"""Catalog planning and bounded preparation of a fresh EPIC window."""

import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np

import inspect_epic
from . import epic_data, frames128, physics, replication, resolved_modulation as resolved
from . import sector_forward, sector_geometry as geometry, sector_range
from .artifacts import digest, read_json, write_json


WORKSPACE = Path("data/earth-epic-sector-holdout")
DATES = ("2026-10-21", "2026-08-15", "2026-04-15")
CHUNK_LIMIT = 64 * 1024**2
CHANNELS = (780, 680)


def plan(root):
    source = read_json(root / "candidate-cmr.json")["selected_catalog"]
    selected = replication.select_manifest(source)
    start = datetime.fromisoformat(selected["start_utc"])
    archived = set()
    data = root.parent
    for path in [
        data / "earth-epic-0a" / "manifest.json",
        *sorted((data / "earth-epic-0a-replication" / "windows").glob("*/manifest.json")),
    ]:
        archived.update(row["id"] for row in read_json(path)["rows"])
    archived.add(sector_forward.SAMPLE.name)
    if start.date().isoformat() not in DATES or any(row["id"] in archived for row in selected["rows"]):
        raise ValueError("the candidate overlaps a previously registered experiment")
    days = {}
    for block in epic_data.BLOCKS:
        times = [(epic_data.epoch_of(row["id"]) - start).total_seconds() - block * epic_data.DAY
                 for row in selected["rows"] if row["block"] == block]
        ordered = [0, *sorted(times), epic_data.DAY]
        days[str(block)] = {"epochs": len(times), "turns": [time / epic_data.DAY for time in times],
                            "covered_two_hour_slots": len({int(time / 7200) for time in times}),
                            "maximum_gap_seconds": max(b - a for a, b in zip(ordered, ordered[1:]))}
    sizes = [row["bytes"] for row in selected["rows"]]
    science_paths = [Path(__file__).with_name(name) for name in (
        "holdout_data.py", "holdout_role.py", "holdout_experiment.py", "sector_geometry.py",
        "sector_range.py", "physics.py",
    )]
    document = {**selected, "candidate_order": list(DATES), "coverage": days,
                "full_hdf5_bytes": sum(sizes), "max_hdf5_bytes": max(sizes),
                "range_ceiling_bytes": len(sizes) * CHUNK_LIMIT, "raw_limit_bytes": epic_data.RAW_LIMIT,
                "science_sha256": {path.name: digest(path) for path in science_paths},
                "days": {"training": [0, 1, 2], "gap": 3, "control": 4},
                "ridge_candidates": list(physics.RIDGES), "primary_nm": 780, "mse_tie": 1e-12}
    sector_forward.keep(root / "protocol.json", document)
    return {key: document[key] for key in ("start_utc", "coverage", "full_hdf5_bytes", "max_hdf5_bytes",
                                          "range_ceiling_bytes", "raw_limit_bytes")}


def image_chunks(granule):
    chunks = []
    for nm in CHANNELS:
        field = granule[f"Band{nm}nm/Image"]
        if field.chunks is None:
            offset = field.id.get_offset()
            if offset is not None:
                chunks.append((offset, field.id.get_storage_size()))
        else:
            for index in range(field.id.get_num_chunks()):
                chunk = field.id.get_chunk_info(index)
                if chunk.size and chunk.byte_offset is not None:
                    chunks.append((chunk.byte_offset, chunk.size))
    return chunks


def extract(source, prefetch=None):
    with h5py.File(source, "r") as granule:
        product = inspect_epic.attributes(
            granule, "granule_version", "product_level", "calibration_file", "geolocation_algorithm",
        )
        if product != {"granule_version": "04", "product_level": "1B", "geolocation_algorithm": "r07",
                       "calibration_file": "EPIC_CalFile_v26.txt"}:
            raise ValueError("the granule does not match the preregistered calibration and geometry version")
        if prefetch is not None:
            prefetch(geometry.geometry_chunks(granule) + image_chunks(granule))
        bands = {}
        for nm in CHANNELS:
            band = granule[f"Band{nm}nm"]
            spatial = geometry.extract_band(band, nm, verify_disk=True)
            observation = inspect_epic.observe_band(granule, nm, False)
            counts = band["Image"][...]
            aperture = band["Geolocation/Earth/Mask"]
            planes, _ = frames128.bin_band(
                counts, aperture[...], inspect_epic.CHANNELS[nm][1],
                aperture_fill(band["Image"]), aperture_fill(aperture),
            )
            signal = observation["sum_reflectance_times_pixel_area"]
            y = observation["mean_reflectance_full_disk"]
            _, sectors = resolved.partition(planes, {"signal": signal, "area": spatial["area"],
                                                    "valid_area": observation["valid_pixels"], "y": y})
            observed = [sector["partial_contribution"] for sector in sectors]
            if (geometry.array_stamp(planes["area"]) != spatial["area_grid_sha256"]
                    or [sector["area"] for sector in sectors] != spatial["sector_areas"]
                    or (y is not None and abs(sum(observed) - y) > geometry.TOL)):
                raise ValueError("geometry and photometry use different projected apertures")
            bands[str(nm)] = {**spatial, "array_sha256": {**spatial["array_sha256"],
                               "Image": geometry.array_stamp(counts)}, "y": y, "observed": observed}
    return {"product": product, "bands": bands}


def aperture_fill(field):
    value = field.attrs.get("_FillValue")
    return np.asarray(value).item() if value is not None else None


def retrieve(row, budget):
    with sector_range.RangeFile(row, os.environ.get("EARTHDATA_TOKEN"), budget) as reader:
        try:
            record = extract(reader, reader.prefetch)
        except (sector_range.RangeFailure, OSError) as exc:
            return {"error": str(exc), "evidence": reader.evidence()}
        except (KeyError, ValueError) as exc:
            record = {"excluded": str(exc)}
        return {"record": record, "evidence": reader.evidence()}


def probe(root, sample, budget):
    if not 0 < budget <= CHUNK_LIMIT:
        raise ValueError("the pilot transfer must be capped at 64 MiB")
    path = root / "range-probe.json"
    if path.exists():
        return read_json(path)
    sha = digest(sample)
    if sha != replication.LOCAL_SAMPLE_SHA:
        raise ValueError("the local range pilot must be the verified V4 sample")
    row = {"id": sample.name, "bytes": sample.stat().st_size,
           "url": f"https://{epic_data.NASA_HOST}/asdc-prod-protected/DSCOVR/DSCOVR_EPIC_L1B_4/2026.11/{sample.name}"}
    remote = retrieve(row, budget)
    local = extract(sample)
    matched = remote.get("record") == local
    evidence = {"matched_local": matched, "sample_sha256": sha, **remote["evidence"],
                "error": remote.get("error")}
    if matched:
        evidence["array_sha256"] = {nm: band["array_sha256"] for nm, band in local["bands"].items()}
    write_json(path, evidence)
    return evidence


def collect(root, budget):
    protocol = read_json(root / "protocol.json")
    probe_doc = read_json(root / "range-probe.json")
    if not probe_doc["matched_local"] or not 0 < budget <= protocol["range_ceiling_bytes"]:
        raise ValueError("a matched pilot and an explicit budget within the preregistered ceiling are required")
    if not os.environ.get("EARTHDATA_TOKEN"):
        raise ValueError("EARTHDATA_TOKEN is required to fetch new granules")
    path = root / "private" / "series-transfer.json"
    ledger = read_json(path) if path.exists() else {"attempts": []}
    inputs = []
    for row in protocol["rows"]:
        target = root / "private" / "records" / f"{row['id']}.json"
        if target.is_file():
            saved = read_json(target)
            if saved["source"] != row or saved["protocol_sha256"] != digest(root / "protocol.json"):
                raise ValueError("a cached record differs from the frozen catalog")
        else:
            inputs.append((row, target))
    n = len(protocol["rows"]) - len(inputs)
    failures = []
    with ProcessPoolExecutor(max_workers=4) as executor:
        pending = {}
        while inputs or pending:
            while inputs and len(pending) < 4:
                left = budget - sector_forward.charged_ranges(ledger)
                if left <= 0:
                    break
                row, target = inputs.pop(0)
                cap = min(CHUNK_LIMIT, left)
                attempt = {"id": row["id"], "reserved_bytes": cap}
                ledger["attempts"].append(attempt)
                write_json(path, ledger)
                pending[executor.submit(retrieve, row, cap)] = (row, target, attempt)
            if not pending:
                raise ValueError("the total transfer budget was exhausted")
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                row, target, attempt = pending.pop(future)
                result = future.result()
                attempt.update(result["evidence"])
                write_json(path, ledger)
                if "error" in result:
                    failures.append({"id": row["id"], "reason": result["error"]})
                    continue
                packet = {"source": row, "protocol_sha256": digest(root / "protocol.json"), **result["record"],
                          "transport": result["evidence"]}
                sector_forward.keep(target, packet)
                n += 1
                print(f"Committed holdout input {n}/{len(protocol['rows'])} {row['id']}", flush=True)
    return {"ready": n, "failures": failures, "charged_bytes": sector_forward.charged_ranges(ledger)}
