"""Reproduce the Earth 0A protocol on the registered EPIC windows."""

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from . import epic_data, frames128
from . import replication_transfer as transfer
from .artifacts import digest, encoded, hexdigest, read_json, write_json


WORKSPACE = Path("data/earth-epic-0a-replication")
PAIRS = (
    ("2026-02-01", "2026-02-06"),
    ("2026-06-01", "2026-06-06"),
    ("2026-09-01", "2026-09-06"),
)
MANIFEST_SHA = {
    "2026-02-01": "6f835e7b3dd6daa4531ad307be276119960bf63b9a591762b4382522fc9f7a94",
    "2026-06-01": "fcc4de4a2549fbe485f68da61d32d560a46ed04ac6dad589e721cf9b5bff7031",
    "2026-09-01": "cb90ac27e0dd7d4ec8b0b9c2b02a68e678e9c11086554c758dc135d0fbb07723",
    "2026-02-06": "c3c692a878a1f458af4b9dd2795114c7e62b4f8be983a1b1be832e8a3df4c142",
    "2026-06-06": "08dae8992f9a94c601512d182a78bec92c5c925b6fa76d7656d194ad275f2570",
    "2026-09-06": "3adc046b0b013d84b198c800157e07f29f1e2a446fb0922ba7abdd4f2548bd10",
}
LOCAL_SAMPLE_SHA = "96428edf19b04d052754224fcaa109a1fad571c4ace2326522fae63083ea6ccc"


def select_manifest(manifest):
    start = datetime.fromisoformat(manifest["start_utc"])
    by_id = {}
    for row in manifest["rows"]:
        within_window = int((epic_data.epoch_of(row["id"]) - start).total_seconds())
        block, seconds = divmod(within_window, epic_data.DAY)
        if block == 3:
            continue
        if block not in epic_data.BLOCKS or block != row["block"] or row["bytes"] <= 0:
            raise ValueError(f"{row['id']}: invalid registered block or file size")
        if by_id.setdefault(row["id"], (seconds, row)) != (seconds, row):
            raise ValueError(f"{row['id']}: conflicting metadata")
    selected = []
    for block in epic_data.BLOCKS:
        available = {name: entry for name, entry in by_id.items() if entry[1]["block"] == block}
        if len(available) <= 13:
            samples = list(available.values())
        else:
            samples = []
            for slot in range(13):
                center = (2 * slot + 1) * epic_data.DAY
                nearest = min(available, key=lambda name: (abs(26 * available[name][0] - center), name))
                samples.append(available.pop(nearest))
        times = sorted(second for second, _ in samples)
        if len(times) < 12 or len({t // 7200 for t in times}) < 10:
            raise ValueError(f"window {start.date()} block {block}: inadequate metadata coverage")
        epic_data.check_coverage([(t + block * epic_data.DAY, block) for t in times], (block,), "catalog")
        selected.extend(row for _, row in samples)
    return {**manifest, "rows": sorted(selected, key=lambda row: row["id"])}


def window(root, start):
    if start not in MANIFEST_SHA:
        raise ValueError("the window is not part of the preregistered study")
    return root / "windows" / start


def read_manifest(root, start):
    path = window(root, start) / "manifest.json"
    if digest(path) != MANIFEST_SHA[start]:
        raise ValueError(f"{start}: manifest differs from the preregistration")
    return read_json(path)


def study(root):
    path = root / "study.json"
    result = read_json(path) if path.exists() else {"active": [primary for primary, _ in PAIRS], "replacements": []}
    if len(result["active"]) != len(PAIRS) or any(
        chosen not in pair for chosen, pair in zip(result["active"], PAIRS, strict=True)
    ):
        raise ValueError("the active study windows violate the preregistration")
    return result


def plan(root):
    for start in MANIFEST_SHA:
        path = window(root, start) / "manifest.json"
        if not path.exists():
            date = datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            manifest = select_manifest(epic_data.catalog(date))
            if hexdigest(encoded(manifest)) != MANIFEST_SHA[start]:
                raise ValueError(f"{start}: current NASA catalog differs from the preregistration")
            write_json(path, manifest)
    return {start: manifest_summary(read_manifest(root, start)) for start in MANIFEST_SHA}


def manifest_summary(manifest):
    return {"selected": len(manifest["rows"]), "bytes": sum(row["bytes"] for row in manifest["rows"]),
            "largest_bytes": max(row["bytes"] for row in manifest["rows"])}


def check_local_export(root, path):
    sha = digest(path)
    if sha != LOCAL_SAMPLE_SHA:
        raise ValueError("the local export check requires the verified November V4 granule")
    start = epic_data.epoch_of(path.name).replace(hour=0, minute=0, second=0)
    row = {"id": path.name}
    observed = epic_data.extract(path, row, sha, epic_data.version(), start)
    if "exclude" in observed["result"]:
        raise ValueError(observed["result"]["exclude"])
    target = root / "checks" / "local-128.npz"
    result = frames128.export(path, target, observed)
    if not all(check["limb_cells"] and check["area"] == check["valid_area"] for check in result["checks"]):
        raise ValueError("local sample did not exercise a complete aperture with limb bins")
    evidence = {**result, "source_sha256": sha, "exporter_sha256": digest(Path(frames128.__file__))}
    write_json(root / "checks" / "local-128.json", evidence)
    return evidence


def confirm_export(root):
    evidence = read_json(root / "checks" / "local-128.json")
    if (
        evidence["source_sha256"] != LOCAL_SAMPLE_SHA
        or evidence["exporter_sha256"] != digest(Path(frames128.__file__))
        or evidence["sha256"] != digest(root / "checks" / "local-128.npz")
    ):
        raise ValueError("rerun the local 128×128 export check before downloading granules")


def saved_record(work, row, processing):
    record = epic_data.existing_record(work, row, processing)
    if record is None or "exclude" in record["result"]:
        return record
    target = frames128.frame_path(work, row["id"])
    if record["frame"]["sha256"] != digest(target):
        raise ValueError(f"{row['id']}: committed frame does not match the record")
    return record


def commit_granule(work, source, row, processing, start):
    sha = epic_data.digests(source, row)
    record = epic_data.extract(source, row, sha, processing, start)
    if "exclude" not in record["result"]:
        record["frame"] = frames128.export(source, frames128.frame_path(work, row["id"]), record)
    write_json(epic_data.record_path(work, row["id"]), record)
    return saved_record(work, row, processing)


def prepare_window(root, start, manifest, directories, ledger, limit, token):
    work = window(root, start)
    epoch = datetime.fromisoformat(manifest["start_utc"])
    processing = epic_data.version()
    records = []
    for index, row in enumerate(manifest["rows"], 1):
        saved = saved_record(work, row, processing)
        owner = root / "private" / "owners" / f"{row['id']}.json"
        if saved is not None:
            if owner.exists():
                partial, owner = epic_data.temporary_source(root, row)
                partial.unlink(missing_ok=True)
                owner.unlink()
        else:
            local = epic_data.local_source(directories, row["id"])
            if local is None:
                partial, owner = epic_data.temporary_source(root, row)
                transfer.download(row, partial, root, ledger, limit, token)
                saved = commit_granule(work, partial, row, processing, epoch)
                partial.unlink()
                owner.unlink()
            else:
                saved = commit_granule(work, local, row, processing, epoch)
            print(f"{start} {index}/{len(manifest['rows'])} {row['id']}", flush=True)
        records.append(saved)
    if epic_data.raw_usage(root):
        raise ValueError("the shared raw cache must be emptied before switching windows")
    epic_data.package_records(work, manifest, records)
    geometry = read_json(work / "model-input.json")["geometry"]
    for wavelength in (680, 780):
        epic_data.check_coverage(
            [(row["t"], 4) for row in geometry if row["nm"] == wavelength],
            (4,), f"{start} control geometry {wavelength} nm",
        )
    products = [record["result"]["product"] for record in records if "exclude" not in record["result"]]
    write_json(work / "prepared.json", {
        "window": start, "granules": len(records), "frames": sum("frame" in record for record in records),
        "frame_bytes": sum(record.get("frame", {}).get("bytes", 0) for record in records),
        "calibration_file": products[0]["calibration_file"],
        "geolocation_algorithm": products[0]["geolocation_algorithm"],
        "model_input_sha256": digest(work / "model-input.json"),
    })


def prepare(root, directories, limit, token):
    with epic_data.writer_lock(root):
        confirm_export(root)
        selected = [(start, read_manifest(root, start)) for start in study(root)["active"]]
        ledger = transfer.load_ledger(root)
        transfer.settle_attempt(root, ledger)
        print(json.dumps({
            "windows": {start: manifest_summary(manifest) for start, manifest in selected},
            "received_bytes": ledger["received_bytes"], "approved_transfer_bytes": limit,
            "free_bytes": shutil.disk_usage(root).free, "raw_limit_bytes": epic_data.RAW_LIMIT,
            "output_reserve_bytes": transfer.OUTPUT_RESERVE,
        }, indent=2), flush=True)
        for start, manifest in selected:
            if (window(root, start) / "prepared.json").exists():
                continue
            prepare_window(root, start, manifest, directories, ledger, limit, token)


def replace_window(root, primary, reason):
    if primary not in dict(PAIRS) or not reason.strip():
        raise ValueError("replacement requires a preregistered primary date and documented reason")
    with epic_data.writer_lock(root):
        if (root / "control-opened.json").exists():
            raise ValueError("an evaluated study cannot change its control windows")
        if epic_data.raw_usage(root):
            raise ValueError("finish or resolve the pending raw granule before replacing a window")
        state = study(root)
        if primary not in state["active"]:
            raise ValueError("that primary window has already been replaced")
        reserve = dict(PAIRS)[primary]
        manifest = read_manifest(root, reserve)
        state["active"][state["active"].index(primary)] = reserve
        replacement = {"primary": primary, "reserve": reserve, "reason": reason,
                       "received_bytes": transfer.load_ledger(root)["received_bytes"],
                       "reserve_bytes": manifest_summary(manifest)["bytes"]}
        state["replacements"].append(replacement)
        write_json(root / "study.json", state)
    return replacement


def add_arguments(parser):
    parser.add_argument("--root", type=Path, default=WORKSPACE)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("plan")
    check = actions.add_parser("check-export")
    check.add_argument("sample", type=Path)
    source = actions.add_parser("prepare")
    source.add_argument("--from-dir", type=Path, action="append", default=[])
    source.add_argument("--max-transfer-bytes", type=int, required=True)
    switch = actions.add_parser("replace")
    switch.add_argument("primary")
    switch.add_argument("--reason", required=True)
    run = actions.add_parser("run")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--reference", type=Path, default=Path("data/earth-epic-0a/result"))


def execute(options):
    root = options.root.resolve()
    if options.action == "plan":
        print(json.dumps(plan(root), indent=2))
    elif options.action == "check-export":
        print(json.dumps(check_local_export(root, options.sample.resolve()), indent=2))
    elif options.action == "prepare":
        prepare(root, options.from_dir, options.max_transfer_bytes, os.environ.get("EARTHDATA_TOKEN"))
    elif options.action == "replace":
        print(json.dumps(replace_window(root, options.primary, options.reason), indent=2))
    else:
        from .replication_report import run_study

        print(json.dumps(run_study(root, options.output.resolve(), options.reference.resolve()), indent=2))
