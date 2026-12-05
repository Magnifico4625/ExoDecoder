"""Staged sector-only forward check of the frozen EPIC 0A models."""

import csv
import json
import os
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import epic_data, experiment, replication, replication_transfer, resolved_modulation
from . import sector_geometry as geometry, sector_range
from .artifacts import digest, encoded, hexdigest, read_json, write_json


WORKSPACE = Path("data/earth-epic-sector-forward-check")
SAMPLE = Path("epic_1b_20261129171658_04.h5")
SELECTION_SHA = "2d2f30dd1676c752fdf62b75f4d07f2a4285aa880ed6e88a4b9893b668f97fe2"
WINDOWS = tuple(primary for primary, _ in replication.PAIRS)
MODELS = experiment.MODEL_NAMES
MSE_TIE = 1e-12


def keep(path, document):
    if path.exists():
        if read_json(path) != document:
            raise ValueError(f"{path.name}: committed sector-forward artifact has changed")
        return digest(path)
    return write_json(path, document)


def pilot(sample, output):
    sha = digest(sample)
    if sha != replication.LOCAL_SAMPLE_SHA:
        raise ValueError("the local V4 pilot differs from the checked November sample")
    document = {"id": SAMPLE.name, "sha256": sha, "sectors": list(geometry.SECTORS),
                **geometry.extract(sample, verify_disk=True)}
    keep(output / "pilot.json", document)
    return document


def probe(sample, output, token, limit):
    if not 0 < limit <= sector_range.PROBE_LIMIT:
        raise ValueError("supply a positive range probe budget of at most 64 MiB")
    sha = digest(sample)
    if sha != replication.LOCAL_SAMPLE_SHA:
        raise ValueError("the local reference for the range probe differs from the checked sample")
    receipt_path = output / "range-probe.json"
    previous_charge = 0
    if receipt_path.is_file():
        existing = read_json(receipt_path)
        if existing["matched_local"] and existing["local_sha256"] == sha:
            return existing
        previous_charge = existing.get("cumulative_charged_bytes", existing["charged_bytes"])
    row = {
        "id": SAMPLE.name, "bytes": sample.stat().st_size,
        "url": f"https://{epic_data.NASA_HOST}/asdc-prod-protected/DSCOVR/DSCOVR_EPIC_L1B_4/2026.11/{SAMPLE.name}",
    }
    if limit <= previous_charge:
        raise ValueError("the cumulative 64 MiB limit for the reference range probe is exhausted")
    with sector_range.RangeFile(row, token, limit - previous_charge) as source:
        try:
            remote = geometry.extract(source, prefetch=source.prefetch)
            if remote != geometry.extract(sample):
                raise ValueError("geometry over HTTP ranges differs from the verified local sample")
        except (ValueError, KeyError, OSError) as error:
            write_json(receipt_path, {"matched_local": False, "id": row["id"], "local_sha256": sha,
                                      "cumulative_charged_bytes": previous_charge + source.charged,
                                      **source.evidence()})
            raise ValueError(f"range probe failed: {error}") from None
        receipt = {"matched_local": True, "id": row["id"], "local_sha256": sha, **source.evidence(),
                   "cumulative_charged_bytes": previous_charge + source.charged,
                   "array_sha256": {str(band["nm"]): band["array_sha256"] for band in remote["bands"]}}
    write_json(receipt_path, receipt)
    return receipt


def protocol(root):
    windows, selected = {}, {}
    for start in WINDOWS:
        work = replication.window(root, start)
        frozen = root / "result" / "windows" / start
        manifest = replication.read_manifest(root, start)["rows"]
        freeze = experiment.verify_freeze(work, frozen)
        control_path = work / "private" / "control.json"
        if digest(control_path) != freeze["control_sha256"]:
            raise ValueError(f"{start}: the 0A control differs from its fixed snapshot")
        controls = resolved_modulation.keyed(read_json(control_path))
        epochs = sorted(set.intersection(*(
            {epoch for (epoch, nm), row in controls.items() if nm == band and row["y"] is not None}
            for band in geometry.BANDS
        )))
        selected[start] = [manifest[epoch]["id"] for epoch in epochs]
        frozen_predictions = resolved_modulation.keyed(read_json(frozen / "predictions.json"))
        profiles = read_json(frozen / "profiles.json")
        prior = read_json(frozen / "metrics.json")["bands_nm"]
        channels = {str(nm): {model: profiles[str(nm)][model]["coefficients"] for model in MODELS}
                    for nm in geometry.BANDS}
        entries = []
        for epoch in epochs:
            row = manifest[epoch]
            record_path = epic_data.record_path(work, row["id"])
            record = read_json(record_path)
            if (row["block"] != 4 or record["source"] != row
                    or hexdigest(encoded(record["result"])) != record["result_sha256"]):
                raise ValueError(f"{row['id']}: invalid 0A record")
            bands = {}
            for band in record["result"]["bands"]:
                nm = band["nm"]
                observed = controls[(epoch, nm)]
                predicted = frozen_predictions[(epoch, nm)]
                if band["t"] != observed["t"] or band["t"] != predicted["t"] or band["q"] != observed["q"]:
                    raise ValueError(f"{row['id']}: band timing or geometry differs from the 0A snapshot")
                bands[str(nm)] = {**{field: band[field] for field in ("utc", "area", "q")},
                                  **{model: predicted[model] for model in MODELS}}
            entries.append({"source": row, "epoch": epoch, "bands": bands, "product": record["result"]["product"],
                            "source_sha256": record["source_sha256"], "record_sha256": digest(record_path),
                            "frame_sha256": record["frame"]["sha256"]})
        windows[start] = {"freeze_sha256": digest(frozen / "freeze.json"), "coefficients": channels, "entries": entries,
                          "reference_disk_rmse": {band: {model: prior[band][f"rmse_{model}"] for model in MODELS}
                                                  for band in channels}}
    stamp = hexdigest(json.dumps(selected, sort_keys=True, separators=(",", ":")).encode())
    if stamp != SELECTION_SHA:
        raise ValueError("the 38 control granules differ from the preregistered selection")
    sizes = [entry["source"]["bytes"] for window in windows.values() for entry in window["entries"]]
    return {"mode": "development", "selection_sha256": stamp, "planned": len(sizes),
            "full_hdf5_bytes": sum(sizes), "max_hdf5_bytes": max(sizes), "raw_cache_limit": epic_data.RAW_LIMIT,
            "mse_tie": MSE_TIE, "absolute_tolerance": geometry.TOL, "windows": windows}


def plan(root, output):
    document = protocol(root)
    keep(output / "protocol.json", document)
    return {key: document[key] for key in ("planned", "full_hdf5_bytes", "max_hdf5_bytes", "raw_cache_limit")}


def check_geometry(entry, document):
    source = entry["source"]
    if (document["id"] != source["id"] or document["registered_source_sha256"] != entry["source_sha256"]
            or document["product"] != entry["product"] or len(document["bands"]) != len(geometry.BANDS)
            or {band["nm"] for band in document["bands"]} != set(geometry.BANDS)):
        raise ValueError(f"{source['id']}: sector geometry provenance differs")
    for band in document["bands"]:
        expected = entry["bands"][str(band["nm"])]
        q = np.asarray(band["q"])
        if (band["utc"] != expected["utc"] or band["area"] != expected["area"]
                or sum(band["sector_areas"]) != expected["area"] or q.shape != (4, 3)
                or not np.allclose(q.sum(axis=0), expected["q"], atol=geometry.TOL, rtol=0)):
            raise ValueError(f"{source['id']}: sector geometry does not reproduce the archived 0A moments")


def charged_ranges(ledger):
    return sum(row.get("charged_bytes", row["reserved_bytes"]) for row in ledger["attempts"])


def prepare_ranges(output, row, token, budget):
    ledger_path = output / "range-transfer.json"
    ledger = read_json(ledger_path) if ledger_path.exists() else {"attempts": []}
    full = replication_transfer.load_ledger(output)
    replication_transfer.settle_attempt(output, full)
    limit = min(sector_range.PROBE_LIMIT, budget - charged_ranges(ledger) - full["received_bytes"])
    if limit <= 0:
        raise ValueError("the approved cumulative range transfer budget is exhausted")
    attempt = {"id": row["id"], "reserved_bytes": limit}
    with sector_range.RangeFile(row, token, limit) as source:
        ledger["attempts"].append(attempt)
        write_json(ledger_path, ledger)
        try:
            document = geometry.extract(source, prefetch=source.prefetch)
        finally:
            attempt.update(source.evidence())
            write_json(ledger_path, ledger)
    return document, {"transport": "https-range", **source.evidence(), "full_file_sha256_verified": False}


def prepare(output, directories, transport, budget, token):
    pinned = read_json(output / "protocol.json")
    if transport == "range" and not read_json(output / "range-probe.json")["matched_local"]:
        raise ValueError("an accepted range probe is required before preparing the control series")
    complete = 0
    missing = []
    for window in pinned["windows"].values():
        for entry in window["entries"]:
            row = entry["source"]
            path = output / "geometry" / f"{row['id']}.json"
            receipt = output / "geometry-fingerprints" / path.name
            if path.exists():
                check_geometry(entry, read_json(path))
                keep(receipt, {"sha256": digest(path)})
                if (output / "private" / "owners" / f"{row['id']}.json").exists():
                    temporary, owner = epic_data.temporary_source(output, row)
                    temporary.unlink(missing_ok=True)
                    owner.unlink()
                complete += 1
                continue
            local = epic_data.local_source(directories, row["id"])
            temporary, owner = None, None
            if local is None:
                if transport == "local":
                    missing.append(row["id"])
                    continue
                if transport == "range":
                    document, evidence = prepare_ranges(output, row, token, budget)
                else:
                    temporary, owner = epic_data.temporary_source(output, row)
                    ledger = replication_transfer.load_ledger(output)
                    replication_transfer.settle_attempt(output, ledger)
                    selective_path = output / "range-transfer.json"
                    selective = charged_ranges(read_json(selective_path)) if selective_path.exists() else 0
                    replication_transfer.download(row, temporary, output, ledger, budget - selective, token)
                    local = temporary
            if local is not None:
                if epic_data.digests(local, row) != entry["source_sha256"]:
                    raise ValueError(f"{row['id']}: the full source SHA-256 differs from 0A")
                document = geometry.extract(local)
                evidence = {"transport": "https-full" if temporary else "local", "full_file_sha256_verified": True}
            packet = {"id": row["id"], "registered_source_sha256": entry["source_sha256"], **document,
                      "evidence": evidence}
            check_geometry(entry, packet)
            stamp = keep(path, packet)
            check_geometry(entry, read_json(path))
            keep(receipt, {"sha256": stamp})
            if temporary is not None:
                temporary.unlink()
                owner.unlink()
            complete += 1
            print(f"Committed geometry {complete}/{pinned['planned']} {row['id']}", flush=True)
    return {"complete": complete, "missing": missing}


def project(band, expected, coefficients):
    q = np.asarray(band["q"])
    result = {}
    for model in MODELS:
        values = q @ coefficients[model]
        if not np.isfinite(values).all() or abs(values.sum() - expected[model]) > geometry.TOL:
            raise ValueError(f"{model}: sector forecasts do not reproduce the frozen disk")
        result[model] = {"disk": expected[model], "sectors": values.tolist()}
    return result


def freeze(output):
    pinned_path = output / "protocol.json"
    pinned = read_json(pinned_path)
    predicted, missing = {}, []
    for start, window in pinned["windows"].items():
        for entry in window["entries"]:
            name = entry["source"]["id"]
            path = output / "geometry" / f"{name}.json"
            if not path.is_file():
                missing.append(name)
                continue
            stamp = digest(path)
            if read_json(output / "geometry-fingerprints" / path.name)["sha256"] != stamp:
                raise ValueError(f"{name}: compact geometry changed since it was committed")
            packet = read_json(path)
            check_geometry(entry, packet)
            bands = {}
            for band in packet["bands"]:
                nm = str(band["nm"])
                bands[nm] = {
                    "utc": band["utc"], "area_grid_sha256": band["area_grid_sha256"],
                    "sector_areas": band["sector_areas"],
                    **project(band, entry["bands"][nm], window["coefficients"][nm]),
                }
            predicted[name] = {"window": start, "epoch": entry["epoch"], "geometry_sha256": stamp, "bands": bands}
    if not predicted:
        raise ValueError("there is no checked control geometry to freeze")
    stamp = keep(output / "predictions.json", predicted)
    receipt = {"mode": "development", "protocol_sha256": digest(pinned_path), "predictions_sha256": stamp,
               "predicted": len(predicted), "missing": missing}
    keep(output / "freeze.json", receipt)
    return receipt


def read_frozen(output):
    receipt_path = output / "freeze.json"
    if not receipt_path.is_file():
        raise ValueError("freeze the sector forward forecasts before reading observed signal")
    receipt = read_json(receipt_path)
    for name in ("protocol", "predictions"):
        path = output / (name + ".json")
        if not path.is_file() or digest(path) != receipt[name + "_sha256"]:
            raise ValueError(f"the frozen {name} has changed or is missing")
    return receipt, read_json(output / "protocol.json"), read_json(output / "predictions.json")


def read_observation(root, start, entry, forecast):
    name = entry["source"]["id"]
    work = replication.window(root, start)
    path = epic_data.record_path(work, name)
    if digest(path) != entry["record_sha256"]:
        raise ValueError(f"{name}: the original photometry record differs from the protocol")
    record = read_json(path)
    archive = resolved_modulation.load_frame(work, {"id": name, "frame_sha256": entry["frame_sha256"]}, record)
    outcomes = {}
    for wavelength, (band, _, sectors, area) in archive.items():
        expected = forecast["bands"][str(wavelength)]
        if (band["utc"] != expected["utc"] or band["y"] is None
                or geometry.array_stamp(area) != expected["area_grid_sha256"]
                or [sector["area"] for sector in sectors] != expected["sector_areas"]):
            raise ValueError(f"{name}: control photometry and forecast aperture do not match")
        observed = np.asarray([sector["partial_contribution"] for sector in sectors])
        if abs(observed.sum() - band["y"]) > geometry.TOL:
            raise ValueError(f"{name}: the observed sectors do not reproduce the archived disk measurement")
        outcomes[str(wavelength)] = (observed, band["y"], expected)
    return outcomes


def score(samples):
    if not samples:
        return None
    observed = np.asarray([values for values, _, _ in samples])
    disk = np.asarray([value for _, value, _ in samples])
    result = {}
    for model in MODELS:
        sector_forecast = np.asarray([item[model]["sectors"] for _, _, item in samples])
        disk_forecast = np.asarray([item[model]["disk"] for _, _, item in samples])
        result[model] = resolved_modulation.error_terms(observed - sector_forecast, disk - disk_forecast)
        result[model]["sector_mse"] = [value**2 for value in result[model]["sector_rmse"]]
    reference = result["baseline"]["sector_mse_sum"]
    gain = reference - result["harmonic"]["sector_mse_sum"]
    return {"models": result, "sector_gain": gain, "gain_percent": 100 * gain / reference if reference > 0 else None,
            "outcome": "improved" if gain > MSE_TIE else "worsened" if gain < -MSE_TIE else "tie"}


def evaluate(root, output):
    receipt, pinned, predicted = read_frozen(output)
    rows = []
    for start, window in pinned["windows"].items():
        samples = {str(nm): [] for nm in geometry.BANDS}
        missing = []
        for entry in window["entries"]:
            name = entry["source"]["id"]
            if name in predicted:
                for nm, measurement in read_observation(root, start, entry, predicted[name]).items():
                    samples[nm].append(measurement)
            else:
                missing.append(name)
        for nm, values in samples.items():
            metrics = score(values)
            if metrics is not None and not missing and any(
                abs(metrics["models"][model]["disk_rmse"] - window["reference_disk_rmse"][nm][model]) > geometry.TOL
                for model in MODELS
            ):
                raise ValueError(f"{start} {nm} nm: validation does not reproduce the archived disk RMSE")
            rows.append({"window": start, "nm": int(nm), "epochs": len(values), "planned": len(window["entries"]),
                         "missing_geometry": missing, "metrics": metrics})
    result = {"mode": "development", "freeze_sha256": digest(output / "freeze.json"),
              "n_granules": receipt["predicted"], "rows": rows}
    keep(output / "metrics.json", result)
    report(output, rows)
    return result


def report(output, rows):
    outcome_labels = {"improved": "меньше", "worsened": "больше", "tie": "численная ничья"}
    fields = ("control_utc", "nm", "epochs", "planned", "sector_baseline", "sector_harmonic", "sector_gain",
              "gain_percent", "disk_baseline", "disk_harmonic", "cross_baseline", "cross_harmonic")
    lines = ["# Геометрический прогноз секторной яркости EPIC", "", "Режим development. "
             "Прогноз использует только секторную геометрию и зафиксированные коэффициенты 0A.", "",
             "| Дата UTC | нм | Эпохи | Σ MSE однородной | Σ MSE гармоники | "
             "Изменение секторной ошибки | MSE диска одн. / гарм. | Перекрёстный вклад одн. / гарм. |",
             "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |"]
    pending = output / "scores.pending"
    with pending.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            day = (date.fromisoformat(row["window"]) + timedelta(days=4)).isoformat()
            entry = {"control_utc": day, **{key: row[key] for key in ("nm", "epochs", "planned")}}
            prefix = f"| {day} | {row['nm']} | {row['epochs']}/{row['planned']} | "
            values = row["metrics"]
            if values is None:
                lines.append(prefix + "— | — | Нет геометрии | — | — |")
            else:
                base, harm = (values["models"][model] for model in MODELS)
                percent = values["gain_percent"]
                change = f"{outcome_labels[values['outcome']]} на {abs(percent):.1f}%" if percent and values[
                    "outcome"] != "tie" else outcome_labels[values["outcome"]]
                if row["missing_geometry"]:
                    change += " на частичном наборе"
                lines.append(prefix + f"{base['sector_mse_sum']:.7g} | {harm['sector_mse_sum']:.7g} | {change} | "
                             f"{base['disk_mse']:.6g} / {harm['disk_mse']:.6g} | "
                             f"{base['cross_mse']:+.6g} / {harm['cross_mse']:+.6g} |")
                entry.update(sector_baseline=base["sector_mse_sum"], sector_harmonic=harm["sector_mse_sum"],
                             sector_gain=values["sector_gain"], gain_percent=percent,
                             disk_baseline=base["disk_mse"], disk_harmonic=harm["disk_mse"],
                             cross_baseline=base["cross_mse"], cross_harmonic=harm["cross_mse"])
            writer.writerow(entry)
    pending.replace(output / "scores.csv")
    lines += ["", "Отрицательный перекрёстный вклад означает компенсацию ошибок секторов в дисковой сумме. "
              "Положительное значение секторного выигрыша в CSV означает меньшую ошибку гармоники.", "",
              "[Таблица](scores.csv) · [Машиночитаемые метрики](metrics.json) · [Фиксация](freeze.json)", ""]
    pending = output / "report.pending"
    pending.write_text("\n".join(lines), encoding="utf-8")
    pending.replace(output / "report.md")


def add_arguments(parser):
    parser.add_argument("action", choices=("pilot", "plan", "probe", "prepare", "freeze", "evaluate"))
    parser.add_argument("--source", type=Path, default=replication.WORKSPACE)
    parser.add_argument("--output", type=Path, default=WORKSPACE)
    parser.add_argument("--sample", type=Path, default=SAMPLE)
    parser.add_argument("--from-dir", type=Path, action="append", default=[])
    parser.add_argument("--transport", choices=("local", "range", "full"), default="local")
    parser.add_argument("--max-transfer-bytes", type=int, default=0)


def execute(options):
    output, source = options.output.resolve(), options.source.resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("sector-forward output must be separate from the archived 0A source")
    with epic_data.writer_lock(output):
        if options.action == "pilot":
            result = pilot(options.sample.resolve(), output)
        elif options.action == "plan":
            result = plan(source, output)
        elif options.action == "probe":
            result = probe(options.sample.resolve(), output, os.environ.get("EARTHDATA_TOKEN"), options.max_transfer_bytes)
        elif options.action == "prepare":
            result = prepare(output, options.from_dir, options.transport,
                             options.max_transfer_bytes, os.environ.get("EARTHDATA_TOKEN"))
        elif options.action == "freeze":
            result = freeze(output)
        else:
            result = evaluate(source, output)
    print(json.dumps(result, indent=2))
