"""Reproduce the 0A forecast as a sum of measured disk-sector contributions."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from . import epic_data, experiment, frames128, replication
from .artifacts import digest, encoded, hexdigest, read_json, write_json


WORKSPACE = Path("data/earth-epic-resolved-modulation")
WINDOWS = tuple(primary for primary, _ in replication.PAIRS)
BANDS = (780, 680)
SECTORS = ("NW", "NE", "SW", "SE")
MODELS = experiment.MODEL_NAMES
RULES = {
    "mode": "development", "frame_format": "epic-l1b-v4-projected-aperture-128-v1",
    "axis_order": ["east", "south"], "sectors": list(SECTORS),
    "orientation_basis": "NASA north-up L1B and local V4 r07 geolocation",
    "days": {"training": [0, 1, 2], "gap": 3, "control": 4},
    "projection_min": 0.25, "template_min": 1e-10, "direction_min": 0.10,
    "similarity_min": 0.80, "paired_epochs_min": 10,
    "max_center_offset": 1.0, "min_aperture_overlap": 0.99,
    "absolute_tolerance": experiment.ABS_TOL,
}


def keyed(rows):
    indexed = {(row["epoch"], row["nm"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("duplicate observation or prediction in the 0A source")
    return indexed


def inventory(root):
    sources = {}
    for start in WINDOWS:
        work = replication.window(root, start)
        frozen = root / "result" / "windows" / start
        manifest = replication.read_manifest(root, start)
        original_freeze = experiment.verify_freeze(work, frozen)
        control = work / "private" / "control.json"
        if digest(control) != original_freeze["control_sha256"]:
            raise ValueError(f"{start}: 0A control differs from the frozen source")
        original_protocol = read_json(frozen / "protocol.json")
        if original_protocol["days"] != RULES["days"] or original_protocol["mode"] != RULES["mode"]:
            raise ValueError(f"{start}: unexpected training protocol in the 0A source")
        records = []
        for row in manifest["rows"]:
            name = row["id"]
            record_path = epic_data.record_path(work, name)
            record = read_json(record_path)
            if record["source"] != row or record["result_sha256"] != hexdigest(encoded(record["result"])):
                raise ValueError(f"{name}: compact record provenance changed")
            entry = {"id": name, "record_sha256": digest(record_path)}
            if "frame" in record:
                stamp = digest(frames128.frame_path(work, name))
                if stamp != record["frame"]["sha256"]:
                    raise ValueError(f"{name}: compact frame provenance changed")
                entry["frame_sha256"] = stamp
            elif "exclude" not in record["result"]:
                raise ValueError(f"{name}: compact frame missing without source exclusion")
            records.append(entry)
        sources[start] = {"freeze_sha256": digest(frozen / "freeze.json"), "records": records}
    return sources


def register(root, output):
    protocol = {
        "rules": RULES, "sources": inventory(root),
        "code_sha256": {name: digest(Path(__file__).with_name(name))
                        for name in ("resolved_modulation.py", "resolved_report.py")},
    }
    path = output / "protocol.json"
    if path.exists():
        if read_json(path) != protocol:
            raise ValueError("resolved configuration or input differs from its protocol")
    else:
        write_json(path, protocol)
    return protocol


def partition(planes, band):
    shape = (128, 128)
    for key, dtype in frames128.FIELD_TYPES.items():
        if planes[key].shape != shape or planes[key].dtype != np.dtype(dtype):
            raise ValueError(f"invalid shape or dtype for frame plane {key}")
    a, v, s, u = (planes[field] for field in ("area", "valid_area", "signal", "unknown_area"))
    if (np.any(v > a) or np.any(a.astype(np.int32) + u > 256)
            or not np.isfinite(s).all() or np.any(s[v == 0] != 0)):
        raise ValueError("invalid signal or aperture counts in compact frame")
    scale = float(np.abs(s).sum())
    frames128.check_band(planes, band, scale)
    total_area = int(a.sum())
    if total_area <= 0:
        raise ValueError("the compact frame has an empty known aperture")
    east, south = np.indices(shape)
    center = (float(np.sum(a * east) / total_area), float(np.sum(a * south) / total_area))
    right, lower = east >= center[0], south >= center[1]
    codes = right.astype(np.int8) + 2 * lower.astype(np.int8)
    sectors = []
    for index in range(len(SECTORS)):
        select = codes == index
        signal = float(s[select].sum())
        sectors.append({
            "signal": signal, "area": int(a[select].sum()), "valid_area": int(v[select].sum()),
            "unknown_area": int(u[select].sum()), "partial_contribution": signal / total_area,
        })
    if (sum(row["area"] for row in sectors) != band["area"]
            or sum(row["valid_area"] for row in sectors) != band["valid_area"]
            or abs(sum(row["signal"] for row in sectors) - band["signal"]) > 1e-12 * max(1.0, scale)):
        raise ValueError("disk-sector partition did not preserve the source observation")
    return center, sectors


def load_frame(work, entry, record):
    path = frames128.frame_path(work, entry["id"])
    if digest(path) != entry["frame_sha256"]:
        raise ValueError(f"{entry['id']}: compact frame changed since registration")
    with np.load(path, allow_pickle=False) as archive:
        info = json.loads(archive["metadata"].tobytes())
        if (info["format"] != RULES["frame_format"] or info["origin"] != [0, 0]
                or info["native_pixels_per_side"] != 2048 or info["source"] != record["source"]
                or info["source_sha256"] != record["source_sha256"]
                or info["product"] != record["result"]["product"]
                or info["processing_sha256"] != record["processing_sha256"]
                or info["product"]["granule_version"] != "04"
                or info["product"]["product_level"] != "1B"
                or info["product"]["geolocation_algorithm"] != "r07"):
            raise ValueError(f"{entry['id']}: frame schema or orientation provenance differs")
        bands = {}
        planes = {key: archive[key] for key in frames128.FIELD_TYPES}
        if any(plane.shape != (len(BANDS), 128, 128) for plane in planes.values()):
            raise ValueError(f"{entry['id']}: unexpected band count or grid")
        for index, (band, meta) in enumerate(zip(record["result"]["bands"], info["bands"], strict=True)):
            if any(meta[key] != band[key] for key in ("nm", "utc", "q")) or band["nm"] in bands:
                raise ValueError(f"{entry['id']}: band identity, timing or geometry differs")
            arrays = {key: plane[index] for key, plane in planes.items()}
            center, sectors = partition(arrays, band)
            bands[band["nm"]] = (band, center, sectors, arrays["area"])
    if set(bands) != set(BANDS):
        raise ValueError(f"{entry['id']}: expected both passbands in the frame")
    return bands


def paired_aperture(bands):
    _, center_a, _, a = bands[BANDS[0]]
    _, center_b, _, b = bands[BANDS[1]]
    shift = float(np.linalg.norm(np.subtract(center_a, center_b)))
    overlap = float(np.minimum(a, b).sum() / np.maximum(a, b).sum())
    usable = shift <= RULES["max_center_offset"] and overlap >= RULES["min_aperture_overlap"]
    return {"center_offset_cells": shift, "aperture_overlap": overlap, "usable": usable}


def observed_rows(root, start, entries, training, control):
    work = replication.window(root, start)
    discard = {row["epoch"]: row["reason"] for row in read_json(work / "private" / "diagnostics.json")}
    rows, exclusions = [], []
    match = {**training, **control}
    observations = set()
    for epoch, entry in enumerate(entries):
        path = epic_data.record_path(work, entry["id"])
        if digest(path) != entry["record_sha256"]:
            raise ValueError(f"{entry['id']}: compact record changed since registration")
        record = read_json(path)
        if "frame_sha256" not in entry:
            exclusions.append({"id": entry["id"], "reason": record["result"]["exclude"], "day": record["source"]["block"]})
            continue
        bands = load_frame(work, entry, record)
        pair = paired_aperture(bands)
        for nm, (band, center, sectors, _) in bands.items():
            ref = match.get((epoch, nm))
            y = ref["y"] if ref is not None else None
            if ref is not None and (ref["t"] != band["t"] or ref["q"] != band["q"]
                                    or ref["day"] != record["source"]["block"]):
                raise ValueError(f"{entry['id']}: compact row does not match the 0A geometry or split")
            if y is not None and (band["y"] is None or abs(sum(s["partial_contribution"] for s in sectors) - y)
                                  > RULES["absolute_tolerance"]):
                raise ValueError(f"{entry['id']}: 0A disk observation fails sector conservation")
            if ref is not None:
                observations.add((epoch, nm))
            rows.append({
                "id": entry["id"], "epoch": epoch, "nm": nm, "t": band["t"], "utc": band["utc"],
                "day": record["source"]["block"], "q": band["q"], "observed": y,
                "total_area": band["area"], "center": center, "pair_quality": pair, "sectors": sectors,
                "exclusion": (discard.get(epoch) or "not in the 0A observation set") if y is None else None,
            })
    if observations != set(match):
        raise ValueError(f"{start}: 0A epochs without supporting compact frames")
    return rows, exclusions


def sector_coefficients(training_q, training_y, disk_coefficients, ridge):
    """Solve the common ridge fit of sector deviations under a fixed disk sum."""
    training_q, training_y, parent = map(np.asarray, (training_q, training_y, disk_coefficients))
    features = training_q.shape[1]
    weight = 1 / np.sqrt(len(training_q))
    penalty = np.diag(np.sqrt([0] + [ridge] * (features - 1)))
    design = np.vstack((training_q * weight, penalty))
    deviations = training_y - training_y.mean(axis=1, keepdims=True)
    target = np.vstack((deviations * weight, np.zeros((features, len(SECTORS)))))
    correction, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    if rank != features:
        raise ValueError("insufficient rank for sector decomposition on training epochs")
    return parent[:, None] / len(SECTORS) + correction - correction.mean(axis=1, keepdims=True)


def allocate_predictions(rows, training, control, predictions, profiles):
    if set(control) != set(predictions):
        raise ValueError("control epoch list differs from the frozen 0A forecast")
    for nm in BANDS:
        train = [row for row in rows if (row["epoch"], nm) in training and row["nm"] == nm]
        design = np.asarray([row["q"] for row in train])
        target = [[s["partial_contribution"] for s in row["sectors"]] for row in train]
        profile = profiles[str(nm)]
        for model, features in (("baseline", 1), ("harmonic", 3)):
            parent = profile[model]["coefficients"][:features]
            ridge = profile["ridge"] if model == "harmonic" else 0
            coefficients = sector_coefficients(design[:, :features], target, parent, ridge)
            for row in rows:
                key = (row["epoch"], nm)
                if row["nm"] != nm or key not in predictions:
                    continue
                reference = predictions[key]
                terms = np.asarray(row["q"][:features]) @ coefficients
                if row["t"] != reference["t"] or abs(terms.sum() - reference[model]) > RULES["absolute_tolerance"]:
                    raise ValueError("sector forecasts fail the frozen 0A disk sum")
                row[model] = float(reference[model])
                for sector, forecast in zip(row["sectors"], terms, strict=True):
                    sector[model] = float(forecast)


def sector_values(rows, field):
    return np.asarray([[s[field] for s in row["sectors"]] for row in rows])


def error_terms(residuals, whole_residual):
    mse_by_sector = np.mean(residuals**2, axis=0)
    cross = float(2 * sum(np.mean(residuals[:, a] * residuals[:, b])
                          for a, b in combinations(range(len(SECTORS)), 2)))
    disk = float(np.mean(whole_residual**2))
    if abs(mse_by_sector.sum() + cross - disk) > RULES["absolute_tolerance"]:
        raise ValueError("the sector error decomposition fails the disk MSE")
    return {"sector_rmse": np.sqrt(mse_by_sector).tolist(), "disk_rmse": np.sqrt(disk),
            "sector_mse_sum": float(mse_by_sector.sum()), "cross_mse": cross, "disk_mse": disk}


def projected_shares(observation, baseline, harmonic, disk_template):
    g = disk_template - disk_template.mean()
    power = g @ g
    if np.sqrt(power) <= RULES["template_min"]:
        return {"gain": None, "observed": None, "forecast": None, "reason": "weak_disk_template"}
    observed_projection = (g @ (observation - baseline)) / power
    forecast_projection = (g @ (harmonic - baseline)) / power
    gain = float(observed_projection.sum())
    return {
        "gain": gain, "forecast": forecast_projection.tolist(),
        "observed": (observed_projection / gain).tolist() if gain >= RULES["projection_min"] else None,
        "reason": None if gain >= RULES["projection_min"] else "weak_observed_projection",
    }


def usable_control(rows, nm, eligible_ids=None):
    return sorted((row for row in rows if row["nm"] == nm and "harmonic" in row
                   and row["observed"] is not None and (eligible_ids is None or row["id"] in eligible_ids)),
                  key=lambda row: row["t"])


def summarize_band(rows):
    obs = sector_values(rows, "partial_contribution")
    disk_obs = np.asarray([row["observed"] for row in rows])
    forecasts = {model: sector_values(rows, model) for model in MODELS}
    disk = {model: np.asarray([row[model] for row in rows]) for model in MODELS}
    return {
        "epochs": len(rows),
        "shares": projected_shares(obs, forecasts["baseline"], forecasts["harmonic"], disk["harmonic"] - disk["baseline"]),
        "errors": {model: error_terms(obs - forecasts[model], disk_obs - disk[model]) for model in MODELS},
        "coverage": [float(x) for x in np.min(
            [[s["valid_area"] / s["area"] if s["area"] else 0 for s in row["sectors"]] for row in rows], axis=0)],
    }


def directional_cosine(left, right):
    if left is None or right is None:
        return {"cosine": None, "reason": "undefined_projection"}
    a, b = np.asarray(left) - 0.25, np.asarray(right) - 0.25
    norms = (np.linalg.norm(a), np.linalg.norm(b))
    if min(norms) < RULES["direction_min"]:
        return {"cosine": None, "reason": "weak_direction"}
    return {"cosine": float(np.clip((a @ b) / np.prod(norms), -1, 1)), "reason": None}


def analyze_window(root, start, entries):
    work = replication.window(root, start)
    frozen = root / "result" / "windows" / start
    packet = read_json(work / "model-input.json")
    training = keyed(packet["training"])
    control = keyed(read_json(work / "private" / "control.json"))
    if [{k: v for k, v in row.items() if k != "y"} for row in control.values()] != packet["geometry"]:
        raise ValueError(f"{start}: control geometry differs from the frozen model input")
    rows, exclusions = observed_rows(root, start, entries, training, control)
    allocate_predictions(rows, training, control, keyed(read_json(frozen / "predictions.json")),
                         read_json(frozen / "profiles.json"))
    bands = {str(nm): summarize_band(usable_control(rows, nm)) for nm in BANDS}
    parent_results = read_json(frozen / "metrics.json")["bands_nm"]
    for band, outcome in bands.items():
        if outcome["epochs"] != parent_results[band]["observations"] or any(
            abs(outcome["errors"][model]["disk_rmse"] - parent_results[band][f"rmse_{model}"])
            > RULES["absolute_tolerance"] for model in MODELS
        ):
            raise ValueError(f"{start}: disk errors do not match the original evaluation")
    paired = [usable_control(rows, nm) for nm in BANDS]
    common = set.intersection(*({row["id"] for row in group} for group in paired))
    usable = {row["id"] for row in paired[0] if row["id"] in common and row["pair_quality"]["usable"]}
    if len(usable) < RULES["paired_epochs_min"]:
        spectral = {"cosine": None, "reason": "insufficient_paired_epochs"}
    else:
        spectral = directional_cosine(*(summarize_band(usable_control(rows, nm, usable))["shares"]["observed"]
                                       for nm in BANDS))
    return rows, {"bands": bands, "paired_comparison": {**spectral, "epochs": len(usable),
                   "aperture_rejections": len(common) - len(usable)}, "excluded_granules": exclusions,
                  "frames": len(rows) // len(BANDS)}


def evaluate(root, output):
    from . import resolved_report

    if not (output / "protocol.json").is_file():
        raise ValueError("register the resolved-modulation protocol with plan first")
    protocol = register(root, output)
    series, windows = {}, {}
    for start, source in protocol["sources"].items():
        series[start], windows[start] = analyze_window(root, start, source["records"])
    comparisons = {}
    for nm in map(str, BANDS):
        pairs = [{"windows": [a, b], **directional_cosine(
            windows[a]["bands"][nm]["shares"]["observed"], windows[b]["bands"][nm]["shares"]["observed"],
        )} for a, b in combinations(WINDOWS, 2)]
        scores = [row["cosine"] for row in pairs]
        state = ("undetermined" if None in scores else
                 "repeatable" if min(scores) >= RULES["similarity_min"] else "below_threshold")
        comparisons[nm] = {"pairs": pairs, "state": state}
    metrics = {"mode": RULES["mode"], "windows": windows, "between_windows": comparisons,
               "protocol_sha256": digest(output / "protocol.json")}
    resolved_report.write_series(output / "sectors.csv", series)
    resolved_report.draw(output / "resolved-modulation.png", series)
    resolved_report.write_report(output / "report.md", metrics)
    write_json(output / "metrics.json", metrics)
    return metrics


def add_arguments(parser):
    parser.add_argument("action", choices=("plan", "run"))
    parser.add_argument("--source", type=Path, default=replication.WORKSPACE)
    parser.add_argument("--output", type=Path, default=WORKSPACE)


def execute(options):
    source, output = options.source.resolve(), options.output.resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("resolved-modulation output must be separate from the 0A source")
    if options.action == "plan":
        protocol = register(source, output)
        summary = {date: sum("frame_sha256" in row for row in window["records"])
                   for date, window in protocol["sources"].items()}
    else:
        result = evaluate(source, output)
        summary = {"mode": result["mode"], "between_windows": result["between_windows"]}
    print(json.dumps(summary, indent=2))
