import csv
import importlib.metadata
from itertools import combinations
from pathlib import Path

import numpy as np

from inspect_epic import CHANNELS
from . import epic_data, physics
from .artifacts import digest, read_json, write_json


MODEL_NAMES = ("baseline", "harmonic")
ABS_TOL = 1e-10


def code_version():
    return {
        "extractor": epic_data.version(),
        "experiment": digest(Path(__file__)),
        "packages": {name: importlib.metadata.version(name) for name in (
            "numpy", "h5py", "scipy", "matplotlib",
        )},
    }


def temporal_correlations(times, residuals):
    pairs = [[] for _ in range(18)]
    for (first, left), (second, right) in combinations(sorted(zip(times, residuals)), 2):
        bucket = int((second - first) // 7200)
        if bucket < len(pairs):
            pairs[bucket].append((left, right))
    result = []
    for i, samples in enumerate(pairs):
        value = None
        if len(samples) >= 8 and (np.std(samples, axis=0) > 0).all():
            value = float(np.corrcoef(np.asarray(samples).T)[0, 1])
        result.append({"hours": [2 * i, 2 * (i + 1)], "pairs": len(samples), "r": value})
    return result


def development_summary(model, gap_seconds):
    folds = model["development"]
    timestamps = [t for fold in folds for t in fold["timestamps"]]
    correlations, percentiles = {}, {}
    for name in MODEL_NAMES:
        residuals = [error for fold in folds for error in fold[name + "_residuals"]]
        correlations[name] = temporal_correlations(timestamps, residuals)
        percentiles[name] = np.percentile(residuals, [16, 84]).tolist()
    gap_bin = int(gap_seconds // 7200)
    at_gap = {
        name: values[gap_bin]["r"] if gap_bin < len(values) else None
        for name, values in correlations.items()
    }
    return {
        "gap_hours": gap_seconds / 3600,
        "correlation_at_gap": at_gap,
        "correlation_warning": any(r is not None and abs(r) >= 0.3 for r in at_gap.values()),
        "training_correlations": correlations,
        "descriptive_residual_p16_p84": percentiles,
        "development_delta_rmse_range": [min(fold["delta_rmse"] for fold in folds),
                                         max(fold["delta_rmse"] for fold in folds)],
    }


def freeze(work, output):
    packet_path = work / "model-input.json"
    packet = read_json(packet_path)
    manifest_path = work / "manifest.json"
    if digest(manifest_path) != packet["manifest_sha256"]:
        raise ValueError("the current NASA manifest differs from the prepared series")
    output.mkdir(parents=True, exist_ok=False)
    predictions, models = [], {}
    for wavelength in CHANNELS:
        training = [row for row in packet["training"] if row["nm"] == wavelength]
        geometry = [row for row in packet["geometry"] if row["nm"] == wavelength]
        if not geometry:
            raise ValueError(f"insufficient_data: no control geometry at {wavelength} nm")
        model = physics.train(training)
        gap = min(row["t"] for row in geometry) - max(row["t"] for row in training)
        model["uncertainty"] = development_summary(model, gap)
        models[str(wavelength)] = model
        for row in geometry:
            q = np.asarray(row["q"])
            predictions.append({
                **{key: row[key] for key in ("epoch", "nm", "t")},
                **{name: float(q @ model[name]["coefficients"]) for name in MODEL_NAMES},
            })
    protocol = {
        "mode": "development", "days": {"training": [0, 1, 2], "gap": 3, "control": 4},
        "metric": "equal_weight_rmse_per_band", "ridge_candidates": physics.RIDGES,
        "min_per_block": 10, "max_gap_hours": 4, "aperture_coverage": 1.0,
        "abs_tolerance": ABS_TOL, "code": code_version(),
    }
    interpretation = {
        "purpose": "Predict disk-mean reflectance on the frozen temporal block.",
        "limitation": "A single held-out rotation does not establish repeatability across blocks.",
        "gap_assessment": {
            nm: model["uncertainty"]["correlation_at_gap"] for nm, model in models.items()
        },
        "gap_warning": any(model["uncertainty"]["correlation_warning"] for model in models.values()),
    }
    artifacts = {}
    for filename, value in (
        ("predictions.json", predictions), ("profiles.json", models),
        ("protocol.json", protocol), ("interpretation.json", interpretation),
    ):
        artifacts[filename] = write_json(output / filename, value)
    write_json(output / "freeze.json", {
        "artifacts": artifacts, "manifest_sha256": packet["manifest_sha256"],
        "input_sha256": digest(packet_path), "control_sha256": packet["control_sha256"],
        "event": "prediction_frozen",
    })
    return interpretation


def verify_freeze(work, output):
    frozen_path = output / "freeze.json"
    if not frozen_path.is_file():
        raise ValueError("the prediction must be frozen before opening the control")
    frozen = read_json(frozen_path)
    files = ("predictions.json", "profiles.json", "protocol.json", "interpretation.json")
    if frozen.get("event") != "prediction_frozen" or set(frozen["artifacts"]) != set(files):
        raise ValueError("the prediction freeze is incomplete")
    for filename in files:
        if digest(output / filename) != frozen["artifacts"][filename]:
            raise ValueError(f"frozen artifact changed: {filename}")
    for filename, expected in (
        ("model-input.json", frozen["input_sha256"]), ("manifest.json", frozen["manifest_sha256"]),
    ):
        if digest(work / filename) != expected:
            raise ValueError(f"frozen input changed: {filename}")
    if read_json(output / "protocol.json")["code"] != code_version():
        raise ValueError("the processing version has changed since the forecast was frozen")
    return frozen


def evaluate(work, output):
    frozen = verify_freeze(work, output)
    predictions = read_json(output / "predictions.json")
    control_path = work / "private" / "control.json"
    if digest(control_path) != frozen["control_sha256"]:
        raise ValueError("the closed control data changed since preparation")
    control = {(row["epoch"], row["nm"]): row for row in read_json(control_path)}
    write_json(output / "events.json", [
        {"event": "prediction_frozen", "snapshot_sha256": digest(output / "freeze.json")},
        {"event": "validation_control_opened", "control_sha256": digest(control_path)},
    ])
    evaluated = []
    for row in predictions:
        observation = control[(row["epoch"], row["nm"])]
        if observation["t"] != row["t"]:
            raise ValueError("control timestamp does not match the fixed forecast")
        observed = observation["y"]
        evaluated.append({
            **row, "observed": observed,
            **{name + "_residual": observed - row[name] if observed is not None else None
               for name in MODEL_NAMES},
        })
    metrics = {}
    profiles = read_json(output / "profiles.json")
    for wavelength in CHANNELS:
        rows = [row for row in evaluated if row["nm"] == wavelength and row["observed"] is not None]
        epic_data.check_coverage([(row["t"], 4) for row in rows], (4,), f"control at {wavelength} nm")
        observed = [row["observed"] for row in rows]
        scores = {name: physics.rmse(observed, [row[name] for row in rows]) for name in MODEL_NAMES}
        metrics[str(wavelength)] = {
            "observations": len(rows),
            "excluded_photometry": sum(row["nm"] == wavelength for row in evaluated) - len(rows),
            "rmse_baseline": scores["baseline"], "rmse_harmonic": scores["harmonic"],
            "delta_rmse": scores["harmonic"] - scores["baseline"],
            **profiles[str(wavelength)]["uncertainty"],
        }
    conclusions = {
        "bands_nm": metrics,
        "harmonic_improved_both_on_this_block": all(row["delta_rmse"] < 0 for row in metrics.values()),
        "independent_control_uncertainty": "Unavailable with one independent control block.",
    }
    with (output / "control-forecast.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=evaluated[0].keys())
        writer.writeheader()
        writer.writerows(evaluated)
    write_json(output / "metrics.json", conclusions)
    write_json(output / "diagnostics.json", read_json(work / "private" / "diagnostics.json"))
    draw_graph(evaluated, output)
    write_report(work, output, conclusions)
    return conclusions


def draw_graph(rows, output):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 6), dpi=150, layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 1, sharex=True)
    for wavelength, axis in zip(CHANNELS, axes, strict=True):
        band = [row for row in rows if row["nm"] == wavelength]
        hours = [(row["t"] - 4 * epic_data.DAY) / 3600 for row in band]
        axis.plot(hours, [row["baseline"] for row in band], "--", color="#6a6f79", label="Uniform")
        axis.plot(hours, [row["harmonic"] for row in band], color="#007b78", label="First harmonic")
        axis.scatter(hours, [row["observed"] for row in band], color="#102124", s=18, label="EPIC")
        axis.set_ylabel(f"{wavelength} nm")
        axis.grid(alpha=0.16)
    axes[0].legend(frameon=False, loc="best")
    axes[1].set_xlabel("UTC hours from start of held-out block")
    fig.suptitle("Earth | Held-out disk-mean reflectance")
    fig.savefig(output / "held-out.png")


def write_report(work, output, conclusions):
    manifest = read_json(work / "manifest.json")
    lines = [
        "# Earth EPIC 0A",
        "",
        f"Режим `development`. Начало окна UTC {manifest['start_utc']}. "
        "Дни 1–3 использованы для обучения, день 4 зарезервирован, день 5 отложен для контроля.",
        "",
        "| Полоса, нм | Эпохи | RMSE однородной | RMSE гармоники | ΔRMSE |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for wavelength, metrics in conclusions["bands_nm"].items():
        lines.append(
            f"| {wavelength} | {metrics['observations']} | {metrics['rmse_baseline']:.6g} | "
            f"{metrics['rmse_harmonic']:.6g} | {metrics['delta_rmse']:+.6g} |"
        )
    lines.extend(["", "Один контрольный блок не позволяет оценить разброс между независимыми блоками."])
    if any(row["correlation_warning"] for row in conclusions["bands_nm"].values()):
        lines.append("Остатки разработки указывают на возможную зависимость на масштабе зазора.")
    lines.extend(["", "График — `held-out.png`. Остатки и прогнозы — `control-forecast.csv`."])
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_experiment(work, output):
    freeze(work, output)
    return evaluate(work, output)
