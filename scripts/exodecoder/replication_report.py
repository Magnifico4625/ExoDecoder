"""Freeze the three forecasts before releasing their control photometry."""

import csv
import math
from datetime import date, timedelta

from . import epic_data, experiment, replication
from .artifacts import digest, read_json, write_json


REFERENCE_SHA = {
    "protocol.json": "61eb0756129084b40783ce50da0d6f7c55ae69bcd8fbc3a26068bd80778dc628",
    "control-forecast.csv": "1be3463bdf2a2d4d92d5b9a312a1b9e4bea2c89df51f1ecaf83478d883720d5f",
    "metrics.json": "09bad5c68b00b753a911c2f95722435a113a2c36909f3e20d19a70f6fe30cce7",
}


def verify_batch(root, output, dates):
    if len(dates) != len(replication.PAIRS) or len(set(dates)) != len(dates):
        raise ValueError("the control gate requires three distinct preregistered windows")
    verified = {}
    for start in dates:
        work, run = replication.window(root, start), output / "windows" / start
        experiment.verify_freeze(work, run)
        verified[start] = digest(run / "freeze.json")
    return {"event": "all_predictions_frozen", "freezes": verified}


def control_date(start):
    return (date.fromisoformat(start) + timedelta(days=4)).isoformat()


def score_window(run, start, reference=False):
    measured = read_json(run / "metrics.json")["bands_nm"]
    with (run / "control-forecast.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    scored = []
    for wavelength in (680, 780):
        block = measured[str(wavelength)]
        valid = [row for row in rows if int(row["nm"]) == wavelength and row["observed"] != ""]
        if len(valid) != block["observations"] or not valid:
            raise ValueError(f"{start} {wavelength} nm: CSV and metrics disagree on the control sample")
        observed = [float(row["observed"]) for row in valid]
        absolute = {key: [
            abs(y - float(row[key])) for y, row in zip(observed, valid, strict=True)
        ] for key in ("baseline", "harmonic")}
        rmse = {key: math.sqrt(math.fsum(error**2 for error in values) / len(values))
                for key, values in absolute.items()}
        for key in rmse:
            if not math.isclose(rmse[key], block[f"rmse_{key}"], abs_tol=1e-14):
                raise ValueError(f"{start} {wavelength} nm: CSV and metrics disagree on {key} RMSE")
        delta = rmse["harmonic"] - rmse["baseline"]
        if not math.isclose(delta, block["delta_rmse"], abs_tol=1e-14):
            raise ValueError(f"{start} {wavelength} nm: CSV and metrics disagree on ΔRMSE")
        lag = int(block["gap_hours"] // 2)
        correlation = {}
        for key in rmse:
            bins = block["training_correlations"][key]
            correlation[key] = bins[lag] if lag < len(bins) else {"r": None, "pairs": 0}
        scored.append({
            "start_utc": start, "control_utc": control_date(start), "nm": wavelength, "reference": reference,
            "observations": len(valid), "rmse_baseline": rmse["baseline"], "rmse_harmonic": rmse["harmonic"],
            "delta_rmse": delta, "gain_percent": -100 * delta / rmse["baseline"] if rmse["baseline"] else None,
            "wins": sum(h < b for b, h in zip(absolute["baseline"], absolute["harmonic"], strict=True)),
            "gap_hours": block["gap_hours"], "correlation_at_gap": correlation, "correlation_warning":
                block["correlation_warning"],
        })
    return scored


def assess(rows):
    control = [row for row in rows if not row["reference"]]
    wavelengths = {}
    tolerance = experiment.ABS_TOL
    for nm in (680, 780):
        values = [row["delta_rmse"] for row in control if row["nm"] == nm and "delta_rmse" in row]
        wavelengths[str(nm)] = {
            "eligible_days": len(values), "wins": sum(value < -tolerance for value in values),
            "losses": sum(value > tolerance for value in values),
            "ties": sum(abs(value) <= tolerance for value in values),
            "delta_range": [min(values), max(values)] if values else None,
            "repeated": len(values) == 3 and all(value < -tolerance for value in values),
        }
    by_day = {}
    for row in control:
        if row.get("gain_percent") is not None:
            by_day.setdefault(row["start_utc"], {})[row["nm"]] = row["gain_percent"]
    stronger = sum({680, 780}.issubset(pair) and pair[780] > pair[680] for pair in by_day.values())
    near_ir = wavelengths["780"]
    if near_ir["repeated"] and stronger >= 2:
        priority = "spatial_structure"
    elif near_ir["eligible_days"] == 3 and near_ir["wins"] and near_ir["losses"]:
        priority = "time_variation"
    else:
        priority = "inconclusive"
    return {"by_band_nm": wavelengths, "days_780_gain_exceeds_680": stronger, "priority": priority}


def format_summary(rows, verdict, preparation):
    lines = [
        "# Повторная проверка Earth EPIC 0A",
        "",
        "| Контроль UTC | нм | Эпохи | RMSE однородной | RMSE гармоники | ΔRMSE | Выигрыш | Ближе | r одн. (пар) | r гарм. (пар) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        label = row["control_utc"] + (" (референс)" if row["reference"] else "")
        if "reason" in row:
            lines.append(f"| {label} | {row['nm']} | — | — | — | — | — | — | — | — |")
            continue
        r = row["correlation_at_gap"]
        formatted = ["—" if bin["r"] is None else f"{bin['r']:+.2f}" for bin in r.values()]
        gain = "—" if row["gain_percent"] is None else f"{row['gain_percent']:+.2f}%"
        lines.append(
            f"| {label} | {row['nm']} | {row['observations']} | {row['rmse_baseline']:.6g} | "
            f"{row['rmse_harmonic']:.6g} | {row['delta_rmse']:+.6g} | {gain} | {row['wins']} | "
            f"{formatted[0]} ({r['baseline']['pairs']}) | {formatted[1]} ({r['harmonic']['pairs']}) |"
        )
    lines.extend(["", "Корреляции относятся к остаткам на данных разработки около фактического зазора.", ""])
    for wavelength, result in verdict["by_band_nm"].items():
        bounds = result["delta_range"]
        delta = f"{bounds[0]:+.6g}…{bounds[1]:+.6g}" if bounds else "—"
        lines.append(f"- {wavelength} нм. Выигрыш в {result['wins']} из {result['eligible_days']} пригодных дней, ΔRMSE {delta}.")
    lines.extend(["", {
        "spatial_structure": "По заранее заданному критерию приоритет 0B — проверка пространственных структур.",
        "time_variation": "Знак выигрыша на 780 нм меняется между окнами. Приоритет — учёт изменений яркости со временем.",
        "inconclusive": "По заранее заданному критерию приоритет 0B остаётся неопределённым.",
    }[verdict["priority"]], ""])
    for row in rows:
        if "reason" in row and row["nm"] == 680:
            lines.append(f"- {row['control_utc']}. {row['reason']}")
    for period in preparation:
        lines.append(
            f"- Окно {period['window']}. Калибровка `{period['calibration_file']}`, геолокация "
            f"`{period['geolocation_algorithm']}`. Сохранено {period['frames']} гранул с кадрами 128×128."
        )
    lines.append("")
    return "\n".join(lines)


def run_study(root, output, reference):
    for filename, expected in REFERENCE_SHA.items():
        if digest(reference / filename) != expected:
            raise ValueError(f"November reference has changed: {filename}")
    with epic_data.writer_lock(root):
        registration = replication.study(root)
        dates = registration["active"]
        preparation = []
        output.mkdir(parents=True, exist_ok=False)
        for start in dates:
            work = replication.window(root, start)
            replication.read_manifest(root, start)
            prepared = read_json(work / "prepared.json")
            if prepared["model_input_sha256"] != digest(work / "model-input.json"):
                raise ValueError(f"{start}: compact packet differs from the prepared input")
            preparation.append(prepared)
            experiment.freeze(work, output / "windows" / start)
        gate = verify_batch(root, output, dates)
        write_json(output / "all-frozen.json", gate)
        history = root / "control-opened.json"
        if history.exists() and read_json(history) != gate:
            raise ValueError("the study has already opened control for a different forecast batch")
        if not history.exists():
            write_json(history, gate)

        rows = []
        for start in dates:
            run = output / "windows" / start
            try:
                experiment.evaluate(replication.window(root, start), run)
            except ValueError as error:
                if not str(error).startswith("insufficient_data:"):
                    raise
                rows.extend({
                    "start_utc": start, "control_utc": control_date(start), "nm": nm,
                    "reference": False, "reason": str(error),
                } for nm in (680, 780))
            else:
                rows.extend(score_window(run, start))
        rows.extend(score_window(reference, "2026-11-22", reference=True))
        verdict = assess(rows)
        result = {"registration": registration, "preparation": preparation, "rows": rows, "verdict": verdict}
        write_json(output / "summary.json", result)
        (output / "summary.md").write_text(format_summary(rows, verdict, preparation), encoding="utf-8")
        return result
