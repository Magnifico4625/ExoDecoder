"""Physical contrasts, release gates, and tabular photometry results."""

from collections import Counter
import csv
from dataclasses import replace
from itertools import product

import numpy as np

from . import wasp43b_photometric_data as data, wasp43b_photometric_fit as fit
from . import wasp43b_spectral_data as spectral, wasp43b_spectral_fit as sf
from .wasp43b_robustness_trials import wilson


FIELDS = ("day", "night")
METHODS = ("conditional", "adaptive")


def tolerance(truth):
    return np.maximum(250, .1*np.abs(truth))


def diagnostic_controls(frame, scene, case, point):
    rows = frame.rows
    result = {"ordinary": point}
    comparisons = [("known_order", "obs", case["order"], False, False),
                   ("known_trend", "obs", None, True, False),
                   ("known_order_and_trend", "obs", case["order"], True, False),
                   ("known_zero", "obs", None, False, True),
                   ("white_innovations", "white", None, False, False),
                   ("shifted_eclipse", "offset_eclipse", None, False, False)]
    for name, stream, order, known_trend, known_zero in comparisons:
        divisor = (scene["trend"][rows] if known_trend else np.ones(len(rows))) * (scene["zero"] if known_zero else 1.)
        corrected = replace(frame, series=replace(frame.series, sigma=frame.series.sigma/divisor))
        select = fit.fit_selection(corrected, sf.Sample.observed(scene[stream][rows]/divisor),
                                   forced_order=order, truth_trend=known_trend, truth_zero=known_zero)
        result[name] = fit.levels(select.coefficients, frame.response)[0].tolist() if select.order[0] >= 0 else None
    return result


def summary_for(rows, cadence, field, method, count):
    n = len(rows)
    if not n:
        return {"total": 0, "passes": False}
    truth = np.array([row["truth"][field] for row in rows])
    delta = tolerance(truth)
    offset = np.full(n, np.nan)
    width = np.full(n, np.inf)
    covered = np.zeros(n, bool)
    orders = Counter()
    for index, row in enumerate(rows):
        point = row["estimates"][cadence]
        orders["none" if point["order"] is None else str(point["order"])] += 1
        if point["levels"] is not None:
            offset[index] = point["levels"][field]-truth[index]
        record = point["intervals"].get(method, {}).get(str(count), {})
        interval = record.get("limits")
        if interval is not None and record["valid"] >= .95*count and np.isfinite(offset[index]):
            lo, hi = interval[field]
            width[index] = (hi-lo)/delta[index]
            covered[index] = lo <= truth[index] <= hi
    error = np.where(np.isfinite(offset), np.abs(offset)/delta, np.inf)
    valid_points = np.isfinite(offset)
    inside = int(covered.sum())
    narrow = int((width <= 4).sum())
    normalized = np.median(error)
    width90 = np.sort(width)[int(np.ceil(n*.90))-1]
    return {"total": n, "covered": inside, "coverage": inside/n, "coverage_wilson_95": wilson(inside, n),
            "narrow_enough": narrow, "narrow_fraction": narrow/n, "valid_points": int(valid_points.sum()),
            "valid_intervals": int(np.isfinite(width).sum()), "order_counts": dict(orders),
            "median_abs_error_ppm": float(np.median(np.abs(offset[valid_points]))) if valid_points.any() else None,
            "median_signed_error_ppm": float(np.median(offset[valid_points])) if valid_points.any() else None,
            "median_error_in_tolerance_units": float(normalized) if np.isfinite(normalized) else None,
            "median_width_in_tolerance_units": float(np.median(width)) if np.isfinite(np.median(width)) else None,
            "median_width_ppm_valid": (float(np.median(width[np.isfinite(width)]*delta[np.isfinite(width)]))
                                       if np.isfinite(width).any() else None),
            "p90_width_in_tolerance_units": float(width90) if np.isfinite(width90) else None,
            "passes": bool(inside >= .90*n and narrow >= .90*n and normalized <= 1)}


def all_cells(rows, bands, count):
    result = []
    axes = product(bands, data.REDUCTIONS, data.CADENCES, range(len(FIELDS)), METHODS)
    for band, red, cadence, field, method in axes:
        matched = [x for x in rows if x["band"] == band and x["reduction"] == red]
        for order, chosen in ((0, None), (1, None), (1, 0), (1, 1), (1, 2)):
            subset = [x for x in matched if x["case"]["order"] == order and
                      (chosen is None or x["estimates"][cadence]["order"] == chosen)]
            result.append({"band": band, "reduction": red, "cadence": cadence, "field": FIELDS[field],
                           "method": method, "truth_order": order, "conditional_on_selected_order": chosen,
                           **summary_for(subset, cadence, field, method, count)})
    return result


def release_method(cells):
    ranked = []
    for method in METHODS:
        selected = [x for x in cells if x["method"] == method and x["cadence"] == "full"
                    and x["conditional_on_selected_order"] is None]
        failures = sum(not x["passes"] for x in selected)
        shortfall = sum(max(0, .90-x["coverage"]) + max(0, .90-x["narrow_fraction"]) for x in selected)
        ranked.append((failures, shortfall, method != "adaptive", method))
    return min(ranked)[-1], [{"method": r[-1], "failed_cells": r[0], "coverage_and_width_shortfall": r[1]} for r in ranked]


CONTRASTS = {"order": ("ordinary", "known_order"), "trend": ("ordinary", "known_trend"),
             "order_and_trend": ("ordinary", "known_order_and_trend"), "stellar_zero": ("ordinary", "known_zero"),
             "time_correlation": ("ordinary", "white_innovations"), "eclipse_offset": ("shifted_eclipse", "ordinary")}


def contrast_summary(rows, field, cadence, margin):
    used = [x for x in rows if "diagnostic" in x]
    if not used:
        return {}
    rng = np.random.default_rng(411821)
    strata = {}
    for index, row in enumerate(used):
        case = row["case"]
        strata.setdefault((case["order"], case["rate"], case["regime"]), []).append(index)
    bootstrap = np.concatenate([rng.choice(ids, size=(3999, len(ids))) for ids in strata.values()], axis=1)
    models = list(used[0]["diagnostic"][cadence])
    truth = np.array([row["truth"][field] for row in used])
    errors = {}
    for name in models:
        estimates = [x["diagnostic"][cadence][name] for x in used]
        errors[name] = np.abs(np.array([point[field] if point is not None else np.nan for point in estimates])
                              - truth)/tolerance(truth)
    report = {}
    factors = {name: (errors[before], errors[after]) for name, (before, after) in CONTRASTS.items()}
    joint = errors["known_order"] + errors["known_trend"] - errors["known_order_and_trend"]
    factors["order_trend_interaction"] = joint, errors["ordinary"]
    if cadence == "full":
        thin = [x["diagnostic"]["thin"]["ordinary"] for x in used]
        thin_err = np.abs(np.array([value[field] if value is not None else np.nan for value in thin])-truth)/tolerance(truth)
        factors["thinning"] = thin_err, errors["ordinary"]
    for name, (before, after) in factors.items():
        diff = before-after
        failure_change = int(np.count_nonzero(~np.isfinite(after))-np.count_nonzero(~np.isfinite(before)))
        finite = np.isfinite(diff)
        record = {"total": len(used), "valid_pairs": int(finite.sum()), "failure_count_change": failure_change}
        if finite.any():
            sampled = diff[bootstrap]
            good = np.isfinite(sampled).any(axis=1)
            draws = np.nanmean(sampled[good], axis=1)
            record.update({"mean_error_reduction_in_tolerance_units": float(np.mean(diff[finite])),
                           "simultaneous_95": np.quantile(draws, [margin, 1-margin]).tolist()})
        report[name] = record
    return report


def diagnose(rows, band):
    report = {}
    for index, name in enumerate(FIELDS):
        margin = .05/(2*8*len(data.REDUCTIONS))
        by_reduction = {red: {cadence: contrast_summary([row for row in rows if row["band"] == band and
                        row["reduction"] == red], index, cadence, margin) for cadence in data.CADENCES}
                        for red in data.REDUCTIONS}
        factors = {name for name in CONTRASTS if name not in ("order_and_trend", "eclipse_offset")} | {"thinning"}
        supported = {}
        for factor in sorted(factors):
            records = [item["full"].get(factor, {}) for item in by_reduction.values()]
            if all(item.get("simultaneous_95", [-np.inf])[0] > 0 and item["failure_count_change"] <= 0 for item in records):
                supported[factor] = [item["simultaneous_95"] for item in records]
        dominants = [name for name, own in supported.items() if all(
            all(a[0] > b[1] for a, b in zip(own, comparison, strict=True))
            for other, comparison in supported.items() if other != name)]
        report[name] = {"reductions": by_reduction, "dominant_factor": dominants[0] if dominants else None,
                        "compatible_factors": list(supported)}
    return report


def real_band(inputs, band, count, method):
    records, samples = [], []
    for reduction in range(len(data.REDUCTIONS)):
        frame = fit.build_frames(inputs, band, reduction)["full"]
        flux = frame.series.flux[0]
        record, _, draws = fit.intervals(frame, flux, 662081+band, (count,))
        record["eclipses"] = fit.eclipse_controls(frame, flux, 721314+band, count, method)
        records.append(record)
        samples.append(None if draws is None else draws[1 if method == "conditional" else 2])
    if all(value is not None for value in samples):
        pair, valid = fit.bounds(samples[1]-samples[0], count)
    else:
        pair, valid = None, 0
    return {"band": band, "reductions": dict(zip(data.REDUCTIONS, records, strict=True)),
            "difference_v2_minus_v1_ppm": pair, "valid_paired_replicates": valid}


def classify_band(cells, rows, observed, band, method, count, expected):
    selected = [x for x in cells if x["method"] == method and x["band"] == band and x["cadence"] == "full"
                and x["conditional_on_selected_order"] is None]
    if len(selected) != 8 or any(x["total"] < expected//2 for x in selected):
        return "insufficient_evidence", ["incomplete_frozen_trials"]
    reasons = [f"synthetic:{x['reduction']}:{x['field']}:m{x['truth_order']}" for x in selected if not x["passes"]]
    reference = observed["reductions"][data.REDUCTIONS[0]]
    reduction_interval = observed["difference_v2_minus_v1_ppm"]
    if reference["levels"] is None or reduction_interval is None:
        reasons.append("unsupported_reduction_comparison")
    else:
        limit = tolerance(np.array(reference["levels"]))
        delta = np.array(reduction_interval)
        reasons.extend(f"reduction_disagreement:{field}" for field, outside in zip(FIELDS,
                       (delta[:, 0] < -limit) | (delta[:, 1] > limit), strict=True) if outside)
    for red, point in observed["reductions"].items():
        limits = point["intervals"].get(method, {}).get(str(count), {}).get("limits")
        if point["levels"] is None or limits is None:
            reasons.append(f"real_interval_unavailable:{red}")
            continue
        levels = np.array(point["levels"])
        allowed = tolerance(levels)
        for field, wide in zip(FIELDS, np.diff(limits)[:, 0] > 4*allowed, strict=True):
            if wide:
                reasons.append(f"real_interval_too_wide:{red}:{field}")
        if len(point["eclipses"]) < 2 or any(eclipse["limits"] is None or eclipse["limits"][0] < -allowed[1]
                                              or eclipse["limits"][1] > allowed[1] for eclipse in point["eclipses"]):
            reasons.append(f"stellar_zero_inconclusive:{red}")
        applicable = [x for x in rows if x["band"] == band and x["reduction"] == red and x["case"]["order"] == point["order"]]
        if not applicable:
            reasons.append(f"unvalidated_order:{red}:m{point['order']}")
        else:
            truth = np.array([x["truth"]+[x["amplitude_ppm"]] for x in applicable])
            tested = np.r_[levels, point["amplitude_ppm"]]
            if np.any(tested < truth.min(axis=0)) or np.any(tested > truth.max(axis=0)):
                reasons.append(f"outside_injection_range:{red}")
    return ("not_eligible" if reasons else "eligible"), reasons


def csv_output(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def export(output, cells, observed, channels, method, count, reasons, extension):
    csv_output(output/"coverage.csv", ("band", "reduction", "cadence", "method", "field", "truth_order",
               "conditional_on_selected_order", "total", "coverage", "covered", "narrow_fraction", "valid_points",
               "valid_intervals", "median_abs_error_ppm", "median_signed_error_ppm", "median_error_in_tolerance_units",
               "median_width_in_tolerance_units", "median_width_ppm_valid", "p90_width_in_tolerance_units", "passes"), cells)
    summary = []
    for row in channels:
        band = row["band"]
        primary = [x for x in cells if x["band"] == band and x["cadence"] == "full" and x["method"] == method
                   and x["conditional_on_selected_order"] is None and x["total"]]
        extra = {}
        for field in FIELDS:
            target = [x for x in primary if x["field"] == field]
            if target:
                errors = [x["median_abs_error_ppm"] for x in target if x["median_abs_error_ppm"] is not None]
                extra[f"{field}_worst_group_median_abs_error_ppm"] = max(errors, default=None)
                extra[f"{field}_minimum_group_coverage"] = min(x["coverage"] for x in target)
                extra[f"{field}_minimum_group_narrow_fraction"] = min(x["narrow_fraction"] for x in target)
        real = observed.get(str(band))
        if real:
            pair = real["difference_v2_minus_v1_ppm"]
            for idx, field in enumerate(FIELDS):
                extra[f"{field}_paired_v2_minus_v1_95ppm"] = pair[idx] if pair is not None else None
            for red, value in real["reductions"].items():
                extra[f"{red}_order"] = value["order"]
                extra[f"{red}_order_rate_counts"] = value["choices"]
        summary.append({**row, **extra, "reasons": " | ".join(row["reasons"])})
    columns = ("band", "wave_low_um", "wave_high_um", "status", "reasons", *(f"{name}_{suffix}" for name in FIELDS
              for suffix in ("worst_group_median_abs_error_ppm", "minimum_group_coverage", "minimum_group_narrow_fraction",
                             "paired_v2_minus_v1_95ppm")), *(f"{r}_{suffix}" for r in data.REDUCTIONS
              for suffix in ("order", "order_rate_counts")))
    csv_output(output/"channels.csv", columns, summary)
    lines = ["# WASP‑43 b · проверка фотометрической калибровки", "",
             f"Метод выпуска `{method}`, {count} блочных реплик на единицу. Яркости выражены как `10⁶ Fp/F★`.", "",
             "| Полоса, мкм | Статус | Минимальное покрытие дня | Минимальное покрытие ночи |",
             "| --- | --- | ---: | ---: |"]
    for row in summary:
        coverage = [row.get(f"{field}_minimum_group_coverage") for field in FIELDS]
        cells_text = [f"{x:.1%}" if x is not None else "—" for x in coverage]
        lines.append(f"| {row['wave_low_um']:.1f}–{row['wave_high_um']:.1f} | `{row['status']}` | "
                     f"{cells_text[0]} | {cells_text[1]} |")
    lines.extend(["", "Минимум берётся по двум редукциям и двум истинным порядкам на полной каденции.", "",
                  "## Источники ошибок", ""])
    for key, result in reasons.items():
        k = int(key)
        entries = []
        for field in FIELDS:
            item = result[field]
            value = item["dominant_factor"] or ", ".join(item["compatible_factors"]) or "нет однозначного фактора"
            entries.append(f"{field} — {value}")
        lines.append(f"- {spectral.EDGES[k]:.1f}–{spectral.EDGES[k+1]:.1f} мкм. " + ". ".join(entries) + ".")
    lines.extend(["", "## Расширение", "", extension["message"], "",
                  "[Каналы](channels.csv) · [Покрытие](coverage.csv) · [Причины](diagnostics.json) · "
                  "[Реальные редукции](real.json) · [Протокол](freeze.json)", ""])
    (output/"report.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
