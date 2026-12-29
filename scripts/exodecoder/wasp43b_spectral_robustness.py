"""Reproduce the spectral robustness diagnostics from the frozen local archive."""

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from . import wasp43b_data as archive_data, wasp43b_spectral_data as data
from . import wasp43b_robustness_fit as models, wasp43b_robustness_trials as trials
from . import wasp43b_uncertainty as old
from .artifacts import digest, hexdigest, read_json, write_json
from .marci_archive import exclusive_operation


ROOT = Path("data/wasp43b-spectral-robustness")
TARGET = 9
PAIRED_DRAWS = 999


def progress(message):
    print(message, file=sys.stderr, flush=True)


def previous():
    replay = read_json(data.ROOT / "replay.json")
    current = data.historical(archive_data.ROOT.resolve(), data.ATMOSPHERE.resolve())
    if current != replay["historical_sha256"]:
        raise ValueError("the earlier broad-band or atmosphere artifacts no longer match their archive")
    for name, value in replay["result_sha256"].items():
        if digest(data.ROOT/name) != value:
            raise ValueError(f"the historical multispectral result changed: {name}")
    return {**current, "multispectral": {**replay["result_sha256"], "replay.json": digest(data.ROOT/"replay.json")}}


def replay_baseline(phase, used, flux, sigma, forecast, early):
    if not np.all(np.isfinite(forecast[used, :2])):
        raise ValueError("the historic forecast has missing held-out predictions")
    bins = np.minimum((phase*5).astype(int), 4)
    weighted = ((flux[:, None]-forecast)/sigma[:, None])**2
    ratio = [weighted[used & (bins == k), :2].sum(axis=0) for k in range(5)]
    scores = [np.sqrt(sse/np.sum(sigma[used & (bins == k)]**-2))*1e6 for k, sse in enumerate(ratio)]
    early_sse = float(weighted[early & used, 1].sum())
    result = {"win_count": int(sum(a > b for a, b in scores)), "fold_wrmse_ppm": np.asarray(scores).tolist(),
              "fold_rows": [int(np.count_nonzero(used & (bins == k))) for k in range(5)],
              "early_rows": int(np.count_nonzero(early & used)), "early_weighted_sse": early_sse,
              "early_share_all": early_sse / sum(sse[1] for sse in ratio),
              "early_share_fold": early_sse / ratio[2][1],
              "all_early_in_target_fold": bool(np.all(bins[early & used] == 2))}
    result["matches"] = bool(result["win_count"] == 4 and result["early_rows"] == 315 and result["all_early_in_target_fold"]
                         and abs(scores[2][1]-5821.657739844024) <= 1
                         and abs(result["early_share_all"]-.7083294077480379) <= .001
                         and abs(result["early_share_fold"]-.9080564351273331) <= .001)
    return result


def input_baseline(early, series, use, cal, geometry):
    phase = geometry[0]
    with np.load(data.ROOT/"observations.npz") as observations, np.load(data.ROOT/"predictions.npz") as predictions:
        if not (np.array_equal(observations["bmjd_tdb"], series.time)
                and np.array_equal(observations["phase"], phase)
                and np.array_equal(observations["planet_used"], use)
                and np.array_equal(observations["star_used"], cal)
                and np.array_equal(observations["flux"], series.flux, equal_nan=True)
                and np.array_equal(observations["sigma"], series.sigma, equal_nan=True)):
            raise ValueError("the input axes, mask, weights or flux differ from the frozen archive")
        records = [replay_baseline(phase, use[k], series.flux[k], series.sigma[k],
                                   predictions["oof_system_flux"][k], early) for k in range(data.SCIENCE)]
    return records


def isolated_eclipses(series, planet, use, cal, full, orbits, splits, protocol, origin, early):
    records = {}
    frozen = read_json(data.ROOT/"metrics.json")["sensitivity"]
    for number in np.unique(orbits[full]):
        mask = cal & (orbits == number)
        fitted, _, _, models_full = models.analyze(series, TARGET, planet, use, mask, splits,
                                                    protocol, origin, early, variants=("baseline",))
        record = fitted["baseline"]
        row = {"orbit": int(number), "training_eclipse_rows": int(mask.sum()), "validation_eclipse_rows": int((cal & ~mask).sum()),
               "fit": record}
        if record["status"] == "absolute":
            _, matrix, chosen, _ = models_full["baseline", record["order"]]
            sky = 1 + matrix @ chosen.params[0, :matrix.shape[1]]
            test = cal & ~mask
            errors = (series.flux[TARGET]-sky)[test]
            row["held_eclipse_residual_mean_ppm"] = 1e6*float(np.mean(errors))
            row["held_eclipse_wrmse_ppm"] = models.wrmse(errors, series.sigma[TARGET, test])
        reference = frozen[f"single_eclipse_{number}"]["bands"][TARGET]
        old_night = reference["estimates"]["nightside_ppm"]
        row["reference_night_ppm"] = old_night
        point = record.get("estimates", {}).get("nightside_ppm")
        row["matches"] = point is not None and record["order"] == reference["order"] and abs(point-old_night) <= 2
        records[str(number)] = row
    _, _, strict, _ = models.analyze(series, TARGET, planet, use, cal, splits, protocol,
                                     origin, early, variants=("baseline",), strict=True)
    return records, strict


def pair_records(reference, case, ref_draws, draws):
    record = {"reference_order": reference["order"], "order": case["order"], "status": case["status"]}
    if draws is None or ref_draws is None:
        return record
    valid = np.isfinite(draws-ref_draws).all(axis=1)
    record["draws"] = int(valid.sum())
    if valid.mean() < .95:
        return record
    delta = np.quantile((draws-ref_draws)[valid], [.025, .975], axis=0)
    fields = ("dayside_ppm", "nightside_ppm")
    record["intervals_95"] = {field: delta[:, k].tolist() for k, field in enumerate(fields)}
    record["limits_ppm"] = {field: max(250, .1*abs(reference["estimates"][field])) for field in fields}
    record["point_delta_ppm"] = {field: case["estimates"][field]-reference["estimates"][field] for field in fields}
    record["order_changed"] = case["order"] != reference["order"]
    record["equivalent"] = all(lo >= -record["limits_ppm"][key] and hi <= record["limits_ppm"][key]
                               for key, (lo, hi) in record["intervals_95"].items())
    record["beyond_tolerance"] = any(lo > record["limits_ppm"][key] or hi < -record["limits_ppm"][key]
                                    for key, (lo, hi) in record["intervals_95"].items())
    return record


def analyze(series, common, primary, geometry, protocol, origin, early):
    phase, orbits, planet, _, _, full = geometry
    use, cal = common
    splits = data.folds(phase, protocol)
    response = old.response(protocol["priors"]["inc"]["value"], 2)
    results = []
    raw = []
    draws = []
    for channel in range(data.SCIENCE):
        record, forecast, wells, fitted = models.analyze(series, channel, planet, use[channel], cal[channel], splits,
                                                        protocol, origin, early, detail=True)
        intervals = {}
        for name, model in record.items():
            values = None
            if model["status"] == "absolute":
                values = models.flux_draws(series, channel, planet, use[channel], cal[channel], full,
                                           model, fitted[name, model["order"]], protocol, response, PAIRED_DRAWS, 43)
            intervals[name] = values
        data_rows = use[channel]
        sigma = primary.sigma[channel]
        weighted = {}
        for name, prediction in forecast.items():
            weighted[name] = [models.wrmse((series.flux[channel]-star*(1+curve))[data_rows], sigma[data_rows])
                              for star, curve in np.swapaxes(prediction, 1, 2)]
        results.append({"index": channel, "models": record, "fits": wells, "common_v1_weight_wrmse_ppm": weighted,
                        "usable": int(use[channel].sum()), "calibration": int(cal[channel].sum())})
        raw.append(forecast)
        draws.append(intervals)
    return results, raw, draws


def classify(v1, v2, v1_draws, v2_draws, admission):
    output = []
    eligible = [name for name in models.VARIANTS if admission[name]["eligible"]]
    for k in range(14):
        row = {"index": k, "band_um": data.EDGES[k:k+2].tolist(), "status": "insufficient", "calibration": "defer"}
        output.append(row)
        if k >= data.SCIENCE:
            row["reason"] = "архивное исключение по длинноволновой систематике MIRI"
            continue
        # Record the baseline reduction contrast even if the injection tests restrict admission.
        original = v1[k]["models"]["baseline"]
        alternative = v2[k]["models"]["baseline"]
        row["baseline_v1_v2"] = pair_records(original, alternative, v1_draws[k]["baseline"], v2_draws[k]["baseline"])
        pairs = {}
        candidate = None
        for name in eligible:
            if v1[k]["models"][name]["status"] == "absolute" and v2[k]["models"][name]["status"] == "absolute":
                candidate = name
                break
        if candidate is not None:
            for name in eligible:
                for red, result, draws in (("v1", v1, v1_draws), ("v2", v2, v2_draws)):
                    pairs[f"{red}:{name}"] = pair_records(v1[k]["models"][candidate], result[k]["models"][name],
                                                          v1_draws[k][candidate], draws[k][name])
        row.update({"admissible_variants": eligible, "reference_variant": candidate, "comparisons": pairs})
        changed = [key for key, val in pairs.items() if val.get("order_changed") or val.get("beyond_tolerance")]
        if changed:
            row.update(status="sensitive", reason="различие порядка или абсолютного уровня", defining_cases=changed)
        elif len(eligible) >= 2 and pairs and all(val.get("equivalent") for val in pairs.values()):
            row.update(status="stable", calibration="recommend", reason="парные интервалы дня и ночи в пределах допуска")
        else:
            row["reason"] = "ограниченная совместная опора или широкие интервалы разности"
    return output


def mechanism(primary, diagnostics, raw, early, used, synthetic):
    result = []
    for channel, row in enumerate(diagnostics):
        reference = row["models"]["baseline"]["wrmse_ppm"][1]
        active = early & used[channel]
        base = raw[channel]["baseline"][1, active]
        candidates = []
        if not np.isfinite(base).all():
            result.append({"index": channel, "status": "unsupported"})
            continue
        measure = primary.flux[channel, active]
        sigma = primary.sigma[channel, active]
        base_sse = np.sum(((measure-base[:, 0]*(1+base[:, 1]))/sigma)**2)
        for name in models.VARIANTS[1:]:
            alternative = raw[channel][name][1, active]
            if not np.isfinite(alternative).all():
                continue
            stars, planet = models.decompose(base, alternative)
            difference = alternative[:, 0]*(1+alternative[:, 1])-base[:, 0]*(1+base[:, 1])
            if not np.allclose(stars+planet, difference, atol=1e-12):
                raise ValueError("trend and planet terms do not reconstruct the forecast change")
            score = row["models"][name]["wrmse_ppm"][1]
            sse = np.sum(((measure-alternative[:, 0]*(1+alternative[:, 1]))/sigma)**2)
            others = all(score[k] is not None and reference[k] is not None and score[k] <= 1.05*reference[k]
                         for k in (0, 1, 3, 4))
            control = []
            for trial in synthetic:
                if trial["calibration_offset"] or trial["order"] != 1 or trial["rate"] != 8:
                    continue
                entries = {fits["variant"]: fits for fits in trial["variants"]}
                old_ = entries["baseline"].get("early_sse_order1")
                new_ = entries[name].get("early_sse_order1")
                if old_ and new_ is not None:
                    control.append(1-new_/old_)
            support = float(np.median(control)) if control else None
            candidates.append({"variant": name, "early_sse_reduction": float(1-sse/base_sse),
                               "other_folds_within_5pct": bool(others),
                               "combined_wrmse_gain": (1-score[-1]/reference[-1]
                                                       if score[-1] is not None and reference[-1] else None),
                               "stellar_delta_rms_ppm": float(np.sqrt(np.mean(stars**2))*1e6),
                               "planet_delta_rms_ppm": float(np.sqrt(np.mean(planet**2))*1e6),
                               "synthetic_median_early_improvement_slow_ramp": support,
                               "supported": bool(sse <= .75*base_sse and others and support is not None and support > 0)})
        result.append({"index": channel, "early_rows": int(active.sum()),
                       "matched_early_share_oof_sse_order1": float(base_sse/np.sum(
                           ((primary.flux[channel, used[channel]] - raw[channel]["baseline"][1, used[channel], 0] *
                             (1 + raw[channel]["baseline"][1, used[channel], 1]))/primary.sigma[channel, used[channel]])**2)),
                       "candidates": candidates})
    return result


def run(archive_path, output, workers=4):
    from . import wasp43b_robustness_output as results

    output = output.resolve()
    archive_path = archive_path.resolve(strict=True)
    protected = [p.resolve() for p in (data.ROOT, data.ATMOSPHERE, archive_data.ROOT)]
    if any(output.is_relative_to(path) or path.is_relative_to(output) for path in protected) or archive_path.is_relative_to(output):
        raise ValueError("the robustness output must be separate from the frozen inputs")
    old_hashes = previous()
    receipt = archive_data.verify_archive(archive_path)
    if receipt["sha256"] != read_json(data.ROOT/"replay.json")["source_sha256"]:
        raise ValueError("the local archive differs from the frozen multispectral input")
    worker_count = max(1, min(8, workers, os.cpu_count() or 1))
    with exclusive_operation(output), TemporaryDirectory(prefix="robustness-", dir=output) as temp:
        folder = Path(temp)
        inherited = read_json(data.ROOT/"protocol.json")
        inherited["robustness"] = {"variants": list(models.VARIANTS), "rates_per_day": list(models.RATES),
                                   "early_zero_based_inclusive": list(models.EARLY), "paired_draws": PAIRED_DRAWS,
                                   "paired_intervals": "given the supported orders and full-fit rates",
                                   "conditioned_channels": 11, "null_count": trials.N_NULL, "power_per_effect": trials.N_POWER,
                                   "null_bootstrap_repeats": trials.REPLICATES, "full_trials": list(trials.FULL_SUBSET),
                                   "synthetic_decision_stop": "nonpositive held-out gain or lower bound on fixed-budget p reaches alpha",
                                   "target_shift_band_indexes": list(trials.TARGET_BANDS), "subsample_stride": trials.STRIDE,
                                   "thresholds": {"early_sse_reduction": .25, "max_other_wrmse_degradation": .05,
                                                  "min_joint_wrmse_gain": .05, "absolute_tolerance_ppm": 250,
                                                  "relative_tolerance": .10, "synthetic_coverage": .90}}
        with ZipFile(archive_path) as archive:
            primary, alternate = [data.load(archive, name) for name in ("eureka_v1", "eureka_v2")]
        if not np.allclose(primary.time, alternate.time, atol=1e-8, rtol=0):
            raise ValueError("Eureka integration axes do not match")
        geometry = data.geometry(primary.time, inherited)
        phase, orbits, planet, transit, eclipse, full = geometry
        flags, use, cal = data.masks(primary, inherited, transit, eclipse, full)
        other_flags, other_use, other_cal = data.masks(alternate, inherited, transit, eclipse, full)
        common = use & other_use, cal & other_cal
        early = (np.arange(len(phase)) >= models.EARLY[0]) & (np.arange(len(phase)) <= models.EARLY[1])
        origin = primary.time[inherited["early_ramp_rows"]]
        digests = {name: hexdigest(np.ascontiguousarray(array).tobytes()) for name, array in
                   zip(("v1", "v2", "matched_planet", "matched_stellar"), (flags, other_flags, *common), strict=True)}
        write_json(folder/"protocol.json", inherited)
        write_json(folder/"inputs.json", {"archive": receipt, "past_artifacts": old_hashes, "mask_sha256": digests,
                                          "v1": primary.metadata, "v2": alternate.metadata,
                                          "mask_difference_by_band": np.count_nonzero(flags != other_flags, axis=1).tolist(),
                                          "covariates_rms_differences": {
                                              name: float(np.sqrt(np.nanmean((primary.covariates[name]-alternate.covariates[name])**2)))
                                              for name in primary.covariates}})
        baseline = input_baseline(early, primary, use, cal, geometry)
        splits = data.folds(phase, inherited)
        calibration, strict = isolated_eclipses(primary, planet, use[TARGET], cal[TARGET], full, orbits,
                                                 splits, inherited, origin, early)
        write_json(folder/"baseline.json", {"historical_forecasts": baseline, "single_eclipses": calibration,
                                            "strict_phase_folds": strict})
        progress(f"Frozen baseline verified: WRMSE {baseline[TARGET]['fold_wrmse_ppm'][2][1]:.2f}; "
                 f"single-eclipse checks {sum(x['matches'] for x in calibration.values())}/{len(calibration)}")
        historical, _, _, _ = models.analyze(primary, TARGET, planet, use[TARGET], cal[TARGET], splits,
                                               inherited, origin, early, detail=True)
        progress("Matched-integration fits: Eureka v1")
        v1, raw, d1 = analyze(primary, common, primary, geometry, inherited, origin, early)
        progress("Matched-integration fits: Eureka v2")
        v2, raw2, d2 = analyze(alternate, common, primary, geometry, inherited, origin, early)
        write_json(folder/"matched_fits.json", {"v1": v1, "v2": v2, "target_unmatched_v1": historical})
        np.savez_compressed(folder/"predictions.npz", phase=phase, time=primary.time, early=early, use=common[0],
                            star_calibration=common[1], **{f"v1_{m}": np.array([row[m] for row in raw]) for m in models.VARIANTS},
                            **{f"v2_{m}": np.array([row[m] for row in raw2]) for m in models.VARIANTS})
        benchmark = output/"benchmark.json"
        previous_benchmark = read_json(benchmark) if benchmark.is_file() else None
        checkpoint = output/"synthetic-checkpoint.json"
        shape, injections, summary = trials.run(primary, geometry, (use, cal), inherited, origin, worker_count,
                                                lambda obj: write_json(benchmark, obj), progress, previous_benchmark,
                                                lambda obj: write_json(checkpoint, obj))
        write_json(folder/"synthetic.json", {"shape_trials": shape, "injections": injections, "summary": summary})
        status = classify(v1, v2, d1, d2, summary["physical_admission"])
        causes = mechanism(primary, v1, raw, early, common[0], injections)
        write_json(folder/"diagnostics.json", {"causes": causes, "channels": status})
        results.export(folder, primary, alternate, raw, raw2, v1, v2, common, early, status, causes, summary,
                       baseline, calibration)
        if previous() != old_hashes or digest(archive_path) != receipt["sha256"]:
            raise ValueError("a frozen input changed while running robustness")
        files = {path.name: digest(path) for path in sorted(folder.iterdir())}
        write_json(folder/"manifest.json", {"sha256": files, "archive_sha256": receipt["sha256"],
                                            "code_sha256": {file.name: digest(file) for file in
                                                            sorted(Path(__file__).parent.glob("wasp43b*robustness*.py"))},
                                            "mode": "development", "null_trials": summary["null"]["valid"]})
        for name in (*files, "manifest.json"):
            os.replace(folder/name, output/name)
        checkpoint.unlink(missing_ok=True)
    return {"output": str(output), "null": summary["null"],
            "status_counts": {name: sum(row["status"] == name for row in status)
                              for name in ("stable", "sensitive", "insufficient")}}
