"""Compare archived WASP-43 b circulation models with the same MIRI visit."""

import csv
import platform
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import scipy

from . import wasp43b_data as archive
from . import wasp43b_gcm_data as data, wasp43b_gcm_stats as stats, wasp43b_gcm_report as reporting
from .artifacts import digest, encoded, hexdigest, read_json, write_json
from .marci_archive import exclusive_operation
from .wasp43b_robustness_trials import peak_memory


ROOT = data.ROOT
PRIMARY = "native/eureka_v1/0.030"
PILOT_REPEATS = 200


def hash_array(array):
    return hexdigest(np.ascontiguousarray(array).tobytes())


def snapshots():
    project = Path(__file__).parent
    return {path.name: digest(path) for path in sorted(project.glob("wasp43b_gcm*.py"))}


def protected_output(source, output):
    path = output.resolve()
    parents = (archive.ROOT, data.PHOTOMETRY, Path("data/wasp43b-atmospheric-visualization"),
               Path("data/wasp43b-multispectral-reconstruction"), Path("data/wasp43b-spectral-robustness"))
    for protected in (source.resolve(), *(parent.resolve() for parent in parents)):
        if path.is_relative_to(protected) or protected.is_relative_to(path):
            raise ValueError("choose an output apart from the source and frozen results")
    if path.exists() and any(path.iterdir()) and not (path/"protocol.json").is_file():
        raise ValueError("a new comparison requires an empty output directory")
    return path


def secondary_comparison(obs, names, prediction):
    path = archive.ROOT/"flux.csv"
    with path.open(encoding="utf-8-sig", newline="") as handle:
        table = {int(row["integration"]): row for row in csv.DictReader(handle)}
    mask = obs.safe & np.isin(obs.index, list(table)) & obs.native[0]
    if not mask.any():
        raise ValueError("the frozen broad-band reconstruction has no overlapping integrations")
    spread = [table[i] for i in obs.index[mask]]
    if np.max(np.abs(np.array([float(r["bmjd_tdb"]) for r in spread])-obs.time[mask])) > 1e-8:
        raise ValueError("the frozen broad-band reconstruction differs on the observing clock")
    reference = np.array([float(item["independent_planet_ppm"]) for item in spread])
    sigma = np.array([float(item["sigma_ppm"]) for item in spread])
    errors = prediction[:, mask]-reference
    score = np.sqrt(np.sum((errors/sigma)**2, axis=1)/np.sum(sigma**-2))
    return {"epochs": int(mask.sum()), "source": "frozen independent_planet_ppm, 5–10.5 um", "enters_ranking": False,
            "source_sha256": digest(path), "phase_curve_sha256": digest(archive.ROOT/"prediction.csv"),
            "model_minus_own_wrmse_ppm": dict(zip(names, score.tolist(), strict=True))}


def evaluate(obs, names, predicted, pchip, zero):
    runs = {}
    for n, red in enumerate(data.REDUCTIONS):
        for label, mask in (("native", obs.safe & obs.native[n]), ("common", obs.common)):
            for duration in stats.LENGTHS:
                key = f"{label}/{red}/{duration:.3f}"
                runs[key] = stats.rank_observations(obs, names, predicted, n, mask, duration)
        runs[f"binned/{red}/0.030"] = stats.rank_observations(obs, names, predicted, n, obs.common, mode="binned")
        runs[f"pchip/{red}/0.030"] = stats.rank_observations(obs, names, pchip, n, obs.common)
        for label, selection in (("wider-contacts", obs.wider_safe), ("nominal-contacts-diagnostic", obs.nominal_safe)):
            use = selection & obs.native.all(axis=0)
            # Use blocks drawn on the corresponding observing support.
            runs[f"{label}/{red}/0.030"] = stats.rank_observations(obs, names, predicted, n, use, geometry_mask=selection)
        amount = zero[red]["common_shift_sensitivity_ppm"]
        if amount:
            for name, shift in (("zero-minus", -amount), ("zero-plus", amount)):
                runs[f"{name}/{red}/0.030"] = stats.rank_observations(obs, names, predicted, n, obs.common, offset=shift)
        name = f"common/{red}/0.030"
        for i, key in enumerate(names):
            raw = obs.values[n]-predicted[i]
            runs[name].metrics["metrics"][key]["adjacent_standardized_residual_correlation"] = stats.adjacent_correlations(
                obs.time, raw, obs.sigma[n], obs.duration*obs.period, obs.common)
    return runs


def rank_summary(runs, names):
    primary = runs[PRIMARY].metrics
    stable_keys = [PRIMARY, *(key for key in runs if key.startswith("common/"))]
    supported = [set(runs[key].metrics["closest_set"]) for key in stable_keys if runs[key].metrics["interval_support"]]
    common = set.intersection(*supported) if len(supported) == len(stable_keys) else set()
    sensitivity_keys = [key for key in runs if key.startswith(("binned/", "pchip/", "zero-", "wider-contacts/"))]
    comparable = [set(runs[key].metrics["closest_set"]) for key in sensitivity_keys if runs[key].metrics["interval_support"]]
    extended = common.intersection(*comparable) if len(comparable) == len(sensitivity_keys) else set()
    pairs = {}
    for key in (PRIMARY, *(f"common/{red}/0.030" for red in data.REDUCTIONS)):
        assessed = runs[key]
        if assessed.pair_half is None:
            continue
        left, right = np.triu_indices(len(names), 1)
        values = assessed.losses[left]-assessed.losses[right]
        intervals = assessed.pair_half[left, right]
        pairs[key] = [{"model_a": names[i], "model_b": names[j], "delta_weighted_mse_ppm2": float(delta),
                       "simultaneous_95": [float(delta-h), float(delta+h)]}
                      for i,j,delta,h in zip(left, right, values, intervals, strict=True)]
    return {"primary": primary, "stable_closest_set": sorted(common), "stable_including_sensitivity": sorted(extended),
            "sensitivity_cases_in_intersection": sensitivity_keys,
            "stability_definition": "intersection of simultaneous closest sets, not posterior probabilities",
            "cases": {name: result.metrics for name,result in runs.items()}, "all_pairs_primary_and_common": pairs}, stable_keys


def contact_residuals(obs, names, predicted):
    values = []
    width = obs.receipt["primary_outer_halfwidth_phase"]
    for event, center in (("transit", 0.), ("secondary_eclipse", obs.receipt["secondary_center"])):
        phase = (obs.orbit-center+.5) % 1-.5
        for sign, side in ((-1, "before"), (1, "after")):
            rows = obs.common & (phase*sign >= width) & (phase*sign < width+.06)
            if not rows.any():
                continue
            for red, name in enumerate(data.REDUCTIONS):
                spread = obs.values[red, rows]-predicted[:, rows]
                mass = obs.sigma[red, rows]**-2
                mean = np.average(spread, axis=1, weights=mass)
                rms = np.sqrt(np.average(spread**2, axis=1, weights=mass))
                values.extend({"reduction": name, "event": event, "side": side, "epochs": int(rows.sum()), "model": item,
                               "mean_residual_ppm": float(mean[i]), "wrmse_ppm": float(rms[i])} for i,item in enumerate(names))
    return values


def run(archive_path, output):
    started = perf_counter()
    output = protected_output(archive_path, output)
    with exclusive_operation(output):
        source = archive.verify_archive(archive_path)
        if source["sha256"] != read_json(archive.ROOT/"archive.json")["sha256"]:
            raise ValueError("local archive differs from the frozen JWST pilot")
        prior = data.original_artifacts()
        pc = read_json(data.PHOTOMETRY/"channels.json")
        if any(row["status"] == "eligible" for row in pc):
            raise ValueError("expected the previously frozen photometry acceptance result")
        original_protocol = read_json(archive.ROOT/"protocol.json")
        package = data.Package(archive_path)
        try:
            bank, angle, values = data.inventory(package)
            obs = data.observations(package, original_protocol)
            spectrum = data.spectral_audit(package)
            spectrum["source_scope"] = {"zip_non_mac_members": sorted(name for name in package.archive.namelist()
                                       if not name.endswith("/") and "__MACOSX" not in name),
                                       "stellar_irradiation_reference_in_methods": "PHOENIX in applicable GCMs",
                                       "numeric_response_and_stellar_arrays_for_this_observing_band": "not verified in local product"}
        finally:
            package.archive.close()
        ready = perf_counter()
        mask = np.array([row["phase_compatible"] for row in bank])
        names = [row["model"] for row in bank if row["phase_compatible"]]
        if len(names) < 2:
            raise ValueError("insufficient physically comparable model curves")
        interp = data.model_curve(angle, values)
        prediction = data.exposure_average(interp, obs.angle, obs.duration*360)
        cubic = data.model_curve(angle, values, method="pchip")
        nonlinear = data.exposure_average(cubic, obs.angle, obs.duration*360)
        phase = np.linspace(0, 1, 481)
        displayed = interp(data.wrap(phase*360))
        pairs = stats.physical_pairs()
        zero = stats.eclipse_zero(obs)
        t0 = perf_counter()
        baseline = stats.rank_observations(obs, names, prediction[mask], 0, obs.safe & obs.native[0], repeats=PILOT_REPEATS)
        t1 = perf_counter()
        with TemporaryDirectory(prefix="pilot-", dir=output) as temp:
            preview = {"primary": baseline.metrics}
            reporting.figures(Path(temp), bank, phase, displayed, obs, prediction, preview)
            pilot_bytes = sum(p.stat().st_size for p in Path(temp).glob("*.png"))
        t2 = perf_counter()
        write_json(output/"benchmark.json", {"input_and_prior_check_seconds": ready-started, "pilot_resamples": PILOT_REPEATS,
                   "pilot_projection_and_zero_seconds": t0-ready, "pilot_statistics_seconds": t1-t0,
                   "pilot_graph_seconds": t2-t1, "pilot_peak_rss_bytes": peak_memory(), "pilot_png_bytes": pilot_bytes,
                   "primary_blocks": baseline.metrics["blocks_per_quarter"]})
        protocol = {"mode": "development", "archive": source, "archive_members": package.receipts,
                    "literature": {"paper": data.PAPER, "extended_table_1": data.TABLE, "release": data.RELEASE},
                    "model_curve_role": "published fixed broadband Fp/F_star in ppm", "observed_unit": "ppm",
                    "observations": obs.receipt, "primary": PRIMARY, "phase_convention": "zero transit, +time, transit-centered wrapped angular grid",
                    "geometry_sha256": digest(archive.ROOT/"protocol.json"), "phase_grid_sha256": hash_array(angle),
                    "model_catalog_payload_sha256": hexdigest(encoded(bank)), "zero_check_frozen_before_scores": zero,
                    "model_grid": {"raw_nodes": 96, "canonical_nodes": 78, "periodic_overlap_limit_ppm": 10,
                                   "exposure_width_orbit": obs.duration, "primary_interpolation": "piecewise_linear"},
                    "mask_sha256": {"safe": hash_array(obs.safe), "window": hash_array(obs.window), "common": hash_array(obs.common),
                                    "nominal_contact": hash_array(obs.nominal_safe), "wider_contact": hash_array(obs.wider_safe),
                                    "native_finite": hash_array(obs.native)}, "family_pairs": pairs, "models_compared": names,
                    "bootstrap": {"resamples": stats.REPEATS, "seed": stats.SEED, "block_widths_in_periods": list(stats.LENGTHS),
                                  "eclipse_block_width_in_periods": .006, "common_draws": True,
                                  "quarter_reweighting": "fixed original quarter weight", "interval_type": "simultaneous centered max-T"},
                    "dependencies": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                                     "h5py": h5py.__version__, "matplotlib": reporting.matplotlib.__version__},
                    "code_sha256": snapshots(), "prior_sha256": prior}
        write_json(output/"protocol.json", protocol)

        runs = evaluate(obs, names, prediction[mask], nonlinear[mask], zero)
        rank, stable_keys = rank_summary(runs, names)
        cloud = stats.paired_results(pairs, names, bank, runs)
        for row in cloud:
            support = [row["evaluation"].get(key, {}).get("night", {}).get("simultaneous_95") for key in stable_keys]
            row["robust_night_gain"] = all(confidence is not None and confidence[1] < 0 for confidence in support)
            sensitivity = [row["evaluation"].get(key, {}).get("night", {}).get("simultaneous_95")
                           for key in rank["sensitivity_cases_in_intersection"]]
            row["robust_night_gain_including_sensitivity"] = row["robust_night_gain"] and all(
                interval is not None and interval[1] < 0 for interval in sensitivity)
        secondary = secondary_comparison(obs, names, prediction[mask])
        write_json(output/"models.json", bank)
        write_json(output/"ranking.json", rank)
        write_json(output/"spectral_audit.json", spectrum)
        write_json(output/"cloud_pairs.json", cloud)
        write_json(output/"eclipse_zero.json", zero)
        write_json(output/"broadband_crosscheck.json", secondary)
        reporting.table(output/"models.csv", bank)
        reporting.table(output/"phase_metrics.csv", [{"evaluation": key, "model": name, **item}
                        for key, result in runs.items() for name, item in result.metrics["metrics"].items()])
        reporting.table(output/"spectral_coverage.csv", spectrum["bands"])
        reporting.table(output/"contact_residuals.csv", contact_residuals(obs, names, prediction[mask]))
        reporting.table(output/"cloud_pairs.csv", [{**{k:v for k,v in row.items() if k != "evaluation"},
                         "evaluation": key, **metrics} for row in cloud for key, metrics in row["evaluation"].items()])
        with (output/"phase_residuals.npz").open("wb") as stream:
            safe = obs.safe
            measured = obs.values[:, safe]
            model = prediction[mask][:, safe]
            np.savez_compressed(stream, epoch=obs.index[safe], bmjd_tdb=obs.time[safe], phase=(obs.angle[safe]/360)%1,
                                models=names, reductions=data.REDUCTIONS, native_valid=obs.native[:, safe], common=obs.common[safe],
                                observed_ppm=measured, errors_ppm=obs.sigma[:, safe], prediction_ppm=model,
                                residual_ppm=measured[:, None, :]-model[None, :, :])
        reporting.figures(output, bank, phase, displayed, obs, prediction, rank)
        reporting.visual_constraints(output, cloud)
        reporting.report(output, bank, runs, rank, cloud, spectrum, obs, secondary)
        if data.original_artifacts() != prior or digest(archive_path) != source["sha256"]:
            raise ValueError("a frozen product changed during the comparison")
        eligible = {"models.json", "models.csv", "phase_metrics.csv", "ranking.json", "spectral_audit.json", "spectral_coverage.csv",
                    "cloud_pairs.json", "cloud_pairs.csv", "broadband_crosscheck.json", "eclipse_zero.json", "phase_residuals.npz", "contact_residuals.csv",
                    "protocol.json", "phase-curves.png", "phase-residuals.png", "amplitude-offset.png", "report.md", "blender_constraints.md"}
        files = {name: digest(output/name) for name in sorted(eligible)}
        result = {"catalogued": len(bank), "physically_compared": len(names), "main_epoch_count": rank["primary"]["epoch_count"],
                  "common_epoch_count": int(obs.common.sum()), "closest_primary": rank["primary"]["closest_set"],
                  "stable_closest": rank["stable_closest_set"], "absolute_spectral_comparison": spectrum["absolute_available"]}
        write_json(output/"manifest.json", {"sha256": files, **result})
        write_json(output/"runtime.json", {"wall_seconds": perf_counter()-started, "peak_rss_bytes": peak_memory(),
                   "result_bytes_without_timing": sum((output/name).stat().st_size for name in eligible | {"manifest.json"})})
    return result
