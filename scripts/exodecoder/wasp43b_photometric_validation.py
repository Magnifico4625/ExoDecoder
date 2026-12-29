"""Run and resume the offline WASP-43 b photometric calibration experiment."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy

from . import wasp43b_photometric_data as data, wasp43b_photometric_fit as fit
from . import wasp43b_robustness_trials as legacy
from .artifacts import digest, read_json, write_json
from .marci_archive import exclusive_operation


METHODS = ("conditional", "adaptive")
ROOT = data.ROOT
DEV_START = 1_227_000
FINAL_START = 1_600_000
DEV_CASES = data.make_cases(DEV_START, 3)
FINAL_CASES = data.make_cases(FINAL_START, 20)
INITIAL_REPLICATES = 399
EXTENDED_REPLICATES = 999
_INPUTS = None
_FRAMES = {}


def init_worker(inputs):
    global _INPUTS, _FRAMES
    _INPUTS, _FRAMES = inputs, {}


def frames(band, reduction):
    key = band, reduction
    if key not in _FRAMES:
        _FRAMES[key] = fit.build_frames(_INPUTS, *key)
    return _FRAMES[key]


def measure_pair(band, reduction, case, budgets, diagnostic=False):
    scenario = data.make_injection(_INPUTS, band, reduction, case)
    estimates, times, raw = {}, {}, {}
    for cadence, frame in frames(band, reduction).items():
        estimates[cadence], times[cadence], draws = fit.intervals(frame, scenario["obs"][frame.rows], case["seed"], budgets)
        if draws is not None:
            _, fixed, adaptive, chosen = draws
            raw[f"{cadence}_conditional"] = fixed
            raw[f"{cadence}_adaptive"] = adaptive
            raw[f"{cadence}_order"] = chosen.order.astype(np.int8)
            raw[f"{cadence}_rate"] = chosen.rates.astype(np.int8)
    record = {"band": band, "reduction": data.REDUCTIONS[reduction], "case": case,
              "truth": scenario["truth"], "amplitude_ppm": scenario["amplitude_ppm"], "estimates": estimates}
    if diagnostic:
        from . import wasp43b_photometric_report as reporting

        begin = perf_counter()
        record["diagnostic"] = {key: reporting.diagnostic_controls(frame, scenario, case, estimates[key]["levels"])
                                for key, frame in frames(band, reduction).items()}
        times["diagnostic"] = perf_counter() - begin
    return record, times, raw, legacy.peak_memory()


def key_for(band, reduction, case):
    return f"{band:02d}-{reduction}-{case['seed']}"


def write_draws(path, arrays):
    pending = path.with_suffix(".tmp")
    try:
        with pending.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def ensemble(inputs, folder, jobs, workers, save_draws=False):
    folder.mkdir(parents=True, exist_ok=True)
    pending = {}
    records = {}
    samples = []
    started = perf_counter()
    for job in jobs:
        key = key_for(*job[:3])
        path = folder / f"{key}.json"
        if path.is_file():
            old = read_json(path)
            if old["band"] != job[0] or old["reduction"] != data.REDUCTIONS[job[1]] or old["case"] != job[2]:
                raise ValueError(f"checkpoint case does not match the frozen protocol: {key}")
            if save_draws and digest(folder / f"{key}.npz") != old["replicates_sha256"]:
                raise ValueError(f"replicate file changed for completed pair {key}")
            records[key] = old
        else:
            pending[key] = job
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(inputs,)) as pool:
        submitted = {pool.submit(measure_pair, *job): key for key, job in pending.items()}
        for future in as_completed(submitted):
            key = submitted[future]
            row, times, draws, memory = future.result()
            if save_draws:
                npz = folder / f"{key}.npz"
                write_draws(npz, draws)
                row["replicates_sha256"] = digest(npz)
            write_json(folder / f"{key}.json", row)
            records[key] = row
            samples.append({"key": key, "times": times, "memory_bytes": memory})
            if len(records) % 12 == 0 or len(records) == len(jobs):
                print(f"{folder.name}: {len(records)}/{len(jobs)} pairs", flush=True)
    return [records[key_for(*job[:3])] for job in jobs], samples, perf_counter()-started


def threshold(truth):
    return np.maximum(250, .1*np.abs(truth))


def stability_changed(row, method):
    for point in row["estimates"].values():
        results = point["intervals"].get(method, {})
        old = results.get(str(INITIAL_REPLICATES), {}).get("limits")
        new = results.get(str(EXTENDED_REPLICATES), {}).get("limits")
        if old is None or new is None:
            if old != new:
                return True
            continue
        truth = np.array(row["truth"])
        limit = threshold(truth)
        a, b = np.array(old), np.array(new)
        if (np.any(np.abs(a-b) > .10*limit[:, None])
                or np.any((np.diff(a)[:, 0] <= 4*limit) != (np.diff(b)[:, 0] <= 4*limit))
                or np.any(((a[:, 0] <= truth) & (truth <= a[:, 1])) != ((b[:, 0] <= truth) & (truth <= b[:, 1])))):
            return True
    return False


def pilot(inputs, output, workers):
    combos = list(product(data.BANDS, range(len(data.REDUCTIONS))))
    cases = [DEV_CASES[0], DEV_CASES[-1]]
    jobs = [(band, red, case, (INITIAL_REPLICATES,)) for (band, red), case in product(combos, cases)]
    single, samples, wall = ensemble(inputs, output/"pilot-one", jobs, 1)
    write_json(output/"pilot-one-timing.json", {"units": samples, "wall_seconds": wall})
    parallel, samples, wall = ensemble(inputs, output/"pilot-parallel", jobs, workers)
    write_json(output/"pilot-parallel-timing.json", {"units": samples, "wall_seconds": wall, "workers": workers})
    if single != parallel:
        raise ValueError("pilot disagrees between worker counts")
    long_jobs = [(band, red, cases[index % 2], (INITIAL_REPLICATES, EXTENDED_REPLICATES))
                 for index, (band, red) in enumerate(combos)]
    extended, extended_samples, extended_wall = ensemble(inputs, output/"pilot-extended", long_jobs, workers)
    change = sum(any(stability_changed(row, method) for method in METHODS) for row in extended)
    repeats = EXTENDED_REPLICATES if change > 1 else INITIAL_REPLICATES
    return {"replicates": repeats, "changed_pairs": change, "checked_pairs": len(extended),
            "single": read_json(output/"pilot-one-timing.json"), "parallel": read_json(output/"pilot-parallel-timing.json"),
            "extended": {"units": extended_samples, "wall_seconds": extended_wall},
            "bytes_on_disk": sum(p.stat().st_size for p in output.rglob("*.json"))}


def code_snapshot():
    return {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("wasp43b*.py"))}


def protect_output(path, source):
    from . import wasp43b_data, wasp43b_spectral_data, wasp43b_spectral_robustness

    protected = (source, wasp43b_data.ROOT.resolve(), wasp43b_spectral_data.ROOT.resolve(),
                 wasp43b_spectral_data.ATMOSPHERE.resolve(), wasp43b_spectral_robustness.ROOT.resolve())
    if any(path.is_relative_to(p) or p.is_relative_to(path) for p in protected):
        raise ValueError("choose an output apart from the source and frozen results")


def run_pilot(source, output, workers):
    output = output.resolve()
    protect_output(output, source.resolve(strict=True))
    with exclusive_operation(output):
        inputs = data.load_inputs(source)
        if (output/"benchmark.json").is_file():
            if read_json(output/"inputs.json") != inputs.receipt:
                raise ValueError("a different source was already benchmarked in this directory")
            return read_json(output/"benchmark.json")
        write_json(output/"inputs.json", inputs.receipt)
        if not (output/"historical.json").is_file():
            write_json(output/"historical.json", data.replay_legacy(inputs, workers))
        benchmark = pilot(inputs, output, workers)
        benchmark["code"] = code_snapshot()
        write_json(output/"benchmark.json", benchmark)
        return benchmark


def measured_budget(benchmark, path):
    one = benchmark["single"]["wall_seconds"]
    workers = benchmark["parallel"]["workers"]
    efficiency = one/(workers*benchmark["parallel"]["wall_seconds"])
    pilot_group = benchmark["extended"] if benchmark["replicates"] == EXTENDED_REPLICATES else benchmark["parallel"]
    units = pilot_group["units"]
    if not units:
        raise ValueError("a pilot timing receipt is required before freezing the acceptance run")
    rates = {}
    for cadence in data.CADENCES:
        rates[cadence] = {}
        for method in ("setup", *METHODS):
            elapsed = [pair["times"][cadence][method] for pair in units if method in pair["times"][cadence]]
            if not elapsed:
                raise ValueError(f"the pilot did not time {cadence}/{method}")
            rates[cadence][method] = {"mean": float(np.mean(elapsed)), "median": float(np.median(elapsed)),
                                      "p90": float(np.quantile(elapsed, .9))}
    per_pair = sum(stats["mean"] for frame in rates.values() for stats in frame.values())
    resident = max((x["memory_bytes"] for x in units if x["memory_bytes"] is not None), default=None)
    diagnostic_time = path/"development-timing.json"
    development = read_json(diagnostic_time)["wall_seconds"] if diagnostic_time.is_file() else None
    observed_wall = pilot_group["wall_seconds"]
    pair_wall = observed_wall/len(units)
    return {"seconds_per_component": rates, "seconds_per_pair_worker_mean": per_pair,
            "pilot_parallel_efficiency_399": efficiency, "workers": workers, "peak_rss_bytes_per_worker": resident,
            "measured_development_wall_seconds": development, "pilot_output_bytes": benchmark["bytes_on_disk"],
            "projected_acceptance_wall_seconds": pair_wall*len(FINAL_CASES)*len(data.BANDS)*len(data.REDUCTIONS),
            "projected_extension_wall_seconds": pair_wall*len(FINAL_CASES)*8*len(data.REDUCTIONS),
            "bootstrap_storage_upper_estimate_bytes": len(FINAL_CASES)*len(data.BANDS)*len(data.REDUCTIONS)*
                                                      2*benchmark["replicates"]*(4*8+2)}


def frozen_setup(inputs, output, workers):
    from . import wasp43b_photometric_report as reporting

    if not (output/"benchmark.json").is_file():
        raise ValueError("complete the measured pilot before the acceptance series")
    baseline = read_json(output/"benchmark.json")
    count = baseline["replicates"]
    jobs = [(band, red, case, (count,)) for band, red, case in product(data.BANDS, range(len(data.REDUCTIONS)), DEV_CASES)]
    rows, times, elapsed = ensemble(inputs, output/"development", jobs, workers)
    if times:
        write_json(output/"development-timing.json", {"units": times, "wall_seconds": elapsed})
    cells = reporting.all_cells(rows, data.BANDS, count)
    method, ranked = reporting.release_method(cells)
    write_json(output/"development.json", {"selected_method": method, "candidates": ranked, "cells": cells})
    freeze = {"mode": "development", "inputs_sha256": digest(output/"inputs.json"), "code_sha256": code_snapshot(),
              "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
              "historical_control_sha256": digest(output/"historical.json"),
              "development_sha256": digest(output/"development.json"), "benchmark_sha256": digest(output/"benchmark.json"),
              "budget": measured_budget(baseline, output), "selected_method": method, "replicates": count,
              "bands": list(data.BANDS), "reduction_names": list(data.REDUCTIONS), "cadences": list(data.CADENCES),
              "cases": FINAL_CASES, "stride": data.STRIDE, "rates": list(fit.RATES),
              "trend_selection": "Fold-local first-harmonic training deviance plus BIC penalty for the exponential amplitude and rate",
              "release_gates": {"coverage_min": .9, "abs_floor_ppm": 250, "relative_tolerance": .1,
                                "width_in_tolerance_units_max": 4, "narrow_fraction_min": .9, "valid_replicate_fraction": .95}}
    write_json(output/"freeze.json", freeze)
    return freeze


def build_result(inputs, output, registered, workers):
    from . import wasp43b_photometric_report as reporting, wasp43b_spectral_data as spectral

    count, method, bands = (registered[name] for name in ("replicates", "selected_method", "bands"))
    real_path = output/"real.json"
    if real_path.is_file():
        observed = read_json(real_path)
    else:
        observed = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(reporting.real_band, inputs, band, count, method): band for band in bands}
            for result in as_completed(jobs):
                band = jobs[result]
                observed[str(band)] = result.result()
                print(f"real reductions: {band}", flush=True)
        write_json(real_path, observed)
    jobs = [(band, red, case, (count,), case["diagnostic"])
            for band, red, case in product(bands, range(len(data.REDUCTIONS)), registered["cases"])]
    rows, times, elapsed = ensemble(inputs, output/"acceptance", jobs, workers, save_draws=True)
    if times:
        write_json(output/"acceptance-timing.json", {"units": times, "wall_seconds": elapsed})
    cells = reporting.all_cells(rows, bands, count)
    diagnosed = {str(band): reporting.diagnose(rows, band) for band in bands}
    channels = []
    for k in range(len(spectral.EDGES)-1):
        if k in bands:
            status, reasons = reporting.classify_band(cells, rows, observed[str(k)], k, method, count, len(registered["cases"]))
        elif k < spectral.SCIENCE:
            status, reasons = "not_tested", ["outside_pilot"]
        else:
            status, reasons = "archive_excluded", ["long_wavelength_MIRI_systematics"]
        channels.append({"band": k, "wave_low_um": float(spectral.EDGES[k]), "wave_high_um": float(spectral.EDGES[k+1]),
                         "status": status, "reasons": reasons})
    eligible = [row["band"] for row in channels if row["status"] == "eligible"]
    extension = {"eligible_pilot_bands": eligible, "extension_projected_wall_seconds": registered["budget"]["projected_extension_wall_seconds"],
                 "message": ("Пилот дал допуск. Условие расширения требует также офлайн-повтора и проверки сметы."
                             if eligible else "Ни одна пилотная полоса не получила допуск. Восемь остальных полос ожидают проверки.")}
    write_json(output/"channels.json", channels)
    write_json(output/"diagnostics.json", diagnosed)
    write_json(output/"coverage.json", cells)
    write_json(output/"extension.json", extension)
    reporting.export(output, cells, observed, channels, method, count, diagnosed, extension)
    if data.frozen_history() != inputs.receipt["history_sha256"]:
        raise ValueError("the frozen inputs changed during photometric validation")
    deterministic = ["inputs.json", "freeze.json", "channels.json", "diagnostics.json", "coverage.json", "extension.json",
                     "coverage.csv", "channels.csv", "real.json", "report.md"]
    deterministic.extend(path.relative_to(output).as_posix() for path in sorted((output/"acceptance").glob("*")) if
                         path.suffix in (".json", ".npz"))
    result = {"sha256": {name: digest(output/name) for name in deterministic}, "eligible_bands": eligible,
              "experiment_pairs": len(rows), "selected_method": method, "replicates": count}
    write_json(output/"manifest.json", result)
    return {key: value for key, value in result.items() if key != "sha256"}


def run(source, output, workers, upstream_freeze=None):
    output = output.resolve()
    protect_output(output, source.resolve(strict=True))
    with exclusive_operation(output):
        inputs = data.load_inputs(source)
        write_json(output/"inputs.json", inputs.receipt)
        freeze_path = output/"freeze.json"
        if upstream_freeze is not None:
            freeze = read_json(upstream_freeze)
            if freeze_path.is_file() and read_json(freeze_path) != freeze:
                raise ValueError("replay output already belongs to a different protocol")
            if not freeze_path.is_file():
                write_json(freeze_path, freeze)
        elif freeze_path.is_file():
            freeze = read_json(freeze_path)
        else:
            freeze = frozen_setup(inputs, output, workers)
        if freeze["inputs_sha256"] != digest(output/"inputs.json") or freeze["code_sha256"] != code_snapshot():
            raise ValueError("frozen photometric inputs or code changed")
        if freeze["environment"] != {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}:
            raise ValueError("the numerical environment differs from the frozen protocol")
        return build_result(inputs, output, freeze, workers)
