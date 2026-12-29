"""Seeded injections and calibration trials on registered MIRI schedules."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import os
from time import perf_counter

import numpy as np
from scipy.signal import lfilter

from . import wasp43b_robustness_fit as models
from . import wasp43b_spectral_data as data, wasp43b_spectral_stats as stats, wasp43b_spectral_fit as sf
from . import wasp43b_uncertainty as old


STRIDE = 14
N_NULL = 200
N_POWER = 6
REPLICATES = 199
FULL_SUBSET = (0, 212)
EFFECTS = ("shift15", "shift30", "shift54", "shape25")
TARGET_BANDS = (5, 6, 7)
BOOTSTRAP_ALPHA = .05
CONTEXT = None


def initialization(series, geometry, masks, protocol, origin):
    global CONTEXT
    phase, orbits, planet, transit, eclipse, full = geometry
    use, cal = masks
    CONTEXT = {}
    for key, step in (("compact", STRIDE), ("full", 1)):
        rows = np.arange(0, len(phase), step)
        settings = {**protocol, "exposure_days": protocol["exposure_days"]*step}
        frame = replace(series, time=series.time[rows], flux=series.flux[:11, rows], sigma=series.sigma[:11, rows],
                        flags=series.flags[:11, rows],
                        covariates={key: val[rows] for key, val in series.covariates.items()})
        use_, cal_ = use[:11, rows], cal[:11, rows]
        CONTEXT[key] = (frame, planet[rows], use_, cal_, full[rows], orbits[rows],
                        data.folds(phase[rows], settings), settings, origin,
                        (rows >= models.EARLY[0]) & (rows <= models.EARLY[1]))


def fixture(grid, seed, regime, effect, *, order=None, rate=None, calibration=False):
    series, planet, use, cal, full, orbits, splits, settings, origin, early = CONTEXT[grid]
    rng = np.random.default_rng(seed)
    n = len(series.time)
    color = np.linspace(0, 1, len(use))
    theta = np.full(len(use), 11.)
    if effect.startswith("shift"):
        theta[list(TARGET_BANDS)] += int(effect[5:]) * (1 if seed % 2 else -1)
    angle = np.deg2rad(theta)
    amplitude = (.0026 + .0007*color) * (order != 0)
    secondary = np.zeros(len(use))
    if effect == "shape25":
        secondary[list(TARGET_BANDS)] = amplitude[list(TARGET_BANDS)] * .25
    coeff = np.column_stack((.0038+.0009*color, amplitude*np.cos(angle), amplitude*np.sin(angle),
                             secondary*np.cos(2*angle), secondary*np.sin(2*angle)))
    rate = rate if rate is not None else (64 if regime == "strong" else 8)
    trend = models.nuisance(series, origin, (use | cal).any(axis=0))
    matrix = trend[rate]
    height = .006 if regime == "strong" else .0012
    nuisance = np.column_stack((.001*color, -.001-.0008*color, .00007*np.ones(len(use)),
                                .00004*np.ones(len(use)), height*(1 - .55*color)))
    sky = 1 + nuisance @ matrix.T
    if calibration:
        sky[:, full & (orbits == orbits[full][-1])] += .0013
    share, rho = (.80, .72) if regime == "strong" else (.48, .42)
    innovations = np.sqrt(1-share**2)*rng.normal(size=(len(use), n)) + share*rng.normal(size=n)
    noise = np.empty_like(innovations)
    breaks = np.flatnonzero(np.diff(series.time) > 3*settings["exposure_days"]) + 1
    for segment in np.split(np.arange(n), breaks):
        noise[:, segment] = lfilter([np.sqrt(1-rho**2)], [1, -rho], innovations[:, segment], axis=1)
    flux = sky*(1 + coeff @ planet.T) + series.sigma*noise
    new = replace(series, flux=flux)
    return new, planet, use, cal, full, splits, settings, origin, early, coeff


def global_trial(job):
    key, grid, seed, regime, effect = job
    start = perf_counter()
    series, planet, use, cal, full, splits, protocol, origin, _, _ = fixture(grid, seed, regime, effect)
    # Fixed time and telemetry origins are part of the design, independent of held-out samples.
    fixed_origin = np.zeros(len(series.time), dtype=bool)
    valid_telemetry = np.isfinite(np.array(list(series.covariates.values()))).all(axis=0)
    fixed_origin[np.flatnonzero((series.time >= origin) & valid_telemetry)[0]] = True
    predictors = models.nuisance(series, origin, fixed_origin)
    trend = {r: predictors[r] for r in models.RATES}
    b = 999 if grid == "full" else REPLICATES
    protocol = {**protocol, "bootstrap_seed": seed + 640_002, "bootstrap_repeats": b}
    result = bounded_global_test(series, trend, planet, use, cal, full, splits, protocol, b)
    elapsed = perf_counter()-start
    return {"id": key, "grid": grid, "seed": seed, "effect": effect, "regime": regime,
            "status": result["status"], "p": result.get("p"), "statistic": result.get("statistic"),
            "p_lower_bound": result.get("p_lower_bound"), "decision_reason": result.get("reason"),
            "valid_replicates": result.get("valid"), "evaluated_replicates": result.get("evaluated", 0),
            "requested_replicates": b}, elapsed, peak_memory()


def bounded_global_test(series, trend, planet, use, cal, full, splits, protocol, budget):
    """Same fixed-budget decision, with a conservative stopping bound."""
    observed = [sf.Sample.observed(row) for row in series.flux]
    block, counts = data.blocks(series.time, protocol, np.any(use | cal, axis=0), full, .03)
    value, diagnostic = stats.shape_score(series, trend, planet, observed, use, cal, splits, 2, protocol, block)
    if value is None or not np.isfinite(value[0]):
        return {"status": diagnostic["status"] if value is None else "unsupported_shape_fit"}
    statistic = float(value[0])
    if statistic <= 0:
        return {"status": "not_resolved", "statistic": statistic, "reason": "no held-out gain"}
    if counts["planet"] < 8 or counts["star"] < 4:
        return {"status": "insufficient_joint_support", "statistic": statistic}
    common, _, good = stats.shape_fits(series, trend, planet, observed, use, cal, use, 2, protocol)
    if not good[0]:
        return {"status": "unsupported_full_common_shape", "statistic": statistic}
    expected, shifts = [], []
    for k, fit in enumerate(common):
        prediction = sf.predict(trend, planet, fit, np.ones(len(series.time), dtype=bool))
        expected.append(prediction[0])
        shifts.append(stats.geometry_shifts(series, protocol, cal[k], trend[fit.rate[0]], fit.params[0], 2)[0])
    draws, _, _, _ = stats.sample_draws(series, use, cal, full, protocol, .03, 52, expected, shifts, budget)
    valid = tail = 0
    for cursor in range(0, budget, 24):
        stop = min(cursor+24, budget)
        batch = [sf.Sample(sample.basis, sample.draws[cursor:stop]) for sample in draws]
        simulated, _ = stats.shape_score(series, trend, planet, batch, use, cal, splits, 2, protocol, block)
        okay = np.isfinite(simulated)
        valid += int(okay.sum())
        tail += int(np.count_nonzero(simulated[okay] >= statistic))
        lower_bound = (1+tail)/(budget+1)
        if stop < budget and lower_bound >= protocol["shape_alpha"]:
            return {"status": "not_resolved", "statistic": statistic, "p_lower_bound": lower_bound,
                    "valid": valid, "evaluated": stop, "reason": "minimum possible p reaches alpha"}
    if valid < .95*budget:
        return {"status": "insufficient_null_replicates", "statistic": statistic, "valid": valid, "evaluated": budget}
    p = (1+tail+budget-valid)/(budget+1)
    return {"status": "different" if p < protocol["shape_alpha"] else "not_resolved", "statistic": statistic,
            "p": p, "valid": valid, "evaluated": budget}


def peak_memory():
    if os.name == "nt":
        import ctypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong),
                        *[(name, ctypes.c_size_t) for name in ("peak", "working", "quota_peak", "quota",
                           "nonpaged_peak", "nonpaged", "pagefile", "pagefile_peak")]]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(handle), ctypes.byref(counters), counters.cb):
            return counters.peak
    else:
        import resource
        import sys

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return usage * (1 if sys.platform == "darwin" else 1024)
    return None


def physical_trial(job):
    seed, order, rate, regime, calibration = job
    series, planet, use, cal, full, splits, protocol, origin, early, coeff = fixture(
        "compact", seed, regime, "null", order=order, rate=rate, calibration=calibration)
    k = 9
    result, raw, detail, fits = models.analyze(series, k, planet, use[k], cal[k], splits, protocol, origin, early)
    transmission = old.response(protocol["priors"]["inc"]["value"], 2)
    truth = old.observable(coeff[k], transmission, protocol["secondary_center"])
    rows = []
    for name in models.VARIANTS:
        record = result[name]
        row = {"variant": name, "order": record["order"], "status": record["status"]}
        if record["status"] == "absolute":
            estimate = record["estimates"]
            values = models.flux_draws(series, k, planet, use[k], cal[k], full, record, fits[name, record["order"]],
                                       protocol, transmission, 199, 31)
            valid = np.isfinite(values).all(axis=1)
            intervals = np.quantile(values[valid], [.025, .975], axis=0) if valid.mean() >= .95 else None
            row["intervals"] = intervals.tolist() if intervals is not None else None
            for index, name_ in enumerate(("dayside_ppm", "nightside_ppm")):
                row[f"{name_}_error"] = estimate[name_] - truth[name_]
                row[f"{name_}_covered"] = (bool(intervals[0, index] <= truth[name_] <= intervals[1, index])
                                          if intervals is not None else None)
            lon = estimate["longitude_degrees"]
            row["longitude_error"] = float(stats.wrap(lon-11)) if lon is not None and order == 1 else None
            row["amplitude_error_ppm"] = estimate["disk_amplitude_ppm"] - truth["disk_amplitude_ppm"]
            row["wrmse_ppm"] = record["wrmse_ppm"]
            row["early_sse_order1"] = float(np.nansum(((series.flux[k, early] - (raw[name][1, early, 0] *
                                             (1+raw[name][1, early, 1]))) / series.sigma[k, early])**2))
        rows.append(row)
    return {"seed": seed, "order": order, "rate": rate, "regime": regime, "calibration_offset": calibration,
            "truth": truth, "variants": rows}


def wilson(success, total):
    if not total:
        return None
    z = 1.959963984540054
    p = success/total
    scale = 1 + z*z/total
    center = (p + z*z/(2*total))/scale
    half = z*np.sqrt(p*(1-p)/total + z*z/(4*total**2))/scale
    return [float(max(0, center-half)), float(min(1, center+half))]


def rates(rows):
    accepted = [item for item in rows if item["status"] in ("different", "not_resolved")]
    positive = sum(item["status"] == "different" for item in accepted)
    count = len(accepted)
    return {"requested": len(rows), "valid": count, "unknown": len(rows)-count, "detected": positive,
            "rate": positive/count if count else None, "wilson_95": wilson(positive, count)}


def admit(rows):
    controls = [row for row in rows if row["order"] == 1 and not row["calibration_offset"]]
    report = {}
    for name in models.VARIANTS:
        picks = [(trial, next(row for row in trial["variants"] if row["variant"] == name)) for trial in controls]
        outcome = {}
        for field in ("dayside_ppm", "nightside_ppm"):
            scales = [abs(result[f"{field}_error"])/max(250, .1*trial["truth"][field])
                      for trial, result in picks if f"{field}_error" in result]
            cover = sum(row.get(f"{field}_covered") is True for _, row in picks)/len(picks)
            outcome[field] = {"median_error_in_tolerance_units": float(np.median(scales)) if scales else None,
                              "coverage": cover, "valid": len(scales), "total": len(picks)}
        outcome["eligible"] = all(row["median_error_in_tolerance_units"] is not None
                                  and row["median_error_in_tolerance_units"] <= 1 and row["coverage"] >= .90
                                  for row in outcome.values())
        report[name] = outcome
    return report


def run(series, geometry, masks, protocol, origin, workers, write_benchmark, progress, previous_benchmark=None,
        checkpoint=None):
    # Windows workers inherit the fixed BLAS thread count through the environment.
    jobs = [(i, "compact", 900_000+i, "moderate" if i < 100 else "strong", "null") for i in range(N_NULL)]
    jobs += [(N_NULL+kind*N_POWER+i, "compact", 901_000+kind*100+i,
              "moderate" if i < N_POWER//2 else "strong", effect)
             for kind, effect in enumerate(EFFECTS) for i in range(N_POWER)]
    pilots = [(10_000+i, "compact", 990_000+i, "strong" if i % 2 else "moderate",
               "null" if i < 10 else "shift30") for i in range(15)]
    full = [(key, "full", seed, regime, effect) for key, _, seed, regime, effect in jobs if key in FULL_SUBSET]
    injections = [(980_000+index*100+repeat, order, rate, regime, calibration)
                  for index, (order, rate, regime, calibration) in enumerate(
                      [(q, r, h, False) for q in (0, 1) for r in (8, 64) for h in ("moderate", "strong")]
                      + [(q, 64, "strong", True) for q in (0, 1)])
                  for repeat in range(12)]
    with ProcessPoolExecutor(max_workers=workers, initializer=initialization,
                             initargs=(series, geometry, masks, protocol, origin)) as pool:
        if previous_benchmark and len(previous_benchmark.get("pilot_seconds", ())) == len(pilots):
            times = previous_benchmark["pilot_seconds"]
            memory = previous_benchmark["peak_worker_bytes"]
        else:
            measured = list(pool.map(global_trial, pilots))
            times = [entry[1] for entry in measured]
            memory = max((entry[2] for entry in measured if entry[2] is not None), default=None)
        p90 = float(np.quantile(times, .9))
        projected = (N_NULL*np.mean(times[:10]) + (len(jobs)-N_NULL)*np.mean(times[10:]))/workers
        write_benchmark({"workers": workers, "pilot_seconds": times, "median_seconds": float(np.median(times)),
                         "p90_seconds": p90, "peak_worker_bytes": memory,
                         "projected_compact_wall_seconds_stratified": float(projected),
                         "projected_compact_replay_seconds_stratified": float(2*projected),
                         "null_target": N_NULL, "power_target": len(jobs)-N_NULL})
        progress(f"Pilot p90 {p90:.1f} s per trial; {workers} workers; launching {len(jobs)} compact trials")
        observed = []
        for result, _, _ in pool.map(global_trial, [*jobs, *full]):
            observed.append(result)
            if len(observed) % 40 == 0:
                progress(f"Synthetic shape trials {len(observed)}/{len(jobs)+len(full)}")
                if checkpoint:
                    checkpoint({"shape_trials": observed, "complete": False})
        if checkpoint:
            checkpoint({"shape_trials": observed, "complete": True})
        progress(f"Physical injection controls: {len(injections)}")
        inserted = list(pool.map(physical_trial, injections))
    compact = [row for row in observed if row["grid"] == "compact"]
    summary = {"null": rates([row for row in compact if row["effect"] == "null"]),
               "null_by_regime": {name: rates([row for row in compact if row["effect"] == "null" and row["regime"] == name])
                                  for name in ("moderate", "strong")},
               "power": {effect: rates([row for row in compact if row["effect"] == effect]) for effect in EFFECTS},
               "full_cadence": [row for row in observed if row["grid"] == "full"], "physical_admission": admit(inserted),
               "pairwise_family": "not used for claims of specific adjacent-pair differences in this change"}
    return observed, inserted, summary
