"""Frozen inputs and paired synthetic observations for photometric validation."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.signal import lfilter

from . import wasp43b_data as archive
from . import wasp43b_robustness_fit as models, wasp43b_robustness_trials as legacy
from . import wasp43b_spectral_data as data, wasp43b_spectral_robustness as robustness
from . import wasp43b_uncertainty as thermal
from .artifacts import digest, hexdigest, read_json


ROOT = Path("data/wasp43b-photometric-calibration-validation")
BANDS = (0, 4, 9)
REDUCTIONS = ("eureka_v1", "eureka_v2")
CADENCES = ("full", "thin")
STRIDE = 14


def array_hash(array):
    return hexdigest(np.ascontiguousarray(array).tobytes())


def frozen_history():
    receipt = read_json(robustness.ROOT / "replay.json")
    earlier = robustness.previous()
    current = {name: digest(robustness.ROOT / name) for name in receipt["result_sha256"]}
    if current != receipt["result_sha256"] or earlier != receipt["historical_sha256"]:
        raise ValueError("a frozen scientific artifact differs from its replay receipt")
    return {**earlier, "robustness": {**current, "replay.json": digest(robustness.ROOT / "replay.json")}}


@dataclass
class Inputs:
    series: tuple
    protocol: dict
    geometry: tuple
    masks: tuple
    common: tuple
    origin: float
    receipt: dict


def load_inputs(path):
    history = frozen_history()
    source = archive.verify_archive(path)
    if source["sha256"] != read_json(robustness.ROOT / "manifest.json")["archive_sha256"]:
        raise ValueError("the local archive differs from the frozen source")
    protocol = read_json(robustness.ROOT / "protocol.json")
    with ZipFile(path) as package:
        series = tuple(data.load(package, name) for name in REDUCTIONS)
    if not np.allclose(series[0].time, series[1].time, atol=1e-8, rtol=0):
        raise ValueError("Eureka BMJD_TDB axes do not match")
    geometry = data.geometry(series[0].time, protocol)
    masks = tuple(data.masks(item, protocol, *geometry[3:]) for item in series)
    common = tuple(masks[0][column] & masks[1][column] for column in (1, 2))
    origin = series[0].time[protocol["early_ramp_rows"]]
    receipt = {"mode": "development", "archive": source, "history_sha256": history,
               "wavelength_edges_um": data.EDGES.tolist(), "integration_count": len(series[0].time),
               "integration_exposure_days": protocol["exposure_days"], "common_mask_hashes": [array_hash(x) for x in common],
               "reductions": [{"source": item.metadata, "time_sha256": array_hash(item.time),
                               "sigma_sha256": array_hash(item.sigma), "native_mask_sha256": array_hash(mask[0])}
                              for item, mask in zip(series, masks, strict=True)]}
    return Inputs(series, protocol, geometry, masks, common, float(origin), receipt)


def replay_legacy(inputs, workers):
    expected = read_json(robustness.ROOT / "synthetic.json")["injections"]
    jobs = [(row["seed"], row["order"], row["rate"], row["regime"], row["calibration_offset"]) for row in expected]
    with ProcessPoolExecutor(workers, initializer=legacy.initialization,
                             initargs=(inputs.series[0], inputs.geometry, inputs.masks[0][1:], inputs.protocol,
                                       inputs.origin)) as pool:
        actual = list(pool.map(legacy.physical_trial, jobs, chunksize=1))

    def first_difference(left, right, key=""):
        if isinstance(left, dict) and isinstance(right, dict) and left.keys() == right.keys():
            for name in left:
                result = first_difference(left[name], right[name], f"{key}/{name}")
                if result:
                    return result
        elif isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
            for index, (a, b) in enumerate(zip(left, right, strict=True)):
                result = first_difference(a, b, f"{key}/{index}")
                if result:
                    return result
        elif isinstance(left, float) and isinstance(right, (int, float)):
            atol = .01 if "ppm" in key or "/intervals/" in key else 1e-9
            if not np.isclose(left, right, atol=atol, rtol=1e-7):
                return key, left, right
        elif left != right:
            return key, left, right
        return None

    for a, b in zip(expected, actual, strict=True):
        difference = first_difference(a, b)
        if difference:
            raise ValueError(f"historical injection {a['seed']} diverged: {difference}")
    comparison = [r for r in actual if r["order"] == 1 and not r["calibration_offset"]]
    orders = [sum(r["variants"][0]["order"] == order for r in comparison) for order in range(3)]
    if orders != [22, 25, 1]:
        raise ValueError(f"unexpected historical baseline order counts: {orders}")
    return {"band": 9, "stride": STRIDE, "checked": len(actual), "order_counts": orders, "rows": actual}


def make_cases(first_seed, count_per_scenario):
    cases = []
    for order in (0, 1):
        for rate in (8, 64):
            for regime in ("moderate", "strong"):
                for index in range(count_per_scenario):
                    cases.append({"seed": first_seed + len(cases), "order": order, "rate": rate, "regime": regime,
                                  "lag_correlation": .42 if regime == "moderate" else .72,
                                  "mean_ppm": (1500, 3000, 5000, 7000)[index % 4],
                                  "relative_amplitude": (.15, .65)[index // 4 % 2] if order else 0.,
                                  "longitude_deg": (-30, 0, 30)[(index + index // 4) % 3] if order else 0,
                                  "diagnostic": index in (0, 5, 10, 15, 19)})
    return cases


def correlated(innovations, starts, breaks, rho):
    result = np.empty_like(innovations)
    segments = np.split(np.arange(len(innovations)), breaks)
    for rows, start in zip(segments, starts, strict=True):
        result[rows] = lfilter([np.sqrt(1 - rho**2)], [1., -rho], innovations[rows], zi=[rho * start])[0]
    return result


def make_injection(inputs, band, reduction, case):
    series = inputs.series[reduction]
    phase, orbits, planet, _, _, full = inputs.geometry
    use, cal = (mask[band] for mask in inputs.common)
    rng = np.random.default_rng(np.random.SeedSequence([case["seed"], 511]))
    time_gaps = np.flatnonzero(np.diff(series.time) > 3 * inputs.protocol["exposure_days"]) + 1
    innovations = rng.standard_normal(len(series.time))
    initial = rng.standard_normal(len(time_gaps) + 1)
    shape = correlated(innovations, initial, time_gaps, case["lag_correlation"])
    reference = np.zeros(len(use), bool)
    reference[np.flatnonzero(use | cal)[0]] = True
    matrix = models.nuisance(series, inputs.origin, reference)[case["rate"]]
    nuisance = np.array([0., -.0015, .00007, .00004, .006 if case["regime"] == "strong" else .0012])
    trend = 1 + matrix @ nuisance
    trend /= trend[reference][0]
    stellar_zero = 1 + rng.uniform(-.0008, .0008)
    angle = np.deg2rad(case["longitude_deg"])
    mean = case["mean_ppm"] * 1e-6
    amp = mean * case["relative_amplitude"]
    coeff = np.array([mean, amp*np.cos(angle), amp*np.sin(angle), 0., 0.])
    transmission = thermal.response(inputs.protocol["priors"]["inc"]["value"], 2)
    true_levels = thermal.observable(coeff, transmission, inputs.protocol["secondary_center"])
    visibility = 1 + planet @ coeff
    nominal = stellar_zero * trend * visibility
    error = series.sigma[band]
    noise = error * shape
    displaced = full & (orbits == orbits[cal][-1])
    return {"mean": nominal, "noise": noise, "obs": nominal + noise, "white": nominal + error * innovations,
            "offset_eclipse": nominal + noise + .0013 * displaced, "trend": trend, "zero": stellar_zero,
            "truth": [true_levels["dayside_ppm"], true_levels["nightside_ppm"]],
            "amplitude_ppm": true_levels["disk_amplitude_ppm"]}


def cadence_rows(size, cadence):
    return np.arange(0, size, 1 if cadence == "full" else STRIDE)
