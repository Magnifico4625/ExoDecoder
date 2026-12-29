"""Reproducible open controls for physical phase and spectral inference."""

import numpy as np
from scipy.signal import lfilter

from . import wasp43b_spectral_data as data, wasp43b_spectral_stats as stats, wasp43b_physics as physics


def fixture(protocol, seed, shift=0, size=640):
    rng = np.random.default_rng(seed)
    elapsed = np.linspace(.29, 1.71, size)
    period = protocol["priors"]["per"]["value"]
    time = protocol["priors"]["t0"]["value"] + period*elapsed
    phase = elapsed % 1
    eclipse = np.abs(phase - protocol["secondary_center"]) < .052
    full = np.abs(phase - protocol["secondary_center"]) < .028
    transit = np.minimum(phase, 1-phase) < .035
    planet = physics.visibility(phase - protocol["secondary_center"] + .5, protocol["priors"]["inc"]["value"])
    planet[full] = 0
    trends = {8: np.column_stack((np.ones(size), elapsed-1, np.exp(-8*period*(elapsed-elapsed[0]))))}
    angles = np.deg2rad([12, 12+shift, 12])
    amp = np.array([.0021, .0030, .0028])
    coeff = np.column_stack(([.0031, .0045, .0038], amp*np.cos(angles), amp*np.sin(angles)))
    sys = 1 + trends[8] @ np.array([.002, -.0009, .0023])
    individual = rng.normal(size=(3, size))
    shared = rng.normal(size=size)
    errors = lfilter([np.sqrt(1-.48**2)], [1, -.48], .78*individual + .62*shared)
    sigma = np.broadcast_to(np.array([.00035, .0005, .00042])[:, None], errors.shape)
    flux = sys * (1 + coeff @ planet[:, :3].T) + sigma*errors
    keep = rng.random(flux.shape) > .015
    usable, calibration = keep & ~eclipse & ~transit, keep & full
    series = data.Series("synthetic", time, flux, sigma, ~keep, {}, {})
    settings = {**protocol, "exposure_days": float(np.median(np.diff(time)))}
    return series, trends, planet, usable, calibration, full, data.folds(phase, protocol), 1, settings


def check(protocol):
    inclination = protocol["priors"]["inc"]["value"]
    phases = np.linspace(0, 1, 21, endpoint=False)
    direct = physics.projected_disk(phases, inclination)
    if not np.allclose(direct[:, 0], 1, atol=1e-10):
        raise ValueError("the independent projection fails uniform radiance")
    longitude = np.deg2rad(179)
    map_ = [1, .3*np.cos(longitude), .3*np.sin(longitude), .02, 0]
    if not np.allclose(direct @ map_, physics.visibility(phases, inclination) @ map_, atol=1e-6):
        raise ValueError("the independent operator disagrees for a hotspot at the longitude seam")
    shifted = stats.global_test(*fixture(protocol, 430013, shift=54), .03, repeats=79)
    if shifted["status"] != "different":
        raise ValueError(f"the synthetic spectral-shift control did not pass: {shifted}")
    runs = [stats.global_test(*fixture(protocol, 430100 + index), .03, repeats=39) for index in range(24)]
    evaluated = [row for row in runs if row["status"] in ("not_resolved", "different")]
    positive = sum(row["status"] == "different" for row in evaluated)
    if len(evaluated) != len(runs) or positive > 5:
        raise ValueError(f"the synthetic common-shape control yielded {positive}/{len(evaluated)} positives")
    return {"uniform_operator": True, "seam_operator": True, "shift_degrees": 54,
            "shift_test": {key: value for key, value in shifted.items() if key != "folds"},
            "null_ensembles": len(evaluated), "null_false_positives": positive,
            "null_p_values": [row["p"] for row in evaluated],
            "description": "shared amplitude-independent shape, variable band levels and amplitudes, "
                           "joint AR(1) noise, shared residuals and partially missing intervals"}
