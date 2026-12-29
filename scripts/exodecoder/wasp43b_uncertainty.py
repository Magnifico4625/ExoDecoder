"""Chronological bootstrap and physically distinct WASP-43 b observables."""

import numpy as np

from . import thermal_validation as thermal, wasp43b_fit as fit, wasp43b_physics as physics


def response(inclination, order):
    row = physics.visibility([0.5], inclination, order)[0]
    return np.repeat(row[np.r_[0, np.arange(1, len(row), 2)]], [1] + [2] * order)


def observable(coeff, transmission, secondary):
    if len(coeff) == 1 or np.max(np.abs(coeff[1:])) < 1e-12:
        return {"longitude_degrees": None, "disk_peak_phase": None, "disk_offset_degrees": None,
                "disk_amplitude_ppm": 0.0, "day_night_ppm": 0.0, "dayside_ppm": float(coeff[0] * 1e6),
                "nightside_ppm": float(coeff[0] * 1e6), "map_day_night_ppm": 0.0}
    longitudes, brightness = physics.extrema(coeff)
    angles, model = physics.extrema(coeff * transmission)
    angle = float(angles[np.argmax(model)])
    order = (len(coeff) - 1) // 2
    hemispheres = thermal.basis(np.array([0, np.pi]), order) @ (coeff * transmission)
    day, night = hemispheres * 1e6
    return {"longitude_degrees": float(np.rad2deg(thermal.wrap(longitudes[np.argmax(brightness)]))),
            "disk_peak_phase": float((secondary - angle / (2 * np.pi)) % 1),
            "disk_offset_degrees": float(np.rad2deg(thermal.wrap(angle))),
            "disk_amplitude_ppm": float(np.ptp(model) * 1e6), "dayside_ppm": float(day),
            "nightside_ppm": float(night), "day_night_ppm": float(day - night),
            "map_day_night_ppm": float(4 * coeff[1] / np.pi * 1e6)}


def time_segments(time, kind, cadence):
    cuts = np.flatnonzero((np.diff(time) > 3 * cadence) | (kind[:-1] != kind[1:])) + 1
    return np.split(np.arange(len(time)), cuts)


def moving_blocks(segments, kind, width):
    segments_by_kind = {value: [ids for ids in segments if kind[ids[0]] == value] for value in (False, True)}
    recipes = []
    for kind_value, groups in segments_by_kind.items():
        if not groups:
            raise ValueError(f"bootstrap lacks observations of type {kind_value}")
        length = min(width, max(len(ids) for ids in groups))
        if kind_value:
            length = min(length, min(len(ids) for ids in groups) // 2)
        if length < 1:
            raise ValueError("the eclipse calibration has too few integrations to resample")
        donors = np.concatenate([ids[:len(ids) - length + 1] for ids in groups if len(ids) >= length])
        available = sum(len(ids) // length for ids in groups)
        if available < 4:
            raise ValueError(f"bootstrap has fewer than four separate blocks for type {kind_value}")
        for target in groups:
            recipes.append((target, length, donors))
    return recipes


def draw_residuals(rng, values, recipes):
    draws = np.empty_like(values)
    for target, width, donors in recipes:
        starts = rng.choice(donors, size=(len(target) + width - 1) // width)
        drawn = (starts[:, None] + np.arange(width)).ravel()[:len(target)]
        draws[target] = values[drawn]
    return draws


def geometry_terms(time, protocol, rank, cal):
    priors = protocol["priors"]
    t0, period, inclination = [priors[field]["value"] for field in ("t0", "per", "inc")]
    dt0, dp, di = [priors[field]["sigma"] for field in ("t0", "per", "inc")]
    delay_days = protocol["secondary_light_time_seconds"] / 86400
    exposure = protocol["exposure_days"]

    def matrix(zero, orbit, tilt):
        return physics.visibility((time - zero - delay_days) / orbit, tilt, rank, exposure / orbit)

    setups = ((matrix(t0 + dt0, period, inclination), matrix(t0 - dt0, period, inclination)),
              (matrix(t0, period + dp, inclination), matrix(t0, period - dp, inclination)),
              (matrix(t0, period, inclination + di), matrix(t0, period, inclination - di)))
    changes = np.array([(high - low) / 2 for high, low in setups])
    changes[:, cal] = 0
    transfer_i = (response(inclination + di, rank) - response(inclination - di, rank)) / 2
    phase_change = -delay_days * dp / period**2
    return changes, transfer_i, phase_change


def bootstrap(columns, protocol, trend, planet, params, chosen, calibration, order):
    time, measured, sigma = (columns[name][chosen] for name in ("time", "flux_white", "err_white"))
    trend, planet, cal = trend[chosen], planet[chosen], calibration[chosen]
    expected, _ = fit.predict(trend, planet, params)
    residuals = (measured - expected) / sigma
    for flag in (False, True):
        residuals[cal == flag] -= np.mean(residuals[cal == flag])
    segments = time_segments(time, cal, protocol["exposure_days"])
    inclination = protocol["priors"]["inc"]["value"]
    transmission = response(inclination, order)
    geom_delta, response_delta, phase_delta = geometry_terms(time, protocol, order, cal)
    star_truth, coefficients = fit.split(params, trend)
    baseline = observable(coefficients, transmission, protocol["secondary_center"])
    batches = {}
    for index, length in enumerate(protocol["bootstrap_blocks"]):
        records, errors = [], []
        width = round(length * protocol["priors"]["per"]["value"] / protocol["exposure_days"])
        try:
            recipe = moving_blocks(segments, cal, width)
        except ValueError as exc:
            batches[str(length)] = {"records": [], "diagnostics": [str(exc)]}
            continue
        rng = np.random.default_rng(np.random.SeedSequence([protocol["bootstrap_seed"], index]))
        for _ in range(protocol["bootstrap_repeats"]):
            perturbation = rng.normal(size=3)
            matrix = planet + np.einsum("a,ajk->jk", perturbation, geom_delta)
            synthetic = expected + sigma * draw_residuals(rng, residuals, recipe)
            try:
                updated, _ = fit.joint_fit(trend, matrix, synthetic, sigma, initial=params, verify_rank=False)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            stars, radiance = fit.split(updated, trend)
            metrics = observable(radiance, transmission + perturbation[2] * response_delta,
                                 protocol["secondary_center"] + perturbation[1] * phase_delta)
            metrics["stellar_level"] = float(np.mean(trend[cal] @ stars))
            metrics["coefficients"] = radiance.tolist()
            records.append(metrics)
        calibration_width = next(size for indices, size, _ in recipe if cal[indices[0]])
        batches[str(length)] = {"records": records, "diagnostics": errors, "block_samples": width,
                                "calibration_block_samples": calibration_width}
    if not np.isfinite(star_truth).all():
        raise ValueError("the stellar calibration is nonfinite")
    return baseline, batches


def interval(values):
    return np.quantile(values, [0.025, 0.16, 0.5, 0.84, 0.975]).tolist()


def wrapped_interval(values, reference, period):
    samples = np.asarray(values)
    offsets = (samples - reference + period / 2) % period - period / 2
    return [reference + width for width in interval(offsets)]


def uncertainty(base, batches):
    sections = {}
    for size, data in batches.items():
        observations = data["records"]
        if len(observations) < 450:
            sections[size] = {"status": "inadequate", "trials": len(observations)}
            continue
        limits = {}
        for name, value in base.items():
            if value is None or any(row[name] is None for row in observations):
                continue
            values = [row[name] for row in observations]
            if name in ("longitude_degrees", "disk_offset_degrees", "disk_peak_phase"):
                period = 1 if name == "disk_peak_phase" else 360
                limits[name] = wrapped_interval(values, value, period)
            else:
                limits[name] = interval(values)
        limits["stellar_level"] = interval([row["stellar_level"] for row in observations])
        sections[size] = {"status": "estimated", "trials": len(observations), "intervals": limits}
    longitude = [row.get("intervals", {}).get("longitude_degrees") for row in sections.values()]
    eastern = all(bounds is not None and 0 < bounds[0] < bounds[-1] < 180 for bounds in longitude)
    western = all(bounds is not None and -180 < bounds[0] < bounds[-1] < 0 for bounds in longitude)
    return {"blocks": sections, "longitude_sign": "east" if eastern else "west" if western else "undetermined",
            "quantiles": [0.025, 0.16, 0.5, 0.84, 0.975]}


def residual_diagnostics(time, residual, cadence):
    pairs = np.diff(time) <= 1.5 * cadence
    lag_one = float(np.corrcoef(residual[:-1][pairs], residual[1:][pairs])[0, 1]) if pairs.sum() > 2 else None
    sizes = {}
    for minutes in (5, 15, 30):
        bins = np.floor((time - min(time)) * 1440 / minutes).astype(int)
        results = [residual[bins == index].mean() for index in np.unique(bins) if np.count_nonzero(bins == index) >= 3]
        sizes[str(minutes)] = {"bins": len(results), "rms_ppm": float(1e6 * np.sqrt(np.mean(np.square(results))))}
    return {"lag_one": lag_one, "binned": sizes}
