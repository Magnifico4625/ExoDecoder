"""Fit the observed system flux and instrument response without using published fits."""

import numpy as np
from scipy.optimize import LinearConstraint, minimize

from . import thermal_validation as thermal, wasp43b_physics as physics


def nuisance(columns, protocol, rate):
    time = columns["time"] - columns["time"][protocol["early_ramp_rows"]]
    center = time - np.median(time)
    position = columns["centroid_y"] - np.nanmedian(columns["centroid_y"])
    width = columns["psf_width_y"] - np.nanmedian(columns["psf_width_y"])
    return np.column_stack((np.ones(len(time)), center, np.exp(-rate * time), 100 * position, 100 * width))


def design_for(phases, protocol, calibration):
    priors = protocol["priors"]
    inclination = priors["inc"]["value"]
    duration = protocol["exposure_days"] / priors["per"]["value"]
    # Light-time shifts the observed full-eclipse geometry by the same small phase.
    phase = phases - (protocol["secondary_center"] - 0.5)
    design = physics.visibility(phase, inclination, duration=duration)
    design[calibration] = 0
    return design


def split(params, trend):
    n = trend.shape[1]
    return params[:n], params[n:]


def predict(trend, planet, params):
    systematics, luminosity = split(params, trend)
    stellar = trend @ systematics
    return stellar * (1 + planet @ luminosity), stellar


def joint_fit(trend, planet, flux, sigma, *, initial=None, verify_rank=True):
    order = (planet.shape[1] - 1) // 2
    count = trend.shape[1]
    weights = np.median(sigma) / sigma
    singular = np.linalg.svd(planet * weights[:, None], compute_uv=False) if verify_rank else None
    if verify_rank and (singular[0] <= 0 or singular[-1] < 1e-3 * singular[0]):
        raise ValueError("the phase block has an underdetermined planet design")
    if initial is None:
        matrix = np.column_stack((trend, planet))
        params, _, rank, _ = np.linalg.lstsq(matrix * weights[:, None], flux * weights, rcond=None)
        if rank != matrix.shape[1]:
            raise ValueError("the stellar trend and planet design are not independently estimable")
    else:
        params = np.array(initial, copy=True)
    for _ in range(10):
        prediction, stellar = predict(trend, planet, params)
        luminosity = params[count:]
        jacobian = np.column_stack((trend * (1 + planet @ luminosity)[:, None], stellar[:, None] * planet))
        step = np.linalg.lstsq(jacobian * weights[:, None], (flux - prediction) * weights, rcond=None)[0]
        params += step
        if np.max(np.abs(step)) <= 1e-11:
            break
    _, bounds = physics.extrema(params[count:])
    if np.min(bounds) < -1e-10:
        knots = np.linspace(-np.pi, np.pi, 16, endpoint=False)

        def loss(values):
            estimate, star = predict(trend, planet, values)
            residual = (estimate - flux) * weights
            jacobian = np.column_stack((trend * (1 + planet @ values[count:])[:, None], star[:, None] * planet))
            return residual @ residual / 2, (jacobian * weights[:, None]).T @ residual

        for _ in range(12):
            angles, minimum = physics.extrema(params[count:])
            if np.min(minimum) >= -1e-10:
                break
            knots = np.r_[knots, angles[minimum < 0]]
            checks = thermal.basis(knots, order)
            limiter = LinearConstraint(np.c_[np.zeros((len(checks), count)), checks], 0, np.inf)
            result = minimize(loss, params, method="SLSQP", jac=True, constraints=[limiter],
                              options={"ftol": 1e-15, "maxiter": 110})
            if not result.success:
                raise ValueError("the nonnegative thermal fit failed")
            params = result.x
    _, bounds = physics.extrema(params[count:])
    _, stellar = predict(trend, planet, params)
    if np.any(stellar <= 0) or not np.isfinite(params).all() or np.min(bounds) < -1e-10:
        raise ValueError("the calibrated stellar level or planet map is unphysical")
    return params, singular


def best_fit(trends, planet, flux, sigma, training):
    fitted = []
    for rate, matrix in trends.items():
        trend, design = matrix[training], planet[training]
        observed, error = flux[training], sigma[training]
        try:
            params, singular = joint_fit(trend, design, observed, error)
        except ValueError:
            continue
        signals, _ = predict(trend, design, params)
        fit_score = physics.wrmse(observed - signals, error)
        fitted.append((fit_score, rate, params, singular))
    if not fitted:
        raise ValueError("no physical model with a resolved longitudinal design")
    return min(fitted, key=lambda fit: fit[:2])


def phase_distance(phase, left, right):
    distances = [np.maximum.reduce([left - (phase + shift), (phase + shift) - right,
                                    np.zeros_like(phase)]) for shift in (-1, 0, 1)]
    return np.minimum.reduce(distances)


def compare_orders(phases, usable, cal, columns, protocol, design, trends):
    flux, sigma = columns["flux_white"], columns["err_white"]
    models, validation = {}, {}
    edges = protocol["fold_edges"]
    for order in range(3):
        oof = np.full(len(phases), np.nan)
        blocks = []
        planet = design[:, :1 + 2 * order]
        for left, right in zip(edges[:-1], edges[1:], strict=True):
            test = usable & (phases >= left) & (phases < right)
            if np.count_nonzero(test) < 5:
                raise ValueError("too few usable integrations in a registered phase block")
            train = cal | (usable & (phase_distance(phases, left, right) > protocol["fold_guard"]))
            try:
                _, rate, params, singular = best_fit(trends, planet, flux, sigma, train)
            except ValueError as exc:
                blocks.append({"phase": [left, right], "status": "inapplicable", "reason": str(exc)})
                continue
            expected, _ = predict(trends[rate][test], planet[test], params)
            oof[test] = expected
            blocks.append({"phase": [left, right], "score": physics.wrmse(flux[test] - expected, sigma[test]),
                           "planetary_training": int(np.count_nonzero(train & usable)), "holdout": int(test.sum()),
                           "stellar_calibration": int(cal.sum()), "ramp_rate_per_day": rate,
                           "rank_ratio": float(singular[-1] / singular[0])})
        valid = np.isfinite(oof[usable]).all()
        score = physics.wrmse(flux[usable] - oof[usable], sigma[usable]) if valid else None
        validation[str(order)] = {"score": score, "blocks": blocks}
        models[order] = oof
    if validation["0"]["score"] is None:
        raise ValueError("no valid out-of-fold constant reference")
    selected = 0
    for more in (1, 2):
        lower, higher = validation[str(selected)], validation[str(more)]
        if higher["score"] is None or lower["score"] <= 0:
            break
        wins = sum(r["score"] < s["score"] for r, s in zip(higher["blocks"], lower["blocks"], strict=True))
        improvement = 1 - higher["score"] / lower["score"]
        higher["comparison"] = {"reference_order": selected, "phase_block_wins": int(wins),
                                "score_reduction": float(improvement)}
        if improvement >= protocol["wrmse_improvement"] and wins >= protocol["required_block_wins"][more-1]:
            selected = more
        else:
            break
    return selected, validation, models
