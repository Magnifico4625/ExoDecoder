"""Paired temporal resampling and the held-out comparison of spectral shapes."""

import numpy as np

from . import thermal_validation as thermal, wasp43b_spectral_fit as sf, wasp43b_uncertainty as old
from . import wasp43b_spectral_data as data, wasp43b_physics as physics


def wrap(value):
    return (value + 180) % 360 - 180


def sample_draws(series, usable, cal, full, protocol, length, section, nominal, geometry, repeats=None):
    """Draw shared block signs and ephemeris perturbations once per ensemble."""
    count = protocol["bootstrap_repeats"] if repeats is None else repeats
    active = np.any(usable | cal, axis=0)
    index, counts = data.blocks(series.time, protocol, active, full, length)
    nblocks = sum(counts.values())
    rng = np.random.default_rng(np.random.SeedSequence(
        [protocol["bootstrap_seed"], round(length * 1000), section]))
    signs = 2*rng.integers(0, 2, (count, nblocks)) - 1
    variables = rng.standard_normal((count, 3))
    draws = np.column_stack((np.ones(count), signs, variables))
    epochs = np.flatnonzero(active)
    output = []
    for channel, expected in enumerate(nominal):
        used = usable[channel] | cal[channel]
        residual = np.zeros_like(expected)
        residual[used] = (series.flux[channel, used] - 1 - expected[used]) / series.sigma[channel, used]
        for flag in (usable[channel], cal[channel]):
            if flag.any():
                residual[flag] -= residual[flag].mean()
        # Reconstruction in the original measurement scale preserves each mask and error bar.
        basis = np.zeros((len(expected), draws.shape[1]))
        basis[:, 0] = expected
        sigma = np.where(used, series.sigma[channel], 0)
        basis[epochs, 1 + index[epochs]] = residual[epochs] * sigma[epochs]
        basis[:, -3:] = geometry[channel]
        output.append(sf.Sample(basis, draws))
    return output, index, counts, variables


def geometry_shifts(series, protocol, cal, trend, solution, order):
    changes, transfer, phase = old.geometry_terms(series.time, protocol, order, cal)
    stars = len(trend.T)
    level = 1 + trend @ solution[:stars]
    return (changes @ solution[stars:]).T * level[:, None], transfer, phase


def common_direction(coefficients, information):
    """Profile the band amplitudes in the nuisance-projected harmonic metric."""
    rhs = sf.multiply(information, coefficients)
    direction = np.sum(rhs, axis=1)
    radius = np.linalg.norm(direction, axis=1)
    direction = direction / np.maximum(radius[:, None], 1e-30)
    direction[radius < 1e-30, 0] = 1
    for _ in range(24):
        product = sf.multiply(information, direction[:, None, :])
        weighted = np.sum(product * direction[:, None, :], axis=2)
        amplitudes = np.maximum(0, np.sum(rhs * direction[:, None, :], axis=2) / np.maximum(weighted, 1e-30))
        sums = np.einsum("bk,bkij->bij", amplitudes**2, information)
        vectors = np.einsum("bk,bki->bi", amplitudes, rhs)
        new = sf.solve(sums, vectors)
        norm = np.linalg.norm(new, axis=1)
        update = np.where(norm[:, None] > 1e-30, new/np.maximum(norm[:, None], 1e-30), direction)
        delta = np.max(np.abs(update - direction))
        direction = update
        if delta < 1e-8:
            break
    return direction


def lift_modes(direction, stars):
    """Shared shape restricts each channel's harmonic vector to one amplitude."""
    draws, harmonic = direction.shape
    modes = 1 + harmonic
    linear = np.zeros((draws, modes, 2))
    linear[:, 0, 0] = 1
    linear[:, 1:, 1] = direction
    transform = np.zeros((draws, stars + modes + stars*modes, stars + 2 + stars*2))
    transform[:, :stars, :stars] = np.eye(stars)
    transform[:, stars:stars+modes, stars:stars+2] = linear
    for index in range(stars):
        start = stars + modes + index*modes
        reduced = stars + 2 + index*2
        transform[:, start:start+modes, reduced:reduced+2] = linear
    return transform


def common_fit(choices, independent, direction, stars):
    modes = 1 + direction.shape[1]
    indices = sf.feature_indexes(stars, modes)
    params = np.empty_like(independent.params)
    minimum = sf.minima(np.column_stack((np.zeros(len(direction)), direction)))
    loss = np.full(len(direction), np.inf)
    for candidate in choices:
        draw = independent.rate == candidate.rate
        if not draw.any():
            continue
        moments = candidate.train.subset(indices)
        lift = lift_modes(direction[draw], stars)
        transpose = np.swapaxes(lift, 1, 2)
        merged = sf.Normal(transpose @ moments.gram @ lift, sf.multiply(transpose, moments.rhs[draw]),
                           moments.energy[draw], moments.weights)
        fitted = sf.enforce(merged, sf.optimize(merged, stars, 2), stars, minimum[draw])
        params[draw, :stars+1] = fitted[:, :stars+1]
        params[draw, stars+1:] = fitted[:, stars+1:] * direction[draw]
        loss[draw] = sf.residual_sum(merged, fitted, stars)
    return sf.Fit(independent.rate, params, loss, loss, independent.ratio, independent.uncertainty, [])


def shape_fits(series, trend, planet, samples, use, cal, train, order, protocol):
    choices = [list(sf.candidates(trend, planet, series.sigma[k], sample, train[k] | cal[k]))
               for k, sample in enumerate(samples)]
    independent = [sf.compare(rates, order, protocol["rank_ratio"]) for rates in choices]
    stars = next(iter(trend.values())).shape[1]
    estimates = np.stack([fit.params[:, stars+1:] for fit in independent], axis=1)
    info = np.stack([fit.uncertainty[:, 1:, 1:]
                     - fit.uncertainty[:, 1:, :1] @ fit.uncertainty[:, :1, 1:]
                     / np.maximum(fit.uncertainty[:, :1, :1], 1e-30) for fit in independent], axis=1)
    # Undo the numerical per-channel weight scaling for the pooled shape.
    medians = np.array([np.median(series.sigma[k, train[k] | cal[k]]) for k in range(len(samples))])
    info *= (np.median(medians) / medians)[None, :, None, None]**2
    direction = common_direction(estimates, info)
    common = [common_fit(rates, fit, direction, stars) for rates, fit in zip(choices, independent, strict=True)]
    good = np.isfinite(np.array([fit.loss for fit in (*common, *independent)])).all(axis=0)
    return common, independent, good


def quadratic(errors, covariance, mask):
    scores = np.zeros(len(errors))
    distinct, inverse = np.unique(mask.T, axis=0, return_inverse=True)
    for index, flags in enumerate(distinct):
        if not flags.any():
            continue
        rows = inverse == index
        vectors = errors[:, rows][:, :, flags]
        inverse_cov = np.linalg.inv(covariance[:, flags, :][:, :, flags])
        scores += np.einsum("bti,bij,btj->b", vectors, inverse_cov, vectors, optimize=True)
    return scores


def subset(fit, rows):
    return sf.Fit(fit.rate[rows], fit.params[rows], fit.loss[rows], fit.error[rows],
                  fit.ratio[rows], fit.uncertainty[rows], [])


def shape_score(series, trend, planet, samples, use, cal, splits, order, protocol, block_index):
    n = len(samples[0].draws)
    output = np.zeros((2, n))
    viable = np.ones(n, dtype=bool)
    support = []
    denominator = 0
    for held, learning in splits:
        test = use & held
        train = use & learning
        complete = train.all(axis=0)
        rows = np.unique(block_index[complete])
        support.append({"paired_rows": int(complete.sum()), "paired_blocks": int(np.count_nonzero(rows >= 0)),
                        "held_channel_integrations": int(test.sum())})
        if (complete.sum() < len(samples)*protocol["covariance_min_rows_per_channel"]
                or support[-1]["paired_blocks"] < protocol["minimum_planet_blocks"]):
            return None, {"status": "insufficient_joint_support", "folds": support}
        common, independent, good = shape_fits(series, trend, planet, samples, use, cal, train, order, protocol)
        viable &= good
        any_test = test.any(axis=0)
        denominator += int(test.sum())
        sigma = np.where(test[:, any_test], series.sigma[:, any_test], 1).T
        for start in range(0, n, 48):
            index = slice(start, min(start + 48, n))

            def observed(rows):
                return np.stack([sample.draws[index] @ sample.basis[rows].T for sample in samples], axis=-1)

            def predicted(fits, rows):
                return np.stack([sf.predict(trend, planet, subset(fit, index), rows) for fit in fits], axis=-1)

            residual = (observed(complete) - predicted(common, complete)) / series.sigma[:, complete].T
            centered = residual - np.mean(residual, axis=1, keepdims=True)
            unit = centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-30)
            correlation = unit.swapaxes(1, 2) @ unit
            shrink = protocol["correlation_shrinkage"]
            covariance = (1-shrink)*correlation + shrink*np.eye(len(samples))
            if n == 1:
                support[-1]["error_correlation"] = covariance[0].tolist()
            y = observed(any_test)
            for mode, fits in enumerate((common, independent)):
                error = np.where(test[:, any_test].T, (y - predicted(fits, any_test)) / sigma, 0)
                output[mode, index] += quadratic(error, covariance, test[:, any_test])
    output /= denominator
    statistic = np.divide(output[1], output[0], out=np.ones(n), where=output[0] > 0)
    statistic = np.where(viable, 1-statistic, np.nan)
    return statistic, {"status": "evaluated", "folds": support,
                       "q_common": float(output[0, 0]), "q_independent": float(output[1, 0])}


def global_test(series, trend, planet, use, cal, full, splits, order, protocol, length, repeats=None,
                *, sensitivity=False):
    samples = [sf.Sample.observed(flux) for flux in series.flux]
    block_index, counts = data.blocks(series.time, protocol, np.any(use | cal, axis=0), full, length)
    actual, record = shape_score(series, trend, planet, samples, use, cal, splits, order, protocol, block_index)
    if actual is None or not np.isfinite(actual[0]):
        return {**record, "status": record["status"] if actual is None else "unsupported_shape_fit"}
    if sensitivity and actual[0] <= 0:
        return {**record, "status": "not_resolved", "statistic": float(actual[0]), "p": None,
                "reason": "the required held-out gain is absent", "order": order}
    expected, shifts = [], []
    common, _, good = shape_fits(series, trend, planet, samples, use, cal, use, order, protocol)
    if not good[0]:
        return {"status": "unsupported_full_common_shape"}
    for k, fit in enumerate(common):
        right = use[k] | cal[k]
        expected.append(sf.predict(trend, planet, fit, np.ones_like(right))[0])
        shifts.append(geometry_shifts(series, protocol, cal[k], trend[fit.rate[0]], fit.params[0], order)[0])
    perturbed, _, _, _ = sample_draws(series, use, cal, full, protocol, length, 52, expected, shifts, repeats)
    ensemble, _ = shape_score(series, trend, planet, perturbed, use, cal, splits, order, protocol, block_index)
    valid = np.isfinite(ensemble)
    total = int(valid.sum())
    requested = len(ensemble)
    if total < .95*requested or counts["planet"] < 8 or counts["star"] < 4:
        return {**record, "status": "insufficient_null_replicates", "valid": total, "requested": requested}
    tail = int(np.count_nonzero(ensemble[valid] >= actual[0]))
    # Failed draws count conservatively in the upper tail.
    p = (1 + tail + requested - total) / (requested + 1)
    return {**record, "status": "different" if actual[0] > 0 and p < protocol["shape_alpha"] else "not_resolved",
            "order": order, "statistic": float(actual[0]), "p": p, "valid": total, "requested": requested,
            "block_counts": counts, "null_95": float(np.quantile(ensemble[valid], .95))}


def intervals(estimated, samples, phase_like=False, max_arc=180, maximum_missing=.05):
    if estimated is None or np.isfinite(samples).mean() <= 1-maximum_missing:
        return None
    delta = wrap((samples - estimated) * (360 if phase_like else 1))
    good = np.sort(delta[np.isfinite(delta)] % 360)
    length = max(1, int(np.ceil(.95 * len(good))))
    double = np.r_[good, good + 360]
    widths = double[length-1:length-1+len(good)] - good
    start = int(np.argmin(widths))
    if widths[start] > max_arc:
        return None
    end = double[start + length-1]
    inside = ((0 - good[start]) % 360) <= widths[start]
    scale = 360 if phase_like else 1
    return {"ends": [float(wrap(estimated*scale + edge)/scale) for edge in (good[start], end)],
            "width_degrees": float(widths[start]),
            "includes_zero": bool(((0-estimated*scale-good[start]) % 360) <= widths[start]),
            "includes_estimate": bool(inside)}


def max_t(points, draws, eligible):
    pairs = [(k, k+1) for k in range(len(points)-1) if eligible[k] and eligible[k+1]]
    if not pairs:
        return []
    observed = np.array([wrap(points[b] - points[a]) for a, b in pairs])
    joint = np.column_stack([wrap(draws[:, b] - draws[:, a] - center)
                             for (a, b), center in zip(pairs, observed, strict=True)])
    complete = np.isfinite(joint).all(axis=1)
    if np.mean(complete) <= .95:
        return [{"bands": [a, b], "delta_degrees": float(center), "status": "insufficient_joint_angles"}
                for (a, b), center in zip(pairs, observed, strict=True)]
    scales = np.maximum(np.std(joint[complete], axis=0, ddof=1), 1e-12)
    quantile = np.quantile(np.max(np.abs(joint[complete] / scales), axis=1), .95)
    return [{"bands": [a, b], "delta_degrees": float(center),
             "half_width_degrees": float(min(180, width)),
             "interval_95": [float(wrap(center-width)), float(wrap(center+width))] if width < 180 else None,
             "excludes_zero": bool(width < abs(center))}
            for (a, b), center, width in zip(pairs, observed, quantile*scales, strict=True)]
