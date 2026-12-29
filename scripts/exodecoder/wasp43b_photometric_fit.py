"""Batched, fold-local photometric inference and selection-aware intervals."""

from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np

from . import wasp43b_robustness_fit as models
from . import wasp43b_spectral_data as data, wasp43b_spectral_fit as sf, wasp43b_spectral_stats as stats
from . import wasp43b_uncertainty as thermal
from .wasp43b_photometric_data import cadence_rows


# The fast ramp was unstable out of sample in the previous experiment. The
# registered bounded exponential and linear families are the new search bank.
RATES = (0, 2, 4, 8, 16)
BLOCK_PHASE = .03


@dataclass
class Frame:
    series: data.Series
    protocol: dict
    origin: float
    planet: np.ndarray
    use: np.ndarray
    cal: np.ndarray
    full: np.ndarray
    orbit: np.ndarray
    folds: list
    rows: np.ndarray
    blocks: np.ndarray
    block_count: int
    changes: np.ndarray
    response: np.ndarray
    transfer: np.ndarray

    @property
    def sigma(self):
        return self.series.sigma[0]


def build_frames(inputs, band, reduction):
    src = inputs.series[reduction]
    phase, orbit, planet, _, _, full = inputs.geometry
    use, cal = (a[band] for a in inputs.common)
    block, _ = data.blocks(src.time, inputs.protocol, use | cal, full, BLOCK_PHASE)
    changes, transfer, _ = thermal.geometry_terms(src.time, inputs.protocol, 2, cal)
    response = thermal.response(inputs.protocol["priors"]["inc"]["value"], 2)
    splits = data.folds(phase, inputs.protocol)
    frames = {}
    for cadence in ("full", "thin"):
        rows = cadence_rows(len(phase), cadence)
        series = replace(src, time=src.time[rows], flux=src.flux[band:band+1, rows],
                         sigma=src.sigma[band:band+1, rows], flags=src.flags[band:band+1, rows],
                         covariates={key: value[rows] for key, value in src.covariates.items()})
        frames[cadence] = Frame(series, inputs.protocol, inputs.origin, planet[rows], use[rows], cal[rows],
                               full[rows], orbit[rows], [(test[rows], train[rows]) for test, train in splits],
                               rows, block[rows], int(block.max())+1, changes[:, rows], response, transfer)
    return frames


def group_rows(frame, fold):
    if fold is None:
        return frame.use | frame.cal, None
    held, allowed = frame.folds[fold]
    return (allowed & frame.use) | frame.cal, held & frame.use


def restrict(candidate, use):
    def subset(normal):
        return replace(normal, rhs=normal.rhs[use], energy=normal.energy[use]) if normal is not None else None

    return replace(candidate, train=subset(candidate.train), test=subset(candidate.test))


def finite_test(candidate, fit, test):
    if test is None:
        return np.isfinite(fit.loss)
    stars = candidate.trend.shape[1]
    params = fit.params[:, :stars]
    limit = np.max(np.abs(candidate.trend[test]), axis=0)
    check = np.sum(np.abs(params)*limit, axis=1) >= 1
    valid = np.isfinite(fit.loss)
    if np.any(check & valid):
        indices = check & valid
        valid[indices] &= (1 + params[indices] @ candidate.trend[test].T).min(axis=1) > 0
    return valid


def bank(frame, sample, fold, truth_trend=False, truth_zero=False):
    train, test = group_rows(frame, fold)
    if not frame.cal.any() or (test is not None and not test.any()):
        raise ValueError("a fitting block lacks observed planet or stellar calibration rows")
    if truth_trend:
        trend = {0: np.ones((len(train), 1))[:, int(truth_zero):]}
    else:
        trend = models.nuisance(frame.series, frame.origin, train)
        trend = {rate: trend[rate] for rate in RATES}
        if truth_zero:
            pivot = np.flatnonzero(frame.use | frame.cal)[0]
            trend = {rate: values[:, 1:] - values[pivot, 1:] for rate, values in trend.items()}
    candidates = list(sf.candidates(trend, frame.planet, frame.sigma, sample, train, test))
    return candidates, train, test


def choose_rate(candidates, train, threshold, scale):
    """Use training-only first-harmonic deviance with a trend complexity penalty."""
    evaluated = [sf.compare([candidate], 1, threshold) for candidate in candidates]
    deviance = np.array([np.where(finite_test(candidate, fitted, None), fitted.loss/scale**2, np.inf)
                         + (2*np.log(train.sum()) if candidate.rate else 0)
                         for candidate, fitted in zip(candidates, evaluated, strict=True)])
    chosen = np.argmin(deviance, axis=0)
    supported = np.isfinite(deviance[chosen, np.arange(len(chosen))])
    return chosen, supported, evaluated


def order_at_rate(candidates, chosen, supported, test, order, threshold, first, subset=None, return_params=False):
    if subset is not None:
        supported = supported & subset
    score = np.full(len(chosen), np.inf)
    params = np.full((len(chosen), 5), np.nan) if return_params else None
    coefficients = np.full((len(chosen), 5), np.nan) if return_params else None
    rates = np.full(len(chosen), -1, dtype=int) if return_params else None
    for index, candidate in enumerate(candidates):
        rows = (chosen == index) & supported
        if not rows.any():
            continue
        focus = restrict(candidate, rows)
        if order == 1:
            full = first[index]
            fit = replace(full, params=full.params[rows], loss=full.loss[rows], error=full.error[rows])
        else:
            fit = sf.compare([focus], order, threshold)
        valid = finite_test(focus, fit, test)
        loc = np.flatnonzero(rows)[valid]
        score[loc] = fit.error[valid] if test is not None else fit.loss[valid]
        if return_params:
            stars = candidate.trend.shape[1]
            params[loc, :stars] = fit.params[valid, :stars]
            coefficients[loc] = 0.
            coefficients[loc, :2*order+1] = fit.params[valid, stars:]
            rates[loc] = candidate.rate
    return score, params, coefficients, rates


@dataclass
class Selection:
    order: np.ndarray
    rates: np.ndarray
    nuisance: np.ndarray
    coefficients: np.ndarray
    errors: np.ndarray


def good_order(errors, overall, order, protocol):
    return (np.isfinite(overall[order]) & (overall[order-1] > 0) & np.isfinite(overall[order-1])
            & (overall[order] <= overall[order-1]*(1-protocol["wrmse_improvement"]))
            & ((errors[order] < errors[order-1]).sum(axis=0) >= protocol["required_block_wins"][order-1]))


def fit_selection(frame, sample, forced_order=None, truth_trend=False, truth_zero=False):
    count = len(sample.draws)
    threshold = frame.protocol["rank_ratio"]
    errors = np.full((3, len(frame.folds), count), np.inf)
    weights = []
    folded = []
    for index in range(len(frame.folds)):
        candidates, train, test = bank(frame, sample, index, truth_trend, truth_zero)
        chosen, supported, first = choose_rate(candidates, train, threshold, np.median(frame.sigma[train]))
        weights.append(np.sum(frame.sigma[test]**-2))
        for order in (0, 1) if forced_order is None else (forced_order,):
            errors[order, index] = order_at_rate(candidates, chosen, supported, test, order, threshold, first)[0]
        folded.append((candidates, chosen, supported, test, first))
    weights = np.array(weights)
    overall = np.sqrt(np.einsum("ijk,j->ik", errors**2, weights) / weights.sum())
    candidates, train, _ = bank(frame, sample, None, truth_trend, truth_zero)
    chosen, supported, first = choose_rate(candidates, train, threshold, np.median(frame.sigma[train]))
    full = {}
    for order in (0, 1) if forced_order is None else (forced_order,):
        full[order] = order_at_rate(candidates, chosen, supported, None, order, threshold, first, return_params=True)
    if forced_order is None:
        selected = np.where(np.isfinite(overall[0]) & np.isfinite(full[0][0]), 0, -1)
        selected[(selected == 0) & good_order(errors, overall, 1, frame.protocol) & np.isfinite(full[1][0])] = 1
        second = selected == 1
        if second.any():
            for index, (choices, item, valid, test, fits) in enumerate(folded):
                errors[2, index] = order_at_rate(choices, item, valid, test, 2, threshold, fits, second)[0]
            overall[2] = np.sqrt(np.einsum("ij,i->j", errors[2]**2, weights) / weights.sum())
            full[2] = order_at_rate(candidates, chosen, supported, None, 2, threshold, first, second, True)
            selected[second & good_order(errors, overall, 2, frame.protocol) & np.isfinite(full[2][0])] = 2
    else:
        selected = np.where(np.isfinite(overall[forced_order]) & np.isfinite(full[forced_order][0]), forced_order, -1)
    nuisance = np.full((count, 5), np.nan)
    coeff = np.full((count, 5), np.nan)
    rates = np.full(count, -1, dtype=int)
    for order, (_, beta, values, rate) in full.items():
        keep = selected == order
        nuisance[keep], coeff[keep], rates[keep] = beta[keep], values[keep], rate[keep]
    return Selection(selected, rates, nuisance, coeff, overall)


def levels(coeff, response):
    received = coeff * response
    base = received[:, 0] + received[:, 3]
    return 1e6 * np.column_stack((base + received[:, 1], base - received[:, 1]))


def nominal_fit(frame, flux):
    return fit_selection(frame, sf.Sample.observed(flux))


def selected_sky(frame, selection, rows):
    train, _ = group_rows(frame, None)
    design = models.nuisance(frame.series, frame.origin, train)[selection.rates[0]]
    return 1 + design[rows] @ selection.nuisance[0, :design.shape[1]]


def block_sample(frame, flux, point, seed, count):
    """Draw independent streams so extending the budget preserves both prefixes."""
    weight_rows = frame.use | frame.cal
    star = selected_sky(frame, point, slice(None))
    planet = frame.planet @ point.coefficients[0]
    expected = star * (1 + planet)
    geometry = (frame.changes @ point.coefficients[0]).T * star[:, None]
    residual = np.zeros(len(star))
    residual[weight_rows] = (flux[weight_rows] - expected[weight_rows])/frame.sigma[weight_rows]
    for rows in (frame.use, frame.cal):
        residual[rows] -= residual[rows].mean()
    blocks = frame.blocks
    nblocks = frame.block_count
    signs = np.random.default_rng(np.random.SeedSequence([seed, 30, 0])).integers(0, 2, (count, nblocks))
    geometry_draws = np.random.default_rng(np.random.SeedSequence([seed, 30, 1])).standard_normal((count, 3))
    basis = np.zeros((len(star), 1+nblocks+3))
    basis[:, 0] = expected - 1
    basis[weight_rows, 1 + blocks[weight_rows]] = (residual*frame.sigma)[weight_rows]
    basis[:, -3:] = geometry
    return sf.Sample(basis, np.column_stack((np.ones(count), 2*signs-1, geometry_draws))), geometry_draws


def fixed_draws(frame, sample, point, response):
    train, _ = group_rows(frame, None)
    rate = point.rates[0]
    order = point.order[0]
    trend = models.nuisance(frame.series, frame.origin, train)[rate]
    fit = sf.compare(list(sf.candidates({rate: trend}, frame.planet, frame.sigma, sample, train)),
                     order, frame.protocol["rank_ratio"])
    coeff = np.zeros((len(sample.draws), 5))
    coeff[:, :2*order+1] = fit.params[:, trend.shape[1]:]
    coeff[~np.isfinite(fit.loss)] = np.nan
    return levels(coeff, response)


def bounds(values, count):
    valid = np.isfinite(values[:count]).all(axis=1)
    return (np.quantile(values[:count][valid], [.025, .975], axis=0).T.tolist() if valid.mean() >= .95 else None,
            int(valid.sum()))


def intervals(frame, flux, seed, budgets):
    started = perf_counter()
    point = nominal_fit(frame, flux)
    if point.order[0] < 0:
        return {"order": None, "rate": None, "levels": None, "intervals": {}, "choices": {}}, {}, None
    sample, geometry = block_sample(frame, flux, point, seed, max(budgets))
    response = frame.response + geometry[:, 2, None]*frame.transfer
    fixed_start = perf_counter()
    fixed = fixed_draws(frame, sample, point, response)
    chosen_start = perf_counter()
    chosen = fit_selection(frame, sample)
    adaptive = levels(chosen.coefficients, response)
    elapsed = {"setup": fixed_start-started, "conditional": chosen_start-fixed_start,
               "adaptive": perf_counter()-chosen_start}
    point_levels = levels(point.coefficients, frame.response)[0]
    amplitude = thermal.observable(point.coefficients[0], frame.response, frame.protocol["secondary_center"])[
        "disk_amplitude_ppm"]
    record = {"order": int(point.order[0]), "rate": int(point.rates[0]), "levels": point_levels.tolist(),
              "amplitude_ppm": amplitude, "intervals": {method: {str(count): dict(zip(("limits", "valid"), bounds(draws, count)))
                            for count in budgets} for method, draws in (("conditional", fixed), ("adaptive", adaptive))},
              "choices": {str(order): {str(rate): int(np.count_nonzero((chosen.order == order) & (chosen.rates == rate)))
                                      for rate in RATES} for order in range(3)},
              "selection_failures": int(np.count_nonzero(chosen.order < 0))}
    return record, elapsed, (point, fixed, adaptive, chosen)


def predicted_sky(frame, selection, rows):
    train, _ = group_rows(frame, None)
    design = models.nuisance(frame.series, frame.origin, train)
    predictions = np.full((len(selection.order), np.count_nonzero(rows)), np.nan)
    for rate in np.unique(selection.rates[selection.order >= 0]):
        eligible = (selection.rates == rate) & (selection.order >= 0)
        columns = design[rate][rows]
        predictions[eligible] = 1 + selection.nuisance[eligible, :columns.shape[1]] @ columns.T
    return predictions


def eclipse_controls(frame, flux, seed, count, method):
    records = []
    for eclipse in np.unique(frame.orbit[frame.cal]):
        held = frame.cal & (frame.orbit == eclipse)
        training = replace(frame, cal=frame.cal & ~held)
        if not training.cal.any():
            records.append({"orbit": int(eclipse), "rows": int(held.sum()), "limits": None, "failure": "one_eclipse"})
            continue
        point = nominal_fit(training, flux)
        if point.order[0] < 0:
            records.append({"orbit": int(eclipse), "rows": int(held.sum()), "limits": None, "failure": "rank_or_fit"})
            continue
        sample, _ = block_sample(training, flux, point, seed, count)
        prediction = predicted_sky(training, point, held)[0]
        weights = frame.sigma[held]**-2
        weights /= weights.sum()
        residual = flux[held] - prediction
        offset = residual @ weights
        if method == "adaptive":
            forecast = predicted_sky(training, fit_selection(training, sample), held)
        else:
            train, _ = group_rows(training, None)
            rate, order = point.rates[0], point.order[0]
            trend = models.nuisance(frame.series, frame.origin, train)[rate]
            values = sf.compare(list(sf.candidates({rate: trend}, frame.planet, frame.sigma, sample, train)),
                                order, frame.protocol["rank_ratio"])
            forecast = 1 + values.params[:, :trend.shape[1]] @ trend[held].T
            forecast[~np.isfinite(values.loss)] = np.nan
        perturbation = sample.draws[:, 1+frame.blocks[held]] * (residual-offset)
        draws = (flux[held] + perturbation - forecast) @ weights
        valid = np.isfinite(draws)
        records.append({"orbit": int(eclipse), "rows": int(held.sum()), "offset_ppm": float(1e6*offset),
                        "limits": (1e6*np.quantile(draws[valid], [.025, .975])).tolist() if valid.mean() >= .95 else None,
                        "valid_replicates": int(valid.sum())})
    return records
