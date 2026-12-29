"""Fold-local trend comparisons and extrapolation diagnostics."""

import numpy as np

from . import wasp43b_physics as physics, wasp43b_spectral_fit as sf
from . import wasp43b_uncertainty as old


VARIANTS = ("baseline", "shared_rate", "bounded_rate", "linear")
RATES = (2, 4, 8, 16, 32, 64)
EARLY = (800, 1114)


def nuisance(series, origin, rows):
    elapsed = series.time - origin
    predictors = [elapsed, 100*series.covariates["centroid_y"], 100*series.covariates["psf_width_y"]]
    common = np.column_stack((np.ones(len(elapsed)), *(
        np.nan_to_num(col - np.median(col[rows])) for col in predictors)))
    output = {0: common}
    for rate in RATES:
        # Early masked integrations never enter the fit.
        output[rate] = np.column_stack((common, np.exp(np.clip(-rate*elapsed, -750, 100))))
    return output


def fixed(choices, order, threshold):
    return {entry.rate: sf.compare([entry], order, threshold) for entry in choices}


def best(options):
    return min(options.items(), key=lambda item: (item[1].loss[0], item[0]))


def inner_rate(series, origin, planet, sigma, sample, planet_train, star, protocol):
    time = series.time
    counts = {rate: [] for rate in RATES}
    guard = protocol["fold_guard"] * protocol["priors"]["per"]["value"]
    for group in np.array_split(np.flatnonzero(planet_train), 3):
        test = np.isin(np.arange(len(time)), group)
        if test.sum() < 5:
            return None
        train = (planet_train & ((time < time[group[0]]-guard) | (time > time[group[-1]]+guard))) | star
        if np.count_nonzero(train & ~star) < 5:
            return None
        models = nuisance(series, origin, train)
        bank = list(sf.candidates({rate: models[rate] for rate in RATES}, planet, sigma, sample, train, test))
        for order in (0, 1):
            estimates = fixed(bank, order, protocol["rank_ratio"])
            for rate, guess in estimates.items():
                score = guess.error[0]**2 * np.sum(1/sigma[test]**2) / test.sum()
                counts[rate].append(score if np.isfinite(guess.loss[0]) else np.inf)
    score, rate = min((np.mean(values), rate) for rate, values in counts.items())
    return rate if np.isfinite(score) else None


def wrmse(residual, sigma):
    if not len(residual) or not np.isfinite(residual).all():
        return None
    return 1e6*physics.wrmse(residual, sigma)


def summary_for(series, matrix, planet, guess, order, train, test, early, y, sigma, detail):
    design = planet[:, :2*order+1]
    stars = matrix.shape[1]
    params = guess.params[0]
    sky = 1 + matrix @ params[:stars]
    curve = design @ params[stars:]
    if np.min(sky[train | test]) <= 0 or not np.isfinite(sky[train | test]).all():
        return {"status": "invalid_stellar_extrapolation"}
    forecast = sky * (1 + curve)
    record = {"status": "ok", "train_ppm": wrmse((y-forecast)[train], sigma[train]),
              "test_ppm": wrmse((y-forecast)[test], sigma[test]),
              "early_sse": float(np.sum(((y-forecast)[test & early]/sigma[test & early])**2)),
              "test_sse": float(np.sum(((y-forecast)[test]/sigma[test])**2)),
              "rank_ratio": float(guess.ratio[0]), "stellar_rows": int(np.count_nonzero(train & (planet[:, 0] == 0)))}
    planet_train = train & (planet[:, 0] != 0)
    if detail and planet_train.any() and (test & early).any():
        onset = test & early
        jac = np.column_stack((matrix*(1+curve[:, None]), design*sky[:, None]))
        weighted = jac[train] / sigma[train, None]
        sv = np.linalg.svd(weighted, compute_uv=False)
        covariance = np.linalg.pinv(weighted.T @ weighted, rcond=1e-12)
        correlation = covariance / np.sqrt(np.maximum(np.outer(covariance.diagonal(), covariance.diagonal()), 1e-40))
        w = jac[onset] / sigma[onset, None]
        leverage = np.einsum("ni,ij,nj->n", w, covariance, w)
        stellar = (y[train]-forecast[train])/sigma[train]
        residual_scale = np.sqrt(np.mean(stellar**2))
        sky_jac = matrix[onset]
        sky_se = residual_scale*np.sqrt(np.maximum(0, np.einsum("ni,ij,nj->n", sky_jac,
                                             covariance[:stars, :stars], sky_jac)))
        gradient = np.gradient(sky[onset], series.time[onset]) if onset.sum() > 1 else np.zeros(1)
        cal = train & (planet[:, 0] == 0)
        record["extrapolation"] = {
            "first_training_planet_bmjd_tdb": float(np.min(series.time[planet_train])),
            "maximum_backward_days": float(max(0, np.min(series.time[planet_train])-np.min(series.time[onset]))),
            "stellar_anchors_bmjd_tdb": [float(x) for x in (series.time[cal].min(), series.time[cal].max())],
            "stellar_level_at_early_edges": sky[onset][[0, -1]].tolist(),
            "stellar_slope_at_early_edges_per_day": gradient[[0, -1]].tolist(),
            "stellar_linearized_se_max_ppm": float(sky_se.max()*1e6),
            "leverage_p95": float(np.quantile(leverage, .95)),
            "residual_rms_sigma": float(np.sqrt(np.mean(((y-forecast)[onset]/sigma[onset])**2))),
            "weighted_singular_values": sv.tolist(),
            "conditional_singular_values": guess.diagnostics[0][1],
            "max_star_planet_correlation": float(np.max(np.abs(correlation[:stars, stars:]))),
            "profile_minimum_ppm": float(1e6*physics.extrema(params[stars:])[1].min()),
            "covariates": {key: {"train": [float(col[train].min()), float(col[train].max())],
                                  "early": [float(col[onset].min()), float(col[onset].max())]}
                           for key, col in series.covariates.items()},
        }
    return record


def select_order(errors, protocol):
    if not np.isfinite(errors[0]).all():
        return None
    order = 0
    for q, wins in enumerate(protocol["required_block_wins"], 1):
        if (not np.isfinite(errors[q]).all() or errors[q, -1] > (1-protocol["wrmse_improvement"])*errors[q-1, -1]
                or not errors[q-1, -1] or np.sum(errors[q, :-1] < errors[q-1, :-1]) < wins):
            break
        order = q
    return order


def analyze(series, channel, planet, use, cal, splits, protocol, origin, early, *,
            variants=VARIANTS, strict=False, detail=False):
    flux, sigma = series.flux[channel], series.sigma[channel]
    sample = sf.Sample.observed(flux)
    raw = {name: np.full((3, len(series.time), 2), np.nan) for name in variants}
    details = []
    full_models = {}
    rows_by_fold = [(*entry, False) for entry in splits] + [(np.zeros_like(use), np.ones_like(use), True)]
    for test, train, full in rows_by_fold:
        test = test & use
        star = cal & train if strict else cal
        if not star.any():
            details.append({"status": "no_training_eclipse", "held_rows": int(test.sum())})
            continue
        planet_train = use & train
        train = planet_train | star
        matrices = nuisance(series, origin, train)
        threshold = protocol["rank_ratio"]
        allowed = (*RATES, 0) if "linear" in variants else RATES
        choices = list(sf.candidates({rate: matrices[rate] for rate in allowed}, planet, sigma, sample, train,
                                     test if test.any() else None))
        fitted = [fixed(choices, q, threshold) for q in range(3)]
        shared = (inner_rate(series, origin, planet, sigma, sample, planet_train, star, protocol)
                  if "shared_rate" in variants else None)
        saved = {"stellar_rows": int(star.sum()), "planet_rows": int(planet_train.sum()),
                 "held_rows": int(test.sum()), "variants": {}}
        make_fixed = detail and not full and (test & early).any()
        if make_fixed:
            saved["fixed_rates"] = [
                {str(rate): summary_for(series, matrices[rate], planet, guess, q, train, test, early, flux, sigma, True)
                 if np.isfinite(guess.loss[0]) else {"status": "rank_or_optimization_failure"}
                 for rate, guess in fits.items()} for q, fits in enumerate(fitted)]
        for name in variants:
            selected = []
            saved["variants"][name] = selected
            for q, fits in enumerate(fitted):
                limits = {"baseline": RATES, "bounded_rate": RATES[:4], "linear": (0,),
                          "shared_rate": (shared,) if shared is not None else ()}[name]
                if not limits:
                    selected.append({"status": "nested_selection_unavailable"})
                    continue
                rate, guess = best({r: fits[r] for r in limits})
                if not np.isfinite(guess.loss[0]):
                    selected.append({"status": "rank_or_optimization_failure", "rate": rate})
                    continue
                matrix = matrices[rate]
                result = summary_for(series, matrix, planet, guess, q, train, test, early, flux, sigma, make_fixed)
                selected.append({"rate": rate, **result})
                if result["status"] != "ok":
                    continue
                if full:
                    full_models[name, q] = (rate, matrix, guess, train)
                else:
                    n = matrix.shape[1]
                    raw[name][q, test, 0] = 1 + matrix[test] @ guess.params[0, :n]
                    raw[name][q, test, 1] = planet[test, :2*q+1] @ guess.params[0, n:]
        details.append(saved)
    results = {}
    incl = protocol["priors"]["inc"]["value"]
    transmission = old.response(incl, 2)
    for name in variants:
        predictions = raw[name][..., 0]*(1 + raw[name][..., 1])
        errors = np.full((3, len(splits)+1), np.nan)
        for q in range(3):
            for index, (held, _) in enumerate(splits):
                test = held & use
                value = wrmse((flux-predictions[q])[test], sigma[test])
                if value is not None:
                    errors[q, index] = value
            total = wrmse((flux-predictions[q])[use], sigma[use])
            if total is not None:
                errors[q, -1] = total
        order = select_order(errors, protocol)
        result = {"order": order, "wrmse_ppm": [[float(x) if np.isfinite(x) else None for x in row] for row in errors]}
        if order is not None and (name, order) in full_models:
            rate, matrix, guess, train = full_models[name, order]
            coeff = guess.params[0, matrix.shape[1]:]
            result.update({"rate": rate, "status": "absolute", "estimates": old.observable(
                coeff, transmission[:len(coeff)], protocol["secondary_center"]), "coefficients": coeff.tolist()})
        else:
            result["status"] = "unsupported"
        results[name] = result
    return results, raw, details, full_models


def decompose(before, after):
    star, planet = before.T
    other_star, other_planet = after.T
    return ((other_star-star)*(1+(planet+other_planet)/2),
            (other_planet-planet)*(star+other_star)/2)


def flux_draws(series, channel, planet, use, cal, full, record, model, protocol, transmission, count, seed):
    """Conditional intervals at the registered fit order and full-fit rate."""
    from dataclasses import replace

    from . import wasp43b_spectral_stats as stats

    order = record["order"]
    modes = 2*order+1
    rate, matrix, guess, train = model
    stars = matrix.shape[1]
    theta, coeff = guess.params[0, :stars], guess.params[0, stars:]
    sky = 1 + matrix @ theta
    expected = sky*(1 + planet[:, :modes] @ coeff) - 1
    subset = replace(series, flux=series.flux[channel:channel+1], sigma=series.sigma[channel:channel+1])
    shifts, response_delta, _ = stats.geometry_shifts(series, protocol, cal, matrix, guess.params[0], order)
    sample, _, _, geometry = stats.sample_draws(subset, use[None], cal[None], full,
                                               protocol, .03, seed, [expected], [shifts], count)
    candidate = list(sf.candidates({rate: matrix}, planet, series.sigma[channel], sample[0], train))
    draws = sf.compare(candidate, order, protocol["rank_ratio"])
    samples = draws.params[:, stars:] * (transmission[:modes] + geometry[:, 2, None]*response_delta)
    values = np.column_stack((samples[:, 0] + (samples[:, 1] if modes > 1 else 0)
                              + (samples[:, 3] if modes > 3 else 0),
                              samples[:, 0] - (samples[:, 1] if modes > 1 else 0)
                              + (samples[:, 3] if modes > 3 else 0))) * 1e6
    values[~np.isfinite(draws.loss)] = np.nan
    return values
