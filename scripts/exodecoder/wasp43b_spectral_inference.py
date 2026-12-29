"""Reconstruct the channels and evaluate the registered sensitivities."""

from dataclasses import replace

import numpy as np

from . import wasp43b_spectral_data as data, wasp43b_spectral_fit as sf, wasp43b_spectral_stats as stats
from . import wasp43b_fit as broadband_fit, wasp43b_uncertainty as broadband_stats
from . import wasp43b_physics as physics
from .wasp43b import check_operator


def trends(series, protocol, omit_width=False):
    columns = {**series.covariates, "time": series.time}
    return {rate: np.nan_to_num(broadband_fit.nuisance(columns, protocol, rate)[:, :4 if omit_width else 5])
            for rate in protocol["ramp_rates_per_day"]}


def support_order(series, trend, planet, use, cal, splits, protocol):
    # This gate uses only metadata, noise weights and the geometry at unit stellar level.
    sample = sf.Sample(np.zeros((len(series.time), 1)), np.ones((1, 1)))
    stars = next(iter(trend.values())).shape[1]
    best = None
    for k in range(len(use)):
        if not cal[k].any() or any(np.count_nonzero(use[k] & held) < 5 for held, _ in splits):
            continue
        ranks = [[], []]
        for _, learning in splits:
            mask = (use[k] & learning) | cal[k]
            moments = list(sf.candidates(trend, planet, series.sigma[k], sample, mask))
            for order in (1, 2):
                modes = 1 + 2*order
                index = sf.feature_indexes(stars, modes)
                ranks[order-1].append(max(sf.rank_info(rate.train.subset(index), np.zeros((1, stars + modes)),
                                                        stars)[0][0] for rate in moments))
        allowed = [order for order in (1, 2) if min(ranks[order-1]) >= protocol["rank_ratio"]]
        if allowed:
            best = max(allowed) if best is None else min(best, max(allowed))
    return best or 0


def obtain(series, phase, orbits, planet, use, cal, model, splits, protocol, check=True):
    records, expected, shifts, predictions, coefficients = [], [], [], [], []
    stars = next(iter(model.values())).shape[1]
    incl = protocol["priors"]["inc"]["value"]
    transmission = broadband_stats.response(incl, 2)
    for k in range(len(use)):
        row = {"index": k, "band_um": data.EDGES[k:k+2].tolist(), "planet_integrations": int(use[k].sum()),
               "stellar_integrations": int(cal[k].sum()), "status": "unsupported",
               "stellar_by_orbit": {str(num): int(np.count_nonzero(cal[k] & (orbits == num)))
                                    for num in np.unique(orbits[cal[k]])}}
        records.append(row)
        if not (use[k].any() and cal[k].any()):
            row["reason"] = "missing usable flux or a full-eclipse reference"
            expected.append(np.zeros(len(phase)))
            shifts.append(np.zeros((len(phase), 3)))
            predictions.append(None)
            coefficients.append(np.full(5, np.nan))
            continue
        sample = sf.Sample.observed(series.flux[k])
        selected, fit, score, blocks, heldout = sf.profile(
            model, planet, series.sigma[k], sample, use[k], cal[k], splits, protocol)
        selected = int(selected[0])
        if selected < 0:
            row["reason"] = "insufficient guarded folds or a singular stellar/planet design"
            expected.append(np.zeros(len(phase)))
            shifts.append(np.zeros((len(phase), 3)))
            predictions.append(None)
            coefficients.append(np.full(5, np.nan))
            continue
        best = fit[selected]
        count = 2*selected + 1
        coeff = best.params[0, stars:]
        padded = np.pad(coeff, (0, 5-count))
        estimate = broadband_stats.observable(coeff, transmission[:count], protocol["secondary_center"])
        oof = np.full((len(phase), 3), np.nan)
        fold_diagnostics = []
        for j, (hold, fits) in enumerate(heldout):
            detail = {"fold": j, "held_rows": int(hold.sum()), "candidates": {}}
            for q, candidate in enumerate(fits):
                if np.isfinite(candidate.loss[0]):
                    oof[hold, q] = sf.predict(model, planet, candidate, hold)[0] + 1
                    detail["candidates"][str(q)] = {"wrmse_ppm": float(candidate.error[0]*1e6),
                                                     "ramp_rate": int(candidate.rate[0]),
                                                     "rank_ratio": float(candidate.ratio[0])}
            fold_diagnostics.append(detail)
        all_rows = np.ones_like(use[k])
        fit_system = sf.predict(model, planet, best, all_rows)[0]
        rate = int(best.rate[0])
        stellar = 1 + model[rate] @ best.params[0, :stars]
        diag = broadband_stats.residual_diagnostics(series.time[use[k]],
                                                    series.flux[k, use[k]] - 1 - fit_system[use[k]],
                                                    protocol["exposure_days"])
        row.update({"status": "absolute", "order": selected, "coefficients": coeff.tolist(), "estimates": estimate,
                    "oof_wrmse_ppm": [float(x*1e6) if np.isfinite(x) else None for x in score[:, 0]],
                    "folds": fold_diagnostics, "ramp_rate": rate, "rank_ratio": float(best.ratio[0]),
                    "singular_values": dict(zip(("thermal", "conditional"), best.diagnostics[0], strict=True)),
                    "min_map_ppm": float(physics.extrema(coeff)[1].min()*1e6),
                    "stellar_median": float(np.median(stellar[cal[k]])), "residuals": diag})
        if check:
            _, row["forward_check"] = check_operator(phase[use[k]], coeff, protocol, series.sigma[k, use[k]] / stellar[use[k]])
        expected.append(fit_system)
        shifts.append(stats.geometry_shifts(series, protocol, cal[k], model[rate], best.params[0], selected)[0])
        predictions.append((stellar, oof, fit_system + 1))
        coefficients.append(padded)
    return records, expected, shifts, predictions, np.asarray(coefficients)


def interval_values(draws, row, protocol, variables):
    incl = protocol["priors"]["inc"]["value"]
    response = broadband_stats.response(incl, 2)
    sig = protocol["priors"]["inc"]["sigma"]
    diff = (broadband_stats.response(incl+sig, 2) - broadband_stats.response(incl-sig, 2)) / 2
    period = protocol["priors"]["per"]
    phase_delta = -protocol["secondary_light_time_seconds"]/86400 * period["sigma"] / period["value"]**2
    estimates = row["estimates"]
    outcomes = np.full((len(draws), len(estimates)), np.nan)
    for index, (coeff, common) in enumerate(zip(draws, variables, strict=True)):
        if not np.isfinite(coeff).all():
            continue
        order = 2 if np.any(coeff[3:]) else 1 if np.any(coeff[1:3]) else 0
        end = 2*order + 1
        observed = broadband_stats.observable(coeff[:end], (response + diff*common[2])[:end],
                                               protocol["secondary_center"] + phase_delta*common[1])
        if order == 2:
            angles, values = physics.extrema(coeff)
            # A second local maximum within the numerical comparison tolerance makes the draw ambiguous.
            basis = broadband_fit.thermal.basis
            peaks = (values > basis(angles-.001, 2) @ coeff) & (values > basis(angles+.001, 2) @ coeff)
            possible = angles[peaks & (values >= values.max() - protocol["comparable_peak_delta_ppm"]*1e-6)]
            if len(np.unique(np.round(stats.wrap(np.rad2deg(possible)), 5))) > 1:
                observed["longitude_degrees"] = None
        outcomes[index] = [value if value is not None else np.nan for value in observed.values()]
    summary = {}
    for index, (key, nominal) in enumerate(estimates.items()):
        col = outcomes[:, index]
        if key in ("longitude_degrees", "disk_peak_phase", "disk_offset_degrees"):
            summary[key] = stats.intervals(nominal, col, key == "disk_peak_phase",
                                          protocol["peak_arc_max_deg"], protocol["peak_undefined_fraction"])
        else:
            summary[key] = np.quantile(col[np.isfinite(col)], [.025, .975]).tolist() if np.isfinite(col).mean() > .95 else None
    return summary, outcomes[:, list(estimates).index("longitude_degrees")]


def ensemble(series, planet, use, cal, full, model, splits, protocol, results, expected, shifts, length):
    samples, _, counts, variables = stats.sample_draws(series, use, cal, full, protocol, length, 21, expected, shifts)
    n = protocol["bootstrap_repeats"]
    coefficient = np.full((n, len(results), 5), np.nan)
    longitude = np.full((n, len(results)), np.nan)
    stats_rows = []
    stars = next(iter(model.values())).shape[1]
    for k, row in enumerate(results):
        if row["status"] != "absolute":
            stats_rows.append(None)
            continue
        # Refitting under the registered rules also repeats held-out order selection.
        selected, fits, _, _, _ = sf.profile(model, planet, series.sigma[k], samples[k],
                                           use[k], cal[k], splits, protocol)
        for order, fitted in enumerate(fits):
            chosen = selected == order
            count = 2*order + 1
            coefficient[chosen, k] = np.pad(fitted.params[chosen, stars:], ((0, 0), (0, 5-count)))
        report, angles = interval_values(coefficient[:, k], row, protocol, variables)
        longitude[:, k] = angles
        stats_rows.append({"interval_95": report, "order_counts": {str(order): int(np.count_nonzero(selected == order))
                                                                   for order in (-1, 0, 1, 2)},
                           "longitude_missing_fraction": float(np.mean(~np.isfinite(angles)))})
    points = [row.get("estimates", {}).get("longitude_degrees") for row in results]
    okay = [row is not None and row["interval_95"]["longitude_degrees"] is not None for row in stats_rows]
    return coefficient, {"bands": stats_rows, "block_counts": counts,
                         "adjacent": stats.max_t(points, longitude, okay)}, variables


def cut(series, eligible):
    return replace(series, flux=series.flux[eligible], sigma=series.sigma[eligible], flags=series.flags[eligible])


def apply_shape(series, model, planet, use, cal, full, splits, order, protocol, length, eligible,
                *, sensitivity=False):
    if not order or len(eligible) < 2:
        return {"status": "insufficient_joint_rank_or_channels", "order": order}
    return stats.global_test(cut(series, eligible), model, planet, use[eligible], cal[eligible], full,
                             splits, order, protocol, length, sensitivity=sensitivity)
