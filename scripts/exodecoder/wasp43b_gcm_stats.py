"""Paired comparisons on one observed orbit, with time-block uncertainty."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

from . import wasp43b_gcm_data as data


LENGTHS = (.015, .03, .06)
PRIMARY_LENGTH = .03
REPEATS = 1999
SEED = 4383472
QUARTERS = ("night", "evening", "day", "morning")


def quarters(angle):
    return np.floor(((angle+45) % 360)/90).astype(int)


def time_blocks(time, usable, sector, span, cadence):
    """Use the observation clock before applying a reduction's bad-row mask."""
    changes = ((np.diff(time) > 3*cadence) | (usable[:-1] != usable[1:]) | (sector[:-1] != sector[1:]))
    segments = np.split(np.arange(len(time)), np.flatnonzero(changes)+1)
    assigned = np.full(len(time), -1, dtype=int)
    groups = []
    for members in segments:
        if not len(members) or not usable[members[0]]:
            continue
        index = np.floor((time[members]-time[members[0]])/span).astype(int)
        for rows in np.split(members, np.flatnonzero(np.diff(index))+1):
            assigned[rows] = len(groups)
            groups.append(int(sector[rows[0]]))
    return assigned, np.array(groups, dtype=int)


def block_sums(block_id, weights, residual, count):
    sums = np.bincount(block_id, weights=weights, minlength=count)
    squared = np.column_stack([np.bincount(block_id, weights=weights*model**2, minlength=count) for model in residual.T])
    signed = np.column_stack([np.bincount(block_id, weights=weights*model, minlength=count) for model in residual.T])
    return sums, squared, signed


def bootstrap_weights(multipliers, masses, sectors):
    """Preserve each quarter's full statistical weight in every draw."""
    normalized = multipliers.copy()
    for sector in np.unique(sectors):
        keep = sectors == sector
        total = masses[keep].sum()
        if total:
            normalized[:, keep] *= (total / (multipliers[:, keep] @ masses[keep]))[:, None]
    return normalized


@dataclass
class Ranking:
    metrics: dict
    losses: np.ndarray
    draws: np.ndarray | None
    pair_half: np.ndarray | None
    night_losses: np.ndarray | None
    night_half: np.ndarray | None


def pair_intervals(loss, repeated):
    left, right = np.triu_indices(len(loss), 1)
    expected = loss[left]-loss[right]
    fluctuations = repeated[:, left]-repeated[:, right]-expected
    width = np.std(fluctuations, axis=0, ddof=1)
    active = width > 1e-8
    fraction = np.zeros_like(fluctuations)
    fraction[:, active] = np.abs(fluctuations[:, active]/width[active])
    critical = float(np.quantile(fraction.max(axis=1), .95)) if len(left) else 0.
    matrix = np.zeros((len(loss), len(loss)))
    matrix[left, right] = matrix[right, left] = np.where(active, width*critical, 0.)
    return matrix, critical


def comparison(model_names, residual, weight, sector, block_id, block_sector, multipliers, epoch_count=None):
    blocks, squared, signed = block_sums(block_id, weight, residual, len(block_sector))
    loss = squared.sum(axis=0)/blocks.sum()
    night = block_sector == 0
    night_mass = blocks[night].sum()
    night_loss = squared[night].sum(axis=0)/night_mass if night_mass > 0 else None
    per_quarter = np.bincount(block_sector[blocks > 0], minlength=4)
    support = bool((per_quarter >= 2).all() and per_quarter.sum() >= 8)
    rmse = np.sqrt(np.mean(residual**2, axis=0))
    ranks = rankdata(loss, method="min")
    rows = {name: {"rank": int(ranks[i]), "rmse_ppm": float(rmse[i]), "wrmse_ppm": float(np.sqrt(loss[i])),
                   "weighted_mse_ppm2": float(loss[i]), "night_wrmse_ppm": float(np.sqrt(night_loss[i])) if night_mass else None}
            for i, name in enumerate(model_names)}
    first = np.min(loss)
    flags = {"epoch_count": int(epoch_count if epoch_count is not None else len(weight)), "evaluated_rows": len(weight),
             "rows_per_quarter": np.bincount(sector, minlength=4).tolist(), "blocks_per_quarter": per_quarter.tolist(),
             "best_by_score": [name for i, name in enumerate(model_names) if loss[i] == first],
             "closest_set": None, "interval_support": support, "metrics": rows}
    normalized = bootstrap_weights(multipliers, blocks, block_sector) if support else None
    if support:
        draws = (normalized @ squared)/blocks.sum()
        nocturnal = (normalized[:, night] @ squared[night])/night_mass
        half, quantile_band = pair_intervals(loss, draws)
        night_half, night_q = pair_intervals(night_loss, nocturnal)
        losers = ((loss[:, None]-loss[None, :])-half > 0).any(axis=1)
        flags["closest_set"] = [name for i, name in enumerate(model_names) if not losers[i]]
        flags["max_t_critical"] = quantile_band
        flags["night_max_t_critical"] = night_q
        sample_ranks = rankdata(draws, method="min", axis=1)
    else:
        draws = half = night_half = None
    for q, key in enumerate(QUARTERS):
        b = block_sector == q
        if not blocks[b].any():
            continue
        mean = signed[b].sum(axis=0)/blocks[b].sum()
        interval = np.quantile(normalized[:, b] @ signed[b]/blocks[b].sum(), [.025, .975], axis=0) if support else None
        for i, name in enumerate(model_names):
            rows[name][f"{key}_residual_ppm"] = float(mean[i])
            rows[name][f"{key}_residual_95_ppm"] = interval[:, i].tolist() if support else None
    if support:
        for i, name in enumerate(model_names):
            rows[name]["rank_95"] = np.quantile(sample_ranks[:, i], [.025, .975], method="inverted_cdf").tolist()
            rows[name]["best_rank_frequency"] = float(np.mean(sample_ranks[:, i] == 1))
    return Ranking(flags, loss, draws, half, night_loss, night_half)


def prepare_observation(obs, red, mask, prediction, offset=0.):
    y = obs.values[red, mask] + offset
    weight = obs.sigma[red, mask]**-2
    return y, weight, prediction[:, mask].T


def binned(time, angle, y, weight, prediction, run):
    clock = np.floor((time-time[0])*96).astype(int)
    sector = quarters(angle)
    cut = (np.diff(clock) != 0) | (np.diff(run) != 0) | (np.diff(sector) != 0)
    group = np.r_[0, np.cumsum(cut)]
    mass = np.bincount(group, weights=weight)
    value = np.bincount(group, weights=weight*y)/mass
    model = np.column_stack([np.bincount(group, weights=weight*v)/mass for v in prediction.T])
    return value, mass, model, sector[np.r_[True, cut]], run[np.r_[True, cut]]


def rank_observations(obs, names, prediction, red, mask, length=PRIMARY_LENGTH, repeats=REPEATS, mode="native", offset=0.,
                      geometry_mask=None):
    sector = quarters(obs.angle)
    support = obs.safe if geometry_mask is None else geometry_mask
    ids, groups = time_blocks(obs.time, support, sector, length*obs.period, obs.duration*obs.period)
    y, weight, rendered = prepare_observation(obs, red, mask, prediction, offset)
    if mode == "binned":
        y, weight, rendered, sampled_sector, sampled_ids = binned(obs.time[mask], obs.angle[mask], y, weight, rendered,
                                                                   ids[mask])
    else:
        sampled_sector, sampled_ids = sector[mask], ids[mask]
    generator = np.random.default_rng(np.random.SeedSequence([SEED, round(length*1000)]))
    multipliers = generator.exponential(size=(repeats, len(groups)))
    return comparison(names, y[:, None]-rendered, weight, sampled_sector, sampled_ids, groups, multipliers, mask.sum())


def eclipse_zero(obs):
    result = {}
    for i, name in enumerate(data.REDUCTIONS):
        records = []
        for eclipse in obs.complete_eclipses:
            keep = eclipse & obs.native[i]
            ids, sector = time_blocks(obs.time, eclipse, np.zeros(len(obs.time), dtype=int), .006*obs.period,
                                      obs.duration*obs.period)
            w, x = obs.sigma[i, keep]**-2, obs.values[i, keep]
            masses = np.bincount(ids[keep], weights=w, minlength=len(sector))
            numerator = np.bincount(ids[keep], weights=w*x, minlength=len(sector))
            if not len(w):
                records.append({"epochs": 0, "mean_ppm": None, "interval_95_ppm": None, "block_count": 0})
                continue
            rng = np.random.default_rng(SEED+771)
            draws = rng.exponential(size=(REPEATS, len(sector)))
            support = int(np.count_nonzero(masses))
            bounds = np.quantile((draws @ numerator)/(draws @ masses), [.025, .975]).tolist() if support >= 4 else None
            records.append({"epochs": int(keep.sum()), "mean_ppm": float(numerator.sum()/masses.sum()),
                            "interval_95_ppm": bounds, "block_count": support})
        significant = any(row["interval_95_ppm"] and not row["interval_95_ppm"][0] <= 0 <= row["interval_95_ppm"][1]
                          for row in records)
        eligible = [abs(row["mean_ppm"]) for row in records if row["mean_ppm"] is not None]
        result[name] = {"eclipses": records, "common_shift_sensitivity_ppm": max(eligible) if significant else 0.}
    return result


def physical_pairs():
    pairs = []

    def add(first, second, factor, status):
        pairs.append({"reference": f"gcm-{first:02}", "variant": f"gcm-{second:02}", "varied": factor,
                      "interpretation": status})

    for base in (1, 2):
        for index in range(1, 6):
            add(base, base+2*index, "silicate_cloud_configuration_at_fixed_metallicity", "matched_family_cloud_configuration")
    for variant in range(14, 19):
        add(13, variant, "prescribed_condensate_configuration", "matched_family_cloud_configuration")
    for first, second in ((14, 15), (15, 16), (16, 17)):
        add(first, second, "particle_reference_radius", "matched_parameter")
    add(18, 17, "added_MgSiO3_at_3_um", "matched_parameter")
    add(19, 20, "metallicity_in_clear_expeRT", "matched_parameter")
    for variant in range(22, 30):
        add(21, variant, "condensate_set_and_vertical_extent", "cloud_settings_bundle")
    for first, second in ((22, 23), (23, 24), (25, 26), (26, 27), (27, 28), (28, 29)):
        add(first, second, "maximum_vertical_extent", "matched_parameter")
    for first, second in ((25, 22), (26, 23), (28, 24)):
        add(first, second, "condensate_set_at_matched_vertical_extent", "matched_parameter")
    add(30, 31, "fixed_grey_nightside_cloud_configuration", "matched_family_cloud_configuration")
    return pairs


def paired_results(pairs, names, model_bank, evaluations):
    index = {name:i for i, name in enumerate(names)}
    by_id = {model["model"]:model for model in model_bank}
    output = []
    for pair in pairs:
        before, after = (pair[k] for k in ("reference", "variant"))
        left, right = by_id[before], by_id[after]
        row = {**pair, "family": left["family"], "metallicity_reference": left["metallicity_solar"],
               "metallicity_variant": right["metallicity_solar"], "shared_reference_is_not_independent": True,
               "night_flux_change_ppm": right["night_ppm"]-left["night_ppm"],
               "fixed_settings": {"family": left["family"], **({"metallicity_solar": left["metallicity_solar"]}
                                   if left["metallicity_solar"] == right["metallicity_solar"] else {})},
               "different_settings": {k: [left[k], right[k]] for k in ("metallicity_solar", "cloudy", "cloud_composition",
                                     "particle_radius_um", "vertical_extent_scale_heights") if left[k] != right[k]},
               "evaluation": {}}
        output.append(row)
        if before not in index or after not in index:
            row["status"] = "phase_incompatible_pair"
            continue
        row["status"] = "evaluated"
        i, j = index[before], index[after]
        for key, experiment in evaluations.items():
            values = {}
            for name, loss, half in (("orbit", experiment.losses, experiment.pair_half),
                                      ("night", experiment.night_losses, experiment.night_half)):
                if loss is None:
                    values[name] = {"delta_weighted_mse_ppm2": None, "simultaneous_95": None}
                    continue
                difference = float(loss[j]-loss[i])
                values[name] = {"delta_weighted_mse_ppm2": difference, "simultaneous_95":
                                (difference+half[i, j]*np.array([-1, 1])).tolist() if half is not None else None}
            row["evaluation"][key] = values
    return output


def adjacent_correlations(time, values, sigma, cadence, keep):
    left = keep[:-1] & keep[1:] & (np.diff(time) <= 1.5*cadence)
    residual = np.full(len(values), np.nan)
    residual[keep] = values[keep]/sigma[keep]
    if left.sum() < 3:
        return None
    a, b = residual[:-1][left], residual[1:][left]
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a)*np.std(b) > 0 else None
