"""Fold-local weighted multiplicative fits using exact small normal matrices."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import LinearConstraint, minimize

from . import thermal_validation as thermal, wasp43b_physics as physics


def expanded(trend, planet):
    return np.column_stack((trend, planet, (trend[:, :, None] * planet[:, None, :]).reshape(len(trend), -1)))


def feature_indexes(stars, modes, total=5):
    return np.r_[np.arange(stars), stars + np.arange(modes),
                 stars + total + (np.arange(stars)[:, None] * total + np.arange(modes)).ravel()]


@dataclass
class Sample:
    """Unperturbed flux minus one plus a low-rank perturbation matrix."""

    basis: np.ndarray
    draws: np.ndarray

    @classmethod
    def observed(cls, flux):
        return cls(np.nan_to_num(flux - 1)[:, None], np.ones((1, 1)))

    def data(self, rows):
        return self.draws @ self.basis[rows].T


@dataclass
class Normal:
    gram: np.ndarray
    rhs: np.ndarray
    energy: np.ndarray
    weights: float

    def subset(self, indexing):
        return Normal(self.gram[np.ix_(indexing, indexing)], self.rhs[:, indexing], self.energy, self.weights)


def normal(features, sigma, sample, rows, scale):
    weight = scale / sigma[rows]
    design = features[rows] * weight[:, None]
    y = sample.basis[rows] * weight[:, None]
    middle = sample.draws @ (y.T @ y)
    return Normal(design.T @ design, sample.draws @ (y.T @ design),
                  np.sum(middle * sample.draws, axis=1), float(np.sum(weight**2)))


def product(params, stars):
    theta, planet = params[:, :stars], params[:, stars:]
    return np.column_stack((params, (theta[:, :, None] * planet[:, None, :]).reshape(len(params), -1)))


def jacobian(params, stars):
    rays, nparams = params.shape
    modes = nparams - stars
    linear = np.broadcast_to(np.eye(nparams), (rays, nparams, nparams))
    dtheta = np.eye(stars)[None, :, None, :] * params[:, None, stars:, None]
    dplanet = np.eye(modes)[None, None, :, :] * params[:, :stars, None, None]
    outer = np.concatenate((dtheta, dplanet), axis=-1).reshape(rays, stars*modes, nparams)
    return np.concatenate((linear, outer), axis=1)


def solve(matrix, target):
    try:
        return np.linalg.solve(matrix, target[..., None])[..., 0]
    except np.linalg.LinAlgError:
        return (np.linalg.pinv(matrix, rcond=1e-12) @ target[..., None])[..., 0]


def residual_sum(moments, params, stars):
    estimate = product(params, stars)
    return np.maximum(moments.energy + np.sum(estimate * (multiply(moments.gram, estimate) - 2*moments.rhs), axis=1), 0)


def multiply(matrix, vec):
    return (matrix @ vec[..., None])[..., 0]


def optimize(moments, stars, modes):
    """Exact Gauss–Newton on S(t) · (1 + P(t)), centered on unit stellar flux."""
    n = stars + modes
    linear = moments.gram[..., :n, :n]
    params = solve(linear, moments.rhs[:, :n])
    for _ in range(8):
        derivatives = jacobian(params, stars)
        residual = moments.rhs - multiply(moments.gram, product(params, stars))
        transposed = np.swapaxes(derivatives, 1, 2)
        step = solve(transposed @ moments.gram @ derivatives,
                     (transposed @ residual[..., None])[..., 0])
        params += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return params


def minima(coeff):
    if coeff.shape[1] == 1:
        return coeff[:, 0]
    if coeff.shape[1] == 3:
        return coeff[:, 0] - np.hypot(coeff[:, 1], coeff[:, 2])
    # Most solutions have a strictly positive lower bound from the triangle inequality.
    bounds = coeff[:, 0] - np.hypot(coeff[:, 1], coeff[:, 2]) - np.hypot(coeff[:, 3], coeff[:, 4])
    for index in np.flatnonzero(bounds < 0):
        bounds[index] = physics.extrema(coeff[index])[1].min()
    return bounds


def enforce(moments, params, stars, minimum=None):
    modes = params.shape[1] - stars
    planet = params[:, stars:]
    violation = minima(planet) if minimum is None else np.minimum(planet[:, 1], planet[:, 0] + minimum*planet[:, 1])
    for draw in np.flatnonzero(violation < -1e-10):
        x = params[draw].copy()
        matrix = moments.gram if moments.gram.ndim == 2 else moments.gram[draw]
        rhs = moments.rhs[draw]
        # Express steps in the natural sub-percent photometric scale. The
        # objective below uses the reciprocal squared scale.
        scale = 1e3 * np.sqrt(np.maximum(np.diag(matrix)[:stars + modes], 1e-30))

        def loss(scaled):
            point = (scaled / scale)[None, :]
            model = product(point, stars)[0]
            residual = matrix @ model - rhs
            derivative = jacobian(point, stars)[0]
            # Scale the small photometric residual into a range suitable for SLSQP.
            return (model @ (residual - rhs) / 2 * 1e6,
                    (derivative.T @ residual) / scale * 1e6)

        if minimum is None:
            x[stars] -= violation[draw]
            angles = np.linspace(-np.pi, np.pi, 16, endpoint=False)
            constraints = thermal.basis(angles, (modes - 1)//2)
        else:
            constraints = np.array([[0, 1], [1, minimum[draw]]])
            x[stars + 1] = max(0, x[stars + 1])
            x[stars] = max(x[stars], -minimum[draw]*x[stars + 1])
        for _ in range(8):
            row = np.column_stack((np.zeros((len(constraints), stars)), constraints))
            result = minimize(loss, x * scale, jac=True, method="SLSQP",
                              constraints=[LinearConstraint(row / scale, 0, np.inf)],
                              options={"ftol": 1e-12, "maxiter": 60})
            x = result.x / scale
            if minimum is not None:
                # The two constraints are linear and can be verified directly.
                feasible = np.min(constraints @ x[stars:]) >= -1e-10
                break
            phase, values = physics.extrema(x[stars:])
            feasible = values.min() >= -1e-10
            if feasible:
                break
            constraints = np.vstack((constraints, thermal.basis(phase[values < 0], (modes - 1)//2)))
        params[draw] = x if feasible and np.isfinite(x).all() else np.nan
    return params


def rank_info(moments, params, stars):
    """Singular spectra before and after removing the fitted stellar Jacobian."""
    derivatives = jacobian(params, stars)
    information = np.swapaxes(derivatives, 1, 2) @ moments.gram @ derivatives
    optical = moments.gram[stars:params.shape[1], stars:params.shape[1]]
    cross = information[:, :stars, stars:]
    conditional = information[:, stars:, stars:] - np.swapaxes(cross, 1, 2) @ (
        np.linalg.pinv(information[:, :stars, :stars], rcond=1e-12) @ cross)

    def singular(gram):
        return np.sqrt(np.maximum(np.linalg.eigvalsh(gram), 0))[..., ::-1]

    values = singular(conditional)
    raw = singular(optical)
    ratio = np.minimum(raw[-1] / max(raw[0], 1e-30), values[:, -1] / np.maximum(values[:, 0], 1e-30))
    # A constant design with no eclipse cannot be recovered from stellar normalization.
    ratio = np.minimum(ratio, values[:, 0] / max(raw[0], 1e-30))
    return ratio, raw, values, conditional


@dataclass
class Candidate:
    rate: int
    trend: np.ndarray
    planet: np.ndarray
    train: Normal
    test: Normal | None
    rows: np.ndarray

    def predict(self, params, use):
        stars = self.trend.shape[1]
        sky = 1 + params[:, :stars] @ self.trend[use].T
        return sky * (1 + params[:, stars:] @ self.planet[use, :params.shape[1]-stars].T) - 1


def candidates(trend, planet, sigma, sample, train, test=None):
    scale = float(np.median(sigma[train]))
    for rate, covariates in trend.items():
        features = expanded(covariates, planet)
        fit = normal(features, sigma, sample, train, scale)
        validation = normal(features, sigma, sample, test, scale) if test is not None else None
        yield Candidate(rate, covariates, planet, fit, validation, train)


@dataclass
class Fit:
    rate: np.ndarray
    params: np.ndarray
    loss: np.ndarray
    error: np.ndarray
    ratio: np.ndarray
    uncertainty: np.ndarray
    diagnostics: list


def compare(all_candidates, order, threshold):
    modes = 1 + 2*order
    stars = all_candidates[0].trend.shape[1]
    indices = feature_indexes(stars, modes)
    selected = None
    for candidate in all_candidates:
        train = candidate.train.subset(indices)
        params = enforce(train, optimize(train, stars, modes), stars)
        # A failed constrained fit is marked in the same way as an unsupported rank.
        bad = ~np.isfinite(params).all(axis=1)
        safe = np.where(bad[:, None], 0, params)
        ratio, optical, conditional, precision = rank_info(train, safe, stars)
        # Exact positive stellar level is checked on the actual training domain.
        bounds = np.max(np.abs(candidate.trend[candidate.rows]), axis=0)
        possible = np.sum(np.abs(safe[:, :stars])*bounds, axis=1) >= 1
        if possible.any():
            good = np.min(1 + safe[possible, :stars] @ candidate.trend[candidate.rows].T, axis=1) > 0
            bad[possible] |= ~good
        loss = np.where(bad | (ratio < threshold), np.inf, residual_sum(train, safe, stars))
        if candidate.test is None:
            error = loss
        else:
            test = candidate.test.subset(indices)
            error = np.sqrt(residual_sum(test, safe, stars) / test.weights)
        diagnostic = [(optical.tolist(), vector.tolist()) for vector in conditional[:1]]
        current = Fit(np.full(len(params), candidate.rate), params, loss, error, ratio, precision, diagnostic)
        if selected is None:
            selected = current
        else:
            improve = current.loss < selected.loss
            for name in ("rate", "params", "loss", "error", "ratio", "uncertainty"):
                getattr(selected, name)[improve] = getattr(current, name)[improve]
            if improve[0]:
                selected.diagnostics = current.diagnostics
    return selected


def predict(trend, planet, chosen, rows):
    stars = next(iter(trend.values())).shape[1]
    expected = np.empty((len(chosen.rate), np.count_nonzero(rows)))
    for rate in np.unique(chosen.rate):
        select = chosen.rate == rate
        params = chosen.params[select]
        star = 1 + params[:, :stars] @ trend[rate][rows].T
        expected[select] = star * (1 + params[:, stars:] @ planet[rows, :params.shape[1]-stars].T) - 1
    return expected


def profile(trend, planet, sigma, sample, usable, cal, splits, protocol):
    count = len(sample.draws)
    scores = np.full((3, len(splits), count), np.inf)
    block_weight = np.zeros(len(splits))
    heldout = []
    for i, (test, train) in enumerate(splits):
        test = test & usable
        train = (train & usable) | cal
        block_weight[i] = np.sum(1 / sigma[test]**2)
        if test.sum() < protocol["minimum_fold_rows"] or not cal.any():
            heldout.append((test, []))
            continue
        choices = list(candidates(trend, planet, sigma, sample, train, test))
        results = [compare(choices, order, protocol["rank_ratio"]) for order in range(3)]
        for order, fitted in enumerate(results):
            scores[order, i] = np.where(np.isfinite(fitted.loss), fitted.error, np.inf)
        heldout.append((test, results))
    with np.errstate(invalid="ignore"):
        overall = np.sqrt(np.sum(scores**2 * block_weight[None, :, None], axis=1) / block_weight.sum())
    overall = np.where(np.isfinite(overall), overall, np.inf)
    full = list(candidates(trend, planet, sigma, sample, usable | cal))
    fits = [compare(full, order, protocol["rank_ratio"]) for order in range(3)]
    selected = np.where(np.isfinite(overall[0]) & np.isfinite(fits[0].loss), 0, -1)
    for order, wins in enumerate(protocol["required_block_wins"], start=1):
        better = ((selected == order-1) & np.isfinite(fits[order].loss) & np.isfinite(overall[order])
                  & (overall[order-1] > 0)
                  & (overall[order] <= overall[order-1]*(1-protocol["wrmse_improvement"]))
                  & (np.sum(scores[order] < scores[order-1], axis=0) >= wins))
        selected[better] = order
    return selected, fits, overall, scores, heldout
