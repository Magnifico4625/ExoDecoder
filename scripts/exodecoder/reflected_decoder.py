"""Fit reflected curves and exhibit compatible maps along weak directions."""

import re
from functools import lru_cache

import numpy as np
from scipy.optimize import lsq_linear

from .reflected_physics import (
    EPOCHS, FIT_LIMIT, cap, cell_centers, decoder_operator, harmonic_phase, whiten,
)


GRID = (10, 24)
REGULARIZATION = 3.0
METHOD = {
    "grid": list(GRID), "decoder_quadrature_order": 4,
    "regularization": REGULARIZATION, "mean_penalty": 0.05,
    "fit_margin": 0.02, "distance_margin": 0.02,
    "contrast_latitude_deg": 36, "contrast_width_deg": 21,
    "contrast_longitude_step_deg": 30, "contrast_max_albedo": 0.34,
    "effective_resolution": "longitude phase; hemisphere unresolved if both signs fit",
}
UNITS = "dimensionless Lambertian reflected flux"
FIELDS = {"id", "channel", "turns", "sun", "observer", "units", "flux", "covariance"}


def packet_arrays(packet):
    if (not isinstance(packet, dict) or packet.keys() != FIELDS
            or not isinstance(packet["id"], str) or not re.fullmatch(r"[a-f0-9]{32}", packet["id"])
            or packet["units"] != UNITS or type(packet["channel"]) is not int or packet["channel"] != 0):
        raise ValueError("reflected input contains missing, forbidden or invalid fields")
    arrays = []
    for key, shape in (("turns", (EPOCHS,)), ("sun", (EPOCHS, 3)), ("observer", (EPOCHS, 3)),
                       ("flux", (EPOCHS,)), ("covariance", (EPOCHS, EPOCHS))):
        values = np.asarray(packet[key])
        if values.shape != shape or values.dtype.kind not in "fiu" or not np.isfinite(values).all():
            raise ValueError(f"invalid reflected input array: {key}")
        arrays.append(values.astype(float))
    turns, sun, observer, flux, covariance = arrays
    if turns[0] != 0 or np.any(np.diff(turns) <= 0):
        raise ValueError("reflected epochs must increase from zero")
    for vectors in (sun, observer):
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1, rtol=0, atol=1e-12):
            raise ValueError("reflected directions must be unit vectors")
    if not np.allclose(covariance, covariance.T, rtol=0, atol=1e-14):
        raise ValueError("reflected covariance is not symmetric")
    try:
        cholesky = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as error:
        raise ValueError("reflected covariance is not positive definite") from error
    return turns, sun, observer, flux, cholesky


@lru_cache(maxsize=4)
def smoothness(shape):
    cells = np.eye(np.prod(shape)).reshape(*shape, -1)
    # Longitude is periodic. Scale by angular cell separation and spherical metric.
    u = -1 + (2 * np.arange(shape[0]) + 1) / shape[0]
    lon_weights = np.sqrt(2 / (shape[0] * shape[1])) / (
        (2 * np.pi / shape[1]) * np.sqrt(1 - u**2)
    )
    lat_weights = np.sqrt(2 / (shape[0] * shape[1])) / np.diff(np.arcsin(u))
    longitude = (cells - np.roll(cells, 1, axis=1)) * lon_weights[:, None, None]
    latitude = np.diff(cells, axis=0) * lat_weights[:, None, None]
    return np.vstack((longitude.reshape(-1, cells.shape[-1]), latitude.reshape(-1, cells.shape[-1])))


def fit_baseline(shape, weighted, observation):
    """Use an equator-symmetric representative, then explore both signs."""
    cells = np.arange(np.prod(shape)).reshape(shape)
    halves = np.eye(cells.size // 2).reshape(shape[0] // 2, shape[1], -1)
    symmetry = np.concatenate((halves, halves[::-1])).reshape(cells.size, -1)
    penalty = REGULARIZATION * smoothness(shape) @ symmetry
    center = METHOD["mean_penalty"]
    design = np.vstack((weighted @ symmetry, penalty, center * np.eye(halves.shape[-1])))
    target = np.concatenate((observation, np.zeros(len(penalty)), np.full(halves.shape[-1], 0.30 * center)))
    fit = lsq_linear(design, target, bounds=(0, 1), lsq_solver="exact")
    if not fit.success:
        raise ValueError("bounded reflected-map fit failed")
    return (symmetry @ fit.x).reshape(shape)


def find_alternatives(base, weighted, observation):
    normal = cell_centers(base.shape)
    contrast_lat = METHOD["contrast_latitude_deg"]
    width = METHOD["contrast_width_deg"]
    limit = METHOD["fit_margin"]
    pairs = []
    for longitude in range(-180, 180, METHOD["contrast_longitude_step_deg"]):
        odd = cap(normal, contrast_lat, longitude, width) - cap(normal, -contrast_lat, longitude, width)
        amplitude = np.minimum(METHOD["contrast_max_albedo"] * abs(odd), np.minimum(base, 1 - base))
        delta = np.sign(odd) * amplitude
        north, south = base + delta, base - delta
        diff = weighted @ (2 * delta.ravel())
        distance = float(np.linalg.norm(diff))
        misfits = (np.linalg.norm(observation - weighted @ trial.ravel())**2 for trial in (north, south))
        if distance <= 1 - METHOD["distance_margin"] and max(misfits) <= FIT_LIMIT - limit:
            pairs.append({"longitude_deg": longitude, "distance": distance, "maps": [north, south]})
    return pairs


def decode_packet(packet, shape=GRID):
    turns, sun, observer, flux, cholesky = packet_arrays(packet)
    operator = decoder_operator(shape, sun, observer, METHOD["decoder_quadrature_order"])
    weighted = whiten(cholesky, operator)
    observation = whiten(cholesky, flux)
    base = fit_baseline(shape, weighted, observation)
    alternatives = find_alternatives(base, weighted, observation)
    pairs = [
        {"longitude_deg": pair["longitude_deg"], "distance": pair["distance"],
         "maps": [a.tolist() for a in pair["maps"]],
         "curves": [(operator @ a.ravel()).tolist() for a in pair["maps"]]}
        for pair in alternatives
    ]
    return {
        "id": packet["id"], "phase": harmonic_phase(turns, flux, cholesky),
        "grid": list(shape), "singular_values": np.linalg.svd(weighted, compute_uv=False).tolist(),
        "effective_resolution": METHOD["effective_resolution"],
        "base_curve": (operator @ base.ravel()).tolist(), "pairs": pairs,
    }


def interpret(decoded):
    return {
        "entries": [
            {"id": row["id"], "phase": row["phase"]["degrees"]
             if row["phase"]["interval_offsets_deg"] is not None else None,
             "hemisphere": "both_compatible" if row["pairs"] else "undetermined"}
            for row in decoded
        ],
        "scope": "Фаза относится к модуляции сигнала. Пространственная интерпретация ограничена допустимыми картами.",
    }
