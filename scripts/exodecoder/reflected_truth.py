"""Synthetic preparation and independent projection of maps for validation."""

import json

import numpy as np
from scipy.special import roots_legendre

from .artifacts import hexdigest, read_json
from .reflected_physics import (
    EPOCHS, PERIOD_S, cap, cell_edges, circular_delta, covariance, direction, geometry,
    harmonic_phase, whiten,
)


CADENCE = "68487535b52f8b52a78d4d04b07f0c046de1e00cdf25056cd84d2c79c5032537"
LIMITS = {
    "exact_max_abs": 1e-10, "physical_abs": 1e-6, "truth_quadrature_abs": 2e-6,
    "candidate_quadrature_abs": 1e-5, "phase_deg": 15, "map_rms": 0.04, "contrast": 0.05,
    "near_d": [0.05, 0.5], "candidate_d": 1, "positive_d": 5, "positive_deg": 35,
    "required": 7, "realizations": 8, "replay_absolute": 1e-10, "refined_phase_deg": 1,
}


def load_cadence(path):
    rows = read_json(path)["geometry"]
    times = sorted(row["t"] for row in rows if row["nm"] == 780 and row["day"] == 4)
    if len(times) != EPOCHS or not np.isfinite(times).all():
        raise ValueError("the EPIC cadence must have 13 finite epochs")
    offsets = [round(1000 * (t - times[0])) for t in times]
    stamp = hexdigest(json.dumps(offsets, separators=(",", ":")).encode())
    if stamp != CADENCE:
        raise ValueError("EPIC cadence fingerprint differs from the registered cadence")
    return offsets


def truth_nodes(n_u, n_lon, midpoint=False):
    if midpoint:
        u = 2 * (np.arange(n_u) + 0.5) / n_u - 1
        weights = np.full(n_u, 2 / n_u)
    else:
        u, weights = roots_legendre(n_u)
    longitude = 2 * np.pi * (np.arange(n_lon) + 0.5) / n_lon - np.pi
    normals = direction(np.arcsin(u[:, None]), longitude)
    return normals, np.repeat(weights, n_lon) * (2 / n_lon)


def integrate(normal, area_over_pi, sun, observer, maps):
    """Direct pointwise evaluation of the illuminated and visible intersection."""
    nx, ny, nz = normal.reshape(-1, 3).T
    factors = maps.reshape(len(maps), -1) * area_over_pi
    curves = []
    for (sx, sy, sz), (ox, oy, oz) in zip(sun, observer, strict=True):
        mu0 = np.clip(sx * nx + sy * ny + sz * nz, 0, None)
        mu = np.clip(ox * nx + oy * ny + oz * nz, 0, None)
        curves.append(np.sum(factors * (mu0 * mu), axis=1))
    return np.asarray(curves).T


def validator_operator(shape, sun, observer, subdivisions):
    """Cell integrals by composite midpoint, independent of the decoder's Gauss rule."""
    u, lon = cell_edges(shape)
    weights = (np.arange(subdivisions) + 0.5) / subdivisions
    u_mid = u[:-1, None] + np.diff(u)[:, None] * weights
    lon_mid = lon[:-1, None] + np.diff(lon)[:, None] * weights
    norm = direction(np.arcsin(u_mid[:, None, :, None]), lon_mid[None, :, None, :])
    x, y, z = np.moveaxis(norm, -1, 0)
    projections = []
    for s, o in zip(sun, observer, strict=True):
        first = np.maximum(0, s[0] * x + s[1] * y + s[2] * z)
        second = np.maximum(0, o[0] * x + o[1] * y + o[2] * z)
        projections.append(4 * np.mean(first * second, axis=(2, 3)) / np.prod(shape))
    return np.asarray(projections).reshape(len(sun), -1)


def surface_maps(normal, settings):
    common = settings["base"] + settings["common_amplitude"] * cap(
        normal, 0, settings["common_lon"], settings["common_width"],
    )
    shifted = settings["base"] + settings["common_amplitude"] * cap(
        normal, 0, settings["common_lon"] + settings["shift"], settings["common_width"],
    )
    latitude = settings["secondary_lat"]
    secondary = [settings["secondary_amplitude"] * cap(
        normal, sign * latitude, settings["secondary_lon"], settings["secondary_width"],
    ) for sign in (1, -1)]
    return np.array([common + secondary[0], common + secondary[1],
                     shifted + secondary[0], shifted + secondary[1]])


def settings_for(seed, open_example):
    rng = np.random.default_rng(seed)
    common_lon = -120 if open_example else rng.uniform(-180, 180)
    return {
        "common_lon": common_lon, "secondary_lon": common_lon + rng.uniform(158, 170),
        "secondary_lat": rng.uniform(32, 38), "origin": rng.uniform(-120, 120),
        "tilt": rng.uniform(1.3, 1.8), "separation": rng.uniform(7, 9),
        "base": rng.uniform(0.13, 0.18), "common_width": rng.uniform(26, 29),
        "common_amplitude": rng.uniform(0.54, 0.60), "secondary_width": rng.uniform(15, 17),
        "secondary_amplitude": rng.uniform(0.32, 0.37), "shift": rng.uniform(-49, -45),
        "region_radius": 18,
    }


def synthesize(turns, settings):
    exact = geometry(turns, 0, settings["origin"], settings["separation"])
    near = geometry(turns, settings["tilt"], settings["origin"], settings["separation"])
    covariance_matrix = covariance(turns)
    lower = np.linalg.cholesky(covariance_matrix)
    normal, area = truth_nodes(256, 1024)
    maps = surface_maps(normal, settings)
    checked_normal, checked_area = truth_nodes(512, 1536, midpoint=True)
    checked_maps = surface_maps(checked_normal, settings)
    if min(maps.min(), checked_maps.min()) < 0 or max(maps.max(), checked_maps.max()) > 1:
        raise ValueError("synthetic true maps exceed albedo bounds")
    curves_exact = integrate(normal, area, *exact, maps[:2])
    curves_near = integrate(normal, area, *near, maps)
    differences = [
        np.max(np.abs(integrate(checked_normal, checked_area, *exact, checked_maps[:2]) - curves_exact)),
        np.max(np.abs(integrate(checked_normal, checked_area, *near, checked_maps) - curves_near)),
    ]
    rms = float(np.sqrt(np.sum((maps[0] - maps[1]).ravel()**2 * area) / 4))
    exact_max = float(np.max(np.abs(curves_exact[0] - curves_exact[1])))
    near_d = float(np.linalg.norm(whiten(lower, curves_near[0] - curves_near[1])))
    positive = []
    for old, new in zip(curves_near[:2], curves_near[2:], strict=True):
        phase = circular_delta(harmonic_phase(turns, new, lower)["degrees"],
                               harmonic_phase(turns, old, lower)["degrees"])
        positive.append({"distance": float(np.linalg.norm(whiten(lower, new - old))), "phase_deg": phase})
    if (rms < LIMITS["map_rms"] or exact_max > LIMITS["exact_max_abs"]
            or not LIMITS["near_d"][0] <= near_d <= LIMITS["near_d"][1]
            or max(differences) > LIMITS["truth_quadrature_abs"]
            or any(row["distance"] < LIMITS["positive_d"]
                   or abs(row["phase_deg"]) < LIMITS["positive_deg"] for row in positive)):
        raise ValueError("preregistered reflected cases fail the noiseless preflight")
    exact_d = float(np.linalg.norm(whiten(lower, curves_exact[0] - curves_exact[1])))
    diagnostics = {"map_rms": rms, "exact_max_abs": exact_max, "exact_d": exact_d,
                   "near_d": near_d, "positive": positive,
                   "quadrature_max_abs": float(max(differences))}
    return exact, near, covariance_matrix, curves_exact, curves_near, diagnostics
