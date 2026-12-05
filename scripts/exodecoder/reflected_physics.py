"""Numerics shared by the reflected-light experiment and decoder."""

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import roots_legendre
from scipy.stats import chi2


EPOCHS = 13
PERIOD_S = 86400
FIT_LIMIT = float(chi2.ppf(0.95, EPOCHS))


def direction(latitude, longitude):
    latitude, longitude = np.broadcast_arrays(latitude, longitude)
    return np.stack((np.cos(latitude) * np.cos(longitude),
                     np.cos(latitude) * np.sin(longitude), np.sin(latitude)), axis=-1)


def geometry(turns, observer_latitude, origin, separation):
    longitude = np.deg2rad(origin) - 2 * np.pi * turns
    return (direction(0, longitude + np.deg2rad(separation)),
            direction(np.deg2rad(observer_latitude), longitude))


def cell_edges(shape):
    return np.linspace(-1, 1, shape[0] + 1), np.linspace(-np.pi, np.pi, shape[1] + 1)


def cell_centers(shape):
    u, lon = cell_edges(shape)
    return direction(np.arcsin((u[:-1] + u[1:])[:, None] / 2),
                     (lon[:-1] + lon[1:])[None, :] / 2)


def decoder_operator(shape, sun, observer, order=4):
    """Integrate each equal-area cell using local Gauss–Legendre nodes."""
    nodes, weights = roots_legendre(order)
    u, lon = cell_edges(shape)
    u_nodes = u[:-1, None] + np.diff(u)[:, None] * (nodes + 1) / 2
    lon_nodes = lon[:-1, None] + np.diff(lon)[:, None] * (nodes + 1) / 2
    normal = direction(np.arcsin(u_nodes[:, None, :, None]), lon_nodes[None, :, None, :])
    normal = normal.reshape(-1, 3)
    visible = np.maximum(observer @ normal.T, 0)
    lit = np.maximum(sun @ normal.T, 0)
    kernel = (visible * lit).reshape(-1, *shape, order, order)
    return (np.einsum("tijab,a,b->tij", kernel, weights, weights)
            / np.prod(shape)).reshape(len(sun), -1)


def covariance(turns):
    lag_hours = np.abs(turns[:, None] - turns) * (PERIOD_S / 3600)
    return 0.010**2 * np.exp(-lag_hours / 4) + 0.003**2 * np.eye(len(turns))


def whiten(cholesky, values):
    return solve_triangular(cholesky, values, lower=True)


def circular_delta(new, old):
    return (new - old + 180) % 360 - 180


def harmonic_phase(turns, flux, cholesky):
    angle = 2 * np.pi * turns
    design = whiten(cholesky, np.column_stack((np.ones(len(turns)), np.cos(angle), np.sin(angle))))
    q, r = np.linalg.qr(design, mode="reduced")
    coeff = solve_triangular(r, q.T @ whiten(cholesky, flux))[1:]
    transform = solve_triangular(r, np.eye(3))[1:]
    ellipse = np.linalg.cholesky(transform @ transform.T)
    center = whiten(ellipse, coeff)
    length = np.linalg.norm(center)
    radius = np.sqrt(chi2.ppf(0.975, 2))
    phase = float(np.degrees(np.arctan2(coeff[1], coeff[0])) % 360)
    if length <= radius:
        return {"degrees": phase, "interval_offsets_deg": None}
    perpendicular = np.array([-center[1], center[0]]) / length
    fraction = 1 - (radius / length)**2
    tangent = (center[:, None] * fraction
               + perpendicular[:, None] * np.sqrt(fraction) * radius * np.array([-1, 1]))
    endpoints = ellipse @ tangent
    offsets = circular_delta(np.degrees(np.arctan2(endpoints[1], endpoints[0])), phase)
    return {"degrees": phase, "interval_offsets_deg": sorted(offsets.tolist())}


def cap(normal, latitude, longitude, width):
    center = direction(np.deg2rad(latitude), np.deg2rad(longitude))
    return np.exp((normal @ center - 1) / np.deg2rad(width)**2)
