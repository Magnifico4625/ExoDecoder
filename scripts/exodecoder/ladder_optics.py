"""Equatorial Lambertian kernels in sky and surface coordinates."""

from functools import lru_cache

import numpy as np
from scipy.special import roots_legendre


SHAPE = (10, 24)
HALF_FIELD = 1.125
MASTER = 128
LEVELS = (1, 2, 4)
EXPOSURE = 30000
SEPARATION = 8.0
DECODER_ORDER = 96
REFERENCE_ORDER = 192
PHYSICAL_TOL = 1e-4


@lru_cache(maxsize=12)
def latitude_strips(pixels, order):
    nodes, weights = roots_legendre(order)
    sky = np.linspace(-HALF_FIELD, HALF_FIELD, pixels + 1)
    surface = np.linspace(-1, 1, SHAPE[0] + 1)
    strips = []
    for row in range(pixels):
        for lat in range(SHAPE[0]):
            lower = max(sky[row], surface[lat])
            upper = min(sky[row + 1], surface[lat + 1])
            if upper > lower:
                du = (upper - lower) / 2
                strips.append((row, lat, np.sqrt(1 - ((upper + lower) / 2 + du * nodes)**2),
                               du * weights / np.pi))
    return sky, strips


def longitude_limits(turn, separation):
    observer = (-2 * np.pi * turn + np.pi) % (2 * np.pi) - np.pi
    bounds = np.linspace(-np.pi, np.pi, SHAPE[1] + 1) - observer
    bounds = (bounds[None, :] + (2 * np.pi * np.arange(-1, 2))[:, None]).reshape(3, -1)
    visible_low = max(-np.pi / 2, separation - np.pi / 2)
    visible_high = min(np.pi / 2, separation + np.pi / 2)
    return (np.clip(bounds[:, :-1], visible_low, visible_high).ravel(),
            np.clip(bounds[:, 1:], visible_low, visible_high).ravel())


def strip_kernel(sky, radius, weights, limits, separation, projected):
    r = radius[:, None, None]
    lower, upper = [edge[None, :, None] for edge in (sky[:-1], sky[1:])]
    start, stop = limits
    if projected:
        # Direct integral of mu0 over projected x for the reference and renderer.
        left = np.maximum(lower, r * np.sin(start))
        right = np.minimum(upper, r * np.sin(stop))
        left = np.clip(left, -r, r)
        right = np.clip(np.maximum(left, right), -r, r)

        def primitive(x):
            return (np.cos(separation) * (x * np.sqrt(np.maximum(0, r*r - x*x))
                    + r*r * np.arcsin(np.clip(x / r, -1, 1))) + np.sin(separation) * x*x) / 2
    else:
        # Surface longitude integral of mu*mu0 for the decoder.
        left = np.maximum(np.arcsin(np.clip(lower / r, -1, 1)), start)
        right = np.maximum(left, np.minimum(np.arcsin(np.clip(upper / r, -1, 1)), stop))

        def primitive(angle):
            return r*r * (np.cos(separation) * angle / 2 + np.sin(2 * angle - separation) / 4)

    integral = np.maximum(0, primitive(right) - primitive(left))
    reduced = np.einsum("q,qxc->xc", weights, integral)
    return reduced.reshape(len(sky) - 1, 3, SHAPE[1]).sum(axis=1)


def kernels(turns, pixels, separation, order, projected):
    sky, strips = latitude_strips(pixels, order)
    sep = np.deg2rad(separation)
    for epoch, turn in enumerate(turns):
        limits = longitude_limits(turn, sep)
        for row, lat, radius, weights in strips:
            yield epoch, row, lat, strip_kernel(sky, radius, weights, limits, sep, projected)


def operator(turns, pixels, separation=SEPARATION, *, order=DECODER_ORDER, projected=False):
    matrix = np.zeros((len(turns), pixels, pixels, *SHAPE))
    for epoch, row, lat, weights in kernels(turns, pixels, separation, order, projected):
        matrix[epoch, row, :, lat, :] = weights
    return matrix.reshape(-1, int(np.prod(SHAPE)))


def render(turns, maps, pixels=MASTER, separation=SEPARATION, *, order=12):
    result = np.zeros((len(maps), len(turns), pixels, pixels))
    for epoch, row, lat, weights in kernels(turns, pixels, separation, order, True):
        result[:, epoch, row, :] += maps[:, lat, :] @ weights.T
    return result


def coarsen(frames, level):
    n = frames.shape[-1]
    if frames.shape[-2] != n or level not in LEVELS or n % level:
        raise ValueError("the detector grid must divide exactly into the chosen level")
    block = n // level
    return frames.reshape(*frames.shape[:-2], level, block, level, block).sum(axis=(-3, -1))


def contrast_vector():
    return np.repeat(np.sign(np.arange(SHAPE[0]) + 0.5 - SHAPE[0] / 2), SHAPE[1]) * (2 / np.prod(SHAPE))
