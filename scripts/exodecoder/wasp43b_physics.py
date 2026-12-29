"""Inclined disk projection and nonnegative longitudinal profiles."""

import numpy as np
from scipy.special import roots_legendre

from . import thermal_validation as thermal


def mix_modes(phases, transmission, duration=0):
    order = len(transmission) - 1
    phase = thermal.observer(phases)
    averaged = np.sinc(np.asarray(duration)[..., None] * np.arange(1, order + 1))
    result = thermal.basis(phase, order) * np.repeat(transmission, [1] + [2] * order)
    result[..., 1:] *= np.repeat(averaged, 2, axis=-1)
    return result


def visibility(phases, inclination, order=2, duration=0, resolution=512):
    """Analytic longitude integral at each Gauss-Legendre latitude."""
    nodes, weights = roots_legendre(resolution)
    latitude = np.deg2rad(90 - inclination)
    slope = np.sqrt(1 - nodes**2) * np.cos(latitude)
    intercept = nodes * np.sin(latitude)
    limit = np.arccos(np.clip(-intercept / slope, -1, 1))
    modes = np.arange(order + 1)

    def primitive(k):
        return limit[:, None] * np.sinc(limit[:, None] * k / np.pi)

    integrals = (slope[:, None] / 2 * (primitive(modes + 1) + primitive(modes - 1))
                 + intercept[:, None] * primitive(modes))
    response = 2 / np.pi * (weights @ integrals)
    return mix_modes(phases, response, duration)


def projected_disk(phases, inclination, order=2, duration=0, radial=192, azimuthal=768):
    """Independent projected-area quadrature in sky-plane coordinates."""
    radial_nodes, weights = roots_legendre(radial)
    radial_angle = (radial_nodes + 1)[:, None] * (np.pi / 4)
    azimuth = (np.arange(azimuthal) + 0.5) * (2 * np.pi / azimuthal)
    r = np.sin(radial_angle)
    mu = np.cos(radial_angle)
    beta = np.deg2rad(90 - inclination)
    x = r * np.cos(azimuth)
    y = r * np.sin(azimuth)
    longitude = np.arctan2(x, mu * np.cos(beta) - y * np.sin(beta))
    area = np.pi / (2 * azimuthal) * weights * (r * mu).ravel()
    transfer = np.einsum("r,ram->m", area, np.cos(longitude[..., None] * np.arange(order + 1)))
    return mix_modes(phases, transfer, duration)


def extrema(coefficients):
    """Find all stationary longitudes, including the tangent substitution seam."""
    order = (len(coefficients) - 1) // 2
    if order == 0:
        return np.array([0]), np.asarray(coefficients)
    _, a, b = coefficients[:3]
    c, d = coefficients[3:5] if order == 2 else (0, 0)
    polynomial = [-b + 2*d, -2*a + 8*c, -12*d, -2*a - 8*c, b + 2*d]
    roots = np.roots(polynomial)
    angles = np.array([0, -np.pi] + [2 * np.arctan(r.real) for r in roots if abs(r.imag) < 1e-7])
    return angles, thermal.basis(angles, order) @ coefficients


def masks(phases, first, fourth, reference_phase, duration):
    """Integer phase windows are repeated across every observed orbit."""
    phase_offset = (np.asarray(phases) - reference_phase + 0.5) % 1 - 0.5
    return (phase_offset + duration / 2 >= first) & (phase_offset - duration / 2 <= fourth)


def wrmse(residual, sigma):
    return float(np.sqrt(np.sum((residual / sigma)**2) / np.sum(1 / sigma**2)))
