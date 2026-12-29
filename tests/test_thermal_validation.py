import numpy as np
import pytest
from scipy.stats import chi2

from exodecoder import thermal_validation as thermal


def test_equatorial_operator_preserves_constant_and_distinguishes_harmonics():
    phases = np.array([0.19, 0.35, 0.45, 0.55, 0.65, 0.81])
    longitude = np.pi - 2 * np.pi * phases
    expected = np.column_stack((np.ones(len(phases)),
                                np.pi / 4 * np.cos(longitude), np.pi / 4 * np.sin(longitude),
                                np.cos(2 * longitude) / 3, np.sin(2 * longitude) / 3,
                                np.zeros((len(phases), 2))))
    np.testing.assert_allclose(thermal.operator(phases, 3), expected, atol=1e-12)
    np.testing.assert_allclose(thermal.disk_reference(phases, 128, 512), expected, atol=1e-5)
    grid, valid = thermal.schedule()
    assert len(grid) == 96
    assert np.count_nonzero(valid) == 80
    assert all(min(p, 1 - p, abs(p - 0.5)) >= 0.04 for p in grid[valid])


@pytest.mark.parametrize("direction", (1, -1))
def test_fit_recovers_signed_longitude_from_orbital_flux(direction):
    p = np.linspace(0.06, 0.95, 31)
    amplitude = 0.38 * np.pi / 4
    maximum = 0.5 - direction / 12
    f = 1 + amplitude * np.cos(2 * np.pi * (p - maximum))
    coefficients, _, best, _, angle, radius = thermal.fit(thermal.operator(p), f, 0.02)
    inferred = thermal.quantities(coefficients, angle, radius)
    np.testing.assert_allclose(best, f, atol=1e-12)
    assert inferred["longitude_degrees"] == pytest.approx(direction * 30, abs=1e-12)
    assert inferred["peak_phase"] == pytest.approx(maximum, abs=1e-12)
    assert inferred["flux_semiamplitude"] == pytest.approx(amplitude, abs=1e-12)
    assert inferred["day_night"] == pytest.approx(0.419009960520562, abs=1e-12)


def test_nonphysical_and_rank_deficient_fits_are_rejected():
    p = np.linspace(0.07, 0.91, 23)
    design = thermal.operator(p)
    with pytest.raises(ValueError, match="negative"):
        thermal.fit(design, design @ [0.1, 0.7, 0], 0.02)
    with pytest.raises(ValueError, match="rank deficient"):
        thermal.fit(thermal.operator([0.25] * 5), np.ones(5), 0.02)


def test_confidence_ellipse_handles_origin_and_wraparound():
    radius = 0.2
    covariance = np.eye(2) * radius**2 / chi2.ppf(0.95, 2)
    bounds, arc, sign = thermal.ellipse(np.array([0.0, 0.0]), covariance)
    assert bounds == pytest.approx([0, radius])
    assert arc is None and sign == "undetermined"
    angle = np.deg2rad(179)
    center = np.array([np.cos(angle), np.sin(angle)])
    bounds, arc, sign = thermal.ellipse(center, covariance)
    assert bounds == pytest.approx([1 - radius, 1 + radius])
    half_angle = np.rad2deg(np.arcsin(radius))
    assert arc["wraps"] is True and sign == "undetermined"
    assert arc["ends_degrees"] == pytest.approx([179 - half_angle, 179 + half_angle - 360])
    _, arc, sign = thermal.ellipse(np.array([0, 1.0]), covariance)
    assert arc["ends_degrees"] == pytest.approx([90 - half_angle, 90 + half_angle])
    assert sign == "east"


def test_ellipse_extrema_agree_with_dense_rotated_boundary():
    center = np.array([0.34, -0.21])
    covariance = np.array([[0.0040, 0.0025], [0.0025, 0.0030]])
    covariance_factor = np.linalg.cholesky(covariance) * np.sqrt(chi2.ppf(0.95, 2))
    angle = np.linspace(0, 2 * np.pi, 40_000, endpoint=False)
    boundary = center[:, None] + covariance_factor @ np.stack((np.cos(angle), np.sin(angle)))
    distance = np.linalg.norm(boundary, axis=0)
    bounds, _, _ = thermal.ellipse(center, covariance)
    assert bounds == pytest.approx([distance.min(), distance.max()], abs=1e-8)
