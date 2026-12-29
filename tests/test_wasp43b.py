import io
import zipfile

import numpy as np
import pytest

from exodecoder import thermal_validation as thermal
from exodecoder import wasp43b_data as data, wasp43b_fit as fit, wasp43b_physics as physics
from exodecoder import wasp43b_uncertainty as stats


def test_inclined_independent_operator_preserves_normalization_and_east():
    p = np.linspace(0, 1, 21)
    visible = physics.visibility(p, 82.33, duration=0.01)
    projected = physics.projected_disk(p, 82.33, duration=0.01)
    np.testing.assert_allclose(visible, projected, atol=1e-5)
    np.testing.assert_allclose(visible[:, 0], np.ones(len(p)), atol=1e-7)
    equatorial = physics.visibility(p, 90)
    np.testing.assert_allclose(equatorial, thermal.operator(p, order=2), atol=1e-10)
    assert not np.allclose(visible[:, 3:5], equatorial[:, 3:5])
    c = [1, np.cos(np.pi / 6) * 0.3, np.sin(np.pi / 6) * 0.3]
    signal = physics.visibility([5/12, 7/12], 82.33, 1) @ c
    assert signal[0] > signal[1]


def test_contacts_match_sky_separation_and_mask_integrations_at_the_seam():
    inclination, distance, radius = 82.33, 4.93, 0.1577
    for outside in (True, False):
        half = data.contacts(distance, inclination, radius, outside)
        longitude = 2*np.pi*half
        projected = distance * np.hypot(np.sin(longitude), np.cos(longitude) * np.cos(np.deg2rad(inclination)))
        assert projected == pytest.approx(1 + radius if outside else 1 - radius)
    assert physics.masks(np.array([0, .97, .963, .5]), -.035, .035, 0, .01).tolist() == [True, True, True, False]


def test_fit_uses_full_eclipse_to_recover_stellar_level_and_planet_signal():
    phase = np.linspace(0, 1, 100)
    planet = physics.visibility(phase, 82.33, 2)
    planet[48:52] = 0
    trend = np.c_[np.ones(100), phase - 0.5]
    stellar = np.array([0.996, -0.003])
    brightness = np.array([0.0036, 0.0025, 0.0004, 0.0003, -0.0002])
    flux = (trend @ stellar) * (1 + planet @ brightness)
    result, _ = fit.joint_fit(trend, planet, flux, np.full(100, 0.0003))
    np.testing.assert_allclose(result, np.r_[stellar, brightness], atol=1e-12)
    with pytest.raises(ValueError, match="underdetermined"):
        fit.joint_fit(trend, np.zeros_like(planet), flux, np.full(100, 0.0003))


def test_continuous_second_order_extrema_match_dense_profile():
    coefficients = np.array([0.0008, 0.0029, 0.0003, -0.0002, 0.0006])
    _, bounds = physics.extrema(coefficients)
    dense = thermal.basis(np.linspace(-np.pi, np.pi, 80_000), 2) @ coefficients
    assert np.min(bounds) < 0
    assert np.min(bounds) == pytest.approx(np.min(dense), abs=1e-10)
    assert np.max(bounds) == pytest.approx(np.max(dense), abs=1e-10)


def test_phase_guard_wraps_and_residual_blocks_stay_within_eclipse_classes():
    phase = np.array([.99, .01, .07, .19, .23, .4])
    eligible = fit.phase_distance(phase, 0, .2) > .02
    assert eligible.tolist() == [False, False, False, False, True, True]
    time = np.r_[np.arange(12), np.arange(20, 32), np.arange(40, 50), np.arange(54, 64)] * .001
    is_calibration = np.r_[np.zeros(24, dtype=bool), np.ones(20, dtype=bool)]
    segments = stats.time_segments(time, is_calibration, .001)
    recipe = stats.moving_blocks(segments, is_calibration, 5)
    drawn = stats.draw_residuals(np.random.default_rng(42), np.arange(44), recipe)
    np.testing.assert_array_equal(is_calibration[drawn], is_calibration)
    for target, width, _ in recipe:
        for start in range(0, len(target), width):
            indices = drawn[target[start:start + width]]
            assert any(np.all(np.isin(indices, group)) for group in segments)


def test_parser_uses_geometry_prior_columns_not_author_fitted_values():
    bytes_ = io.BytesIO()
    with zipfile.ZipFile(bytes_, "w") as archive:
        archive.writestr(data.PREFIX + data.S4, "wave_min 5.0\nwave_max 10.5\n")
        archive.writestr(data.PREFIX + data.S5, "manual_clip [[None,779]]\n")
        values = ("rp 0.55 'free' 0.15 0.01 N", "per 0.50 'free' 0.81 0.01 N",
                  "t0 27 'free' 36 0.01 N", "inc 93 'free' 82 0.1 N", "a 8 'free' 5 0.1 N", "ecc 0 'fixed'")
        archive.writestr(data.PREFIX + data.PRIORS, "\n".join(values))
    with zipfile.ZipFile(bytes_) as archive:
        band, geometry, discarded = data.read_setup(archive)
    assert band == [5, 10.5] and discarded == 779
    assert geometry["inc"]["value"] == 82 and geometry["rp"]["value"] == .15
    assert geometry["per"]["value"] == .81 and geometry["ecc"]["sigma"] == 0
