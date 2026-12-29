import numpy as np
import pytest
from scipy.stats import chi2

from exodecoder import ladder_role, reflected_sensitivity as experiment


def hemisphere_matrix():
    operator = np.zeros((2, 240))
    operator[0, :120] = 1 / 120
    operator[1, 120:] = 1 / 120
    return operator


def test_registered_cards_have_physical_albedo_and_mirrored_contrasts():
    maps = experiment.open_maps()
    assert tuple(maps) == experiment.CARDS
    for (name, values), expected in zip(maps.items(), (0.0245, -0.0245, 0.0245, -0.0245, 0), strict=True):
        assert 0 < values.min() < values.max() < 1
        assert (values[120:].sum() - values[:120].sum()) / 120 == pytest.approx(expected, abs=1e-14)
        if name.endswith("_north"):
            opposite = name.replace("_north", "_south")
            np.testing.assert_array_equal(values.reshape(10, 24)[::-1], maps[opposite].reshape(10, 24))


def test_exact_limits_fix_the_sign_only_when_the_operator_distinguishes_hemispheres():
    resolved = hemisphere_matrix()
    status, bounds, maps, _ = experiment.interval(resolved, np.array([0.4, 0.6]))
    assert status == "north"
    assert bounds == pytest.approx((0.2, 0.2), abs=1e-12)
    np.testing.assert_allclose(resolved @ maps.T, np.array([[0.4, 0.4], [0.6, 0.6]]))

    disk = resolved.mean(axis=0, keepdims=True)
    status, bounds, maps, _ = experiment.interval(disk, np.array([0.5]))
    assert status == "ambiguous"
    assert bounds == pytest.approx((-1, 1), abs=1e-12)
    np.testing.assert_allclose(disk @ maps.T, [[0.5, 0.5]])


def test_photon_limits_keep_the_original_tail_and_flux_padding_at_all_exposures():
    matrix = hemisphere_matrix()
    epsilon = np.array([0.002, 0.008])
    for exposure in (30_000, 300_000, 3_000_000):
        counts = (np.array([0.4, 0.6]) * exposure).astype(int)
        tail = 0.05 / (2 * 6 * 2)
        lo = chi2.ppf(tail, 2 * counts) / (2 * exposure) - epsilon
        hi = chi2.isf(tail, 2 * (counts + 1)) / (2 * exposure) + epsilon
        status, bounds, _, _ = experiment.photon_interval(matrix, counts, epsilon, exposure)
        assert status == "north"
        assert bounds == pytest.approx([lo[1] - hi[0], hi[1] - lo[0]], abs=1e-12)
        if exposure == 30_000:
            baseline = ladder_role.infer(matrix, counts, epsilon * exposure)
            assert bounds == pytest.approx(baseline["interval"], abs=1e-12)


def test_threshold_requires_every_later_exposure_and_counts_diagnostics_in_denominator():
    rows = []
    for card in experiment.CARDS:
        for factor in experiment.FACTORS:
            for index in range(100):
                invalid = card == "spot_south" and factor == 10 and index < 11
                rows.append({"card": card, "factor": factor, "lower": None if invalid else 0.01,
                             "upper": None if invalid else 0.04, "success": not invalid and card.startswith("spot"),
                             "covers_truth": not invalid, "false_confident": False})
    exact = {"4": {card: {"status": "both_signs"} for card in experiment.CARDS}}
    result = experiment.summarize(rows, exact)
    assert result["thresholds"] == {"spot": 100, "gradient": None}
    middle = result["cases"]["spot_south"][1]
    assert (middle["samples"], middle["successes"], middle["invalid"]) == (100, 89, 11)
