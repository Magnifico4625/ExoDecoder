import copy

import numpy as np
import pytest

from exodecoder import frames128, resolved_modulation as resolved


def frame():
    planes = {key: np.zeros((128, 128), dtype=dtype) for key, dtype in frames128.FIELD_TYPES.items()}
    # First index increases east, second index increases south.
    for cell, signal in [((30, 30), 2), ((90, 30), 4), ((30, 90), 6), ((90, 90), 8)]:
        planes["area"][cell] = 4
        planes["valid_area"][cell] = 4
        planes["signal"][cell] = signal
    planes["valid_area"][90, 90] = 2
    planes["unknown_area"][90, 90] = 3
    band = {"area": 16, "valid_area": 14, "signal": 20, "y": None}
    return planes, band


def test_sector_orientation_and_common_denominator():
    planes, band = frame()
    center, result = resolved.partition(planes, band)
    assert center == (60, 60)
    assert [s["signal"] for s in result] == [2, 4, 6, 8]
    assert [s["valid_area"] for s in result] == [4, 4, 4, 2]
    assert [s["unknown_area"] for s in result] == [0, 0, 0, 3]
    assert [s["partial_contribution"] for s in result] == [0.125, 0.250, 0.375, 0.500]
    planes["signal"][1, 1] = 0.5
    with pytest.raises(ValueError, match="invalid signal"):
        resolved.partition(planes, band)


def test_incompatible_apertures_only_fail_band_pairing():
    planes, band = frame()
    center, sectors = resolved.partition(planes, band)
    aligned = (band, center, sectors, planes["area"])
    shifted = (band, (center[0] + 1.5, center[1]), sectors, planes["area"])
    assert resolved.paired_aperture({780: aligned, 680: aligned})["usable"]
    assert not resolved.paired_aperture({780: aligned, 680: shifted})["usable"]


def test_constrained_ridge_and_control_brightness_independence():
    angle = np.arange(8) * (2 * np.pi / 8)
    q = np.column_stack((np.ones(8), np.cos(angle), np.sin(angle)))
    arbitrary = np.array([[0.1, 0.3, 0.2, 0.4], [0.1, 0.04, -0.02, 0.01], [0.01, 0.02, -0.02, 0.01]])
    sectors = q @ arbitrary
    frozen = np.array([0.6, 0.08, -0.01])
    ridge = 0.2
    # The harmonic columns are orthogonal with mean square 0.5.
    factors = np.array([1, 0.5 / (0.5 + ridge), 0.5 / (0.5 + ridge)])
    expected = frozen[:, None] / 4 + factors[:, None] * (arbitrary - arbitrary.mean(axis=1, keepdims=True))
    actual = resolved.sector_coefficients(q, sectors, frozen, ridge)
    assert actual == pytest.approx(expected, abs=1e-12)
    assert actual.sum(axis=1) == pytest.approx(frozen, abs=1e-12)

    training, control, predictions, rows = {}, {}, {}, []
    for nm in resolved.BANDS:
        for epoch, (geometry, values) in enumerate(zip(q, sectors, strict=True)):
            training[(epoch, nm)] = {}
            rows.append({"epoch": epoch, "nm": nm, "q": geometry.tolist(),
                         "sectors": [{"partial_contribution": y} for y in values]})
        ref_q = np.array([0.9, 0.02, -0.24])
        control[(8, nm)] = {}
        predictions[(8, nm)] = {"t": 2, "baseline": 0.9 * frozen[0], "harmonic": ref_q @ frozen}
        rows.append({"epoch": 8, "nm": nm, "t": 2, "q": ref_q.tolist(), "observed": None,
                     "sectors": [{"partial_contribution": -1} for _ in range(4)]})
    profiles = {str(nm): {"baseline": {"coefficients": [frozen[0], 0, 0]},
                         "harmonic": {"coefficients": frozen}, "ridge": ridge} for nm in resolved.BANDS}
    changed = copy.deepcopy(rows)
    for row in changed:
        if row["epoch"] == 8:
            row["observed"] = 100
            row["sectors"][0]["partial_contribution"] = 100
    for series in (rows, changed):
        resolved.allocate_predictions(series, training, control, predictions, profiles)
        for row in series:
            if row["epoch"] == 8:
                assert sum(sector["harmonic"] for sector in row["sectors"]) == pytest.approx(
                    predictions[(8, row["nm"])]["harmonic"])
    assert [s["harmonic"] for s in rows[8]["sectors"]] == [s["harmonic"] for s in changed[8]["sectors"]]


def test_projected_signed_shares_and_compensating_errors():
    g = np.array([-1.0, 0.0, 1.0])
    baseline = np.ones((3, 4))
    weights = np.array([0.9, 0.3, -0.2, 0])
    forecast = baseline + g[:, None] * weights
    observed = baseline + 0.6 * g[:, None] * weights
    result = resolved.projected_shares(observed, baseline, forecast, g)
    assert result["gain"] == pytest.approx(0.6)
    assert result["observed"] == pytest.approx(weights)
    assert result["forecast"] == pytest.approx(weights)
    assert resolved.projected_shares(baseline, baseline, forecast, g)["observed"] is None
    residuals = np.array([[1, -1, 0, 0], [-1, 1, 0, 0]])
    errors = resolved.error_terms(residuals, np.zeros(2))
    assert errors["sector_mse_sum"] == 2
    assert errors["cross_mse"] == -2
    assert errors["disk_mse"] == 0
    assert resolved.directional_cosine(weights, weights)["cosine"] == pytest.approx(1)
    assert resolved.directional_cosine(weights, [0.25] * 4)["cosine"] is None


def test_unregistered_run_fails_before_reading_sources(tmp_path):
    with pytest.raises(ValueError, match="protocol"):
        resolved.evaluate(tmp_path / "source", tmp_path / "output")
