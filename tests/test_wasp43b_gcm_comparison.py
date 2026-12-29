from io import BytesIO

import h5py
import numpy as np
import pytest

from exodecoder import wasp43b_gcm_data as data, wasp43b_gcm_stats as stats


def test_periodic_exposure_average_and_east_peak():
    angles = np.arange(-220., 221., 2.)
    curve = 2_000 + 500*np.cos(np.deg2rad(angles - 162.))
    interpolant = data.model_curve(angles, curve)
    assert float(data.wrap(180-angles[curve.argmax()])) == 18
    at_seam = data.exposure_average(interpolant, [-180., 180., 540.], .07)
    assert at_seam == pytest.approx([at_seam[0]]*3, abs=1e-10)
    at_peak = data.exposure_average(interpolant, 162., .1)
    expected = 2500 - (2500-interpolant(160.))*.025/2
    assert at_peak == pytest.approx(expected, abs=1e-7)


def test_normalized_units_and_author_model_isolation():
    raw = 59000 + np.arange(.40, 1.601, .002)
    original = raw + data.MJD_SHIFT
    protocol = {"priors": {"per": {"value": 1.}, "t0": {"value": 59000.}},
                "secondary_center": .5002, "exposure_days": .002, "secondary_light_time_seconds": 17.28,
                "transit_and_eclipse_outer_halfwidth": .04, "full_eclipse_halfwidth": .02}
    protocol["priors"].update({"a": {"value": 4.93, "sigma": .1}, "inc": {"value": 82.33, "sigma": .2},
                               "rp": {"value": .1577, "sigma": .05}})

    class Fixture:
        def __init__(self, bogus_model):
            self.bogus_model = bogus_model

        def hdf(self, name):
            h = h5py.File(BytesIO(), "w")
            if name == data.FIGURE:
                h.create_dataset("time", data=original).attrs["time_units"] = "BMJD_TDB"
                for red in data.REDUCTIONS:
                    for kind, value in (("flux", .0015), ("err", .0004), ("model", self.bogus_model)):
                        h.create_dataset(f"{red}_{kind}", data=np.full(len(raw), value)).attrs["units"] = "Fp/Fs"
            else:
                h.create_dataset("time", data=raw)
                h.create_dataset("mask_white", data=np.zeros(len(raw), dtype=bool))
            return h

    first = data.observations(Fixture(.6), protocol)
    second = data.observations(Fixture(-.1), protocol)
    assert np.array_equal(first.values, second.values)
    assert np.all(first.values == 1500) and np.all(first.sigma == 400)
    assert first.receipt["time_metadata"] == "BMJD_TDB" and first.receipt["subtracted_days"] == 2_400_000.5
    assert np.array_equal(np.arange(len(raw)), first.index)
    assert np.count_nonzero(first.window) == 500
    assert not np.any(first.safe & first.complete_eclipses.any(axis=0))
    transit = abs((first.orbit+.5) % 1-.5) <= .04
    assert not np.any(first.safe & transit)
    assert first.common.sum() < first.window.sum()
    assert np.all(~first.wider_safe | first.safe) and np.all(~first.safe | first.nominal_safe)


def test_blocks_stop_at_gaps_and_keep_quarter_weights():
    time = np.array([0., .01, .02, .10, .11, .12, .13, .14])
    active = np.array([True, True, True, True, False, True, True, True])
    sector = np.array([0, 0, 0, 0, 0, 0, 1, 1])
    ids, groups = stats.time_blocks(time, active, sector, .05, .01)
    assert ids.tolist() == [0, 0, 0, 1, -1, 2, 3, 3]
    weights = np.array([4., 1., 2., 6.])
    sample = stats.bootstrap_weights(np.array([[.2, 1.1, 1.6, .9], [2., .4, .2, 1.3]]), weights, groups)
    assert sample[:, :3] @ weights[:3] == pytest.approx([7, 7])
    assert sample[:, 3] * weights[3] == pytest.approx([6, 6])


def test_fixed_models_and_simultaneous_ranking_are_paired():
    groups = np.repeat(np.arange(4), 2)
    ids = np.arange(8)
    weight = np.arange(1, 9, dtype=float)
    residual = np.column_stack((np.ones(8), np.ones(8), np.full(8, 3)))
    factors = np.random.default_rng(42).exponential(size=(199, len(ids)))
    result = stats.comparison(["one", "tie", "far"], residual, weight, groups, ids, groups, factors)
    assert result.metrics["closest_set"] == ["one", "tie"]
    assert result.losses.tolist() == [1, 1, 9]
    assert result.pair_half[0, 1] == 0
    assert result.metrics["metrics"]["far"]["rank"] == 3


def test_spectral_band_requires_edges_and_no_missing_interior_samples():
    wave = np.array([5.0, 5.2, 5.5, 5.8])
    intensity = np.array([1., 2., 3., 4.])
    assert data.spectral_coverage(wave[::-1], intensity[::-1], 5., 5.5)
    assert not data.spectral_coverage(wave, intensity, 4.99, 5.5)
    intensity[1] = np.nan
    assert not data.spectral_coverage(wave, intensity, 5., 5.5)
    broken_wave = wave.copy()
    broken_wave[1] = np.nan
    assert not data.spectral_coverage(broken_wave, np.ones(4), 5., 5.5)
