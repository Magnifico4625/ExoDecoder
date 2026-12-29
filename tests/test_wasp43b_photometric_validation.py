import numpy as np
import pytest

from exodecoder import wasp43b_photometric_data as data, wasp43b_photometric_fit as fit
from exodecoder import wasp43b_photometric_report as reporting
from exodecoder import wasp43b_physics as physics, wasp43b_spectral_data as spectral
from exodecoder import wasp43b_spectral_fit as sf


@pytest.fixture
def inputs():
    time = np.linspace(0, 1.65, 660)
    shape = 1, len(time)
    parameters = {"priors": {"per": {"value": 1., "sigma": 1e-5}, "t0": {"value": .17, "sigma": 1e-5},
                             "inc": {"value": 82., "sigma": .02}},
                  "secondary_center": .5, "secondary_light_time_seconds": 0., "exposure_days": np.median(np.diff(time)),
                  "transit_and_eclipse_outer_halfwidth": .04, "full_eclipse_halfwidth": .025, "early_ramp_rows": 0,
                  "fold_edges": np.linspace(0, 1, 6), "fold_guard": .02, "gap_cadences": 3,
                  "rank_ratio": .001, "required_block_wins": [3, 4], "wrmse_improvement": .05}
    series = spectral.Series("test", time, np.ones(shape), np.full(shape, .0005), np.zeros(shape),
                             {"centroid_y": .001*np.sin(23*time), "psf_width_y": .001*np.cos(17*time)}, {})
    geometry = spectral.geometry(time, parameters)
    flags, use, cal = spectral.masks(series, parameters, *geometry[3:])
    return data.Inputs((series, series), parameters, geometry, ((flags, use, cal), (flags, use, cal)),
                       (use, cal), time[0], {})


def test_thinning_preserves_a_single_noise_realization_and_exposure(inputs):
    frames = fit.build_frames(inputs, 0, 0)
    all_rows, thin = frames["full"], frames["thin"]
    case = data.make_cases(400, 3)[-1]
    first = data.make_injection(inputs, 0, 0, case)
    second = data.make_injection(inputs, 0, 1, case)
    at = thin.rows
    assert np.array_equal(at, np.arange(0, len(all_rows.rows), 14))
    for array in ("noise", "mean", "obs"):
        assert np.array_equal(first[array][at], second[array][at])
    for attr in ("sigma", "planet", "use", "cal", "blocks"):
        assert np.array_equal(getattr(all_rows, attr)[at], getattr(thin, attr))
    assert thin.protocol["exposure_days"] == all_rows.protocol["exposure_days"]
    assert np.all(all_rows.planet[all_rows.cal] == 0)


def test_disk_levels_match_an_independent_phase_evaluation(inputs):
    frame = fit.build_frames(inputs, 0, 0)["full"]
    coeff = np.array([[.003, .001, .0003, .0002, .0001], [.003, 0., 0., 0., 0.]])
    independent = 1e6*physics.visibility([.5, 0.], 82., 2) @ coeff.T
    assert fit.levels(coeff, frame.response) == pytest.approx(independent.T, abs=1e-8)
    assert fit.levels(coeff, frame.response)[1] == pytest.approx([3000., 3000.], abs=.001)


def test_holdout_brightness_cannot_enter_fold_rate_selection(inputs):
    frame = fit.build_frames(inputs, 0, 0)["full"]
    case = data.make_cases(400, 3)[-1]
    flux = data.make_injection(inputs, 0, 0, case)["obs"]
    held = frame.folds[2][0] & frame.use
    altered = flux.copy()
    altered[held] += .02
    snapshots = []
    for values in (flux, altered):
        candidates, train, test = fit.bank(frame, sf.Sample.observed(values), 2)
        chosen, _, bank = fit.choose_rate(candidates, train, frame.protocol["rank_ratio"], np.median(frame.sigma[train]))
        index = chosen[0]
        snapshots.append((index, candidates[index].predict(bank[index].params, test)))
    assert snapshots[0][0] == snapshots[1][0]
    assert np.array_equal(snapshots[0][1], snapshots[1][1])


def test_each_resampled_curve_can_choose_a_different_order(inputs):
    frame = fit.build_frames(inputs, 0, 0)["full"]
    effect = np.column_stack((frame.planet @ [.003, 0., 0., 0., 0.], frame.planet @ [.003, .0015, 0., 0., 0.]))
    samples = sf.Sample(effect, np.eye(2))
    result = fit.fit_selection(frame, samples)
    assert result.order.tolist() == [0, 1]
    assert result.coefficients[:, :3] == pytest.approx(np.array([[.003, 0., 0.], [.003, .0015, 0.]]), abs=1e-8)
    point = fit.nominal_fit(frame, 1+effect[:, 1])
    short, short_geometry = fit.block_sample(frame, 1+effect[:, 1], point, 219, 17)
    long, long_geometry = fit.block_sample(frame, 1+effect[:, 1], point, 219, 31)
    assert np.array_equal(short.draws, long.draws[:17])
    assert np.array_equal(short_geometry, long_geometry[:17])


def test_admission_counts_missing_and_rejects_wide_intervals():
    def row(limits, point=1000.):
        return {"truth": [1000., 800.], "estimates": {"full": {"order": 1, "levels": [point, 800.],
                "intervals": {"adaptive": {"399": {"limits": limits, "valid": 399 if limits else 0}}}}}}

    narrow = row([[750., 1250.], [650., 950.]])
    wide = row([[0., 2000.], [0., 2000.]])
    assert reporting.summary_for([narrow]*9+[row(None)], "full", 0, "adaptive", 399)["passes"]
    assert not reporting.summary_for([narrow]*8+[row(None)]*2, "full", 0, "adaptive", 399)["passes"]
    limited = reporting.summary_for([wide]*10, "full", 0, "adaptive", 399)
    assert limited["coverage"] == 1 and limited["narrow_fraction"] == 0 and not limited["passes"]
