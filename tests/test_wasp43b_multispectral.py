import numpy as np
import pytest

from exodecoder import wasp43b_spectral_controls as controls
from exodecoder import wasp43b_spectral_data as data, wasp43b_spectral_fit as fit
from exodecoder import wasp43b_spectral_stats as stats
from exodecoder import wasp43b_physics as physics, thermal_validation as thermal


@pytest.fixture
def protocol():
    return {
        "priors": {"t0": {"value": 59000, "sigma": .00004}, "per": {"value": .8135, "sigma": .000001},
                   "inc": {"value": 82.3, "sigma": .2}},
        "secondary_center": .5002, "secondary_light_time_seconds": 15, "fold_edges": np.linspace(0, 1, 6),
        "fold_guard": .02, "gap_cadences": 3, "bootstrap_seed": 430527, "bootstrap_repeats": 39,
        "rank_ratio": .001, "minimum_planet_blocks": 8, "covariance_min_rows_per_channel": 10,
        "correlation_shrinkage": .1, "shape_alpha": .05,
    }


def test_compressed_multiplicative_fit_recovers_injected_coefficients():
    t = np.linspace(0, 1.4, 540)
    trend = np.column_stack((np.ones(len(t)), t-.7, np.exp(-5*t)))
    cal = (np.abs(t-.45) < .04) | (np.abs(t-1.25) < .04)
    sky = physics.visibility(t, 84)
    sky[cal] = 0
    expected = np.array([.003, .001, .002, .004, .002, .001, -.0009, .0005])
    measured = (1 + trend @ expected[:3]) * (1 + sky @ expected[3:])
    sample = fit.Sample.observed(measured)
    moments = fit.normal(fit.expanded(trend, sky), np.full(len(t), .01), sample, np.ones(len(t), bool), .01)
    estimate = fit.optimize(moments, 3, 5)
    assert estimate[0] == pytest.approx(expected, abs=1e-10)
    assert fit.rank_info(moments, estimate, 3)[0][0] > .01
    assert fit.residual_sum(moments, estimate, 3)[0] < 1e-14


def test_continuous_constraint_finds_negative_extremum_between_nodes():
    angle = np.deg2rad(22.5)
    x = np.linspace(-np.pi, np.pi, 251, endpoint=False)
    terms = thermal.basis(x, 2)
    coefficients = np.array([.0008, 0, 0, .001*np.cos(2*angle), .001*np.sin(2*angle)])
    y = terms @ coefficients
    model = fit.expanded(np.zeros((len(x), 0)), terms)
    mn = fit.normal(model, np.ones(len(x)), fit.Sample.observed(y+1), np.ones(len(x), bool), 1)
    optimized = fit.optimize(mn, 0, 5)
    assert physics.extrema(optimized[0])[1].min() < -1e-4
    constrained = fit.enforce(mn, optimized, 0)
    assert physics.extrema(constrained[0])[1].min() >= -1e-10
    assert physics.extrema(constrained[0])[1].max() > .001


def test_event_mask_and_synchronized_bootstrap(protocol):
    args = controls.fixture(protocol, 430013)
    source, _, _, planet, star, eclipse, splits, _, registered = args
    assert not np.any(planet & eclipse) and not np.any(star & planet)
    _, size = data.blocks(source.time, registered, (planet | star).any(axis=0), eclipse, .03)
    samples, index, _, _ = stats.sample_draws(source, planet, star, eclipse, registered, .03, 1,
                                              np.zeros_like(source.flux), np.zeros((*source.flux.shape, 3)))
    assert size["star"] >= 4
    epoch = int(np.flatnonzero(planet.all(axis=0))[11])
    for model in samples:
        expected = model.draws[:, 1+index[epoch]] * model.basis[epoch, 1+index[epoch]]
        assert model.data(np.arange(len(source.time)) == epoch)[:, 0] == pytest.approx(expected)
    for held, learning in splits:
        assert np.any(held) and not np.any(held & learning)


def test_independent_shapes_win_only_for_injected_spectral_shift(protocol):
    shift = stats.global_test(*controls.fixture(protocol, 430013, shift=54), .03, repeats=79)
    common = stats.global_test(*controls.fixture(protocol, 430100), .03, repeats=39)
    assert shift["status"] == "different" and shift["statistic"] > 0
    assert common["status"] == "not_resolved"


def test_circular_intervals_and_familywise_differences():
    rng = np.random.default_rng(42)
    cloud = rng.normal(179, 2.5, 800)
    interval = stats.intervals(179, stats.wrap(cloud))
    assert interval["ends"][0] > interval["ends"][1]
    assert not interval["includes_zero"]
    same = stats.wrap(cloud + 12)
    results = stats.max_t([179, -169], np.column_stack((stats.wrap(cloud), same)), [True, True])
    assert results[0]["delta_degrees"] == 12
    assert results[0]["excludes_zero"]
