from dataclasses import replace

import numpy as np
import pytest

from exodecoder import wasp43b_robustness_fit as models, wasp43b_robustness_trials as trials
from exodecoder import wasp43b_spectral_data as data, wasp43b_spectral_robustness as workflow
from exodecoder import wasp43b_physics as physics
from exodecoder import wasp43b_spectral_fit as sf, wasp43b_spectral_stats as stats


def test_weighted_error_uses_both_explicit_denominators():
    phase = np.repeat(np.arange(5)/5+.04, 2)
    samples = np.arange(10)
    sigma = np.tile([1., 2.], 5)
    flux = np.ones(10)
    forecast = np.column_stack((flux+2e-6, flux+1e-6))
    forecast[4, 1] = 1+10e-6
    result = workflow.replay_baseline(phase, np.ones(10, bool), flux, sigma, forecast, samples == 4)
    assert result["win_count"] == 4
    assert result["early_share_fold"] == pytest.approx(100/100.25)
    assert result["early_share_all"] == pytest.approx(100/105.25)
    assert result["fold_wrmse_ppm"][2][1] == pytest.approx(np.sqrt(100.25/1.25))


def test_holdout_brightness_cannot_enter_fold_training_or_rate_selection():
    rng = np.random.default_rng(42)
    times = np.linspace(0, 1.4, 350)
    phase = (times+.3) % 1
    full = abs(phase-.5) < .02
    use = (abs(phase-.5) > .05) & (phase > .04) & (phase < .96)
    planet = physics.visibility(phase, 82)
    planet[full] = 0
    flux = (1+.002*np.exp(-16*times))*(1+planet[:, :3] @ [.004, .002, .001])
    sigma = np.full((1, len(flux)), .001)
    source = data.Series("test", times, flux[None], sigma, sigma == 0,
                         {"centroid_y": rng.normal(size=len(flux)), "psf_width_y": rng.normal(size=len(flux))}, {})
    protocol = {"fold_guard": .02, "fold_edges": np.linspace(0, 1, 6), "priors": {"per": {"value": 1}, "inc": {"value": 82}},
                "rank_ratio": .001, "required_block_wins": [3, 4], "wrmse_improvement": .05, "secondary_center": .5}
    holdout = data.folds(phase, protocol)
    held = holdout[2][0] & use
    sentinel = flux.copy()
    sentinel[held] += .2
    opts = (0, planet, use, full, holdout, protocol, 0, np.zeros(len(use), bool))
    _, a, _, _ = models.analyze(source, *opts)
    _, b, _, _ = models.analyze(replace(source, flux=sentinel[None]), *opts)
    for candidate in models.VARIANTS:
        assert np.isfinite(a[candidate][1, held]).all()
        assert np.array_equal(a[candidate][:, held], b[candidate][:, held])


def test_prediction_change_decomposes_exactly_and_wilson_uses_valid_trials():
    base = np.array([[1.1, .003], [1.01, .005]])
    other = np.array([[1.08, .004], [.99, .003]])
    star, planet = models.decompose(base, other)
    assert star+planet == pytest.approx(other[:, 0]*(1+other[:, 1])-base[:, 0]*(1+base[:, 1]))
    result = trials.rates([{"status": "different"}, {"status": "not_resolved"}, {"status": "failed"}])
    assert result["valid"] == 2 and result["unknown"] == 1
    assert result["wilson_95"] == pytest.approx([.0945312, .9054688])


def test_status_rules_require_overlap_and_keep_the_original_reduction_disagreement():
    a = {"status": "absolute", "order": 1, "estimates": {"dayside_ppm": 4500., "nightside_ppm": 2200.}}
    b = {"status": "absolute", "order": 0, "estimates": {"dayside_ppm": 4500., "nightside_ppm": 4500.}}
    points = np.broadcast_to(np.array([4500, 2200]), (100, 2))
    d1 = [{name: points for name in models.VARIANTS} for _ in range(11)]
    d2 = [{name: points for name in models.VARIANTS} for _ in range(11)]
    d2[0] = {name: points + [0, 2300] for name in models.VARIANTS}
    v1 = [{"models": {name: a for name in models.VARIANTS}} for _ in range(11)]
    v2 = [{"models": {name: b if k == 0 else a for name in models.VARIANTS}} for k in range(11)]
    allow = {name: {"eligible": True} for name in models.VARIANTS}
    rows = workflow.classify(v1, v2, d1, d2, allow)
    assert len(rows) == 14
    assert rows[0]["status"] == "sensitive"
    assert rows[1]["status"] == "stable"
    assert rows[13]["status"] == "insufficient"


@pytest.mark.parametrize(("tail", "decided", "evaluated"), [(9, "not_resolved", 24), (0, "different", 199)])
def test_sequential_bootstrap_cannot_change_fixed_budget_decision(monkeypatch, tail, decided, evaluated):
    seen = []

    def score(series, trend, planet, samples, *args):
        size = len(samples[0].draws)
        if not seen:
            seen.append(1)
            return np.array([.5]), {"status": "evaluated"}
        values = np.zeros(size)
        if len(seen) == 1:
            values[:tail] = 1
        seen.append(size)
        return values, {"status": "evaluated"}

    length = 20
    source = data.Series("test", np.arange(length), np.ones((1, length)), np.ones((1, length)),
                         np.zeros((1, length)), {}, {})
    mask = np.ones((1, length), bool)
    guessed = sf.Fit(np.array([2]), np.zeros((1, 4)), np.zeros(1), np.zeros(1), np.ones(1), np.eye(1), [])
    monkeypatch.setattr(stats, "shape_score", score)
    monkeypatch.setattr(stats, "shape_fits", lambda *args: ([guessed], [], [True]))
    monkeypatch.setattr(stats, "geometry_shifts", lambda *args: (np.zeros((length, 3)), None, None))
    monkeypatch.setattr(sf, "predict", lambda *args: np.zeros((1, length)))
    monkeypatch.setattr(stats, "sample_draws",
                        lambda *args: ([sf.Sample(np.zeros((length, 1)), np.ones((199, 1)))], None, None, None))
    monkeypatch.setattr(data, "blocks", lambda *args: (np.zeros(length), {"planet": 10, "star": 4}))
    output = trials.bounded_global_test(source, {2: np.ones((length, 1))}, np.ones((length, 1)),
                                        mask, ~mask, mask[0], [], {"shape_alpha": .05}, 199)
    assert output["status"] == decided
    assert output["evaluated"] == evaluated == sum(seen[1:])
    if tail == 9:
        assert output["p_lower_bound"] == pytest.approx(.05)
    else:
        assert output["p"] == pytest.approx(.005)
