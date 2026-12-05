from copy import deepcopy

import numpy as np
import pytest

from exodecoder import marci_replication as replication, marci_replication_role as role
from exodecoder.artifacts import digest, read_json, write_json


MODEL = {"coefficients": {"uniform": [0.5, 0, 0], "harmonic": [0.45, 0.12, -0.07]}, "ridge": 0.001}


def packet():
    rows = []
    for key in range(1, 4):
        for phase in range(24):
            angle = 2 * np.pi * phase / 24
            q = [0.6, 0.3 * np.cos(angle), 0.25 * np.sin(angle)]
            rows.append({"id": f"{key:032x}", "phase": phase, "q": q,
                         "sector_q": [[value / 4 for value in q] for _ in range(4)]})
    return {"model": deepcopy(MODEL), "control": rows}


def test_frozen_role_predicts_72_phases_without_fit_and_rejects_leaks(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("replication must not fit")

    monkeypatch.setattr(replication.holdout.role.physics, "fit", forbidden)
    allowed = packet()
    result = role.predict(allowed)
    assert result["model"] == allowed["model"]
    assert len(result["predictions"]) == 72
    phase = result["predictions"][0]
    assert phase["harmonic"]["disk"] == pytest.approx(3 * (0.45 * 0.6 + 0.12 * 0.3))
    leaked = deepcopy(allowed)
    leaked["control"][0]["y"] = 0.5
    with pytest.raises(ValueError, match="unexpected"):
        role.predict(leaked)
    leaked = deepcopy(allowed)
    leaked["training"] = []
    with pytest.raises(ValueError, match="unexpected"):
        role.predict(leaked)


def test_prepare_uses_original_rotation_and_mask_only(tmp_path, monkeypatch):
    angle = np.pi / 2
    products = [{"product": name, "min_coverage": {part: 1.0 for part in replication.holdout.COMPONENTS}}
                for name in replication.PRODUCTS]
    monkeypatch.setattr(replication, "checked_protocol", lambda root: ({"controls": products}, MODEL, angle))
    monkeypatch.setattr(replication.holdout, "read_raster", lambda *args: np.full((2, 2), 128, dtype=np.uint8))
    moments = np.tile(np.array([[0.6, 0.3, 0.0], *([[0.15, 0.075, 0.0]] * 4)]), (24, 1, 1))
    coverage = dict(status="accepted", **{f"{part}_coverage": 1.0 for part in replication.holdout.COMPONENTS})

    def geometry(valid):
        assert valid.dtype == np.bool_ and valid.all()
        return moments, [coverage] * 24

    def forbidden(*args):
        pytest.fail("package preparation must not integrate brightness")

    monkeypatch.setattr(replication.holdout, "geometry_moments", geometry)
    monkeypatch.setattr(replication.holdout, "observation_values", forbidden)
    write_json(tmp_path / "protocol.json", {})
    replication.prepare(tmp_path)
    prepared = read_json(tmp_path / replication.DECODER_INPUT)
    prediction = role.predict(prepared)
    assert prepared["model"] == MODEL
    assert prepared["control"][0]["q"] == pytest.approx([0.6, 0.0, -0.3], abs=1e-14)
    assert prediction["predictions"][0]["harmonic"]["disk"] == pytest.approx(3 * (0.45 * 0.6 + 0.07 * 0.3))


def test_forbidden_open_with_one_missing_forecast_or_changed_coefficient(tmp_path, monkeypatch):
    allowed = packet()
    expected = role.checked_packet(allowed)
    monkeypatch.setattr(replication, "checked_packages", lambda root: ({"model_sha256": "model"}, MODEL, expected))

    def forbidden(*args):
        pytest.fail("control data read despite the invalid batch")

    monkeypatch.setattr(replication.holdout, "read_raster", forbidden)
    for name in replication.FROZEN:
        write_json(tmp_path / name, {})
    image = "image"
    write_json(tmp_path / "image.json", {"image": image})
    proof = {}
    for name in ("decoder", "interpreter"):
        positive = tmp_path / "private/probes" / name / "positive.json"
        isolated = tmp_path / "roles" / name / "result/isolation-probe.json"
        write_json(positive, {})
        write_json(isolated, {})
        proof[name] = {flag: True for flag in replication.runtime.FLAGS} | {
            "profile": {"network": "none", "image": image, "readonly_root": True,
                        "mounts": {"/allowed/input.json": False, "/out": True}},
            "input_sha256": digest(tmp_path / "roles" / name / "input.json"),
            "positive_sha256": digest(positive), "isolated_sha256": digest(isolated),
        }
    write_json(tmp_path / "isolation.json", proof)

    def adversarial_freeze(forecast):
        write_json(tmp_path / replication.FORECAST, forecast)
        write_json(tmp_path / "freeze.json", {"mode": "blind", "image": image, "views": 72,
                   "original_freeze_sha256": replication.INITIAL_FREEZE, "model_sha256": "model",
                   "artifacts": {name: digest(tmp_path / name) for name in replication.FROZEN}})

    missing = role.predict(allowed)
    missing["predictions"].pop()
    adversarial_freeze(missing)
    with pytest.raises(ValueError, match="all 72 phases"):
        replication.evaluate(tmp_path)
    changed = role.predict(allowed)
    changed["model"]["coefficients"]["harmonic"][0] = 0.42
    adversarial_freeze(changed)
    with pytest.raises(ValueError, match="does not match the fixed model"):
        replication.evaluate(tmp_path)
    assert not (tmp_path / "control-opened.json").exists()


def test_seven_mosaics_must_have_disjoint_source_orbits():
    mosaics = [{"product": f"m{index}", "orbits": [index, 50 + index]} for index in range(7)]
    replication.checked_orbits(mosaics)
    mosaics[-1]["orbits"].append(51)
    with pytest.raises(ValueError, match="m1 and m6 share an orbit"):
        replication.checked_orbits(mosaics)


def test_original_receipt_and_synthetic_signal_are_independent_inputs(tmp_path):
    write_json(tmp_path / "freeze.json", {"mode": "blind", "changed": True})
    with pytest.raises(ValueError, match="original freeze differs"):
        replication.original(tmp_path)
    allowed = packet()
    fixed = role.predict(allowed)
    phases = fixed["predictions"][:24]
    for model, outcome in (("uniform", "worsened"), ("harmonic", "improved")):
        synthetic = np.asarray([[row[model]["disk"], *row[model]["sectors"]] for row in phases])
        assert replication.holdout.score(synthetic, phases)["outcome"] == outcome
    assert role.predict(allowed) == fixed


def test_outcome_requires_all_three_and_keeps_ties_and_failures():
    def summarize(*outcomes):
        return replication.summarize([{"outcome": outcome} for outcome in outcomes])

    assert summarize("improved", "improved", "improved")["outcome"] == "full_replication"
    assert summarize("improved", "tie", "improved") == {
        "wins": 2, "required": 3, "evaluated": 3, "outcome": "partial_or_no_replication",
    }
    assert summarize("improved", "worsened", "not_evaluated") == {
        "wins": 1, "required": 3, "evaluated": 2, "outcome": "incomplete",
    }
