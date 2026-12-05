from copy import deepcopy

import numpy as np
import pytest

from exodecoder import marci_holdout as holdout, marci_holdout_role as role
from exodecoder.artifacts import digest, write_json
from exodecoder.holdout_role import rotate
from exodecoder.marci_pilot import SHAPE, STEP_DEG, integrate


def packet():
    training = []
    control = []
    for phase in range(24):
        angle = 2 * np.pi * phase / 24
        q = [0.6, 0.3 * np.cos(angle), 0.3 * np.sin(angle)]
        for mosaic in (1, 2, 3):
            training.append({"id": f"{mosaic:032x}", "phase": phase, "q": q,
                             "y": float(np.dot(q, [0.47 + 0.01 * mosaic, 0.12, -0.07]))})
        control.append({"id": f"{4:032x}", "phase": phase, "q": q,
                        "sector_q": [[value / 4 for value in q] for _ in range(4)]})
    return {"training": training, "control": control}


def test_training_holds_out_whole_mosaics_and_rejects_revealed_fields(monkeypatch):
    allowed = packet()
    actual_fit = role.physics.fit_rows
    fitted = []

    def recorded(rows, ridge, harmonic=True):
        fitted.append(({row["id"] for row in rows}, len(rows), ridge))
        return actual_fit(rows, ridge, harmonic)

    monkeypatch.setattr(role.physics, "fit_rows", recorded)
    forecast = role.forecast(allowed)
    groups = {f"{number:032x}" for number in (1, 2, 3)}
    for index, ridge in enumerate(role.physics.RIDGES):
        assert [(keys, count, value) for keys, count, value in fitted[3 * index:3 * (index + 1)]] == [
            (groups - {held}, 48, ridge) for held in sorted(groups)
        ]
    assert fitted[-2:] == [(groups, 72, 0), (groups, 72, forecast["ridge"])]
    assert forecast["ridge"] == 0
    leaked = deepcopy(allowed)
    leaked["control"][0]["y"] = 0.3
    with pytest.raises(ValueError, match="unexpected"):
        role.forecast(leaked)
    leaked = deepcopy(allowed)
    leaked["training"][0]["sectors"] = [0.1] * 4
    with pytest.raises(ValueError, match="unexpected"):
        role.forecast(leaked)


def test_uniform_round_trip_and_missing_mask_use_pilot_units():
    valid = np.ones(SHAPE, dtype=bool)
    full, _ = holdout.geometry_moments(valid, (0,))
    assert full[0, 0, 0] == pytest.approx(2 / 3, abs=2e-4)
    assert 1.5 * full[0, 0, 0] == pytest.approx(1.0, abs=3e-4)
    assert 1.5 * full[0, 0, 0] / role.SCALE == pytest.approx(1 / 3, abs=1e-4)

    valid[401:850, 1850:2050] = False
    moments, coverage = holdout.geometry_moments(valid, (0,))
    brightness = np.broadcast_to(1.5, SHAPE)
    expected = integrate(brightness, valid, (0,))[0]
    normalized = [expected["disk_signal"] / role.SCALE]
    fitted, _ = role.physics.fit(moments[:, 0], normalized, 0, False)
    scaled = role.SCALE * (moments @ fitted)
    assert fitted == pytest.approx([0.5, 0, 0], abs=1e-12)
    assert scaled[0] == pytest.approx([expected[f"{part}_signal"] for part in holdout.COMPONENTS], abs=1e-10)
    assert scaled[0, 0] < 0.98
    assert coverage[0]["NE_coverage"] < coverage[0]["NW_coverage"]


def test_orientation_limb_rotation_and_nonuniform_direct_signal():
    valid = np.zeros(SHAPE, dtype=bool)
    valid[300:900, 1830:1970] = True
    angle = np.deg2rad(-180 + (np.arange(SHAPE[1]) + 0.5) * STEP_DEG)
    beta = np.array([0.5, 0.10, -0.07])
    field = np.broadcast_to(3 * (beta[0] + beta[1] * np.cos(angle) + beta[2] * np.sin(angle)), SHAPE)
    phases = (0, 180, 360)
    q, _ = holdout.geometry_moments(valid, phases)
    expected = np.array([[row[f"{part}_signal"] for part in holdout.COMPONENTS]
                         for row in integrate(field, valid, phases)])
    _, northwest, northeast, southwest, southeast = expected[0]
    assert northeast > 0 and northwest == southwest == southeast == 0
    assert expected[1] == pytest.approx(np.zeros(5), abs=1e-14)
    assert expected[2] == pytest.approx(expected[0], abs=1e-14)
    assert 3 * (q @ beta) == pytest.approx(expected, abs=1e-10)
    assert 3 * (rotate(q, 0.74) @ rotate(beta, 0.74)) == pytest.approx(expected, abs=1e-10)


def test_control_signal_changes_only_the_score_and_disk_cross_terms():
    prediction = role.forecast(packet())["predictions"]
    harmonic = np.asarray([[row["harmonic"]["disk"], *row["harmonic"]["sectors"]] for row in prediction])
    uniform = np.asarray([[row["uniform"]["disk"], *row["uniform"]["sectors"]] for row in prediction])
    assert holdout.score(harmonic, prediction)["outcome"] == "improved"
    assert holdout.score(uniform, prediction)["outcome"] == "worsened"
    assert role.forecast(packet())["predictions"] == prediction
    cancel = deepcopy(prediction)
    for row in cancel:
        row["uniform"] = {"disk": 0.0, "sectors": [0.2, -0.2, 0.0, 0.0]}
    terms = holdout.score(np.zeros((24, 5)), cancel)["models"]["uniform"]
    assert terms["sector_mse_sum"] == pytest.approx(0.08)
    assert terms["cross_mse"] == pytest.approx(-0.08)
    assert terms["disk_mse"] == 0


def test_missing_or_changed_freeze_blocks_control_read(tmp_path, monkeypatch):
    def unexpected(*args):
        pytest.fail("the validator must not read control data before checking the freeze")

    monkeypatch.setattr(holdout, "read_raster", unexpected)
    with pytest.raises(ValueError, match="must be frozen"):
        holdout.evaluate(tmp_path)
    for name in holdout.FROZEN:
        write_json(tmp_path / name, {"fixture": True})
    hashes = {name: digest(tmp_path / name) for name in holdout.FROZEN}
    write_json(tmp_path / "freeze.json", {"artifacts": hashes, "mode": "development", "image": None})
    write_json(tmp_path / holdout.FORECAST, {"changed": True})
    with pytest.raises(ValueError, match="frozen MARCI artifact changed"):
        holdout.evaluate(tmp_path)
    assert not (tmp_path / "control-opened.json").exists()


def test_wrong_selection_is_rejected_before_source_reads(tmp_path):
    catalog = tmp_path / "selection"
    write_json(catalog / "close-receipt.json", {"selection_sha256": holdout.SELECTION_SHA})
    write_json(catalog / "result/selection.json", {"wrong": True})
    with pytest.raises(ValueError, match="preregistered quartet"):
        holdout.register(tmp_path, catalog)
