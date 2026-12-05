import numpy as np
import pytest

from exodecoder import holdout_docker, holdout_experiment, holdout_role
from exodecoder.artifacts import write_json


def input_packet():
    training = []
    control = []
    for channel in (0, 1):
        for day in (0, 1, 2):
            for idx in range(12):
                turn = idx / 12
                phase = turn * 2 * np.pi
                q = [0.6, 0.3 * np.cos(phase), 0.3 * np.sin(phase)]
                training.append({"id": f"{channel}-{day}-{idx}", "channel": channel, "day": day,
                                 "t": day + turn, "q": q, "y": q @ np.array([0.3, 0.05, 0.04])})
        control.append({"id": f"{channel}-4", "channel": channel, "t": 4.1, "q": [0.6, 0.3, 0],
                        "sector_q": [[0.15, 0.075, 0]] * 4})
    return {"training": training, "control": control}


def test_geometry_only_forecast_and_independent_artifact():
    clean = input_packet()
    result = holdout_role.forecast(clean)
    repeat = holdout_role.forecast(clean)
    assert result == repeat
    for row in result["predictions"]:
        assert row["baseline"]["disk"] == pytest.approx(0.18)
        assert row["harmonic"]["disk"] == pytest.approx(0.195, abs=1e-8)
        assert sum(row["harmonic"]["sectors"]) == pytest.approx(row["harmonic"]["disk"])
    clean["control"][0]["y"] = 0.6
    with pytest.raises(ValueError, match="unexpected"):
        holdout_role.forecast(clean)


def test_coefficient_and_geometry_rotation_preserve_forecast():
    q = np.array([[0.4, 0.05, 0.3], [0.2, 0.1, 0.04]])
    beta = np.array([0.3, 0.1, 0.15])
    origin = 0.78
    transformed = holdout_role.rotate(q, origin)
    rotated_beta = holdout_role.rotate(beta, origin)
    np.testing.assert_allclose(transformed @ rotated_beta, q @ beta, atol=1e-14)


def test_control_is_blocked_without_complete_freeze(tmp_path):
    with pytest.raises(ValueError, match="before opening the control"):
        holdout_experiment.evaluate(tmp_path)
    write_json(tmp_path / "freeze.json", {"mode": "blind", "image": "hypothetical", "artifacts": {}})
    with pytest.raises(ValueError, match="incomplete"):
        holdout_experiment.evaluate(tmp_path)


def test_blind_label_requires_real_profile_for_both_roles(tmp_path):
    stamps = {name: write_json(tmp_path / name, {"valid": True}) for name in holdout_experiment.FILES}
    flags = {"allowed_read": True, "control_blocked": True, "network_blocked": True,
             "network_positive": True, "control_positive": True}
    proof = {name: {**flags, "image": "verified",
                    "input_sha256": stamps[f"roles/{name}/input.json"]} for name in ("decoder", "interpreter")}
    proof["interpreter"]["network_blocked"] = False
    stamps["isolation.json"] = write_json(tmp_path / "isolation.json", proof)
    write_json(tmp_path / "freeze.json", {"mode": "blind", "image": "verified", "artifacts": stamps})
    with pytest.raises(ValueError, match="interpreter"):
        holdout_experiment.evaluate(tmp_path)


def test_real_role_mounts_only_allowed_file_and_separate_output(tmp_path, monkeypatch):
    command = []
    monkeypatch.setattr(holdout_docker, "docker", lambda *args: command.extend(args))
    allowed = tmp_path / "input.json"
    out = tmp_path / "role-out"
    holdout_docker.container("image-by-digest", allowed, out, "forecast", "forecast.json")
    assert command[command.index("--network") + 1] == "none"
    mounts = [command[i + 1] for i, current in enumerate(command) if current == "--mount"]
    assert mounts == [f"type=bind,source={allowed},target=/allowed/input.json,readonly",
                      f"type=bind,source={out},target=/out"]
    assert "--env" not in command and "--cap-drop=ALL" in command
