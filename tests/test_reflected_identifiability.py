import socket
from pathlib import Path

import numpy as np
import pytest

from exodecoder import epic_data, reflected_decoder as decoder
from exodecoder import reflected_experiment as experiment
from exodecoder import reflected_physics as physics
from exodecoder import reflected_truth as truth
from exodecoder import reflected_validation as validation
from exodecoder.__main__ import main
from exodecoder.artifacts import digest, read_json, write_json


OFFSETS_MS = [0, 6481930, 12964197, 19446151, 25927864, 32409824, 38891737, 45374233,
              51856544, 58338989, 64821095, 71303031, 77785234]


@pytest.fixture(scope="module")
def open_batch(tmp_path_factory):
    root = tmp_path_factory.mktemp("reflection")
    cadence = root / "cadence.json"
    write_json(cadence, {"geometry": [{"day": 4, "nm": 780, "t": 345600 + t / 1000}
                                     for t in reversed(OFFSETS_MS)]})
    run = root / "run"
    experiment.prepare(run, cadence, open_example=True)
    return root, cadence, run


def test_reflection_normalization_and_non_null_neighbor():
    surface, area = truth.truth_nodes(256, 1024)
    longitude = np.arctan2(surface[..., 1], surface[..., 0])
    amp = 0.1
    uniform = np.full(longitude.shape, 0.5)
    maps = np.array([uniform, uniform + amp * np.cos(3 * longitude), uniform + amp * np.cos(4 * longitude)])
    sun = observer = physics.direction([0], [0])
    baseline, third, fourth = truth.integrate(surface, area, sun, observer, maps).ravel()
    assert baseline == pytest.approx(1 / 3, abs=1e-6)
    assert (third - baseline) / amp == pytest.approx(16 / (45 * np.pi), abs=1e-6)
    assert (fourth - baseline) / amp == pytest.approx(0, abs=1e-6)

    turns = np.array([0, 0.31, 0.64])
    sun, observer = physics.geometry(turns, 12, 21, 37)
    rotated = truth.integrate(surface, area, sun, observer, maps[:1]).ravel()
    assert rotated == pytest.approx([rotated[0]] * len(turns), abs=1e-6)
    whole_sphere = np.full(10 * 24, 0.5)
    sun = observer = physics.direction([0], [0])
    assert physics.decoder_operator((10, 24), sun, observer)[0] @ whole_sphere == pytest.approx(1 / 3, abs=1e-6)


def test_cadence_hash_and_packet_rejects_leaks(open_batch):
    root, cadence, run = open_batch
    assert truth.load_cadence(cadence) == OFFSETS_MS
    changed = read_json(cadence)
    changed["geometry"][0]["t"] += 1
    wrong = root / "wrong-cadence.json"
    write_json(wrong, changed)
    with pytest.raises(ValueError, match="cadence fingerprint"):
        truth.load_cadence(wrong)
    packet = read_json(run / "input.json")[0]
    with pytest.raises(ValueError, match="forbidden"):
        decoder.packet_arrays({**packet, "truth_branch": "north"})
    covariance = np.asarray(packet["covariance"])
    covariance[0, 0] = -1
    with pytest.raises(ValueError, match="positive definite"):
        decoder.packet_arrays({**packet, "covariance": covariance.tolist()})


def test_geometry_gate_and_refinement_on_open_example(open_batch):
    _, _, run = open_batch
    ref = read_json(run / "private" / "reference.json")
    preflight = ref["preflight"]
    assert preflight["map_rms"] >= 0.04
    assert preflight["exact_max_abs"] <= 1e-10
    assert 0.05 <= preflight["near_d"] <= 0.5
    assert len(preflight["positive"]) == 2
    assert all(row["distance"] >= 5 and abs(row["phase_deg"]) >= 35 for row in preflight["positive"])
    first = next(row for row in ref["entries"] if row["case"] == "near")
    packet = next(row for row in read_json(run / "input.json") if row["id"] == first["id"])
    coarse = decoder.decode_packet(packet)
    refined = decoder.decode_packet(packet, shape=(16, 36))
    turns, _, _, _, lower = decoder.packet_arrays(packet)
    base_phase = [physics.harmonic_phase(turns, row["base_curve"], lower)["degrees"]
                  for row in (coarse, refined)]
    assert abs(physics.circular_delta(*base_phase)) <= truth.LIMITS["refined_phase_deg"]
    assert np.linalg.norm(physics.whiten(lower, np.array(coarse["base_curve"]) - refined["base_curve"])) < 1
    cache = {}
    both = {"hemisphere": "both_compatible"}
    for row in (coarse, refined):
        assert validation.score_ambiguity(packet, row, both, first, cache, ref["settings"])["success"]
    categorical = validation.score_ambiguity(packet, coarse, {"hemisphere": "north"}, first, cache, ref["settings"])
    assert categorical["categorical_hemisphere"] and not categorical["success"]


def test_validator_rejects_identical_maps_and_undetermined_positive():
    shape = (2, 1)
    operator = np.array([[0.5, 0.5]])
    flux, lower, contrast = np.array([0.5]), np.eye(1), np.array([1, -1])
    north = [[0.8], [0.2]]
    south = [[0.2], [0.8]]
    assert validation.evaluate_witness([north, south], flux, lower, operator, contrast, shape)
    assert validation.evaluate_witness([north, north], flux, lower, operator, contrast, shape) is None
    old = {"degrees": 330, "interval_offsets_deg": [-5, 5]}
    new = {"degrees": 20, "interval_offsets_deg": [-5, 5]}
    assert validation.score_shift(old, new, 50)["success"]
    assert not validation.score_shift(old, {**new, "interval_offsets_deg": None}, 50)["success"]
    assert not validation.score_shift(old, new, -50)["success"]


def test_freeze_precedes_reference_and_replays_offline(open_batch, monkeypatch, capsys):
    root, cadence, run = open_batch
    replay = root / "replay"
    private = run / "private"
    registration = read_json(run / "registration.json")
    original_open = Path.open
    revealed = []

    def checked_open(path, *args, **kwargs):
        if path.is_relative_to(private):
            assert (run / "opened.json").is_file(), "private data accessed before validation gate"
            revealed.append(path.name)
        return original_open(path, *args, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("offline reflected experiment attempted HDF5 or network I/O")

    monkeypatch.setattr(Path, "open", checked_open)
    monkeypatch.setattr(epic_data.h5py, "File", forbidden)
    monkeypatch.setattr(epic_data, "urlopen", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    assert main(["reflected", "decode", "--run-dir", str(run), "--mode", "blind"]) == 1
    assert "blind requires verified" in capsys.readouterr().err
    with pytest.raises(ValueError, match="must be frozen"):
        experiment.evaluate(run)
    commit = experiment.decode(run)
    assert commit["registration_sha256"] == digest(run / "registration.json")
    assert digest(run / "input.json") == registration["input_sha256"]
    assert not revealed
    interpretation = run / "snapshot" / "interpretation.json"
    original = interpretation.read_bytes()
    interpretation.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="snapshot.*changed"):
        experiment.evaluate(run)
    assert not revealed
    assert not (run / "opened.json").exists()
    interpretation.write_bytes(original)
    metrics = experiment.evaluate(run)
    assert metrics["passed"]
    assert all(count >= 7 for count in metrics["counts"].values())
    assert len(metrics["rows"]) == 24
    assert read_json(run / "opened.json")["opened_utc"] >= commit["frozen_utc"]
    assert "reference.json" in revealed
    cadence.rename(root / "cadence-moved.json")
    evidence = experiment.replay(run, replay)
    assert evidence["passed"]
    assert all(evidence["snapshot_byte_identical"].values())
    assert evidence["demo_byte_identical"]
