"""Staged, offline CLI for the first 0B development experiment."""

import json
import secrets
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import reflected_decoder as decoder
from . import reflected_physics, reflected_truth as truth, reflected_validation as validation
from .artifacts import digest, encoded, hexdigest, read_json, write_json


DEFAULT_RUN = Path("data/reflected-map-identifiability")
DEFAULT_CADENCE = Path("data/earth-epic-0a-replication/windows/2026-02-01/model-input.json")
EXAMPLE_SEED = 202612030
SNAPSHOT = ("decoded.json", "interpretation.json")
MODULES = (decoder, reflected_physics, truth, validation)


def code_stamp():
    paths = [Path(module.__file__) for module in MODULES] + [Path(__file__)]
    return hexdigest(encoded({path.name: digest(path) for path in paths}))


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def locked(run):
    run.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(run / "gate.sqlite3", timeout=30)) as session, session:
        session.execute("BEGIN IMMEDIATE")
        yield


def commit(path, value):
    """Keep an existing commitment and detect incompatible retries."""
    if path.exists():
        if path.read_bytes() != encoded(value):
            raise ValueError(f"{path.name}: differs from the previously committed artifact")
        return digest(path)
    return write_json(path, value)


def generate_batch(configuration, noiseless):
    turns = np.asarray(configuration["offsets_ms"]) / (1000 * reflected_physics.PERIOD_S)
    settings = configuration["settings"]
    exact, near, covariance, exact_curves, near_curves, preflight = noiseless
    lower = np.linalg.cholesky(covariance)
    rng = np.random.default_rng(configuration["noise_seed"])
    ids = np.random.default_rng(configuration["id_seed"])
    packets, reference = [], []

    def add(case, branch, sightlines, clean, unshifted_id=None):
        packet_id = ids.bytes(16).hex()
        sun, observer = sightlines
        measurement = clean + lower @ rng.standard_normal(len(turns))
        packets.append({
            "id": packet_id, "channel": 0, "turns": turns.tolist(), "sun": sun.tolist(),
            "observer": observer.tolist(), "units": decoder.UNITS,
            "flux": measurement.tolist(), "covariance": covariance.tolist(),
        })
        reference.append({"id": packet_id, "case": case, "branch": branch, "clean": clean.tolist(),
                          "unshifted_id": unshifted_id})
        return packet_id

    for realization in range(truth.LIMITS["realizations"]):
        branch = realization % 2
        add("exact", branch, exact, exact_curves[branch])
        original = add("near", branch, near, near_curves[branch])
        add("positive", branch, near, near_curves[branch + 2], original)
    return sorted(packets, key=lambda packet: packet["id"]), {
        "entries": reference, "settings": settings, "preflight": preflight,
        "near_pair_clean": near_curves[:2].tolist(),
    }


def prepare(run, cadence, open_example):
    offsets = truth.load_cadence(cadence)
    configuration_path = run / "private" / "configuration.json"
    configuration = {
        "offsets_ms": offsets, "cadence_source_sha256": digest(cadence), "open_example": open_example,
        "code_sha256": code_stamp(), "limits": truth.LIMITS, "method": decoder.METHOD,
    }
    if configuration_path.exists():
        saved = read_json(configuration_path)
        if any(saved[key] != value for key, value in configuration.items()):
            raise ValueError("configuration or cadence source changed; use a new run directory")
        configuration = saved
    else:
        seed = EXAMPLE_SEED if open_example else secrets.randbits(128)
        configuration.update(settings=truth.settings_for(seed, open_example),
                             noise_seed=seed + 1, id_seed=seed + 2, preregistered_utc=now())
        commit(configuration_path, configuration)
    turns = np.asarray(offsets) / (1000 * reflected_physics.PERIOD_S)
    noiseless = truth.synthesize(turns, configuration["settings"])
    preflight_stamp = commit(run / "private" / "preflight.json", noiseless[-1])
    packets, reference = generate_batch(configuration, noiseless)
    reference_stamp = commit(run / "private" / "reference.json", reference)
    registration = {
        "mode": "development", "open_example": open_example, "code_sha256": configuration["code_sha256"],
        "registered_utc": configuration["preregistered_utc"], "cadence_sha256": truth.CADENCE,
        "configuration_sha256": digest(configuration_path), "preflight_sha256": preflight_stamp,
        "reference_sha256": reference_stamp,
        "input_sha256": hexdigest(encoded(packets)), "packets": len(packets),
    }
    commit(run / "registration.json", registration)
    commit(run / "input.json", packets)
    return registration


def registered_input(run):
    receipt = read_json(run / "registration.json")
    if receipt["code_sha256"] != code_stamp():
        raise ValueError("the version of the experiment differs from the preregistered version")
    packets = read_json(run / "input.json")
    if len(packets) != receipt["packets"]:
        raise ValueError("the reflected package has an unexpected number of entries")
    ids = []
    for packet in packets:
        decoder.packet_arrays(packet)
        ids.append(packet["id"])
    if len(set(ids)) != len(ids) or digest(run / "input.json") != receipt["input_sha256"]:
        raise ValueError("the reflected package differs from the preregistered input")
    return receipt, packets


def frozen(run):
    snapshot = run / "snapshot"
    path = snapshot / "freeze.json"
    if not path.is_file():
        raise ValueError("the reflected result must be frozen before opening the reference")
    freeze = read_json(path)
    if set(freeze["output_sha256"]) != set(SNAPSHOT) or not all(
        (snapshot / name).is_file() and digest(snapshot / name) == stamp
        for name, stamp in freeze["output_sha256"].items()
    ):
        raise ValueError("the frozen reflected snapshot is missing an output or has changed")
    if digest(run / "registration.json") != freeze["registration_sha256"]:
        raise ValueError("preregistration changed after the reflected result was frozen")
    return freeze


def decode(run):
    _, packets = registered_input(run)
    snapshot = run / "snapshot"
    if (snapshot / "freeze.json").exists():
        return frozen(run)
    decoded = [decoder.decode_packet(packet) for packet in packets]
    decoded_stamp = commit(snapshot / "decoded.json", decoded)
    notes = decoder.interpret(read_json(snapshot / "decoded.json"))
    notes_stamp = commit(snapshot / "interpretation.json", notes)
    freeze = {
        "frozen_utc": now(), "registration_sha256": digest(run / "registration.json"),
        "output_sha256": {"decoded.json": decoded_stamp, "interpretation.json": notes_stamp},
    }
    commit(snapshot / "freeze.json", freeze)
    return freeze


def evaluate(run, reference_run=None):
    freeze = frozen(run)
    receipt, packets = registered_input(run)
    snapshot = run / "snapshot"
    reference_dir = (reference_run or run) / "private"
    opening_path = run / "opened.json"
    opening = {"freeze_sha256": digest(snapshot / "freeze.json"), "reference_sha256": receipt["reference_sha256"]}
    if opening_path.exists():
        recorded = read_json(opening_path)
        if any(recorded[key] != value for key, value in opening.items()):
            raise ValueError("the control was opened with a different snapshot or reference")
        opening = recorded
    else:
        opening["opened_utc"] = now()
        commit(opening_path, opening)
    if digest(reference_dir / "configuration.json") != receipt["configuration_sha256"]:
        raise ValueError("the closed reflected configuration differs from its registration")
    if digest(reference_dir / "preflight.json") != receipt["preflight_sha256"]:
        raise ValueError("the closed reflected preflight differs from its registration")
    if digest(reference_dir / "reference.json") != opening["reference_sha256"]:
        raise ValueError("the closed reflected reference differs from its registration")
    reference = read_json(reference_dir / "reference.json")
    decoded = read_json(snapshot / "decoded.json")
    interpretation = read_json(snapshot / "interpretation.json")
    metrics = validation.score_all(packets, decoded, interpretation, reference)
    result = run / "result"
    result.mkdir(exist_ok=True)
    validation.demo(result / "demo.png", metrics, packets, reference)
    validation.report(result / "report.md", metrics, freeze, opening, receipt)
    commit(result / "metrics.json", metrics)
    return metrics


def compare(original, repeated, limit, key="metrics"):
    if isinstance(original, float) and isinstance(repeated, (float, int)):
        if abs(original - repeated) <= limit:
            return
    elif isinstance(original, list) and isinstance(repeated, list) and len(original) == len(repeated):
        for index, (first, second) in enumerate(zip(original, repeated, strict=True)):
            compare(first, second, limit, f"{key}[{index}]")
        return
    elif isinstance(original, dict) and isinstance(repeated, dict) and original.keys() == repeated.keys():
        for name, value in original.items():
            compare(value, repeated[name], limit, f"{key}.{name}")
        return
    elif type(original) is type(repeated) and original == repeated:
        return
    raise ValueError(f"offline repeat differs at {key}")


def replay(run, output):
    if output == run or output.is_relative_to(run) or run.is_relative_to(output):
        raise ValueError("reflected replay requires a separate directory")
    original = read_json(run / "result" / "metrics.json")
    frozen(run)
    receipt, packets = registered_input(run)
    with locked(output):
        commit(output / "registration.json", receipt)
        commit(output / "input.json", packets)
        decode(output)
        metrics = evaluate(output, reference_run=run)
        limit = truth.LIMITS["replay_absolute"]
        compare(original, metrics, limit)
        for name in SNAPSHOT:
            compare(read_json(run / "snapshot" / name), read_json(output / "snapshot" / name), limit, name)
        replay_evidence = {
            "passed": metrics["passed"], "counts": metrics["counts"], "agreement_absolute": limit,
            "snapshot_byte_identical": {name: digest(run / "snapshot" / name) == digest(output / "snapshot" / name)
                                        for name in SNAPSHOT},
            "demo_byte_identical": digest(run / "result" / "demo.png") == digest(output / "result" / "demo.png"),
        }
        commit(output / "result" / "replay.json", replay_evidence)
        return replay_evidence


def add_arguments(parser):
    commands = parser.add_subparsers(dest="reflection_stage", required=True)
    for action in ("prepare", "decode", "evaluate", "replay"):
        sub = commands.add_parser(action)
        sub.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
        sub.add_argument("--mode", choices=("development", "blind"), default="development")
        if action == "prepare":
            sub.add_argument("--cadence", type=Path, default=DEFAULT_CADENCE)
            sub.add_argument("--open-example", action="store_true")
        if action == "replay":
            sub.add_argument("--output", type=Path, required=True)


def execute(options):
    if options.mode == "blind":
        raise ValueError("blind requires verified file and network isolation for decoder and interpreter")
    run = options.run_dir.resolve()
    with locked(run):
        if options.reflection_stage == "prepare":
            result = prepare(run, options.cadence.resolve(), options.open_example)
        elif options.reflection_stage == "decode":
            result = decode(run)
        elif options.reflection_stage == "evaluate":
            metrics = evaluate(run)
            result = {key: metrics[key] for key in ("mode", "passed", "counts", "preflight")}
        else:
            result = replay(run, options.output.resolve())
    print(json.dumps(result, indent=2))
