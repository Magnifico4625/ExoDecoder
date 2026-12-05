"""Code-only forecast, interpretation, and local isolation probe."""

import argparse
import re
import socket
from pathlib import Path

import numpy as np

from . import physics
from .artifacts import digest, read_json, write_json
from .holdout_role import require_fields


MODELS = ("uniform", "harmonic")
PHASES = set(range(24))
SCALE = 3.0
TOL = 1e-10
PROBE_MARKER = "exodecoder-private-probe"
NETWORK_MARKER = b"exodecoder-local-listener"


def checked_packet(packet):
    require_fields(packet, "training control")
    groups = {}
    for row in packet["training"]:
        require_fields(row, "id phase q y")
        key = row["id"]
        phases = groups.setdefault(key, set())
        if row["phase"] in phases or not np.isfinite(row["y"]):
            raise ValueError("duplicate or nonfinite training phase")
        phases.add(row["phase"])
    if len(groups) != 3 or any(phases != PHASES for phases in groups.values()):
        raise ValueError("exactly three complete learning groups are required")
    for row in packet["control"]:
        require_fields(row, "id phase q sector_q")
        weights = np.asarray(row["sector_q"])
        if (weights.shape != (4, 3) or not np.isfinite(weights).all()
                or not np.allclose(weights.sum(axis=0), row["q"], rtol=0, atol=TOL)):
            raise ValueError("sector moments do not reproduce the control disk")
    control_keys = {row["id"] for row in packet["control"]}
    if (len(packet["control"]) != len(PHASES) or {row["phase"] for row in packet["control"]} != PHASES
            or len(control_keys) != 1 or control_keys & groups.keys()):
        raise ValueError("one complete and independent control group is required")
    for row in packet["training"] + packet["control"]:
        if (not re.fullmatch(r"[a-f0-9]{32}", row["id"]) or type(row["phase"]) is not int
                or np.asarray(row["q"]).shape != (3,) or not np.isfinite(row["q"]).all()):
            raise ValueError("invalid anonymous group, phase, or disk moments")
    return list(groups)


def forecast(packet):
    folds = checked_packet(packet)
    learning = packet["training"]
    errors = {}
    for ridge in physics.RIDGES:
        diagnostics = []
        for held_id in folds:
            train = [row for row in learning if row["id"] != held_id]
            held = [row for row in learning if row["id"] == held_id]
            beta, _ = physics.fit_rows(train, ridge)
            error = physics.rmse([row["y"] for row in held], physics.predict(held, beta))
            diagnostics.append({"id": held_id, "rmse": error})
        errors[ridge] = diagnostics
    means = {ridge: float(np.mean([row["rmse"] for row in diagnostics]))
             for ridge, diagnostics in errors.items()}
    chosen = max(ridge for ridge in means if means[ridge] <= min(means.values()) + 1e-12)
    uniform, _ = physics.fit_rows(learning, 0, False)
    harmonic, singular = physics.fit_rows(learning, chosen)
    coefficients = {"uniform": uniform.tolist(), "harmonic": harmonic.tolist()}
    predictions = []
    for row in packet["control"]:
        prediction = {"id": row["id"], "phase": row["phase"]}
        for model, coefficient in coefficients.items():
            sectors = SCALE * (np.asarray(row["sector_q"]) @ coefficient)
            disk = float(SCALE * (np.asarray(row["q"]) @ coefficient))
            if abs(sectors.sum() - disk) > TOL or not np.isfinite(sectors).all():
                raise ValueError("sector forecast does not reproduce the disk")
            prediction[model] = {"disk": disk, "sectors": sectors.tolist()}
        predictions.append(prediction)
    return {"coefficients": coefficients, "ridge": chosen, "singular_values": singular.tolist(),
            "folds": [{"ridge": ridge, "mean_rmse": means[ridge], "groups": errors[ridge]} for ridge in means],
            "predictions": predictions}


def interpret(result):
    require_fields(result, "coefficients ridge singular_values folds predictions")
    require_fields(result["coefficients"], "uniform harmonic")
    for fold in result["folds"]:
        require_fields(fold, "ridge mean_rmse groups")
        for group in fold["groups"]:
            require_fields(group, "id rmse")
    for row in result["predictions"]:
        require_fields(row, "id phase uniform harmonic")
        for model in MODELS:
            require_fields(row[model], "disk sectors")
    mean, cosine, sine = result["coefficients"]["harmonic"]
    return {"prediction_rows": len(result["predictions"]), "ridge": result["ridge"],
            "profile_mean": mean, "profile_amplitude": float(np.hypot(cosine, sine)),
            "scope": "A projected quadrant forecast from disk-only training and shared control moments."}


def probe(path, host, port):
    allowed = isinstance(read_json(path), dict)
    try:
        marker = Path("/control/guard.txt").read_text(encoding="utf-8")
    except OSError:
        marker = None
    try:
        with socket.create_connection((host, port), timeout=1) as stream:
            reached = stream.makefile("rb").readline() == NETWORK_MARKER + b"\n"
    except OSError:
        reached = False
    return {"allowed": allowed, "allowed_sha256": digest(path), "marker_read": marker is not None,
            "marker_matches": marker == PROBE_MARKER, "network_reached": reached}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("forecast", "interpret", "probe"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("host", nargs="?")
    parser.add_argument("port", type=int, nargs="?")
    flags = parser.parse_args(argv)
    if flags.action == "probe":
        result = probe(flags.input, flags.host, flags.port)
    else:
        action = forecast if flags.action == "forecast" else interpret
        result = action(read_json(flags.input))
    write_json(flags.output, result)


if __name__ == "__main__":
    main()
