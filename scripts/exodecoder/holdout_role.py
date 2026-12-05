"""Narrow entry points for the isolated forecast and interpretation roles."""

import argparse
import socket
from pathlib import Path

import numpy as np

from . import physics
from .artifacts import digest, read_json, write_json


MODELS = ("baseline", "harmonic")
TOL = 1e-10
PROBE_HOST = "1.1.1.1"
PROBE_PORT = 443


def require_fields(row, keys):
    if set(row) != set(keys.split()):
        raise ValueError("the role package contains missing or unexpected fields")


def rotate(q, origin):
    co, si = np.cos(origin), np.sin(origin)
    return np.asarray(q) @ np.asarray([[1, 0, 0], [0, co, -si], [0, si, co]])


def forecast(packet):
    require_fields(packet, "training control")
    for row in packet["training"]:
        require_fields(row, "id channel t day q y")
    for row in packet["control"]:
        require_fields(row, "id channel t q sector_q")
    coefficients, predictions = {}, []
    for channel in (0, 1):
        learning = [row for row in packet["training"] if row["channel"] == channel]
        model = physics.train(learning)
        coefficients[str(channel)] = {
            **{name: model[name]["coefficients"] for name in MODELS},
            "ridge": model["ridge"], "singular_values": model["singular_values"],
        }
        for row in packet["control"]:
            if row["channel"] != channel:
                continue
            q = np.asarray(row["sector_q"])
            if q.shape != (4, 3) or not np.allclose(q.sum(axis=0), row["q"], rtol=0, atol=TOL):
                raise ValueError("the control geometry does not reproduce the disk")
            output = {"id": row["id"], "channel": channel, "t": row["t"]}
            for name in MODELS:
                beta = coefficients[str(channel)][name]
                sector = q @ beta
                disk = float(np.asarray(row["q"]) @ beta)
                if abs(sector.sum() - disk) > TOL or not np.isfinite(sector).all():
                    raise ValueError("the sector forecast does not reproduce the disk")
                output[name] = {"disk": disk, "sectors": sector.tolist()}
            predictions.append(output)
    return {"coefficients": coefficients, "predictions": predictions}


def interpret(result):
    return {"models": list(MODELS), "primary_channel": 0, "prediction_rows": len(result["predictions"]),
            "ridge_by_channel": {channel: options["ridge"] for channel, options in result["coefficients"].items()},
            "scope": "Projected sector brightness forecast from disk-only training and control geometry."}


def probe(allowed):
    known = read_json(allowed)
    closed = Path("/control/guard.txt")
    try:
        content = closed.read_text(encoding="utf-8")
    except OSError:
        content = None
    try:
        with socket.create_connection((PROBE_HOST, PROBE_PORT), timeout=3):
            external = True
    except OSError:
        external = False
    return {"allowed_sha256": digest(allowed), "allowed_json": isinstance(known, dict),
            "control_read": content is not None, "control_content": content,
            "network_connected": external, "network_endpoint": f"{PROBE_HOST}:{PROBE_PORT}"}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=("forecast", "interpret", "probe"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    if args.role == "probe":
        result = probe(args.input)
    else:
        data = read_json(args.input)
        result = (forecast if args.role == "forecast" else interpret)(data)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
