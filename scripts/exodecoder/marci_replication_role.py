"""Apply the two frozen models to three anonymous MARCI mosaics."""

import argparse
import re
from pathlib import Path

import numpy as np

from .artifacts import read_json, write_json
from .holdout_role import require_fields
from .marci_holdout_role import MODELS, PHASES, SCALE, TOL, probe


RIDGE = 0.001


def checked_coefficients(value):
    require_fields(value, "coefficients ridge")
    require_fields(value["coefficients"], "uniform harmonic")
    if value["ridge"] != RIDGE:
        raise ValueError("the ridge differs from the frozen fit")
    for model in MODELS:
        beta = np.asarray(value["coefficients"][model], dtype=float)
        if beta.shape != (3,) or not np.isfinite(beta).all():
            raise ValueError("invalid frozen coefficient vector")
        level, cosine, sine = beta
        if (not 0 <= level <= 1 or np.hypot(cosine, sine) > min(level, 1 - level) + 1e-8
                or (model == "uniform" and (cosine != 0 or sine != 0))):
            raise ValueError("the frozen profile violates its physical bounds")


def phase_keys(rows):
    groups = {}
    for row in rows:
        key, phase = row["id"], row["phase"]
        if not re.fullmatch(r"[a-f0-9]{32}", key) or type(phase) is not int:
            raise ValueError("invalid anonymous group or phase")
        phases = groups.setdefault(key, set())
        if phase in phases:
            raise ValueError("duplicate anonymous phase")
        phases.add(phase)
    if len(groups) != 3 or any(phases != PHASES for phases in groups.values()):
        raise ValueError("all 72 phases of the three mosaics are required")
    return {(key, phase) for key, phases in groups.items() for phase in phases}


def checked_packet(packet):
    require_fields(packet, "model control")
    checked_coefficients(packet["model"])
    for row in packet["control"]:
        require_fields(row, "id phase q sector_q")
        q = np.asarray(row["q"], dtype=float)
        sectors = np.asarray(row["sector_q"], dtype=float)
        if (q.shape != (3,) or sectors.shape != (4, 3) or not np.isfinite(q).all()
                or not np.isfinite(sectors).all() or not np.allclose(q, sectors.sum(axis=0), rtol=0, atol=TOL)):
            raise ValueError("sector moments do not reproduce the independent disk")
    return phase_keys(packet["control"])


def checked_forecast(forecast):
    require_fields(forecast, "model predictions")
    checked_coefficients(forecast["model"])
    for row in forecast["predictions"]:
        require_fields(row, "id phase uniform harmonic")
        for model in MODELS:
            values = row[model]
            require_fields(values, "disk sectors")
            sectors = np.asarray(values["sectors"], dtype=float)
            if (sectors.shape != (4,) or not np.isfinite(sectors).all() or not np.isfinite(values["disk"])
                    or abs(sectors.sum() - values["disk"]) > TOL):
                raise ValueError("sector forecast does not reproduce the independent disk")
    return phase_keys(forecast["predictions"])


def predict(packet):
    checked_packet(packet)
    predictions = []
    for row in packet["control"]:
        prediction = {"id": row["id"], "phase": row["phase"]}
        for model, beta in packet["model"]["coefficients"].items():
            prediction[model] = {
                "disk": float(SCALE * (np.asarray(row["q"]) @ beta)),
                "sectors": (SCALE * (np.asarray(row["sector_q"]) @ beta)).tolist(),
            }
        predictions.append(prediction)
    result = {"model": packet["model"], "predictions": predictions}
    checked_forecast(result)
    return result


def interpret(result):
    keys = checked_forecast(result)
    return {"mosaics": len({key for key, _ in keys}), "prediction_rows": len(keys),
            "ridge": result["model"]["ridge"],
            "scope": "Fixed-model projected quadrant forecasts from geometry. Each group is one control sol."}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("forecast", "interpret", "probe"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("host", nargs="?")
    parser.add_argument("port", type=int, nargs="?")
    opts = parser.parse_args(argv)
    if opts.action == "probe":
        result = probe(opts.input, opts.host, opts.port)
    else:
        action = predict if opts.action == "forecast" else interpret
        result = action(read_json(opts.input))
    write_json(opts.output, result)


if __name__ == "__main__":
    main()
