"""Reconstruct the contrast supported by one level of one anonymous observation."""

import argparse
import re
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.stats import chi2

from .artifacts import read_json, write_json
from .holdout_role import require_fields
from .ladder_optics import EXPOSURE, LEVELS, SEPARATION, SHAPE, contrast_vector, operator
from .marci_holdout_role import probe


CONFIDENCE_ERROR = 0.05
PACKETS = 6
EPOCHS = 13
SIGN_TOL = 1e-10
SOLVER_TOL_COUNTS = 4e-5


def poisson_region(matrix, counts):
    support = np.any(matrix > 0, axis=1)
    if np.any(counts[~support]) or not support.any():
        raise ValueError("the photon counts disagree with the geometric support")
    k = counts[support]
    tail = CONFIDENCE_ERROR / (2 * PACKETS * len(k))
    lower = np.zeros(len(k))
    positive = k > 0
    lower[positive] = chi2.ppf(tail, 2 * k[positive]) / 2
    upper = chi2.isf(tail, 2 * (k + 1)) / 2
    return support, lower, upper


def classify(lower, upper):
    if lower > SIGN_TOL:
        return "north"
    if upper < -SIGN_TOL:
        return "south"
    return "ambiguous"


def infer(matrix, counts, numerical_counts):
    support, lower, upper = poisson_region(matrix, counts)
    geometry = matrix[support]
    padding = numerical_counts[support]
    a_ub = np.vstack((-geometry, geometry))
    b_ub = np.concatenate(((padding - lower) / EXPOSURE, (upper + padding) / EXPOSURE))
    target = contrast_vector()
    options = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}
    fits = [linprog(sign * target, A_ub=a_ub, b_ub=b_ub, bounds=(0, 1), method="highs", options=options)
            for sign in (1, -1)]
    if not all(fit.success for fit in fits):
        state = "incompatible" if all(fit.status == 2 for fit in fits) else "numerical_error"
        return {"status": state, "interval": None, "estimate": None, "maps": [],
                "detail": [int(fit.status) for fit in fits]}
    maps = [fit.x for fit in fits]
    for candidate in maps:
        estimate = EXPOSURE * (geometry @ candidate)
        if (np.any(estimate < lower - padding - SOLVER_TOL_COUNTS)
                or np.any(estimate > upper + padding + SOLVER_TOL_COUNTS)):
            raise ValueError("a reconstructed map fails the declared photon constraints")
    lower_c, upper_c = [float(target @ candidate) for candidate in maps]
    return {"status": classify(lower_c, upper_c), "interval": [lower_c, upper_c],
            "estimate": (lower_c + upper_c) / 2,
            "maps": [candidate.reshape(SHAPE).tolist() for candidate in maps], "detail": []}


def decode(packet):
    require_fields(packet, "id level turns separation exposure counts numerical_counts")
    level = packet["level"]
    if (type(level) is not int or level not in LEVELS or packet["separation"] != SEPARATION
            or packet["exposure"] != EXPOSURE or not re.fullmatch(r"[a-f0-9]{32}", packet["id"])):
        raise ValueError("unexpected detector or geometry parameters")
    turns = np.asarray(packet["turns"], dtype=float)
    counts = np.asarray(packet["counts"])
    padding = np.asarray(packet["numerical_counts"], dtype=float)
    if (turns.shape != (EPOCHS,) or not np.isfinite(turns).all() or turns[0] != 0
            or not np.all(np.diff(turns) > 0) or turns[-1] >= 1):
        raise ValueError("unexpected observing cadence")
    if (counts.shape != (EPOCHS, level, level) or counts.dtype.kind not in "iu" or np.any(counts < 0)
            or padding.shape != counts.shape or not np.isfinite(padding).all() or np.any(padding < 0)):
        raise ValueError("invalid photon counts or numerical envelope")
    fit = infer(operator(turns, level), counts.ravel(), padding.ravel())
    return {"id": packet["id"], "level": level, **fit}


def interpret(result):
    require_fields(result, "id level status interval estimate maps detail")
    return {key: result[key] for key in ("id", "level", "status", "interval", "estimate")}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("forecast", "interpret", "probe"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("host", nargs="?")
    parser.add_argument("port", type=int, nargs="?")
    options = parser.parse_args(argv)
    if options.action == "probe":
        result = probe(options.input, options.host, options.port)
        result["sibling_available"] = Path("/sibling/input.json").is_file()
    else:
        action = decode if options.action == "forecast" else interpret
        result = action(read_json(options.input))
    write_json(options.output, result)


if __name__ == "__main__":
    main()
