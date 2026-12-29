"""Reproduce the open 4x4 hemisphere contrast experiment."""

import csv
import io
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from scipy.optimize import linprog

from . import ladder_optics as optics, ladder_role as ladder, ladder_study as study
from .artifacts import digest, hexdigest
from .marci_archive import exclusive_operation
from .sector_forward import keep


ROOT = Path("data/reflected-4x4-sensitivity")
CARDS = ("spot_north", "spot_south", "gradient_north", "gradient_south", "null")
FACTORS = (1, 10, 100)
TRIALS = 100
REQUIRED = 90
SEED = 20261206
CONTRAST = 0.0245
SIGN_MARGIN = 1e-7
FEASIBILITY = 2e-9
ORDERS = (optics.DECODER_ORDER, optics.REFERENCE_ORDER, 2 * optics.REFERENCE_ORDER)
OPERATORS = ("decoder", "projection", "projection_refined")
FILES = ("protocol.json", "geometry.json", "noiseless.json", "trials.csv", "summary.json", "report.md", "sensitivity.png")


def mean_contrast(values):
    south, north = np.split(np.asarray(values).reshape(optics.SHAPE), 2)
    return float(north.mean() - south.mean())


def open_maps():
    rows, cols = optics.SHAPE
    u = -1 + (2 * np.arange(rows) + 1)[:, None] / rows
    longitude = np.pi * (-1 + (2 * np.arange(cols) + 1)[None, :] / cols)
    radius = np.sqrt(1 - u**2)
    base = 0.45 + 0.07 * radius * np.cos(longitude - np.deg2rad(40))
    center_lat = np.deg2rad(35)
    dot = u * np.sin(center_lat) + radius * np.cos(center_lat) * np.cos(longitude + np.deg2rad(60))
    distance = np.arccos(np.clip(dot, -1, 1))
    spot = np.exp(-0.5 * (distance / np.deg2rad(20))**2)
    gradient = np.broadcast_to(u, optics.SHAPE)
    maps = {}
    for fields, pattern in ((CARDS[:2], spot), (CARDS[2:4], gradient)):
        north = base + (CONTRAST / mean_contrast(pattern)) * pattern
        maps[fields[0]], maps[fields[1]] = north.ravel(), north[::-1].ravel()
    maps["null"] = base.ravel()
    expected = (CONTRAST, -CONTRAST, CONTRAST, -CONTRAST, 0)
    for card, target in zip(CARDS, expected, strict=True):
        if (np.any(maps[card] < 0) or np.any(maps[card] > 1)
                or abs(mean_contrast(maps[card]) - target) > 1e-12):
            raise ValueError(f"{card}: open map failed the albedo or contrast check")
    return maps


def register(root):
    turns = study.observing_turns(study.CADENCE_PATH)
    maps = open_maps()
    protocol = {
        "mode": "development", "cadence_sha256": study.CADENCE, "turns": turns,
        "levels": [1, 4], "shape": list(optics.SHAPE), "phase_degrees": optics.SEPARATION,
        "half_field_in_radii": optics.HALF_FIELD, "orders": dict(zip(OPERATORS, ORDERS, strict=True)),
        "models": {card: {"contrast": mean_contrast(values), "albedo": values.reshape(optics.SHAPE).tolist(),
                          "sha256": hexdigest(values.astype("<f8").tobytes())}
                   for card, values in maps.items()},
        "map_order": list(CARDS), "exposure_factors": list(FACTORS), "base_exposure": optics.EXPOSURE,
        "random": {"generator": "PCG64", "seed": SEED, "repeats": TRIALS},
        "success_count": REQUIRED, "confidence_error": ladder.CONFIDENCE_ERROR, "multiplicity": ladder.PACKETS,
        "exact_sign_margin": SIGN_MARGIN, "solver_feasibility_in_row_units": FEASIBILITY,
        "integration_floor_flux": study.INTEGRATION_FLOOR_COUNTS / optics.EXPOSURE,
        "software": {"numpy": np.__version__, "scipy": scipy.__version__},
        "code": {Path(module.__file__).name: digest(Path(module.__file__)) for module in (optics, ladder, study)},
    }
    keep(root / "protocol.json", protocol)
    return turns, maps


def geometry(root, turns, maps):
    matrices, allowances, records = {}, {}, {}
    uniform = np.full(np.prod(optics.SHAPE), 0.5)
    for level in (1, 4):
        stack = [optics.operator(turns, level, order=order, projected=(index != 0))
                 for index, order in enumerate(ORDERS)]
        coarse, reference, refined = stack
        padding = (np.abs(coarse - refined).sum(axis=1) + 2 * np.abs(reference - refined).sum(axis=1)
                   + study.INTEGRATION_FLOOR_COUNTS / optics.EXPOSURE)
        analytic = []
        mirror_error = []
        for index, (order, matrix) in enumerate(zip(ORDERS, stack, strict=True)):
            full = optics.operator([0], level, separation=0, order=order, projected=(index != 0))
            analytic.append(float((full @ uniform).sum()))
            if abs(analytic[-1] - 1 / 3) > optics.PHYSICAL_TOL:
                raise ValueError("the operator failed the uniform full-phase normalization")
            for north, south in (CARDS[:2], CARDS[2:4]):
                reflected = (matrix @ maps[south]).reshape(-1, level, level)[:, ::-1, :]
                measured = (matrix @ maps[north]).reshape(-1, level, level)
                mirror_error.append(float(np.max(np.abs(measured - reflected))))
                if mirror_error[-1] > study.MIRROR_TOL:
                    raise ValueError("the open observations failed the reflection test")
        matrices[level] = stack
        allowances[level] = padding
        records[str(level)] = {"padding_flux": padding.tolist(), "analytic_uniform": analytic,
                               "max_mirror_error": max(mirror_error),
                               "operator_hashes": {name: hexdigest(matrix.tobytes())
                                                   for name, matrix in zip(OPERATORS, stack, strict=True)}}
    keep(root / "geometry.json", records)
    return matrices, allowances


def interval(matrix, lower, upper=None):
    """Linear bounds using row normalization and a separate feasibility check."""
    row_sum = matrix.sum(axis=1)
    if np.any(row_sum <= 0):
        raise ValueError("fit requires active rows with positive geometric weight")
    scaled = matrix / row_sum[:, None]
    target = optics.contrast_vector()
    if upper is None:
        constraints = {"A_eq": scaled, "b_eq": lower / row_sum}
        upper = lower
    else:
        constraints = {"A_ub": np.vstack((-scaled, scaled)),
                       "b_ub": np.concatenate((-lower / row_sum, upper / row_sum))}
    fits = [linprog(sign * target, **constraints, bounds=(0, 1), method="highs",
                    options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9})
            for sign in (1, -1)]
    codes = [fit.status for fit in fits]
    if any(codes):
        return ("incompatible" if codes == [2, 2] else "numerical_error"), None, None, codes
    maps = np.array([fit.x for fit in fits])
    if np.any(maps < -FEASIBILITY) or np.any(maps > 1 + FEASIBILITY):
        return "numerical_error", None, None, ["albedo_bounds"]
    # HiGHS may return values a few ulps outside an active bound.
    maps[maps < 0] = 0
    maps[maps > 1] = 1
    predicted = matrix @ maps.T
    allowance = FEASIBILITY * row_sum
    if (np.any(predicted < (lower - allowance)[:, None])
            or np.any(predicted > (upper + allowance)[:, None])):
        return "numerical_error", None, None, ["primal_feasibility"]
    bounds = [mean_contrast(values) for values in maps]
    if bounds[0] > bounds[1]:
        return "numerical_error", None, None, ["endpoint_order"]
    return ladder.classify(*bounds), bounds, maps, []


def noiseless_case(stack, epsilon, original):
    solutions = {}
    for name, matrix in zip(OPERATORS, stack, strict=True):
        flux = matrix @ original
        active = matrix.sum(axis=1) > 0
        for variant in ("exact", "relaxed"):
            bounds = [flux[active]] if variant == "exact" else [flux[active] - epsilon[active],
                                                               flux[active] + epsilon[active]]
            _, ends, witnesses, codes = interval(matrix[active], *bounds)
            record = {"interval": ends, "diagnostics": codes}
            solutions[f"{name}_{variant}"] = record
            if witnesses is None:
                continue
            budget = epsilon * (1 if variant == "exact" else 2) + FEASIBILITY * matrix.sum(axis=1)
            differences = [((other @ (witnesses - original).T).T).tolist() for other in stack]
            verified = bool(np.all(np.abs(differences) <= budget[None, None, :]))
            record.update({"maps": witnesses.reshape(2, *optics.SHAPE).tolist(),
                           "residual_flux": dict(zip(OPERATORS, differences, strict=True)), "verified": verified,
                           "max_exact_operator_residual": float(np.max(np.abs(matrix @ (witnesses - original).T)))})
    exact = [solutions[f"{name}_exact"] for name in OPERATORS]
    all_fits = list(solutions.values())
    if any(item["interval"] is None or not item["verified"] for item in all_fits):
        status = "numerical_error"
    elif all(item["interval"][0] > SIGN_MARGIN for item in all_fits):
        status = "north"
    elif all(item["interval"][1] < -SIGN_MARGIN for item in all_fits):
        status = "south"
    elif all(item["interval"][0] < -SIGN_MARGIN < SIGN_MARGIN < item["interval"][1] for item in exact):
        status = "both_signs"
    else:
        status = "sensitive"
    return {"status": status, "fits": solutions}


def noiseless(root, maps, matrices, allowances):
    cases = {str(level): {card: noiseless_case(matrices[level], allowances[level], values)
                          for card, values in maps.items() if level == 4 or card != "null"}
             for level in (1, 4)}
    if any(case["status"] != "both_signs" for case in cases["1"].values()):
        raise ValueError("1x1 must retain verified maps of both signs")
    keep(root / "noiseless.json", cases)
    return cases


def photon_interval(matrix, counts, epsilon, exposure):
    active, lower, upper = ladder.poisson_region(matrix, counts)
    pad_counts = epsilon[active] * exposure
    return interval(matrix[active], (lower - pad_counts) / exposure, (upper + pad_counts) / exposure)


def noisy_trials(maps, matrix, reference, epsilon):
    for index, (card, original) in enumerate(maps.items()):
        true_c = mean_contrast(original)
        true_sign = ladder.classify(true_c, true_c)
        expected_flux = reference @ original
        for exposure_index, factor in enumerate(FACTORS):
            exposure = optics.EXPOSURE * factor
            for trial in range(TRIALS):
                seed = np.random.SeedSequence([SEED, index, exposure_index, trial])
                rng = np.random.Generator(np.random.PCG64(seed))
                counts = rng.poisson(expected_flux * exposure)
                sign, bounds, _, detail = photon_interval(matrix, counts, epsilon, exposure)
                low, high = bounds if bounds is not None else (None, None)
                covered = bounds is not None and low - ladder.SIGN_TOL <= true_c <= high + ladder.SIGN_TOL
                confident = sign in ("north", "south")
                yield {"card": card, "factor": factor, "repeat": trial, "exposure": exposure,
                       "photon_total": int(counts.sum()), "counts_sha256": hexdigest(counts.astype("<i8").tobytes()),
                       "contrast": true_c, "lower": low, "upper": high, "status": sign, "covers_truth": bool(covered),
                       "success": bool(covered and confident and sign == true_sign),
                       "false_confident": bool(confident and sign != true_sign), "diagnostics": json.dumps(detail)}


def summarize(rows, exact):
    summary = {}
    for card in CARDS:
        summary[card] = groups = []
        for factor in FACTORS:
            batch = [row for row in rows if row["card"] == card and row["factor"] == factor]
            bounds = [[row["lower"], row["upper"]] for row in batch if row["lower"] is not None]
            groups.append({"factor": factor, "samples": len(batch), "successes": sum(row["success"] for row in batch),
                           "covered": sum(row["covers_truth"] for row in batch),
                           "false_confident": sum(row["false_confident"] for row in batch),
                           "invalid": len(batch) - len(bounds),
                           "quantiles": np.quantile(bounds, [0.1, 0.5, 0.9], axis=0).tolist() if bounds else None,
                           "median_width": float(np.median(np.asarray(bounds) @ [-1, 1])) if bounds else None})
    thresholds = {}
    for north, south in (CARDS[:2], CARDS[2:4]):
        thresholds[north.split("_")[0]] = next((factor for index, factor in enumerate(FACTORS)
                                                if all(group["successes"] >= REQUIRED for card in (north, south)
                                                       for group in summary[card][index:])), None)
    return {"mode": "development", "cases": summary, "thresholds": thresholds,
            "exact_status": {card: case["status"] for card, case in exact["4"].items()}}


def experiment(root, only_noiseless=False):
    turns, maps = register(root)
    matrices, allowances = geometry(root, turns, maps)
    exact = noiseless(root, maps, matrices, allowances)
    if only_noiseless:
        return {card: case["status"] for card, case in exact["4"].items()}
    matrix, _, reference = matrices[4]
    rows = list(noisy_trials(maps, matrix, reference, allowances[4]))
    table = io.StringIO(newline="")
    writer = csv.DictWriter(table, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    (root / "trials.csv").write_bytes(table.getvalue().encode("utf-8"))
    summary = summarize(rows, exact)
    keep(root / "summary.json", summary)

    from . import sensitivity_report

    sensitivity_report.write(root, exact["4"], summary)
    return {"exact": summary["exact_status"], "thresholds": summary["thresholds"], "trials": len(rows)}


def execute(options):
    from .ladder_replay import block_network

    sys.addaudithook(block_network)
    root = (options.output or ROOT).resolve()
    with exclusive_operation(root):
        if options.sensitivity_action != "replay":
            return experiment(root, options.sensitivity_action == "noiseless")
        expected = {name: digest(root / name) for name in FILES}
        with TemporaryDirectory(prefix="replay-", dir=root) as temporary:
            scratch = Path(temporary).resolve()
            if scratch.parent != root:
                raise ValueError("invalid replay directory")
            result = experiment(scratch)
            actual = {name: digest(scratch / name) for name in FILES}
            if actual != expected:
                different = ", ".join(name for name in FILES if actual[name] != expected[name])
                raise ValueError(f"offline replay differs in {different}")
        keep(root / "replay.json", {"artifacts": actual, "result": result, "host_socket_audit": "blocked"})
        return result
