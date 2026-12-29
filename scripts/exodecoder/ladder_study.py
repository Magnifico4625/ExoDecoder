"""Open calibration and private synthetic observations for the ladder."""

import secrets
from pathlib import Path

import numpy as np
from scipy.special import roots_legendre

from . import ladder_optics as optics, ladder_role as role
from .artifacts import digest, read_json
from .reflected_physics import cell_edges, direction
from .reflected_truth import CADENCE, load_cadence, settings_for, surface_maps
from .sector_forward import keep


CADENCE_PATH = Path("data/earth-epic-0a-replication/windows/2026-02-01/model-input.json")
PERIOD_MS = 86400000
OPEN_SEED = 370827
CONTRASTS = (0, 0.02, 0.04, 0.08, 0.12, 0.20)
TRIALS = 20
BIN_TOL = 1e-12
MIRROR_TOL = 1e-10
INTEGRATION_FLOOR_COUNTS = 1e-4


def observing_turns(cadence):
    return (np.asarray(load_cadence(cadence)) / PERIOD_MS).tolist()


def reference_operator(turns, level, order=2 * optics.REFERENCE_ORDER):
    return optics.operator(turns, level, order=order, projected=True)


def optics_checks(turns):
    uniform = np.full(optics.SHAPE, 0.5)
    north = uniform + 0.1 * np.sign(optics.contrast_vector()).reshape(optics.SHAPE)
    reference = np.array([uniform, north, north[::-1]])
    full = optics.render([0], reference, separation=0)
    projected = optics.coarsen(full, 2)
    disk = projected.sum(axis=(-2, -1))[:, 0]
    north_minus_south = projected[1, 0, 1].sum() - projected[1, 0, 0].sum()
    if (np.max(np.abs(disk - 1 / 3)) > optics.PHYSICAL_TOL
            or abs(north_minus_south - 0.2 / 3) > optics.PHYSICAL_TOL):
        raise ValueError("the independent renderer fails the analytic sphere or hemisphere test")
    master = optics.render(turns, reference)
    numerical, decoder, independent, diagnostics = {}, {}, {}, {}
    for level in optics.LEVELS:
        key = str(level)
        decoder[level] = optics.operator(turns, level)
        check = reference_operator(turns, level, optics.REFERENCE_ORDER)
        fine = reference_operator(turns, level)
        independent[level] = fine
        errors = (np.abs(decoder[level] - fine).sum(axis=1)
                  + 2 * np.abs(fine - check).sum(axis=1)) * optics.EXPOSURE
        errors += INTEGRATION_FLOOR_COUNTS
        frames = optics.coarsen(master, level)
        direct = (fine @ reference.reshape(len(reference), -1).T).T.reshape(frames.shape)
        discrepancy = np.abs(direct - frames).reshape(len(reference), -1).max(axis=0) * optics.EXPOSURE
        # Include the observed open-camera refinement residual in the envelope.
        errors += discrepancy
        total = frames.sum(axis=(-1, -2))
        if not np.allclose(total, master.sum(axis=(-1, -2)), rtol=BIN_TOL, atol=0):
            raise ValueError("binning changes the expected detector flux")
        if not np.allclose(frames[1], frames[2, :, ::-1], rtol=0, atol=MIRROR_TOL):
            raise ValueError("the open images fail north–south reflection")
        numerical[key] = errors.reshape(len(turns), level, level).tolist()
        diagnostics[key] = {"max_envelope_counts": float(errors.max()),
                            "max_open_renderer_difference_counts": float(discrepancy.max())}
    return decoder, independent, {
        "analytic_disk": disk.tolist(), "analytic_ns_flux": float(north_minus_south),
        "numerical_counts": numerical, "diagnostics": diagnostics,
    }


def open_map(rng, contrast):
    u = -1 + (2 * np.arange(optics.SHAPE[0]) + 1) / optics.SHAPE[0]
    lon = (2 * np.arange(optics.SHAPE[1]) + 1) * np.pi / optics.SHAPE[1]
    angle, odd_angle = rng.uniform(0, 2 * np.pi, size=2)
    background = 0.45 + 0.11 * np.cos(lon + angle)[None, :] + 0.09 * u[:, None]**2
    shape = (0.50 + rng.uniform(0.3, 0.7) * np.abs(u[:, None])) * (1 + 0.2 * np.cos(lon + odd_angle)[None, :])
    return background + (contrast / 2 / shape.mean()) * np.sign(u[:, None]) * shape


def calibrate(root, cadence):
    turns = observing_turns(cadence)
    plan = {"cadence_sha256": CADENCE, "turns": turns, "exposure": optics.EXPOSURE,
            "separation": optics.SEPARATION, "open_seed": OPEN_SEED,
            "trials": TRIALS, "contrasts": list(CONTRASTS), "levels": list(optics.LEVELS)}
    keep(root / "calibration-plan.json", plan)
    decoder, independent, optical = optics_checks(turns)
    numerical = optical["numerical_counts"]
    stats = {str(level): [] for level in optics.LEVELS}
    for index, contrast in enumerate(CONTRASTS):
        totals = {level: {"north": 0, "south": 0, "covered": 0, "samples": 0,
                          "false_confident": 0, "invalid": 0} for level in optics.LEVELS}
        for trial in range(TRIALS):
            rng = np.random.default_rng(np.random.SeedSequence([OPEN_SEED, index, trial]))
            sky_map = open_map(rng, contrast)
            # Sums of independent parent Poissons are Poisson. Draw the 4x4
            # sums directly on the open suite, and coarsen the same realization.
            counts = rng.poisson(optics.EXPOSURE * (independent[4] @ sky_map.ravel())).reshape(-1, 4, 4)
            pairs = [(counts, contrast)] if contrast == 0 else [(counts, contrast), (counts[:, ::-1], -contrast)]
            for level in optics.LEVELS:
                pad = np.asarray(numerical[str(level)]).ravel()
                stat = totals[level]
                for values, expected in pairs:
                    case = role.infer(decoder[level], optics.coarsen(values, level).ravel(), pad)
                    stat["samples"] += 1
                    if case["interval"] is None:
                        stat["invalid"] += 1
                        continue
                    low, high = case["interval"]
                    covered = low - role.SIGN_TOL <= expected <= high + role.SIGN_TOL
                    stat["covered"] += int(covered)
                    if expected == 0:
                        stat["false_confident"] += int(case["status"] in ("north", "south"))
                    else:
                        sign = "north" if expected > 0 else "south"
                        stat[sign] += int(covered and case["status"] == sign)
        for level in optics.LEVELS:
            stats[str(level)].append({"contrast": contrast, **totals[level]})
    thresholds = {}
    for level, rows in stats.items():
        if rows[0]["false_confident"] > 1 or any(row["invalid"] for row in rows):
            raise ValueError(f"{level}x{level}: the open calibration failed coverage or numerical checks")
        thresholds[level] = next((row["contrast"] for i, row in enumerate(rows[1:], 1)
                                  if all(item["north"] >= 18 and item["south"] >= 18 for item in rows[i:])), None)
    result = {"plan_sha256": digest(root / "calibration-plan.json"), "optics": optical, "thresholds": thresholds,
              "results": stats, "trials_per_sign": TRIALS, "required_successes": 18,
              "confidence_error": role.CONFIDENCE_ERROR, "contrasts": list(CONTRASTS)}
    keep(root / "calibration.json", result)
    return result


def secret_map(seed):
    settings = settings_for(seed, False)
    u, lon = cell_edges(optics.SHAPE)
    nodes, weights = roots_legendre(12)
    cutoff_u = u[:-1, None] + np.diff(u)[:, None] * (nodes[None, :] + 1) / 2
    cutoff_lon = lon[:-1, None] + np.diff(lon)[:, None] * (nodes[None, :] + 1) / 2
    normals = direction(np.arcsin(cutoff_u[:, None, :, None]), cutoff_lon[None, :, None, :])
    pair = surface_maps(normals, settings)[:2]
    maps = np.einsum("mijuv,u,v->mij", pair, weights, weights) / 4
    if np.any(maps < 0) or np.any(maps > 1) or not np.allclose(maps[0], maps[1, ::-1], rtol=0, atol=1e-14):
        raise ValueError("the hidden maps fail physical bounds or reflection")
    maps[1] = maps[0, ::-1]
    contrast = maps.reshape(2, -1) @ optics.contrast_vector()
    if contrast[0] <= role.SIGN_TOL or contrast[1] >= -role.SIGN_TOL:
        raise ValueError("the hidden pair has no opposite contrasts")
    return maps, contrast


def new_seed(root):
    path = root / "private/seed.json"
    if path.exists():
        return read_json(path)
    value = {"surface": secrets.randbits(64), "photons": secrets.randbits(64)}
    keep(path, value)
    return value
