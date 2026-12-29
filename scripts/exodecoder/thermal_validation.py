"""Reproducible equatorial thermal phase-curve control."""

import csv
import io
from pathlib import Path

import numpy as np
from scipy.special import roots_legendre
from scipy.stats import chi2, norm

from .artifacts import digest
from .marci_archive import exclusive_operation
from .sector_forward import keep


ROOT = Path("data/thermal-emission-validation")
SHAPE = (48, 144)
CASES = ("uniform", "east", "west")
SEED = 20261212
SIGMA = 0.02
TRIALS = 200
TOL = 1e-5
TRANSFER = (1, np.pi / 4, 1 / 3, 0)
TRUTH = ((1, 0, 0), (1, 0.38 * np.cos(np.pi / 6), 0.19), (1, 0.38 * np.cos(np.pi / 6), -0.19))
SPECTRAL_BAND = {"wavelength_um": [8, 10], "response": "synthetic_energy_top_hat"}
UV = {"first_row": "south", "seam_degrees": -180, "latitude_axis": "sin_phi"}
NUMERICAL_FILES = ("protocol.json", "metrics.json", "trials.json", "phase_curve.csv",
                   "brightness.npy", "profile.json", "planet_scene.json", "report.md")


def schedule():
    phases = (np.arange(96) + 0.5) / 96
    valid = np.minimum.reduce([phases, 1 - phases, abs(phases - 0.5)]) >= 0.04
    return phases, valid


def observer(phases):
    return -2 * np.pi * (np.asarray(phases) - 0.5)


def basis(longitudes, order):
    angles = np.asarray(longitudes)[..., None] * np.arange(1, order + 1)
    modes = np.stack((np.cos(angles), np.sin(angles)), axis=-1).reshape(*angles.shape[:-1], 2 * order)
    return np.concatenate((np.ones((*angles.shape[:-1], 1)), modes), axis=-1)


def operator(phases, order=1):
    nodes, weights = roots_legendre(64)
    offset = nodes * (np.pi / 2)
    kernel = weights * (np.pi / 4) * np.cos(offset)
    return np.einsum("pmk,m->pk", basis(observer(phases)[:, None] + offset, order), kernel)


def disk_reference(phases, radial, azimuthal, order=3):
    # Uniform projected area sampling in polar coordinates on the visible disk.
    nodes, weights = roots_legendre(radial)
    t = (nodes + 1) * (np.pi / 4)
    azimuth = (np.arange(azimuthal) + 0.5) * (2 * np.pi / azimuthal)
    x = np.sin(t)[:, None] * np.cos(azimuth)
    offset = np.arctan2(x, np.cos(t)[:, None])
    area = weights * (np.pi / 2 / azimuthal) * np.sin(t) * np.cos(t)
    disk_modes = np.einsum("r,rak->k", area, basis(offset, order))
    center_modes = basis(observer(phases), order)
    phase_cos, phase_sin = center_modes[:, 1::2].copy(), center_modes[:, 2::2].copy()
    center_modes[:, 0] = disk_modes[0]
    center_modes[:, 1::2] = phase_cos * disk_modes[1::2] - phase_sin * disk_modes[2::2]
    center_modes[:, 2::2] = phase_sin * disk_modes[1::2] + phase_cos * disk_modes[2::2]
    return center_modes


def check_physics(phases):
    measured = operator(phases, 3)
    exact = basis(observer(phases), 3) * np.repeat(TRANSFER, [1, 2, 2, 2])
    coarse = disk_reference(phases, 128, 512)
    independent = disk_reference(phases, 256, 1024)
    errors = {"operator_max_error": float(np.max(np.abs(measured - exact))),
              "disk_max_error": float(np.max(np.abs(independent - exact))),
              "disk_max_refinement_error": float(np.max(np.abs(independent - coarse)))}
    if max(errors.values()) > TOL or np.max(np.abs(measured[:, 5:])) > TOL:
        raise ValueError(f"thermal normalization, harmonics or independent projection failed: {errors}")
    return measured[:, :3], independent[:, :3], errors


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def ellipse(center, covariance):
    """Project the 95% coefficient ellipse onto radius and circular angle."""
    eigenvalues, axes = np.linalg.eigh(covariance)
    radii = np.sqrt(eigenvalues * chi2.ppf(0.95, 2))
    if not np.all(np.isfinite(radii)) or np.any(radii <= 0):
        raise ValueError("the hotspot confidence ellipse is singular")
    transform = axes * radii
    whitened = np.linalg.solve(transform, center)
    norm2 = whitened @ whitened
    inside = norm2 <= 1
    first, second = (axes.T @ center) * radii
    squared_diff = radii[1]**2 - radii[0]**2
    # Stationary squared radii on the ellipse under q = tan(t/2).
    roots = np.roots([-second, -2 * (first + squared_diff), 0, 2 * (squared_diff - first), second])
    candidates = np.array([0, np.pi] + [2 * np.arctan(r.real) for r in roots if abs(r.imag) < 1e-8])
    boundary = center[:, None] + transform @ np.stack((np.cos(candidates), np.sin(candidates)))
    distances = np.linalg.norm(boundary, axis=0)
    amplitude = [0.0 if inside else float(distances.min()), float(distances.max())]
    if inside:
        return amplitude, None, "undetermined"
    perpendicular = np.array([-whitened[1], whitened[0]])
    tangency = -whitened[:, None] / norm2 + perpendicular[:, None] * np.sqrt(norm2 - 1) / norm2 * [-1, 1]
    vectors = center[:, None] + transform @ tangency
    angle = np.arctan2(*center[::-1])
    lo, hi = angle + np.sort(wrap(np.arctan2(vectors[1], vectors[0]) - angle))
    sign = "east" if 0 < lo <= hi < np.pi else "west" if -np.pi < lo <= hi < 0 else "undetermined"
    arc = {"ends_degrees": np.rad2deg(wrap(np.array([lo, hi]))).tolist(),
           "wraps": bool(lo < -np.pi or hi >= np.pi)}
    return amplitude, arc, sign


def fit(design, measured, sigma):
    # The weights are equal for this registered Gaussian experiment.
    coefficients, _, rank, _ = np.linalg.lstsq(design / sigma, measured / sigma, rcond=None)
    amplitude = float(np.hypot(*coefficients[1:]))
    if rank != 3 or coefficients[0] < amplitude:
        raise ValueError("thermal fit is rank deficient or the harmonic profile is negative")
    covariance = sigma**2 * np.linalg.inv(design.T @ design)
    best = design @ coefficients
    constant = np.full_like(measured, measured.mean())
    angle = float(np.arctan2(coefficients[2], coefficients[1])) if amplitude > 1e-4 else None
    return coefficients, covariance, best, constant, angle, amplitude


def quantities(coefficients, angle, amplitude):
    return {"coefficients": coefficients.tolist(),
            "longitude_degrees": None if angle is None else float(np.rad2deg(angle)),
            "peak_phase": None if angle is None else float((0.5 - angle / (2 * np.pi)) % 1),
            "flux_semiamplitude": amplitude * TRANSFER[1], "day_night": float(4 * coefficients[1] / np.pi)}


def check_clean(design, reference):
    result = {}
    for name, truth in zip(CASES, TRUTH, strict=True):
        measured = reference @ truth
        coefficients, _, best, constant, angle, amplitude = fit(design, measured, SIGMA)
        case = quantities(coefficients, angle, amplitude)
        if name == "uniform":
            accepted = amplitude <= 1e-4 and angle is None
        else:
            target = 30 if name == "east" else -30
            target_day_night = 4 * truth[1] / np.pi
            accepted = (angle is not None and abs(case["longitude_degrees"] - target) <= 1
                        and abs(wrap(2 * np.pi * (case["peak_phase"] - (0.5 - target / 360)))) <= 2 * np.pi * 0.003
                        and abs(case["flux_semiamplitude"] / (0.38 * TRANSFER[1]) - 1) <= 0.01
                        and abs(case["day_night"] / target_day_night - 1) <= 0.01)
        if not accepted:
            raise ValueError(f"{name}: clean thermal control failed")
        for label, prediction in (("constant", constant), ("harmonic", best)):
            case[f"{label}_weighted_rmse"] = float(np.sqrt(np.mean((measured - prediction)**2)))
        result[name] = case
    return result


def trials(design, reference):
    records, representative = [], None
    for index, (name, truth) in enumerate(zip(CASES, TRUTH, strict=True)):
        truth_flux = reference @ truth
        for repeat in range(TRIALS):
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, index, repeat])))
            measured = truth_flux + rng.normal(0, SIGMA, len(truth_flux))
            entry = {"case": name, "repeat": repeat}
            try:
                coefficients, covariance, best, constant, angle, amplitude = fit(design, measured, SIGMA)
                bounds, arc, sign = ellipse(coefficients[1:], covariance[1:, 1:])
            except ValueError as error:
                records.append({**entry, "status": "numerical_error", "detail": str(error)})
                continue
            contrast = float(4 * coefficients[1] / np.pi)
            half_width = 4 / np.pi * norm.ppf(0.975) * np.sqrt(covariance[1, 1])
            delta = coefficients[1:] - truth[1:]
            covers = delta @ np.linalg.solve(covariance[1:, 1:], delta) <= chi2.ppf(0.95, 2)
            entry.update(quantities(coefficients, angle, amplitude))
            entry.update({"status": sign, "covers_coefficients": bool(covers), "longitude_interval": arc,
                          "flux_semiamplitude_interval": [value * TRANSFER[1] for value in bounds],
                          "day_night_interval": [contrast - half_width, contrast + half_width],
                          "weighted_rmse": float(np.sqrt(np.mean((measured - best)**2))),
                          "constant_weighted_rmse": float(np.sqrt(np.mean((measured - constant)**2)))})
            records.append(entry)
            if name == "east" and repeat == 0:
                representative = (entry, coefficients, covariance, measured, truth_flux, best, constant)
    if representative is None:
        raise ValueError("the registered Blender input has no fitted profile")
    return records, representative


def summarize_trials(records):
    results = {}
    for name, truth in zip(CASES, TRUTH, strict=True):
        batch = [entry for entry in records if entry["case"] == name]
        joint = sum(entry.get("covers_coefficients", False) for entry in batch)
        correct = sum(entry["status"] == name for entry in batch) if name != "uniform" else 0
        confident = sum(entry["status"] in ("east", "west") for entry in batch)
        failures = sum(entry["status"] == "numerical_error" for entry in batch)
        target = np.arctan2(truth[2], truth[1])
        errors = [abs(float(np.rad2deg(wrap(np.deg2rad(entry["longitude_degrees"]) - target))))
                  for entry in batch if entry.get("longitude_degrees") is not None]
        median = float(np.median(errors)) if name != "uniform" and errors else None
        passed = (confident <= 20 if name == "uniform" else
                  180 <= joint <= 198 and correct >= 190 and median is not None and median <= 2)
        results[name] = {"trials": len(batch), "coverage": joint, "correct_sign": correct,
                         "confident_sign": confident, "failures": failures, "median_error_degrees": median,
                         "accepted": bool(passed and len(batch) == TRIALS)}
    return results


def note(root, outcomes, errors, representative):
    lines = ["# Тепловой контроль синтетической планеты", "",
             "Режим development. Полоса 8–10 мкм, 80 внезатменных фаз. Яркость дана относительно I₀.",
             "", f"Расхождение независимой проекции с аналитикой — {errors['disk_max_error']:.3g}.",
             "", "| Карта | Покрытие 95% области | Уверенный знак | Верный знак | Медианная ошибка |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for name, title in zip(CASES, ("Однородная", "Восточный максимум", "Западный максимум"), strict=True):
        row = outcomes[name]
        median = "—" if row["median_error_degrees"] is None else f"{row['median_error_degrees']:.2f}°"
        correct = "—" if name == "uniform" else f"{row['correct_sign']}/200"
        lines.append(f"| {title} | {row['coverage']}/200 | {row['confident_sign']}/200 | {correct} | {median} |")
    lines += ["", f"Научный кадр использует восточную карту, повтор 0. Восстановленная долгота "
              f"максимума {representative['longitude_degrees']:+.2f}°.",
              "", "Профиль по широте задан постоянным. Атмосферный вид имеет иллюстративные цвет и облачность.",
              "", "[Метрики](metrics.json) · [Фазовая кривая](phase_curve.csv) · [Пакет сцены](planet_scene.json)", ""]
    (root / "report.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def scene_package(root, phases, representative):
    entry, coefficients, covariance, measured, truth, best, constant = representative
    csv_contents = io.StringIO(newline="")
    table = csv.writer(csv_contents, lineterminator="\n")
    table.writerow(("phase", "observed", "sigma", "predicted", "constant", "residual", "truth"))
    table.writerows(zip(phases, measured, np.full_like(phases, SIGMA), best, constant, measured - best, truth, strict=True))
    (root / "phase_curve.csv").write_bytes(csv_contents.getvalue().encode())
    longitudes = 360 * ((np.arange(SHAPE[1]) + 0.5) / SHAPE[1] - 0.5)
    profile_basis = basis(np.deg2rad(longitudes), 1)
    values = profile_basis @ coefficients
    delta = norm.ppf(0.975) * np.sqrt(np.einsum("ij,jk,ik->i", profile_basis, covariance, profile_basis))
    keep(root / "profile.json", {"longitude_degrees": longitudes.tolist(), "lower95": (values - delta).tolist(),
                                  "upper95": (values + delta).tolist(), "covariance": covariance.tolist()})
    np.save(root / "brightness.npy", np.broadcast_to(values, SHAPE).copy(), allow_pickle=False)
    inputs = ("protocol.json", "metrics.json", "brightness.npy", "profile.json", "phase_curve.csv")
    keep(root / "planet_scene.json", {"schema_version": 1, "field": "thermal_band_radiance", "unit": "1",
                                      "radiance_reference": "I0", "origin": "model_inferred", "mode": "development",
                                      "band": SPECTRAL_BAND, "shape": list(SHAPE), "range": [0.5, 1.5],
                                      "longitude_positive": "east", "uv": UV, "assumption": "constant_over_latitude",
                                      "map": "brightness.npy", "uncertainty": "profile.json",
                                      "phase_curve": "phase_curve.csv", "case": "east", "repeat": 0,
                                      "coefficients": entry["coefficients"], "longitude_degrees": entry["longitude_degrees"],
                                      "sha256": {name: digest(root / name) for name in inputs}})


def run(root):
    phases, valid = schedule()
    with exclusive_operation(root):
        keep(root / "protocol.json", {"mode": "development", "geometry": "circular_synchronous_edge_on",
                                      "phase_at_transit": 0, "phase_at_secondary_eclipse": 0.5,
                                      "observer_sign": -1, "excluded_half_width": 0.04, "band": SPECTRAL_BAND,
                                      "phases": phases.tolist(), "valid": valid.tolist(), "noise_sigma": SIGMA,
                                      "seed": SEED, "repeats_per_case": TRIALS, "tolerance_flux": TOL,
                                      "cases": {name: list(truth) for name, truth in zip(CASES, TRUTH, strict=True)},
                                      "criteria": {"longitude_degrees": 1, "peak_phase": 0.003, "relative_errors": 0.01,
                                                   "joint_coverage_count": [180, 198], "correct_sign_min": 190,
                                                   "median_error_degrees": 2, "uniform_max_false_signs": 20}})
        selected = phases[valid]
        if len(selected) != 80:
            raise ValueError("unexpected thermal observing schedule")
        design, reference, errors = check_physics(selected)
        clean = check_clean(design, reference)
        records, representative = trials(design, reference)
        outcomes = summarize_trials(records)
        metrics = {"mode": "development", "physical_checks": errors, "noiseless": clean, "noise_trials": outcomes,
                   "accepted": all(outcome["accepted"] for outcome in outcomes.values()), "render_case": representative[0]}
        keep(root / "trials.json", records)
        keep(root / "metrics.json", metrics)
        scene_package(root, selected, representative)
        note(root, outcomes, errors, representative[0])
        return metrics
