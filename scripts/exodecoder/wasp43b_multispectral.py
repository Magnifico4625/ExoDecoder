"""Reproduce the WASP-43 b spectral change from the frozen local Bell archive."""

import io
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import h5py
import numpy as np

from . import wasp43b_data as archive_data
from . import wasp43b_spectral_data as data, wasp43b_spectral_inference as inference
from . import wasp43b_spectral_output as export
from .artifacts import digest, hexdigest, read_json, write_json
from .marci_archive import exclusive_operation
from .wasp43b import csv_file


MODULES = ("wasp43b_multispectral.py", "wasp43b_spectral_data.py", "wasp43b_spectral_fit.py",
           "wasp43b_spectral_stats.py", "wasp43b_spectral_inference.py", "wasp43b_spectral_output.py",
           "wasp43b_physics.py", "wasp43b_data.py", "wasp43b_fit.py", "wasp43b_uncertainty.py",
           "wasp43b_spectral_controls.py")


def progress(message):
    print(message, file=sys.stderr, flush=True)


def alternatives(archive, primary, protocol, tr, ec, fu, primary_mask):
    checks = []
    for name in data.ALTERNATIVES:
        try:
            alternate = data.load(archive, name)
            if not np.allclose(primary.time, alternate.time, atol=1e-8, rtol=0):
                raise ValueError("the BMJD_TDB integration axes are inconsistent")
            mask, use, cal = data.masks(alternate, protocol, tr, ec, fu, primary_mask == 0)
            if not (use[:data.SCIENCE].any(axis=1).all() and cal[:data.SCIENCE].any(axis=1).all()):
                missing = [key for key, values in alternate.covariates.items() if not np.isfinite(values).any()]
                raise ValueError("registered photometric and eclipse calibration support absent"
                                 + (f"; required covariates unavailable: {', '.join(missing)}" if missing else ""))
        except (ValueError, KeyError) as error:
            checks.append({"name": name, "status": "incompatible", "reason": str(error)})
            continue
        checks.append({"name": name, "status": "selected", **alternate.metadata})
        return alternate, mask, use, cal, checks
    return None, None, None, None, checks


def quality(mask):
    return [{label: int(np.count_nonzero(row & flag)) for label, flag in data.EXCLUSIONS.items()} for row in mask]


def run_series(series, mask, use, cal, geometry, registered, *, sensitivities=True, protocol_path=None):
    protocol = dict(registered)
    phase, orbits, planet, _, _, full = geometry
    active = np.arange(data.SCIENCE)
    use, cal = use[active], cal[active]
    own = inference.cut(series, active)
    trend = inference.trends(own, protocol)
    splits = data.folds(phase, protocol)
    q = inference.support_order(own, trend, planet, use, cal, splits, protocol)
    protocol["shape_design_order"] = q
    protocol["shape_channels"] = active.tolist()
    if protocol_path is not None:
        write_json(protocol_path, protocol)
    rows, expected, shifts, predictions, coefficients = inference.obtain(
        own, phase, orbits, planet, use, cal, trend, splits, protocol)
    good = np.array([row["index"] for row in rows if row["status"] == "absolute"], dtype=int)
    for k in range(data.SCIENCE, len(mask)):
        rows.append({"index": k, "band_um": data.EDGES[k:k+2].tolist(), "status": "excluded",
                     "reason": "MIRI shadowed region systematic (Bell et al.)",
                     "planet_integrations": 0, "stellar_integrations": 0})
    for row, counts in zip(rows, quality(mask), strict=True):
        row["mask_counts"] = counts
    if len(good) != len(active):
        # The candidate set is registered on metadata. A failed absolute fit limits the joint result.
        joint = np.empty(0, dtype=int)
    else:
        joint = good
    lengths = [0.03, .015, .06] if sensitivities else [0.03]
    ensembles, shapes, geometry_draws = {}, {}, {}
    for length in lengths:
        progress(f"{series.name}: joint resampling, block {length:.3f} orbit")
        resampled = inference.ensemble(own, planet, use, cal, full, trend, splits, protocol,
                                       rows[:data.SCIENCE], expected, shifts, length)
        ensembles[str(length)] = resampled[:2]
        geometry_draws[str(length)] = resampled[2]
        shapes[str(length)] = inference.apply_shape(own, trend, planet, use, cal, full, splits, q,
                                                    protocol, length, joint, sensitivity=length != .03)
    checks = {}
    if sensitivities:
        variants = [("omit_psf_width", inference.trends(own, protocol, omit_width=True), cal)]
        for orbit in np.unique(orbits[full]):
            variants.append((f"single_eclipse_{orbit}", trend, cal & (orbits == orbit)))
        for name, covariates, stellar in variants:
            progress(f"{series.name}: {name}")
            estimates, *_ = inference.obtain(own, phase, orbits, planet, use, stellar, covariates,
                                             splits, protocol, check=False)
            checks[name] = {"bands": [{"index": row["index"], "status": row["status"],
                                       "estimates": row.get("estimates"), "order": row.get("order")}
                                      for row in estimates],
                            "shape": inference.apply_shape(own, covariates, planet, use, stellar, full, splits, q,
                                                           protocol, .03, joint, sensitivity=True)}
    return {"series": series.metadata, "bands": rows, "shape": shapes, "sensitivity": checks,
            "bootstrap": {key: pair[1] for key, pair in ensembles.items()}, "accepted_channels": len(good)}, (
                predictions, coefficients, ensembles, geometry_draws)


def compare_published(archive, folder, protocol, coefficients, draws):
    freeze = read_json(folder / "freeze.json")
    if any(digest(folder / name) != checksum for name, checksum in freeze["sha256"].items()):
        raise ValueError("the primary multispectral result changed before published comparison")
    payload = archive_data.member(archive, data.FIDUCIAL)
    with h5py.File(io.BytesIO(payload), "r") as source:
        phase = source["phase"][()]
        wave = source["wavelength"][()]
        field, errors = (source[key][()] for key in ("fp_fs", "fp_fs_error"))
        if (not np.array_equal(phase, [0, .25, .5, .75]) or not np.array_equal(wave, data.EDGES[:-1]+.25)
                or field.shape != (4, 14) or errors.shape != (4, 14)
                or any(source[key].attrs["units"] != "Fp/Fs (ppm)" for key in ("fp_fs", "fp_fs_error"))):
            raise ValueError("the published spectra do not match the registered phases, bands and units")
    ours = export.fiducial_prediction(coefficients, protocol, phase)
    all_ours = np.array([export.fiducial_prediction(row, protocol, phase) for row in draws])
    output = []
    for ph, angles in enumerate(phase):
        for k in range(data.SCIENCE):
            valid = np.isfinite(all_ours[:, ph, k])
            if not np.isfinite(ours[ph, k]) or not np.isfinite(field[ph, k]) or not np.isfinite(errors[ph, k]):
                continue
            limits = np.quantile(all_ours[valid, ph, k], [.025, .975]) if valid.mean() > .95 else (None, None)
            output.append((angles, wave[k], ours[ph, k], *limits, field[ph, k], errors[ph, k], ours[ph, k]-field[ph, k]))
    csv_file(folder / "comparison-fiducial.csv",
             ("phase", "wavelength_um", "ours_ppm", "ours_lo95_ppm", "ours_hi95_ppm", "published_ppm",
              "published_sigma_ppm", "difference_ppm"), output)
    return {"status": "compared_after_freeze", "file": data.FIDUCIAL, "sha256": hexdigest(payload), "rows": len(output),
            "freeze_sha256": digest(folder / "freeze.json"), "shared_observations": True,
            "phase_convention": "geometric transit, quadratures, dayside conjunction; unocculted",
            "uncertainty": "published 1σ; own 95%; differences share observations; no independent significance test"}


def prose(primary, alternative=None):
    shape = primary["shape"]["0.03"]
    lines = ["# WASP‑43 b · многоспектральная реконструкция", "",
             "Режим development. Одна серия JWST/MIRI. Фаза 0 соответствует транзиту, восточная долгота положительна.",
             f"Абсолютные профили получены для {primary['accepted_channels']} из 11 основных полос. "
             "Три длинноволновые полосы исключены по инструментальной систематике.", "",
             "| Полоса, мкм | Порядок | Максимум профиля, ° | День, ppm | Ночь, ppm |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for row in primary["bands"][:data.SCIENCE]:
        values = row.get("estimates", {})
        formatted = ["—" if values.get(key) is None else f"{values[key]:.2f}"
                     for key in ("longitude_degrees", "dayside_ppm", "nightside_ppm")]
        left, right = row["band_um"]
        lines.append(f"| {left:.1f}–{right:.1f} | {row.get('order', '—')} | {' | '.join(formatted)} |")
    lines += ["", "## Совместная проверка формы", ""]
    if "p" in shape and shape["p"] is not None:
        gain = shape["statistic"]*100
        lines.append(f"Изменение отложенной квадратичной ошибки при переходе к отдельным формам "
                     f"составило снижение на {gain:.2f}%." if gain >= 0 else
                     f"Отдельные формы увеличили отложенную квадратичную ошибку на {-gain:.2f}%.")
        lines.append(f"Значение p синхронного блочного теста равно {shape['p']:.3f}.")
    lines.append("Различие формы прошло общий критерий." if shape["status"] == "different"
                 else "Общий критерий различия формы не выполнен.")
    pairs = primary["bootstrap"]["0.03"]["adjacent"]
    resolved = [pair for pair in pairs if pair.get("excludes_zero")]
    supported = len(resolved) if shape["status"] == "different" else 0
    lines.append(f"Число заявляемых сдвигов соседних максимумов с контролем семейной ошибки равно {supported}. "
                 "Границы и статусы по парам сохранены в метриках.")
    lines += ["", "Фаза максимума дисковой кривой и долгота максимума карты приведены отдельно. Карта "
              "продольная, широтная яркость задана постоянной. Измеряемая величина относится к ИК-полосе. "
              "Температура, высота слоя, химический состав и видимый цвет требуют отдельной физической инверсии."]
    if alternative is not None:
        note = alternative.get("shape", {}).get("0.03", {})
        lines += ["", "## Сверки после фиксации", "",
                  f"Альтернативная обработка — {alternative.get('name', 'нет совместимой')}. "
                  f"Статус совместного теста — {note.get('status', 'неприменим')}.",
                  "Фазовые спектры Bell et al. и альтернативная редукция используют те же наблюдения. "
                  "В HDF5 нет подтверждённых звёздных весов для интегрирования каналов в белую полосу. "
                  "Количественная широкополосная сверка получила статус неприменимости.", "",
                  "[Таблица каналов](channels.csv) · [Результаты сверки](comparison-fiducial.csv) · "
                  "[Метрики](metrics.json) · [Альтернативная обработка](comparison.json)"]
    return "\n".join(lines) + "\n"


def run(archive_path, output, science=archive_data.ROOT, atmosphere=data.ATMOSPHERE):
    from .wasp43b_spectral_controls import check as controls

    science, atmosphere, output = (path.resolve() for path in (science, atmosphere, output))
    archive_path = archive_path.resolve(strict=True)
    protected = (science, atmosphere)
    if any(output.is_relative_to(path) or path.is_relative_to(output) for path in protected):
        raise ValueError("the spectral output must be outside the historical results")
    if archive_path.is_relative_to(output):
        raise ValueError("the source archive must be outside the spectral output")
    previous = data.historical(science, atmosphere)
    receipt = archive_data.verify_archive(archive_path)
    history = read_json(science / "replay.json")
    if receipt["sha256"] != history["source_zip_sha256"]:
        raise ValueError("the source archive differs from the frozen broadband input")
    with exclusive_operation(output), TemporaryDirectory(prefix="spectral-", dir=output) as temporary:
        folder = Path(temporary)
        with ZipFile(archive_path) as archive:
            main = data.load(archive, data.PRIMARY)
            protocol = data.registered(archive, main, read_json(science / "protocol.json"))
            geom = data.geometry(main.time, protocol)
            phase, _, _, tr, ec, fu = geom
            mask, use, cal = data.masks(main, protocol, tr, ec, fu)
            alternative, other_mask, other_use, other_cal, alt_log = alternatives(archive, main, protocol, tr, ec, fu, mask)
            write_json(folder / "archive.json", {**receipt, "primary": main.metadata, "alternatives": alt_log,
                                                  "historical_sha256": previous, "masked_counts": quality(mask)})
            write_json(folder / "protocol.json", protocol)
            write_json(folder / "synthetic_checks.json", controls(protocol))
            primary, artifacts = run_series(main, mask, use, cal, geom, protocol, protocol_path=folder / "protocol.json")
            predictions, coefficients, ensembles, variables = artifacts
            write_json(folder / "metrics.json", primary)
            export.export(folder, protocol, phase, main, mask, use, cal, primary["bands"],
                          predictions, coefficients, ensembles, variables)
            (folder / "interpretation.md").write_text(prose(primary), encoding="utf-8", newline="\n")
            freeze = {file.name: digest(file) for file in sorted(folder.iterdir())}
            paths = [Path(__file__).with_name(name) for name in MODULES]
            write_json(folder / "freeze.json", {"sha256": freeze, "code_sha256": {file.name: digest(file) for file in paths},
                                                 "mode": "development", "published_values_opened": False})
            pub = compare_published(archive, folder, protocol, coefficients, ensembles["0.03"][0])
            external = {"status": "incompatible", "name": None, "candidates": alt_log}
            if alternative is not None:
                # Both reductions also use the exact matched integration subset to control mask effects.
                matched = data.masks(main, protocol, tr, ec, fu, other_mask == 0)
                benchmark, _ = run_series(main, *matched, geom, protocol, sensitivities=False)
                alternate, _ = run_series(alternative, other_mask, other_use, other_cal,
                                           data.geometry(alternative.time, protocol), protocol, sensitivities=False)
                external = {**alternate, "status": "compared", "name": alternative.name,
                            "matched_primary": benchmark, "candidates": alt_log}
            write_json(folder / "comparison.json", {"published": pub, "alternative": external,
                       "broadband": {"status": "not_applicable", "reference": "frozen 5–10.5 um Eureka v1",
                                     "reason": "median-normalized archive without verified stellar count/response weights",
                                     "shared_observations": True, "reference_sha256": previous["science"]["prediction.csv"]}})
            (folder / "report.md").write_text(prose(primary, external), encoding="utf-8", newline="\n")
        if data.historical(science, atmosphere) != previous:
            raise ValueError("historical results changed during the spectral run")
        published = {file.name: digest(file) for file in sorted(folder.iterdir())}
        write_json(folder / "manifest.json", {"sha256": published, "accepted_channels": primary["accepted_channels"],
                                               "archived_input": receipt["sha256"], "mode": "development"})
        for name in (*published, "manifest.json"):
            os.replace(folder / name, output / name)
    return {"output": str(output), "accepted_channels": primary["accepted_channels"],
            "joint_shape": {key: value for key, value in primary["shape"]["0.03"].items() if key != "folds"},
            "alternative": external["name"], "manifest_files": len(published)}
