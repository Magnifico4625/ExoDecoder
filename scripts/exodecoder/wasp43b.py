"""Reproduce the WASP-43 b pilot from the checked local Bell archive."""

import csv
import io
import numpy as np

from . import thermal_validation as thermal
from . import wasp43b_data as data, wasp43b_fit as fit, wasp43b_physics as physics, wasp43b_uncertainty as stats
from .artifacts import digest, read_json
from .marci_archive import exclusive_operation
from .sector_forward import keep


FILES = ("archive.json", "protocol.json", "observations.csv", "metrics.json", "bootstrap.json", "flux.csv",
         "prediction.csv", "profile.json", "brightness.npy", "planet_scene.json", "interpretation.md")
SHAPE = thermal.SHAPE


def csv_file(path, headers, rows):
    buffer = io.StringIO(newline="")
    table = csv.writer(buffer, lineterminator="\n")
    table.writerow(headers)
    table.writerows(rows)
    path.write_bytes(buffer.getvalue().encode("utf-8"))


def check_operator(phase, coefficients, protocol, sigma):
    order = (len(coefficients) - 1) // 2
    inclination = protocol["priors"]["inc"]["value"]
    duration = protocol["exposure_days"] / protocol["priors"]["per"]["value"]
    adjusted = phase - (protocol["secondary_center"] - 0.5)
    primary = physics.visibility(adjusted, inclination, order, duration) @ coefficients
    coarse = physics.projected_disk(adjusted, inclination, order, duration, radial=96, azimuthal=384) @ coefficients
    independent = physics.projected_disk(adjusted, inclination, order, duration) @ coefficients
    limit = min(1e-6, 0.02 * float(np.median(sigma)))
    error, refinement = (float(np.max(np.abs(primary - independent))),
                         float(np.max(np.abs(coarse - independent))))
    if max(error, refinement) > limit:
        raise ValueError(f"WASP-43 b projected-disk operator falls outside {limit:g} relative-flux tolerance")
    angle = np.deg2rad(30)
    east = np.array([1.0, 0.25 * np.cos(angle), 0.25 * np.sin(angle)])
    reference = protocol["secondary_center"]
    test_phase = np.array([reference - 1/12, reference + 1/12])
    direct = physics.projected_disk(test_phase - reference + 0.5, inclination, 1)
    if not (direct[0] @ east > direct[1] @ east and np.allclose(direct[:, 0], 1, atol=1e-8)):
        raise ValueError("the real-geometry control lost the east sign or the uniform normalization")
    return independent, {"max_operator_difference_ppm": error * 1e6, "max_refinement_change_ppm": refinement * 1e6,
                         "allowed_ppm": limit * 1e6, "east_control": True}


def eclipse_sensitivity(columns, protocol, trend, planet, params, usable, cal, order):
    time, flux, sigma = (columns[name] for name in ("time", "flux_white", "err_white"))
    eclipse_number = np.floor((time - protocol["priors"]["t0"]["value"]) / protocol["priors"]["per"]["value"])
    transmission = stats.response(protocol["priors"]["inc"]["value"], order)
    sensitivity = []
    for orbit in np.unique(eclipse_number[cal]):
        kept = cal & (eclipse_number == orbit)
        accept = usable | kept
        alternative, _ = fit.joint_fit(trend[accept], planet[accept], flux[accept], sigma[accept], initial=params)
        star, radiance = fit.split(alternative, trend)
        case = stats.observable(radiance, transmission, protocol["secondary_center"])
        sensitivity.append({"orbit": int(orbit), "stellar_rows": int(kept.sum()),
                            "stellar_level_at_held_eclipses": float(np.mean(trend[cal] @ star)), **case})
    return sensitivity


def export_map(root, params, metrics, samples, protocol):
    inclination = protocol["priors"]["inc"]["value"]
    order = metrics["selected_order"]
    phase = np.linspace(0, 1, 1001)
    design = physics.visibility(phase - protocol["secondary_center"] + 0.5, inclination, order)
    longitude = 360 * ((np.arange(SHAPE[1]) + 0.5) / SHAPE[1] - 0.5)
    basis = thermal.basis(np.deg2rad(longitude), order)
    map_values = basis @ params
    if len(samples) >= 450:
        draws = np.array([record["coefficients"] for record in samples])
        map_bounds = (np.quantile(draws @ basis.T, [0.025, 0.975], axis=0) * 1e6).tolist()
        lo, hi = np.quantile(draws @ design.T, [0.025, 0.975], axis=0) * 1e6
    else:
        map_bounds = None
        lo = hi = [None] * len(phase)
    np.save(root / "brightness.npy", np.broadcast_to(map_values * 1e6, SHAPE).copy(), allow_pickle=False)
    keep(root / "profile.json", {"longitude_degrees": longitude.tolist(), "bounds_95_ppm": map_bounds,
                                  "mode": order, "units": "ppm equivalent Fp/Fs"})
    csv_file(root / "prediction.csv", ("phase", "planet_ppm", "lo95_ppm", "hi95_ppm"),
             zip(phase, design @ params * 1e6, lo, hi, strict=True))
    assets = ("archive.json", "protocol.json", "metrics.json", "brightness.npy", "profile.json",
              "observations.csv", "flux.csv", "prediction.csv")
    keep(root / "planet_scene.json", {"schema_version": 1, "target": "WASP-43 b", "mode": "development",
                                      "field": "thermal_band_radiance", "unit": "ppm_equivalent_Fp_over_Fs",
                                      "band_um": protocol["band_um"], "shape": list(SHAPE), "uv": thermal.UV,
                                      "longitude_positive": "east", "assumption": "constant_over_latitude",
                                      "origin": "model_inferred", "order": order, "inclination_degrees": inclination,
                                      "coefficients": params.tolist(), "map": "brightness.npy", "profile": "profile.json",
                                      "measurement_curve": "flux.csv", "predicted_curve": "prediction.csv",
                                      "sha256": {name: digest(root / name) for name in assets}})


def interpretation(root, report):
    order = report["selected_order"]
    expected = report["estimates"]
    lines = ["# Научный результат до сопоставления с публикацией", "",
             "Ранний пилот development. Наблюдения Eureka v1 JWST/MIRI, полоса 5–10,5 мкм.",
             f"Пригодных измерений планеты {report['planetary_rows']}. Калибровочных измерений звезды "
             f"в полной части вторичных затмений {report['stellar_rows']}.",
             "", f"Отложенная проверка выбрала порядок {order}. Значения WRMSE в ppm в исходной "
             "нормировке ряда приведены ниже.", "", "| Порядок | WRMSE |", "| ---: | ---: |"]
    for key, row in report["validation"].items():
        number = "—" if row["score"] is None else f"{row['score'] * 1e6:.2f}"
        lines.append(f"| {key} | {number} |")
    lines += ["", f"Дисковая амплитуда от минимума до максимума — {expected['disk_amplitude_ppm']:.1f} ppm. "
              f"Разность дисковой яркости дня и ночи при соединениях — {expected['day_night_ppm']:.1f} ppm.",
              f"Статус знака долготы — {report['uncertainty']['longitude_sign']}. Циклические интервалы, "
              "остатки и чувствительность к калибровке приведены в метриках.",
              "", "Профиль по широте задан постоянным. Калибровка использует полные части двух вторичных затмений. "
              "Температура в K требует дополнительно документированной полосовой калибровки и спектра звезды.",
              "", "[Метрики](metrics.json) · [Прогноз](prediction.csv) · [Ряд и невязки](flux.csv)", ""]
    (root / "interpretation.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def literature(root):
    freeze = read_json(root / "freeze.json")
    if any(digest(root / name) != checksum for name, checksum in freeze["sha256"].items()):
        raise ValueError("the WASP-43 b reconstruction changed after freeze")
    report = read_json(root / "metrics.json")
    own = report["estimates"]
    published = {"amplitude_ppm": [4180, 33], "phase_offset_east_degrees": [7.34, 0.38],
                 "nightside_ppm_author_definition": [1636, 37]}
    ours = {"amplitude_ppm": own["disk_amplitude_ppm"], "phase_offset_east_degrees": own["disk_offset_degrees"],
            "nightside_ppm": own["nightside_ppm"]}
    keep(root / "literature.json", {"freeze_sha256": digest(root / "freeze.json"), "band_um": [5, 10.5],
                                    "citation": "https://pmc.ncbi.nlm.nih.gov/articles/PMC11263128/",
                                    "published": published, "exodecoder": ours,
                                    "status": "external_comparison_after_freeze",
                                    "note": "The curve phase offset and the map longitude are different observables."})
    confidence = report["uncertainty"]["blocks"]["0.03"].get("intervals", {})
    with (root / "flux.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    tail = sorted(int(row["integration"]) for row in rows
                  if abs(float(row["residual_ppm"])) > 5 * float(row["sigma_ppm"]))
    distinct = None
    replicates = [record["coefficients"] for block in read_json(root / "bootstrap.json").values()
                  for record in block["records"]]
    if report["selected_order"] > 0 and replicates:
        modes = report["selected_order"]
        counts = []
        for coeff in replicates:
            angles, center = physics.extrema(coeff)
            shoulders = [thermal.basis(angles + delta, modes) @ coeff for delta in (-0.01, 0.01)]
            peaks = np.unique(np.round(thermal.wrap(angles[(center > shoulders[0]) & (center > shoulders[1])]), 7))
            counts.append(len(peaks))
        distinct = sum(number == 1 for number in counts)
    lines = ["# WASP‑43 b · ранний пилот JWST/MIRI", "",
             "Режим development. Архив Bell et al. проверен по опубликованному MD5. "
             "Вход — наблюдаемый широкополосный поток Eureka v1, 5–10,5 мкм.", "",
             (root / "interpretation.md").read_text(encoding="utf-8").split("\n", 2)[2].rstrip(),
             "", "## Сопоставление после фиксации", "",
             "| Наблюдаемая величина | ExoDecoder | Bell et al. |", "| --- | ---: | ---: |",
             f"| Амплитуда дисковой кривой | {ours['amplitude_ppm']:.1f} ppm | 4180 ± 33 ppm |"]
    if ours["phase_offset_east_degrees"] is not None:
        lines.append(f"| Смещение максимума **дисковой кривой** | {ours['phase_offset_east_degrees']:+.2f}° | +7,34 ± 0,38° |")
    lines += [f"| Поток при геометрии ночной стороны | {ours['nightside_ppm']:.1f} ppm | 1636 ± 37 ppm |",
              "", "Обе оценки используют одну орбиту. Определения ночного уровня и обработка инструментального "
              "тренда могут отличаться. Это внешнее сопоставление разных методов на одних наблюдениях.",
              "", "## Ограничения и диагностика", ""]
    if own["longitude_degrees"] is not None and "longitude_degrees" in confidence:
        angle = confidence["longitude_degrees"]
        lines += [f"Максимум продольного профиля расположен на {own['longitude_degrees']:+.2f}°. "
                  f"Блочный 95%-ный интервал от {angle[0]:+.2f}° до {angle[-1]:+.2f}°. "
                  f"Фаза максимума дисковой кривой {own['disk_peak_phase']:.5f} оборота."]
    if distinct is not None:
        lines.append(f"Единственный локальный максимум получен в {distinct} из {len(replicates)} профилей бутстрэпа.")
    lag_one = report["residual_correlation"]["lag_one"]
    if lag_one is not None:
        lines.append(f"Корреляция остатка с соседней интеграцией {lag_one:.3f}. "
                     f"Остатки за пределом пяти формальных σ сохранились в {len(tail)} интеграциях "
                     f"({', '.join(map(str, tail))}).")
    lines += ["", "Ковариация неизвестна. Интервалы учитывают временные блоки, наклонение, эфемериду "
              "и звёздный уровень при фиксированном выбранном порядке и форме тренда.",
              "", "Фаза максимума кривой и долгота максимума карты приведены раздельно в метриках. "
              "Конкретные облака, цвет и мелкие структуры атмосферного вида иллюстративны.",
              "", "[Кривые и ошибки](flux.csv) · [Протокол](protocol.json) · [Сопоставление](literature.json) · "
              "[Архив и происхождение](archive.json) · [Публикация](https://pmc.ncbi.nlm.nih.gov/articles/PMC11263128/)", ""]
    (root / "report.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def run(path, root):
    with exclusive_operation(root):
        columns, phase, usable, cal, protocol = data.prepare(path, root)
        flux, sigma = columns["flux_white"], columns["err_white"]
        design = fit.design_for(phase, protocol, cal)
        trends = {rate: fit.nuisance(columns, protocol, rate) for rate in protocol["ramp_rates_per_day"]}
        order, validation, oof = fit.compare_orders(phase, usable, cal, columns, protocol, design, trends)
        planet = design[:, :1 + 2 * order]
        score, rate, params, singular = fit.best_fit(trends, planet, flux, sigma, usable | cal)
        trend = trends[rate]
        _, coefficients = fit.split(params, trend)
        _, stars = fit.predict(trend[usable], planet[usable], params)
        observed, uncertainties = flux[usable] / stars - 1, sigma[usable] / stars
        independent, checks = check_operator(phase[usable], coefficients, protocol, uncertainties)
        residual = observed - independent
        bounds = stats.residual_diagnostics(columns["time"][usable], residual, protocol["exposure_days"])
        baseline, ensembles = stats.bootstrap(columns, protocol, trend, planet, params, usable | cal, cal, order)
        uncertainty = stats.uncertainty(baseline, ensembles)
        sensitivity = eclipse_sensitivity(columns, protocol, trend, planet, params, usable, cal, order)
        metrics = {"mode": "development", "selected_order": order, "planetary_rows": int(usable.sum()),
                   "stellar_rows": int(cal.sum()), "validation": validation, "stellar_parameters": params[:trend.shape[1]].tolist(),
                   "ramp_rate_per_day": rate, "design_singular_values": singular.tolist(), "full_fit_system_wrmse": score,
                   "independent_fit_planet_wrmse": physics.wrmse(residual, uncertainties), "forward_check": checks,
                   "estimates": baseline, "uncertainty": uncertainty, "eclipse_calibration_sensitivity": sensitivity,
                   "residual_correlation": bounds, "temperature_status": "relative_infrared_brightness"}
        csv_file(root / "flux.csv", ("integration", "bmjd_tdb", "phase", "observed_planet_ppm", "sigma_ppm",
                                     "independent_planet_ppm", "residual_ppm", "oof_0_system", "oof_1_system",
                                     "oof_2_system"),
                 zip(np.flatnonzero(usable), columns["time"][usable], phase[usable], observed * 1e6, uncertainties * 1e6,
                     independent * 1e6, residual * 1e6, *(oof[n][usable] for n in range(3)), strict=True))
        keep(root / "metrics.json", metrics)
        keep(root / "bootstrap.json", ensembles)
        export_map(root, coefficients, metrics, ensembles["0.03"]["records"], protocol)
        interpretation(root, metrics)
        keep(root / "freeze.json", {"mode": "development", "sha256": {name: digest(root / name) for name in FILES}})
        literature(root)
        return metrics
