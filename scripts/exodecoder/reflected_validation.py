"""Evaluate frozen reconstructions against withheld synthetic facts."""

import numpy as np

from .reflected_decoder import packet_arrays
from .reflected_physics import FIT_LIMIT, circular_delta, direction, harmonic_phase, whiten
from .reflected_truth import LIMITS, surface_maps, validator_operator


def region_weights(shape, settings, subdivisions=24):
    latitude = settings["secondary_lat"]
    longitude = settings["secondary_lon"]
    nu, nl = shape
    u = -1 + 2 * (np.arange(nu * subdivisions) + 0.5) / (nu * subdivisions)
    lon = -np.pi + 2 * np.pi * (np.arange(nl * subdivisions) + 0.5) / (nl * subdivisions)
    normal = direction(np.arcsin(u[:, None]), lon[None, :])
    radius = np.cos(np.deg2rad(settings["region_radius"]))
    weights = []
    for sign in (1, -1):
        center = direction(np.deg2rad(sign * latitude), np.deg2rad(longitude))
        area = (np.einsum("...i,i->...", normal, center) >= radius).reshape(nu, subdivisions, nl, subdivisions)
        fraction = area.mean(axis=(1, 3)).ravel()
        weights.append(fraction / fraction.sum())
    return weights[0] - weights[1]


def evaluate_witness(maps, flux, lower, operator, contrast, shape):
    maps = np.asarray(maps, dtype=float)
    if maps.shape != (2, *shape) or not np.isfinite(maps).all() or maps.min() < 0 or maps.max() > 1:
        return None
    flat = maps.reshape(2, -1)
    rms = float(np.sqrt(np.mean((flat[0] - flat[1])**2)))
    hemispheres = flat @ contrast
    curves = operator @ flat.T
    distance = float(np.linalg.norm(whiten(lower, curves[:, 0] - curves[:, 1])))
    misfits = np.sum(whiten(lower, flux[:, None] - curves)**2, axis=0)
    if (rms < LIMITS["map_rms"] or distance > LIMITS["candidate_d"] or misfits.max() > FIT_LIMIT
            or hemispheres.min() > -LIMITS["contrast"] or hemispheres.max() < LIMITS["contrast"]):
        return None
    return {"rms": rms, "distance": distance, "contrasts": hemispheres.tolist(),
            "chi2": misfits.tolist(), "curves": curves.T.tolist(), "maps": maps.tolist()}


def score_ambiguity(packet, row, notes, truth, geometry_cache, settings):
    turns, sun, observer, flux, lower = packet_arrays(packet)
    expected = harmonic_phase(turns, truth["clean"], lower)["degrees"]
    phase = row["phase"]
    error = abs(circular_delta(phase["degrees"], expected))
    shape = tuple(row["grid"])
    key = (shape, sun.tobytes(), observer.tobytes())
    if key not in geometry_cache:
        first = validator_operator(shape, sun, observer, 40)
        refined = validator_operator(shape, sun, observer, 80)
        # Sum over cells bounds the error for every map in [0,1].
        error_bound = float(np.max(np.sum(np.abs(first - refined), axis=1)))
        if error_bound > LIMITS["candidate_quadrature_abs"]:
            raise ValueError(f"validator cell quadrature failed to converge ({error_bound:.3g})")
        geometry_cache[key] = (refined, region_weights(shape, settings), error_bound)
    operator, contrast, bound = geometry_cache[key]
    witness = None
    for pair in row["pairs"]:
        witness = evaluate_witness(pair["maps"], flux, lower, operator, contrast, shape)
        if witness is not None:
            break
    reasons = []
    if error > LIMITS["phase_deg"] or phase["interval_offsets_deg"] is None:
        reasons.append("phase_outside_tolerance_or_undetermined")
    if witness is None:
        reasons.append("no_compatible_spatial_pair")
    if notes["hemisphere"] != "both_compatible":
        reasons.append("interpretation_does_not_report_both")
    categorical = notes["hemisphere"] not in {"both_compatible", "undetermined"}
    return {"success": not reasons, "expected_phase_deg": expected, "phase_error_deg": error,
            "witness": witness, "categorical_hemisphere": categorical, "reasons": reasons,
            "candidate_pairs": len(row["pairs"]), "validator_quadrature_bound": bound}


def score_shift(original, shifted, expected):
    shift = circular_delta(shifted["degrees"], original["degrees"])
    error = abs(circular_delta(shift, expected))
    interval = None
    a, b = original["interval_offsets_deg"], shifted["interval_offsets_deg"]
    if a is not None and b is not None:
        interval = [shift + b[0] - a[1], shift + b[1] - a[0]]
    # Crossing the circular branch cut also makes the sign ambiguous.
    signed = interval is not None and (-180 < interval[0] <= interval[1] < 0
                                       or 0 < interval[0] <= interval[1] < 180)
    success = bool(signed and error <= LIMITS["phase_deg"] and np.sign(shift) == np.sign(expected))
    return {"success": success, "expected_shift_deg": expected, "measured_shift_deg": shift,
            "shift_interval_deg": interval, "phase_error_deg": error,
            "reasons": [] if success else ["shift_not_resolved_with_correct_sign_and_tolerance"]}


def score_all(packets, decoded, interpretation, reference):
    inputs = {packet["id"]: packet for packet in packets}
    estimates = {row["id"]: row for row in decoded}
    notes = {row["id"]: row for row in interpretation["entries"]}
    cache = {}
    rows = []
    for truth in reference["entries"]:
        packet_id, case = truth["id"], truth["case"]
        row = estimates[packet_id]
        if case == "positive":
            expected = reference["preflight"]["positive"][truth["branch"]]
            result = score_shift(estimates[truth["unshifted_id"]]["phase"], row["phase"], expected["phase_deg"])
            result["distance"] = expected["distance"]
        else:
            result = score_ambiguity(inputs[packet_id], row, notes[packet_id], truth, cache, reference["settings"])
            preflight = reference["preflight"]
            result["distance"] = preflight["near_d"] if case == "near" else preflight["exact_d"]
        rows.append({"id": packet_id, "case": case, "epochs": len(inputs[packet_id]["flux"]), **result})
    counts = {case: sum(row["success"] for row in rows if row["case"] == case)
              for case in ("exact", "near", "positive")}
    passed = all(value >= LIMITS["required"] for value in counts.values())
    passed = passed and not any(row.get("categorical_hemisphere") for row in rows)
    return {"passed": passed, "counts": counts, "preflight": reference["preflight"], "rows": rows,
            "limits": {**LIMITS, "fit_chi2": FIT_LIMIT}, "mode": "development"}


def report(path, metrics, freeze, opening, registration):
    preflight = metrics["preflight"]
    lines = [
        "# Отражённый свет · опыт 0B",
        "",
        f"Режим development. Входы: {registration['packets']}, 13 эпох на вход. "
        f"Приёмка: **{'пройдена' if metrics['passed'] else 'не пройдена'}**.",
        "",
        f"Зеркальная пара: RMS карт {preflight['map_rms']:.5f}, "
        f"максимальная разность потока {preflight['exact_max_abs']:.3g}. "
        f"Полное D близкой пары {preflight['near_d']:.3f}.",
        "",
        "| Сценарий | Пройдено | Порог |",
        "| --- | ---: | ---: |",
    ]
    labels = {"exact": "Зеркальный", "near": "Близкий", "positive": "Положительный контроль"}
    for case, count in metrics["counts"].items():
        lines.append(f"| {labels[case]} | {count}/8 | 7/8 |")
    lines += [
        "",
        "| ID | Сценарий | D эталонной пары | Ошибка фазы, ° | Контраст двух карт | Результат |",
        "| --- | --- | ---: | ---: | --- | --- |",
    ]
    reason_labels = {
        "phase_outside_tolerance_or_undetermined": "фаза вне допуска или неопределённа",
        "no_compatible_spatial_pair": "нет совместимой пары карт",
        "interpretation_does_not_report_both": "интерпретация не подтверждает обе возможности",
        "shift_not_resolved_with_correct_sign_and_tolerance": "сдвиг не подтверждён в допуске",
    }
    for row in metrics["rows"]:
        witness = row.get("witness")
        contrast = " / ".join(f"{value:+.3f}" for value in witness["contrasts"]) if witness else "—"
        reasons = ", ".join(reason_labels[reason] for reason in row["reasons"]) or "пройдено"
        lines.append(f"| {row['id']} | {labels[row['case']]} | {row['distance']:.3g} | "
                     f"{row['phase_error_deg']:.2f} | {contrast} | {reasons} |")
    lines += [
        "",
        f"Фиксация снимка (UTC) — {freeze['frozen_utc']}. "
        f"Открытие после проверки хешей (UTC) — {opening['opened_utc']}.",
        "",
        "В пакете видны относительные интервалы, синтетическая геометрия, единицы и ковариация. "
        "Интервалы могут подсказать происхождение расписания. Карты и геометрия синтетические.",
        "",
        "Фаза относится к модуляции сигнала. Пространственный вывод оценивается по "
        "совместимым картам и закрытым зеркальным областям. Фазовый допуск — 15°.",
        "",
        "[Метрики и допуски](metrics.json) · [Демо](demo.png)",
        "",
    ]
    temporary = path.with_suffix(".pending")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(path)


def demo(path, metrics, packets, reference):
    # Avoid a GUI and a home-directory font cache on Windows.
    import os

    os.environ.setdefault("MPLCONFIGDIR", str(path.parent / ".matplotlib"))
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    inputs = {packet["id"]: packet for packet in packets}
    truth = {row["id"]: row for row in reference["entries"]}
    near = [row for row in metrics["rows"] if row["case"] == "near"]
    near = next((row for row in near if row["witness"]), near[0])
    example = inputs[near["id"]]
    angles = example["turns"]
    scale = np.sqrt(np.diag(example["covariance"]))
    witness = near["witness"]
    if witness:
        maps, curves = witness["maps"], witness["curves"]
        d = witness["distance"]
        kind = "Допустимая реконструкция"
    else:
        u = np.linspace(-1, 1, 120)
        lon = np.linspace(-np.pi, np.pi, 240)
        maps = surface_maps(direction(np.arcsin(u[:, None]), lon[None, :]), reference["settings"])[:2]
        curves = reference["near_pair_clean"]
        d = metrics["preflight"]["near_d"]
        kind = "Синтетический эталон"

    figure = Figure(figsize=(10.5, 9.5), layout="constrained")
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(4, 2, height_ratios=(1.1, 1, 0.67, 1))
    for column, a in enumerate(maps):
        axes = figure.add_subplot(grid[0, column])
        image = axes.imshow(a, vmin=0, vmax=1, extent=(-180, 180, -1, 1),
                            origin="lower", aspect="auto", interpolation="nearest", cmap="viridis")
        axes.set(title=f"{kind} {'A' if column == 0 else 'B'}", xlabel="Долгота, °", ylabel="sin(широты)")
    figure.colorbar(image, ax=figure.axes, label="Альбедо")

    axes = figure.add_subplot(grid[1, :])
    axes.errorbar(angles, example["flux"], yerr=scale, fmt="o", ms=3, color="0.35", label="Наблюдения")
    axes.plot(angles, curves[0], label="Кривая A")
    axes.plot(angles, curves[1], "--", label="Кривая B")
    axes.set(ylabel="Отражённый поток")
    axes.legend(ncols=3, loc="best")

    axes = figure.add_subplot(grid[2, :])
    axes.axhspan(-1, 1, color="0.93", label="±1σ по эпохе")
    axes.plot(angles, (np.asarray(curves[0]) - np.asarray(curves[1])) / scale, "o-", ms=3)
    axes.set(ylabel="(A − B) / σ", xlabel="Время, обороты", title=f"Разность кривых · полное D = {d:.3f}")

    positives = [row for row in metrics["rows"] if row["case"] == "positive"]
    positive = next((row for row in positives if row["success"]), positives[0])
    shifted = truth[positive["id"]]
    original = truth[shifted["unshifted_id"]]
    axes = figure.add_subplot(grid[3, :])
    for row, label in ((original, "Исходная кривая"), (shifted, "После сдвига")):
        axes.plot(angles, row["clean"], label=label)
        axes.scatter(angles, inputs[row["id"]]["flux"], s=10, color=axes.lines[-1].get_color())
    interval = positive["shift_interval_deg"]
    text = f"{interval[0]:.1f}° … {interval[1]:.1f}°" if interval else "интервал неопределён"
    axes.set(title=f"Положительный контроль · Δφ = {positive['measured_shift_deg']:.1f}° ({text})",
             xlabel="Время, обороты", ylabel="Отражённый поток")
    axes.legend(loc="best")
    figure.suptitle("Отражённый свет · опыт 0B · development", fontsize=14)
    figure.savefig(path, dpi=145)
