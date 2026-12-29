"""Independent validation and the single comparison figure after disclosure."""

import csv

import numpy as np

from . import ladder_optics as optics, ladder_role as role, ladder_study as study
from .artifacts import digest, read_json
from .sector_forward import keep


def verify_witnesses(packet, decoded, matrix):
    maps = np.asarray(decoded["maps"], dtype=float)
    if decoded["interval"] is None:
        if maps.size or decoded["status"] not in ("incompatible", "numerical_error"):
            raise ValueError("the solver failure has an inconsistent output")
        return None
    if maps.shape != (2, *optics.SHAPE) or not np.isfinite(maps).all() or maps.min() < 0 or maps.max() > 1:
        raise ValueError("the ladder witness does not lie in the albedo box")
    flat = maps.reshape(2, -1)
    weights = optics.contrast_vector()
    interval = flat @ weights
    if (not np.allclose(interval, decoded["interval"], rtol=0, atol=role.SIGN_TOL)
            or decoded["status"] != role.classify(*interval)
            or not np.isclose(decoded["estimate"], interval.mean(), rtol=0, atol=role.SIGN_TOL)):
        raise ValueError("the contrast and interval do not match the two witness maps")
    counts = np.asarray(packet["counts"]).ravel()
    active, low, high = role.poisson_region(matrix, counts)
    calculated = optics.EXPOSURE * (matrix[active] @ flat.T)
    # One envelope covers the solver bounds and one the independent quadrature.
    padding = 2 * np.asarray(packet["numerical_counts"]).ravel()[active] + role.SOLVER_TOL_COUNTS
    excess = max(0.0, float(np.max(low[:, None] - calculated)), float(np.max(calculated - high[:, None])))
    if np.any(calculated < (low - padding)[:, None]) or np.any(calculated > (high + padding)[:, None]):
        raise ValueError("a decoder witness fails the independent photon check")
    return {"rms_difference": float(np.sqrt(np.mean((maps[1] - maps[0])**2))),
            "max_photon_interval_excess_before_numerical_allowance": excess}


def opened_truth(root, packages):
    for path, key in (("seed.json", "seed_sha256"), ("master.npz", "master_sha256"), ("truth.json", "truth_sha256")):
        if digest(root / "private" / path) != packages[key]:
            raise ValueError("a private ladder artifact differs from the batch seal")
    keep(root / "opening.json", {"freeze_sha256": digest(root / "freeze.json"),
                                 "truth_sha256": packages["truth_sha256"], "cases": 6})
    return read_json(root / "private/truth.json")


def evaluate(root, output=None):
    from . import reflected_ladder as experiment

    frozen, registration, packages, results = experiment.checked_freeze(root)
    truth = opened_truth(root, packages)
    with np.load(root / "private/master.npz", allow_pickle=False) as archive:
        masters = archive["counts"]
    if (masters.shape != (2, role.EPOCHS, optics.MASTER, optics.MASTER)
            or not np.array_equal(masters[0, :, ::-1], masters[1])):
        raise ValueError("master detector observations do not form the frozen mirror pair")
    records = {row["id"]: row["level"] for row in packages["records"]}
    cases = []
    levels = {}
    turns = registration["turns"]
    contrast_vector = optics.contrast_vector()
    for level in optics.LEVELS:
        truth_ids = truth["ids"][str(level)]
        if any(records.get(key) != level for key in truth_ids) or len(set(truth_ids)) != 2:
            raise ValueError("the disclosed maps do not match the six sealed inputs")
        matrix = study.reference_operator(turns, level)
        summed = optics.coarsen(masters, level)
        start = len(cases)
        for index, key in enumerate(truth_ids):
            case = root / "cases" / key
            packet = read_json(case / experiment.DEC_INPUT)
            decoded = results[key]
            true_map = np.asarray(truth["maps"][index], dtype=float)
            contrast = float(contrast_vector @ true_map.ravel())
            if (not np.array_equal(packet["counts"], summed[index])
                    or abs(contrast - truth["contrasts"][index]) > role.SIGN_TOL):
                raise ValueError("the disclosed map or its counts changed")
            certificate = verify_witnesses(packet, decoded, matrix)
            interval = decoded["interval"]
            true_sign = "north" if contrast > 0 else "south"
            cases.append({"level": level, "index": index, "id": key, "true_map": true_map.tolist(),
                          "contrast": contrast, "true_sign": true_sign,
                          "estimate": decoded["estimate"], "interval": interval, "maps": decoded["maps"],
                          "status": decoded["status"], "certificate": certificate,
                          "covers_truth": bool(interval and interval[0] - role.SIGN_TOL <= contrast
                                               <= interval[1] + role.SIGN_TOL)})
        pair = cases[start:]
        levels[str(level)] = ("resolved" if all(row["status"] == row["true_sign"] for row in pair)
                              else "ambiguous" if all(row["status"] in ("ambiguous", row["true_sign"]) for row in pair)
                              else "invalid")
    for row in (item for item in cases if item["level"] == 1):
        bounds = row["interval"]
        if bounds is None or bounds[0] >= -role.SIGN_TOL or bounds[1] <= role.SIGN_TOL:
            raise ValueError("1x1 must retain two independently verified alternatives of opposite sign")
    winner = next((level for level in optics.LEVELS if levels[str(level)] == "resolved"), None)
    metrics = {"mode": frozen["mode"], "levels": levels, "coarsest": winner, "cases": cases,
               "thresholds": read_json(root / "calibration.json")["thresholds"],
               "truth_contrasts": truth["contrasts"], "photos_per_epoch": truth["photoelectrons"],
               "freeze_sha256": digest(root / "freeze.json")}
    output = output or root / "result"
    keep(output / "metrics.json", metrics)
    write_summary(output, metrics)
    figure(output / "ladder.png", metrics)
    return {"mode": metrics["mode"], "levels": levels, "coarsest": winner, "thresholds": metrics["thresholds"],
            "truth_contrasts": metrics["truth_contrasts"]}


def write_summary(output, metrics):
    labels = {"north": "север", "south": "юг", "ambiguous": "знак не определён",
              "incompatible": "модель несовместима", "numerical_error": "численная ошибка"}
    winner = metrics["coarsest"]
    if winner is not None:
        text = f"Оба знака определены на уровне {winner}×{winner}."
    elif "invalid" in metrics["levels"].values():
        text = "Серия содержит неверную классификацию или численную диагностику."
    else:
        text = "Критерий определения полушария не достигнут до 4×4 включительно."
    lines = ["# Отражённый свет · лестница разрешений", "", f"**{text}** Режим `blind`.", "",
             "Две зеркальные карты и три вложенных разрешения используют одно расписание и связанные "
             "пуассоновские реализации. Контраст `C` равен разности средних альбедо севера и юга по площади.",
             "", "| Истинный C | Разрешение | Оценка C | Интервал | Вывод |", "| ---: | --- | ---: | --- | --- |"]
    rows = []
    for case in sorted(metrics["cases"], key=lambda row: (row["index"], row["level"])):
        low, high = case["interval"] or (None, None)
        estimate = case["estimate"]
        row = {"map": case["index"] + 1, "level": case["level"], "truth": case["contrast"],
               "estimate": estimate, "lower": low, "upper": high, "status": case["status"],
               "covers_truth": case["covers_truth"]}
        rows.append(row)
        interval = f"[{low:+.4f}, {high:+.4f}]" if low is not None else "—"
        center = f"{estimate:+.4f}" if estimate is not None else "—"
        n = case["level"]
        lines.append(f"| {case['contrast']:+.4f} | {n}×{n} | {center} | {interval} | {labels[case['status']]} |")
    lights = ", ".join(f"{n}×{n} — " + (f"{value:.2f}" if value is not None else "в диапазоне до 0,20 не найден")
                       for n, value in metrics["thresholds"].items())
    lines += ["", f"Порог по открытой калибровке — {lights}.", "",
              "Вывод относится к межполушарному контрасту для заданной геометрии, сетки и фотонного шума.",
              "", "[Рисунок](ladder.png) · [Численная таблица](scores.csv) · [Фиксация](../freeze.json)", ""]
    with (output / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def figure(path, metrics):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    by_case = {(row["index"], row["level"]): row for row in metrics["cases"]}
    fig = Figure(figsize=(14, 6), layout="constrained", facecolor="white")
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(2, 4, width_ratios=(1, 1.7, 1, 1))
    fig.suptitle("Отражённый свет · различим ли север и юг?", fontsize=17)
    latitude = np.rad2deg(np.arcsin(np.linspace(-1, 1, optics.SHAPE[0] + 1)))
    longitude = np.linspace(-180, 180, optics.SHAPE[1] + 1)
    normalization = Normalize(0, 1)
    axes = []

    def paint(axis, a):
        axes.append(axis)
        axis.set_ylim(-90, 90)
        axis.set_xlim(-180, 180)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.axhline(0, color="white", linewidth=0.6, alpha=0.8, zorder=2)
        if a is not None:
            axis.pcolormesh(longitude, latitude, a, cmap="cividis", norm=normalization, shading="flat")
        else:
            axis.text(0.5, 0.5, "Нет допустимой карты", ha="center", va="center", transform=axis.transAxes, fontsize=9)

    for index in range(2):
        true = by_case[index, 1]
        ax = fig.add_subplot(grid[index, 0])
        paint(ax, true["true_map"])
        ax.set_title("Скрытая карта" if index == 0 else "Зеркальная карта")
        ax.set_xlabel(f"Истинный C = {true['contrast']:+.3f}")
        ax.set_yticks([-90, 0, 90], ["Ю", "0°", "С"])
        sub = grid[index, 1].subgridspec(2, 2, height_ratios=(1, 0.15), hspace=0.04, wspace=0.03)
        low, high = true["interval"]
        for side, name in enumerate(("Юг допустим", "Север допустим")):
            ax = fig.add_subplot(sub[0, side])
            paint(ax, true["maps"][side])
            ax.set_title(f"1×1 · {name}", fontsize=10)
        caption = fig.add_subplot(sub[1, :])
        caption.set_axis_off()
        caption.text(0.5, 0.5, f"C = {true['estimate']:+.3f}  [{low:+.3f}, {high:+.3f}]",
                     ha="center", va="center", fontsize=9)
        for col, level in enumerate((2, 4), 2):
            row = by_case[index, level]
            a = np.mean(row["maps"], axis=0) if row["maps"] else None
            ax = fig.add_subplot(grid[index, col])
            paint(ax, a)
            if row["interval"] is None:
                ax.set_title(f"{level}×{level} · расчёт неприменим", fontsize=10)
            else:
                low, high = row["interval"]
                ax.set_title(f"{level}×{level} · допустимая карта", fontsize=10)
                ax.set_xlabel(f"C = {row['estimate']:+.3f}\n[{low:+.3f}, {high:+.3f}]")
    scale = ScalarMappable(norm=normalization, cmap="cividis")
    fig.colorbar(scale, ax=axes, orientation="horizontal", aspect=48, shrink=0.58, pad=0.06, label="Альбедо")
    fig.savefig(path, dpi=160)
