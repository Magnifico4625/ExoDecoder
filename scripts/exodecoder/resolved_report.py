"""Publish the sector series, one figure and its numerical interpretation."""

import csv
import os
from datetime import date, timedelta

from . import epic_data
from .resolved_modulation import BANDS, MODELS, RULES, SECTORS, WINDOWS


NAMES = ("Верхний левый", "Верхний правый", "Нижний левый", "Нижний правый")
BAND_COLORS = {780: "#006567", 680: "#b14e23"}
REASONS = {
    "weak_disk_template": "слабый дисковый шаблон",
    "weak_observed_projection": "слабая проекция наблюдений",
    "undefined_projection": "неопределённая проекция",
    "weak_direction": "слабая пространственная направленность",
    "insufficient_paired_epochs": "недостаточно сопоставленных эпох",
}


def control_day(start):
    return (date.fromisoformat(start) + timedelta(days=RULES["days"]["control"])).isoformat()


def publish_text(path, text):
    temporary = path.with_suffix(".pending")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_series(path, series):
    fields = ("window", "granule", "epoch", "utc", "day", "nm", "sector", "center_east", "center_south",
              "disk_area", "area", "valid_area", "unknown_area", "signal", "partial_contribution",
              "observed", "baseline", "harmonic", "pair_center_offset", "pair_aperture_overlap", "exclusion")
    pending = path.with_suffix(".pending")
    with pending.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for start, rows in series.items():
            for row in rows:
                for sector, observed in zip(SECTORS, row["sectors"], strict=True):
                    writer.writerow({
                        "window": start, "granule": row["id"], "epoch": row["epoch"], "utc": row["utc"],
                        "day": row["day"], "nm": row["nm"], "sector": sector,
                        "center_east": row["center"][0], "center_south": row["center"][1],
                        "disk_area": row["total_area"], **observed,
                        "observed": observed["partial_contribution"] if row["observed"] is not None else None,
                        "pair_center_offset": row["pair_quality"]["center_offset_cells"],
                        "pair_aperture_overlap": row["pair_quality"]["aperture_overlap"],
                        "exclusion": row["exclusion"],
                    })
    pending.replace(path)


def draw(path, series):
    os.environ.setdefault("MPLCONFIGDIR", str(path.parent / ".matplotlib"))
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    fig = Figure(figsize=(13.2, 10.1), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(5, len(WINDOWS), sharex=True, sharey="row")
    for column, start in enumerate(WINDOWS):
        axes[0, column].set_title(control_day(start), fontweight="semibold")
        for nm in BANDS:
            rows = sorted((row for row in series[start] if row["nm"] == nm and "harmonic" in row),
                          key=lambda row: row["t"])
            hours = [(row["t"] - RULES["days"]["control"] * epic_data.DAY) / 3600 for row in rows]
            for level in range(5):
                axis = axes[level, column]
                values = [row if level == 0 else row["sectors"][level - 1] for row in rows]
                color = BAND_COLORS[nm]
                axis.plot(hours, [row["harmonic"] for row in values], color=color, lw=1.65)
                axis.plot(hours, [row["baseline"] for row in values], color=color, lw=1, ls="--", alpha=0.65)
                points = [(hour, row["observed"] if level == 0 else value["partial_contribution"])
                          for hour, row, value in zip(hours, rows, values, strict=True) if row["observed"] is not None]
                if points:
                    x, y = zip(*points, strict=True)
                    axis.scatter(x, y, color=color, s=12, zorder=3)
                axis.set(xlim=(0, 24), xticks=range(0, 25, 6))
                axis.grid(alpha=0.22, linewidth=0.6)
    for side, label in zip(axes[:, 0], ("Весь диск", *NAMES), strict=True):
        side.set_ylabel(label)
    for axis in axes[-1, :]:
        axis.set_xlabel("Время UTC, ч")
    fig.suptitle("Модуляция яркости Земли по секторам диска", fontsize=20, fontweight="semibold")
    axes[0, 1].legend(handles=[
        Line2D([], [], color=BAND_COLORS[780], lw=2, label="780 нм"),
        Line2D([], [], color=BAND_COLORS[680], lw=2, label="680 нм"),
        Line2D([], [], marker="o", linestyle="", color="0.35", label="Наблюдения"),
        Line2D([], [], color="0.35", lw=1.65, label="Первая гармоника"),
        Line2D([], [], color="0.35", lw=1.1, ls="--", label="Однородная модель"),
    ], ncols=5, loc="lower center", bbox_to_anchor=(0.5, 1.20), frameon=False, fontsize=9)
    pending = path.with_suffix(".pending")
    fig.savefig(pending, format="png", dpi=145)
    pending.replace(path)


def optional(value, reason):
    return f"{value:+.3f}" if value is not None else REASONS.get(reason, "неопределённо")


def write_report(path, metrics):
    frame_count = sum(window["frames"] for window in metrics["windows"].values())
    lines = [
        "# Секторная модуляция EPIC",
        "",
        f"Режим development. Обработано {frame_count} компактных кадров из трёх окон V4. "
        "Верх и низ соответствуют северу и югу в проекции видимого диска.",
        "",
        "[Рисунок](resolved-modulation.png) · [Ряды](sectors.csv) · [Численная оценка](metrics.json) · [Протокол](protocol.json)",
        "",
        "## Подписанные секторные доли",
        "",
        "Доли описывают проекцию измеренной модуляции на зафиксированный дисковый прогноз. "
        "Отрицательная доля соответствует вкладу в противофазе. Сумма определённых долей равна единице.",
        "",
        "| Контроль UTC | нм | Эпохи | Уровень проекции диска | Верх. левый | Верх. правый | Ниж. левый | Ниж. правый |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for start, window in metrics["windows"].items():
        for nm, band in window["bands"].items():
            shares = band["shares"]
            values = (" | ".join(f"{value:+.3f}" for value in shares["observed"]) if shares["observed"] is not None
                      else f"{REASONS[shares['reason']]} | — | — | —")
            lines.append(f"| {control_day(start)} | {nm} | {band['epochs']} | "
                         f"{optional(shares['gain'], shares['reason'])} | {values} |")
    lines += ["", "## Согласованность между датами и полосами", "",
              "Косинус считается для отклонений долей от 0,25. Рабочий порог повторяемости 0,80 "
              "должен выполняться во всех трёх парах окон. Значения описывают эти контрольные сутки.",
              "", "| нм | Даты | Косинус |", "| ---: | --- | ---: |"]
    for nm, comparison in metrics["between_windows"].items():
        for pair in comparison["pairs"]:
            days = " / ".join(control_day(day) for day in pair["windows"])
            lines.append(f"| {nm} | {days} | {optional(pair['cosine'], pair['reason'])} |")
    lines += ["", "| Контроль UTC | Сопоставлено эпох 680/780 | Косинус | Отклонено по апертуре |",
              "| --- | ---: | ---: | ---: |"]
    for start, window in metrics["windows"].items():
        result = window["paired_comparison"]
        lines.append(f"| {control_day(start)} | {result['epochs']} | {optional(result['cosine'], result['reason'])} "
                     f"| {result['aperture_rejections']} |")
    lines += ["", "## Ошибки и их компенсация", "",
              "Перекрёстный вклад складывается с суммой секторных MSE. Отрицательный знак означает "
              "частичную компенсацию ошибок. Дисковые RMSE воспроизводят исходную оценку 0A.", "",
              "| Контроль UTC | нм | Модель | RMSE диска | Сумма MSE секторов | Перекрёстный вклад |",
              "| --- | ---: | --- | ---: | ---: | ---: |"]
    names = dict(zip(MODELS, ("Однородная", "Гармоника"), strict=True))
    for start, window in metrics["windows"].items():
        for nm, band in window["bands"].items():
            for model, result in band["errors"].items():
                lines.append(f"| {control_day(start)} | {nm} | {names[model]} | {result['disk_rmse']:.6g} "
                             f"| {result['sector_mse_sum']:.6g} | {result['cross_mse']:+.6g} |")
    excluded = [row for window in metrics["windows"].values() for row in window["excluded_granules"]]
    lines += ["", "## Учёт исходных кадров", ""]
    for row in excluded:
        lines.append(f"- {row['id']} исключена в 0A. Причина — {row['reason']}.")
    lines += ["", "Разметка относится к наблюдаемому диску и документированной ориентации L1B. "
              "Углы обзора и освещения могут меняться между датами.", ""]
    publish_text(path, "\n".join(lines))
