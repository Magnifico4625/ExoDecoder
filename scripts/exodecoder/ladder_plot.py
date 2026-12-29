"""Lay out the ladder figure from the frozen validator's numerical outputs."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure

from . import ladder_optics as optics, ladder_report
from .artifacts import read_json


def evaluate(root, output=None):
    output = output or root / "result"
    result = ladder_report.evaluate(root, output)
    render(output / "ladder.png", read_json(output / "metrics.json"))
    return result


def render(path, metrics):
    cases = {(row["index"], row["level"]): row for row in metrics["cases"]}
    fig = Figure(figsize=(14, 7), facecolor="white")
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(5, 5, height_ratios=(1, 0.11, 1, 0.11, 0.055),
                           width_ratios=(1, 0.77, 0.77, 1, 1), left=0.045, right=0.985,
                           top=0.89, bottom=0.105, wspace=0.13, hspace=0.29)
    fig.suptitle("Отражённый свет · различим ли север и юг?", fontsize=18, y=0.975)
    latitude = np.rad2deg(np.arcsin(np.linspace(-1, 1, optics.SHAPE[0] + 1)))
    longitude = np.linspace(-180, 180, optics.SHAPE[1] + 1)
    normalization = Normalize(0, 1)

    def paint(slot, a, title, show_latitude=False):
        ax = fig.add_subplot(slot)
        ax.set(xlim=(-180, 180), ylim=(-90, 90), xticks=[], yticks=[])
        ax.set_title(title, fontsize=11, pad=6)
        ax.axhline(0, color="white", linewidth=0.6, alpha=0.8, zorder=2)
        if a is not None:
            ax.pcolormesh(longitude, latitude, a, cmap="cividis", norm=normalization, shading="flat")
        if show_latitude:
            ax.set_yticks([-90, 0, 90], ["Ю", "0°", "С"])

    def caption(slot, label):
        ax = fig.add_subplot(slot)
        ax.set_axis_off()
        ax.text(0.5, 0.65, label, ha="center", va="center", fontsize=9.5)

    def interval(row):
        if row["interval"] is None:
            return "Численная диагностика"
        low, high = row["interval"]
        return f"C = {row['estimate']:+.4f}  [{low:+.4f}, {high:+.4f}]"

    for index in range(2):
        r = 2 * index
        disk = cases[index, 1]
        paint(grid[r, 0], disk["true_map"], ("Скрытая карта", "Зеркальная карта")[index], True)
        caption(grid[r + 1, 0], f"Истинный C = {disk['contrast']:+.4f}")
        for side, label in enumerate(("Юг допустим", "Север допустим")):
            paint(grid[r, side + 1], disk["maps"][side], f"1×1 · {label}")
        caption(grid[r + 1, 1:3], interval(disk))
        for col, level in enumerate((2, 4), 3):
            row = cases[index, level]
            representative = np.mean(row["maps"], axis=0) if row["maps"] else None
            title = "Допустимая карта" if representative is not None else "Нет допустимой карты"
            paint(grid[r, col], representative, f"{level}×{level} · {title}")
            caption(grid[r + 1, col], interval(row))

    scale = ScalarMappable(norm=normalization, cmap="cividis")
    fig.colorbar(scale, cax=fig.add_subplot(grid[4, 1:4]), orientation="horizontal", label="Альбедо")
    fig.savefig(path, dpi=160)
