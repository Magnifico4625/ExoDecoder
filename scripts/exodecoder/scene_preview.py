"""Scientific preview graphics and checks against Blender's rendered pixels."""

import math

import matplotlib
import numpy as np
from PIL import Image

from .scene_package import MAP_SHAPE


MAP_NAMES = ("south-brighter", "north-brighter")
SCIENCE = {
    "size": (1600, 960), "width": 12.8, "radius": 1.32,
    "centers": ((-4.064, -0.024), (-0.704, -0.024)),
}
CONTROL = {
    "size": (1280, 320), "width": 12.8, "radius": 1.35,
    "centers": ((-4.8, 0), (-1.6, 0), (1.6, 0), (4.8, 0)),
}
VARIANTS = ("control", "flip-latitude", "reverse-longitude", "shift-seam")
MARKERS = {
    "north": (1, 9, 11, (239, 96, 93)),
    "south": (1, 0, 12, (87, 190, 245)),
    "east": (1, 5, 15, (251, 193, 81)),
    "west": (1, 4, 8, (118, 222, 164)),
    "seam-west": (-1, 5, 0, (203, 144, 255)),
    "seam-east": (-1, 4, 23, (247, 145, 201)),
}
PALETTE = matplotlib.colormaps["cividis"]
LEGEND = (142, 820, 811, 833)


def colors(values):
    return np.asarray(PALETTE(values, bytes=True), dtype=np.uint8)[..., :3]


def write_graphics(folder, maps, contrasts, peaks):
    for name, array in zip(MAP_NAMES, maps, strict=True):
        Image.fromarray(colors(array)[::-1]).save(folder / f"{name}.png")
    markers = np.full((*MAP_SHAPE, 3), (23, 30, 43), dtype=np.uint8)
    for _, row, col, color in MARKERS.values():
        markers[row, col] = color
    for name, array in zip(VARIANTS, (markers, markers[::-1], markers[:, ::-1],
                                    np.roll(markers, 1, axis=1)), strict=True):
        Image.fromarray(array[::-1]).save(folder / f"{name}.png")
    chart(folder / "chart.png", contrasts, peaks)


def chart(path, contrasts, peaks):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle, Rectangle

    w, h = SCIENCE["size"]
    ground, panel, line = "#101925", "#182637", "#314357"
    text, muted, accent = "#F2F5F6", "#B0C0CE", "#8FE5DF"
    fig = Figure(figsize=(w / 100, h / 100), dpi=100, facecolor=ground)
    FigureCanvasAgg(fig)
    page = fig.add_axes((0, 0, 1, 1), frameon=False, xlim=(0, w), ylim=(h, 0))
    page.set_axis_off()

    def label(x, y, value, size, color=text, weight="normal", align="left"):
        page.text(x, y, value, fontsize=size, color=color, fontweight=weight, ha=align, va="center")

    label(72, 65, "EXODECODER   /   ОТРАЖЁННЫЙ СВЕТ", 12, accent, "bold")
    label(72, 132, "Две карты, один сигнал", 44, text, "bold")
    label(74, 194, "Обе карты воспроизводят потоки 4×4 в пределах численного допуска.", 18, muted)
    page.plot((72, 1528), (234, 234), color=line, linewidth=1)

    scale = w / SCIENCE["width"]
    cy = h / 2 - SCIENCE["centers"][0][1] * scale
    radius = SCIENCE["radius"] * scale
    for (y, _), caption, value in zip(SCIENCE["centers"], ("Юг ярче", "Север ярче"), contrasts, strict=True):
        cx = w / 2 + y * scale
        page.add_patch(Circle((cx, cy), radius + 3, fill=False, edgecolor="#586F82", linewidth=1.1))
        label(cx, 694, caption, 20, text, "bold", "center")
        number = f"{value:+.5f}".replace("-", "−").replace(".", ",")
        label(cx, 735, f"Контраст {number}", 15, muted, align="center")
    label(142, 792, "Альбедо", 13, text)
    left, right, top, bottom = LEGEND
    page.imshow(colors(np.linspace(0, 1, 256))[None, ...], extent=(left, right, bottom, top),
                aspect="auto", interpolation="nearest", zorder=2)
    label(142, 855, "0", 11, muted)
    label(481, 855, "0,5", 11, muted, align="center")
    label(820, 855, "1", 11, muted, align="right")

    page.add_patch(Rectangle((970, 286), 558, 539, facecolor=panel, edgecolor=line, linewidth=0.8))
    label(1009, 334, "Разность потоков", 23, text, "bold")
    label(1010, 373, "Максимум |ΔF| / ε по 16 пикселям", 13, muted)
    axis = fig.add_axes((1048 / w, (h - 693) / h, 428 / w, 270 / h), facecolor=panel)
    axis.set(xlim=(0.6, 13.4), ylim=(-0.02, 1.16), xticks=[1, 4, 7, 10, 13], yticks=[0, 0.5, 1])
    axis.set_yticklabels(("0", "0,5", "1"))
    axis.tick_params(colors=muted, labelsize=10, length=0, pad=8)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.grid(axis="y", color=line, linewidth=0.65)
    axis.axhline(1, color="#F6C479", linewidth=1.2, linestyle=(0, (4, 3)))
    axis.text(13.15, 1.04, "допуск", color="#F6C479", fontsize=10, ha="right")
    axis.plot(range(1, 14), peaks, color=accent, marker="o", markersize=4, linewidth=1.5)
    axis.set_xlabel("Эпоха", labelpad=10, color=muted, fontsize=11)
    maximum = f"{max(peaks) * 100:.1f}".replace(".", ",")
    label(1010, 780, f"Пиковая разность  {maximum}% допуска", 14, accent, "bold")

    page.plot((72, 1528), (897, 897), color=line, linewidth=1)
    label(73, 925, "Синтетический опыт  •  13 эпох  •  208 отсчётов  •  независимая проекция", 11, muted)
    fig.savefig(path, facecolor=ground)


def projected_center(layout, center_index, row, col, hemisphere):
    """Analytic orthographic projection of a source cell center, independent of mesh UV."""
    w, h = layout["size"]
    y, z = layout["centers"][center_index]
    sphere_z = 2 * (row + 0.5) / MAP_SHAPE[0] - 1
    longitude = math.tau * ((col + 0.5) / MAP_SHAPE[1] - 0.5)
    sphere_y = math.sqrt(1 - sphere_z**2) * math.sin(longitude)
    pixels_per_unit = w / layout["width"]
    return (int(w / 2 + pixels_per_unit * (y + hemisphere * layout["radius"] * sphere_y)),
            int(h / 2 - pixels_per_unit * (z + layout["radius"] * sphere_z)))


def read_pixels(path, size):
    with Image.open(path) as image:
        if image.size != tuple(size):
            raise ValueError(f"{path.name}: unexpected Blender image size")
        return np.asarray(image.convert("RGB"), dtype=np.int16)


def sample(pixels, x, y):
    return np.median(pixels[y-1:y+2, x-1:x+2], axis=(0, 1)).astype(int)


def verify_pixels(folder, maps):
    controls = {side: read_pixels(folder / f"control-{side}.png", CONTROL["size"]) for side in (1, -1)}
    checks = {}
    for index, variant in enumerate(VARIANTS):
        observed = {}
        for mark, (side, row, col, expected) in MARKERS.items():
            x, y = projected_center(CONTROL, index, row, col, side)
            actual = sample(controls[side], x, y)
            observed[mark] = {"pixel": [x, y], "camera_side": side, "expected": list(expected),
                              "actual": actual.tolist(), "matches": bool(np.abs(actual - expected).max() <= 2)}
        checks[variant] = observed
    if not all(item["matches"] for item in checks["control"].values()):
        raise ValueError(f"orientation markers failed: {checks['control']}")
    required = {"flip-latitude": ("north", "south"), "reverse-longitude": ("east", "west"),
                "shift-seam": ("seam-west", "seam-east")}
    if any(all(checks[variant][marker]["matches"] for marker in markers) for variant, markers in required.items()):
        raise ValueError("the control render did not detect an injected UV orientation error")

    pixels = read_pixels(folder / "scientific_view.png", SCIENCE["size"])
    sampled = []
    for index, values in enumerate(maps):
        expected = colors(values).astype(int)
        errors = []
        for row in range(MAP_SHAPE[0]):
            for col in range(8, 16):
                x, y = projected_center(SCIENCE, index, row, col, 1)
                errors.append(int(np.abs(sample(pixels, x, y) - expected[row, col]).max()))
        if max(errors) > 2:
            raise ValueError(f"globe {index}: sampled albedo colors differ by {max(errors)} RGB steps")
        sampled.append({"map": MAP_NAMES[index], "samples": len(errors), "max_rgb_error": max(errors)})
    left, right, top, bottom = LEGEND
    bar_samples = []
    for level in (0.1, 0.25, 0.5, 0.75, 0.9):
        x, y = round(left + level * (right - left)), (top + bottom) // 2
        error = int(np.abs(sample(pixels, x, y) - colors(level)).max())
        if error > 2:
            raise ValueError(f"albedo legend differs from the globe palette at {level}")
        bar_samples.append({"albedo": level, "pixel": [x, y], "max_rgb_error": error})
    return {"control": checks["control"], "injected_errors": {
        variant: [marker for marker in markers if not checks[variant][marker]["matches"]]
        for variant, markers in required.items()}, "scientific_color_samples": sampled, "legend_samples": bar_samples}
