"""Verified real-data input and Blender plates for WASP-43 b."""

import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
from PIL import Image

from . import thermal_scene as scene, thermal_validation as thermal, wasp43b_physics as physics
from .artifacts import digest, read_json, write_json
from .marci_archive import exclusive_operation
from .scene_package import local_asset
from .scene_preview import read_pixels, sample


ART = {**scene.ART, "longitude": 74}
PALETTE = matplotlib.colormaps["inferno"]


def load(file):
    file = file.resolve(strict=True)
    record = read_json(file)
    for key, value in {"schema_version": 1, "target": "WASP-43 b", "mode": "development",
                       "field": "thermal_band_radiance", "unit": "ppm_equivalent_Fp_over_Fs",
                       "shape": list(thermal.SHAPE), "uv": thermal.UV, "band_um": [5, 10.5]}.items():
        if record.get(key) != value:
            raise ValueError(f"WASP-43 b render: incompatible {key}")
    assets = record["sha256"]
    paths = {name: local_asset(file.parent, name, assets) for name in assets}
    freeze = read_json(file.parent / "freeze.json")
    if freeze["sha256"]["planet_scene.json"] != digest(file) or any(
        freeze["sha256"][name] != asset for name, asset in assets.items()
    ):
        raise ValueError("the scene does not match the pre-comparison freeze")
    brightness = np.load(paths[record["map"]], allow_pickle=False)
    profile = read_json(paths[record["profile"]])
    metrics = read_json(paths["metrics.json"])
    protocol = read_json(paths["protocol.json"])
    longitudes = np.asarray(profile["longitude_degrees"])
    coeff = np.asarray(record["coefficients"])
    order = record["order"]
    if (not isinstance(brightness, np.ndarray) or brightness.shape != thermal.SHAPE or coeff.shape != (1 + 2*order,)
            or not np.isfinite(brightness).all() or np.min(brightness) < -1e-4 or metrics["selected_order"] != order
            or not np.allclose(brightness, thermal.basis(np.deg2rad(longitudes), order) @ coeff * 1e6,
                               rtol=0, atol=1e-8)):
        raise ValueError("the scientific scene map is inconsistent with its fitted coefficients")

    def series(path, fields):
        with paths[path].open(newline="", encoding="utf-8") as file_:
            rows = csv.DictReader(file_)
            return np.array([[float(row[key]) if row[key] else np.nan for key in fields] for row in rows])

    observed = series(record["measurement_curve"], ("phase", "observed_planet_ppm", "sigma_ppm", "residual_ppm"))
    predicted = series(record["predicted_curve"], ("phase", "planet_ppm", "lo95_ppm", "hi95_ppm"))
    matrix = physics.visibility(predicted[:, 0] - protocol["secondary_center"] + 0.5,
                                record["inclination_degrees"], order)
    if (len(observed) != metrics["planetary_rows"] or not np.isfinite(observed).all()
            or np.any(observed[:, 2] <= 0) or not np.allclose(predicted[:, 1], matrix @ coeff * 1e6, atol=1e-6)):
        raise ValueError("the phase curves do not match the frozen WASP-43 b fit")
    return brightness, observed, predicted, metrics, protocol, {**assets, "planet_scene.json": digest(file)}


def palette(values, cap):
    return np.asarray(PALETTE(np.asarray(values) / cap, bytes=True))[..., :3]


def write_inputs(folder, brightness, obs, predictions, metrics, protocol):
    cap = float(max(1000, np.ceil(brightness.max() / 1000) * 1000))
    plain = palette(brightness, cap)
    # Mark grid lines on the image, with the source radiances stored separately.
    chart = plain.copy()
    rows = (6, 12, 24, 36, 42)
    cols = list(range(0, thermal.SHAPE[1], 12))
    chart[list(rows), :] = 0.8 * chart[list(rows), :] + 0.2 * np.array([207, 220, 232])
    chart[:, cols] = 0.8 * chart[:, cols] + 0.2 * np.array([207, 220, 232])
    Image.fromarray(chart[::-1]).save(folder / "thermal-map.png")
    art_palette = matplotlib.colors.LinearSegmentedColormap.from_list(
        "wasp_proxy", ("#152039", "#36496c", "#705a78", "#925c53", "#d28657", "#f7c187"))
    paint = art_palette(brightness / cap, bytes=True)[..., :3]
    Image.fromarray(paint[::-1]).save(folder / "atmosphere-map.png")
    marks = {**scene.MARKERS, "meridian": (1, 18, 72, (244, 246, 245))}
    if metrics["uncertainty"]["longitude_sign"] != "undetermined":
        marks["hotspot"] = (1, 25, int(np.argmax(brightness[0])), (255, 121, 51))
    scene.write_control_texture(folder, marks)
    scientific_plate(folder / "Scientific plate.png", obs, predictions, cap, metrics, protocol)
    atmosphere_plate(folder / "Atmosphere plate.png")
    return marks, plain


def scientific_plate(path, curve, prediction, limit, metrics, protocol):
    from matplotlib.patches import Circle, Rectangle

    w, h = scene.SCIENCE["size"]
    ground, panel, grid, muted, color = "#101623", "#182435", "#374962", "#B6C5D6", "#F8B77D"
    fig, page = scene.page_figure(scene.SCIENCE["size"], ground)

    def label(x, y, value, size, tint="#F4F4EF", weight="normal", align="left"):
        page.text(x, y, value, fontsize=size, color=tint, weight=weight, ha=align, va="center")

    label(72, 66, "EXODECODER   /   JWST · MIRI", 12, color, "bold")
    label(72, 134, "Тепловая карта WASP‑43 b", 42, weight="bold")
    label(75, 190, "Наблюдения Eureka v1   ·   5–10,5 мкм   ·   ранний научный пилот", 16, muted)
    page.plot((74, 1525), (227, 227), color=grid, linewidth=1)
    scale = w / scene.SCIENCE["width"]
    cx = w / 2 + scale * scene.SCIENCE["center"][0]
    cy = h / 2 - scale * scene.SCIENCE["center"][1]
    radius = scale * scene.SCIENCE["radius"]
    page.add_patch(Circle((cx, cy), radius + 3, fill=False, edgecolor="#607080", linewidth=1.1))
    for longitude, caption in ((-60, "60° з. д."), (0, "0°"), (60, "60° в. д.")):
        x = cx + radius * np.sin(np.deg2rad(longitude))
        y = cy + radius * np.cos(np.deg2rad(longitude)) + 6
        page.plot((x, x), (y, y + 8), color=muted, linewidth=0.8)
        offset, alignment = (-6, "right") if longitude < 0 else (6, "left") if longitude > 0 else (0, "center")
        label(x+offset, y + 24, caption, 10, muted, align=alignment)
    order = metrics["selected_order"]
    maximum = metrics["estimates"]["longitude_degrees"]
    direction = metrics["uncertainty"]["longitude_sign"]
    labels = {"east": "в. д.", "west": "з. д."}
    if maximum is not None and direction in labels:
        angle = f"{abs(maximum):.1f}".replace(".", ",")
        label(cx, 745, f"Максимум карты  {angle}° {labels[direction]}", 19, weight="bold", align="center")
        bounds = metrics["uncertainty"]["blocks"]["0.03"]["intervals"]["longitude_degrees"]
        lo, hi = sorted((abs(bounds[0]), abs(bounds[-1])))
        interval = f"{lo:.1f}–{hi:.1f}".replace(".", ",")
        label(cx, 780, f"95% интервал долготы  {interval}° {labels[direction]}", 12, muted, align="center")
    else:
        label(cx, 745, "Долгота максимума неопределённа", 17, weight="bold", align="center")
    label(179, 819, "Яркость  ·  эквивалент ppm Fₚ/F★", 12)
    page.imshow(palette(np.linspace(0, limit, 256), limit)[None], extent=(179, 685, 855, 835),
                aspect="auto", interpolation="nearest", zorder=2)
    for x, tick in ((179, 0), (432, limit / 2), (685, limit)):
        label(x, 877, f"{tick:.0f}", 10, muted, align="center")
    panel_box = Rectangle((804, 266), 722, 593, facecolor=panel, edgecolor=grid, linewidth=0.8)
    page.add_patch(panel_box)
    label(848, 312, "Инфракрасная фазовая кривая", 23, weight="bold")
    description = {0: "однородная модель", 1: "первая гармоника", 2: "две продольные гармоники"}
    label(849, 347, f"Измерения JWST, {description[order]}, 95% интервал", 12, muted)

    def axis(bottom, height):
        ax = fig.add_axes((923 / w, (h - bottom) / h, 548 / w, height / h), facecolor=panel)
        for line in ax.spines.values():
            line.set_visible(False)
        ax.tick_params(colors=muted, length=0, pad=5, labelsize=10)
        ax.grid(axis="y", color=grid, linewidth=0.55)
        ax.set_xlim(0, 1)
        width = protocol["transit_and_eclipse_outer_halfwidth"]
        secondary = protocol["secondary_center"]
        for a, b in ((0, width), (secondary-width, secondary+width), (1-width, 1)):
            ax.axvspan(a, b, color="#778399", alpha=0.18)
        return ax

    phase, flux, _, residual = curve.T
    predicted, estimate, low, high = prediction.T
    top = axis(644, 248)
    top.scatter(phase, flux, s=1.2, color="#AAC4DE", alpha=0.19, linewidths=0)
    top.plot(predicted, estimate, color=color, linewidth=1.45)
    if np.isfinite(low).all() and np.isfinite(high).all():
        top.fill_between(predicted, low, high, color=color, alpha=0.3)
    top.set(xticks=[], ylabel="Поток планеты, ppm")
    top.yaxis.label.set_color(muted)
    bottom = axis(786, 103)
    bottom.axhline(0, color=muted, linewidth=0.8)
    bottom.scatter(phase, residual, s=0.9, color=color, alpha=0.22, linewidths=0)
    bottom.set(xticks=[0, .25, .5, .75, 1], ylabel="Остатки, ppm", xlabel="Орбитальная фаза")
    bottom.yaxis.label.set_color(muted)
    bottom.xaxis.label.set_color(muted)
    page.plot((74, 1525), (916, 916), color=grid, linewidth=1)
    label(74, 940, "Продольный профиль распространён по широте  ·  Серым отмечены исключённые фазы", 11, muted)
    fig.savefig(path, facecolor=ground)


def atmosphere_plate(path):
    w, h = ART["size"]
    fig, page = scene.page_figure(ART["size"], "#090C13")
    x, y = np.meshgrid(np.linspace(0, 1, 800), np.linspace(0, 1, 480))
    haze = np.exp(-((x - 0.70)**2 + (y - 0.5)**2) * 8)
    page.imshow(np.array([0.025, 0.031, 0.050]) + haze[..., None] * [0.038, 0.053, 0.091],
                extent=(0, w, h, 0), aspect="auto")
    rng = np.random.default_rng(4302)
    page.scatter(rng.uniform(0, w, 180), rng.uniform(0, h, 180), s=rng.uniform(0.1, 2.4, 180), color="#C4D1E6",
                 alpha=0.42, linewidths=0)
    page.plot((76, 573), (98, 98), color="#60718C", linewidth=0.9)
    for text, y_pos, size, color, weight in (
        ("EXODECODER   /   РЕАЛЬНАЯ ЭКЗОПЛАНЕТА", 133, 11, "#F6BF91", "bold"),
        ("WASP‑43 b", 266, 61, "#F6EEE6", "bold"),
        ("Атмосферный вид", 383, 23, "#F6BF91", "normal"),
        ("Тепловое распределение восстановлено", 496, 14, "#C6CDD9", "normal"),
        ("из наблюдений JWST/MIRI.", 526, 14, "#C6CDD9", "normal"),
        ("Видимый цвет, облака и мелкие", 586, 14, "#C6CDD9", "normal"),
        ("структуры иллюстративны.", 616, 14, "#C6CDD9", "normal"),
    ):
        page.text(76, y_pos, text, fontsize=size, color=color, weight=weight, va="center")
    fig.savefig(path, facecolor="#090C13")


def execute(source, root, executable):
    root = root.resolve()
    values, obs, predictions, metrics, protocol, hashes = load(source)
    settings = {"science": scene.SCIENCE, "art": ART, "control": scene.CONTROL, "samples": 24, "seed": 17, "threads": 4}
    with exclusive_operation(root):
        with TemporaryDirectory(prefix="wasp43b-blender-", dir=root) as temporary:
            folder = Path(temporary).resolve()
            if folder.parent != root:
                raise ValueError("invalid Blender preview directory")
            markers, plain = write_inputs(folder, values, obs, predictions, metrics, protocol)
            pixels = scene.render_portable(folder, executable, settings)
            checks = scene.verify_markers(folder, markers)
            science = read_pixels(folder / "scientific_view.png", scene.SCIENCE["size"])
            color_errors = []
            for col in range(50, 94, 2):
                if col % 12 == 0:
                    continue
                x, y = scene.coordinates(scene.SCIENCE, 25, col, 1)
                color_errors.append(int(np.max(np.abs(sample(science, x, y) - plain[25, col]))))
            if max(color_errors) > 3 or hashes != load(source)[-1]:
                raise ValueError("WASP-43 b scientific pixels or frozen inputs do not match the export")
            files = ("planet.blend", *scene.VIEWS)
            manifest = {"mode": "development", "blender": read_json(folder / "blender.json"),
                        "input_sha256": hashes, "pixel_sha256": pixels,
                        "outputs": {name: digest(folder / name) for name in files},
                        "markers": checks, "map_color_max_rgb_error": max(color_errors),
                        "standalone_switch_reproduced_pixels": True}
            write_json(folder / "render_manifest.json", manifest)
            for name in (*files, "render_manifest.json"):
                os.replace(folder / name, root / name)
    return {"blender": manifest["blender"]["version"], "pixel_sha256": pixels}
