"""Export and verify the scientific and atmospheric views of the thermal control."""

import csv
import math
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
from PIL import Image

from . import thermal_validation as thermal
from .artifacts import digest, hexdigest, read_json, write_json
from .marci_archive import exclusive_operation
from .scene_package import local_asset
from .scene_preview import read_pixels, sample
from .scene_render import blender


WORKER = Path(__file__).with_name("blender_thermal_worker.py")
SCIENCE = {"size": (1600, 960), "width": 12.8, "center": (-2.97, -0.02), "radius": 1.66}
ART = {"size": (1600, 960), "width": 12.8, "center": (2.24, -0.05), "radius": 2.96, "longitude": 49}
CONTROL = {"size": (600, 600), "width": 3.2, "center": (0, 0), "radius": 1.37}
MARKERS = {
    "north": (1, 41, 71, (234, 93, 81)), "south": (1, 6, 72, (95, 188, 240)),
    "east": (1, 28, 91, (252, 208, 84)), "west": (1, 20, 52, (81, 225, 146)),
    "seam-east": (-1, 21, 143, (244, 139, 192)), "seam-west": (-1, 26, 0, (200, 145, 255)),
}
VIEWS = ("scientific_view.png", "atmosphere_view.png")
CURVE_FIELDS = ("phase", "observed", "sigma", "predicted", "constant", "residual", "truth")
SCALE = (0.5, 1.5)
PALETTE = matplotlib.colormaps["inferno"]


def load(scene_path):
    scene_path = scene_path.resolve(strict=True)
    record = read_json(scene_path)
    expected = {"schema_version": 1, "field": "thermal_band_radiance", "unit": "1", "band": thermal.SPECTRAL_BAND,
                "mode": "development", "shape": list(thermal.SHAPE), "range": list(SCALE), "uv": thermal.UV,
                "longitude_positive": "east", "assumption": "constant_over_latitude", "case": "east", "repeat": 0}
    if not isinstance(record, dict) or any(record.get(key) != value for key, value in expected.items()):
        raise ValueError("the thermal scene schema or orientation is unsupported")
    hashes = record["sha256"]
    names = (record["map"], record["uncertainty"], record["phase_curve"], "protocol.json", "metrics.json")
    if set(hashes) != set(names) or len(set(names)) != 5:
        raise ValueError("thermal map provenance or scene assets are incomplete")
    map_path, profile_path, curve_path, protocol_path, metrics_path = (
        local_asset(scene_path.parent, name, hashes) for name in names
    )
    brightness = np.load(map_path, allow_pickle=False)
    coeff = np.asarray(record["coefficients"], dtype=float)
    profile, protocol, metrics = [read_json(path) for path in (profile_path, protocol_path, metrics_path)]
    columns = 360 * ((np.arange(thermal.SHAPE[1]) + 0.5) / thermal.SHAPE[1] - 0.5)
    lowers, uppers = (np.asarray(profile[key]) for key in ("lower95", "upper95"))
    covariance = np.asarray(profile["covariance"])
    if (not isinstance(brightness, np.ndarray) or brightness.shape != thermal.SHAPE or coeff.shape != (3,)
            or not np.isfinite(brightness).all() or np.min(brightness) < SCALE[0] or np.max(brightness) > SCALE[1]
            or not np.allclose(brightness, thermal.basis(np.deg2rad(columns), 1) @ coeff, rtol=0, atol=1e-12)
            or not np.array_equal(profile["longitude_degrees"], columns)
            or lowers.shape != columns.shape or uppers.shape != columns.shape or covariance.shape != (3, 3)
            or not (np.isfinite(lowers).all() and np.isfinite(uppers).all() and np.isfinite(covariance).all())
            or np.any(lowers > brightness[0]) or np.any(uppers < brightness[0])):
        raise ValueError("thermal scene map, coefficients or uncertainty disagree")
    representative = metrics["render_case"]
    angular_max = float(np.rad2deg(np.arctan2(coeff[2], coeff[1])))
    if (not metrics["accepted"] or record["coefficients"] != representative["coefficients"]
            or abs(angular_max - record["longitude_degrees"]) > 1e-10
            or not 27.5 <= angular_max <= 32.5):
        raise ValueError("the thermal scene disagrees with the accepted eastward control")
    with curve_path.open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        if tuple(next(reader, ())) != CURVE_FIELDS:
            raise ValueError("unexpected thermal phase curve header")
        curve = np.array(list(reader), dtype=float)
    phases = np.asarray(protocol["phases"])[np.asarray(protocol["valid"], dtype=bool)]
    if (curve.shape != (80, len(CURVE_FIELDS)) or not np.isfinite(curve).all()
            or not np.array_equal(curve[:, 0], phases) or not np.all(curve[:, 2] == protocol["noise_sigma"])
            or not np.allclose(curve[:, 3], thermal.operator(phases) @ coeff, rtol=0, atol=1e-12)
            or not np.allclose(curve[:, 5], curve[:, 1] - curve[:, 3], rtol=0, atol=1e-12)):
        raise ValueError("the thermal phase curve disagrees with its map or observations")
    return record, brightness, curve, covariance, representative, {"planet_scene.json": digest(scene_path), **hashes}


def palette(values):
    return np.asarray(PALETTE((np.asarray(values) - SCALE[0]) / (SCALE[1] - SCALE[0]), bytes=True))[..., :3]


def page_figure(dimensions, background):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    w, h = dimensions
    fig = Figure(figsize=(w / 100, h / 100), dpi=100, facecolor=background)
    FigureCanvasAgg(fig)
    page = fig.add_axes((0, 0, 1, 1), frameon=False, xlim=(0, w), ylim=(h, 0))
    page.set_axis_off()
    return fig, page


def scientific_plate(path, curve, covariance, fit):
    from matplotlib.patches import Circle, Rectangle

    w, h = SCIENCE["size"]
    ground, panel, line, muted, accent = "#111723", "#1a2433", "#394960", "#BBC7D6", "#F8B77D"
    fig, page = page_figure(SCIENCE["size"], ground)

    def label(x, y, value, size, color="#F6F4EF", weight="normal", align="left"):
        page.text(x, y, value, fontsize=size, color=color, weight=weight, ha=align, va="center")

    label(72, 66, "EXODECODER   /   ТЕПЛОВОЙ КОНТРОЛЬ", 12, accent, "bold")
    label(72, 133, "Горячая область смещена к востоку", 37, weight="bold")
    label(75, 190, "Синтетический горячий юпитер  ·  относительная яркость в полосе 8–10 мкм", 16, muted)
    page.plot((74, 1525), (227, 227), color=line, linewidth=1)
    factor = w / SCIENCE["width"]
    cy = h / 2 - factor * SCIENCE["center"][1]
    cx = w / 2 + factor * SCIENCE["center"][0]
    radius = factor * SCIENCE["radius"]
    page.add_patch(Circle((cx, cy), radius + 3, fill=False, edgecolor="#607080", linewidth=1.1))
    for longitude, caption in ((-45, "45° з. д."), (0, "0°"), (45, "45° в. д.")):
        x = cx + radius * math.sin(math.radians(longitude))
        y = cy + radius * math.cos(math.radians(longitude)) + 6
        page.plot((x, x), (y, y + 9), color=muted, linewidth=0.8)
        label(x, y + 24, caption, 10, muted, align="center")
    estimate = f"{fit['longitude_degrees']:.1f}".replace(".", ",")
    low, high = (f"{part:.1f}".replace(".", ",") for part in fit["longitude_interval"]["ends_degrees"])
    label(cx, 745, f"Максимум  {estimate}° в. д.", 20, weight="bold", align="center")
    label(cx, 780, f"95% интервал долготы  {low}–{high}° в. д.", 13, muted, align="center")
    label(177, 820, "Относительная яркость  I / I₀", 12)
    page.imshow(palette(np.linspace(*SCALE, 256))[None, ...], extent=(177, 685, 855, 835),
                aspect="auto", interpolation="nearest", zorder=2)
    for x, tick in ((177, "0,5"), (431, "1,0"), (685, "1,5")):
        label(x, 877, tick, 10, muted, align="center")
    page.add_patch(Rectangle((816, 265), 710, 595, facecolor=panel, edgecolor=line, linewidth=0.8))
    label(855, 311, "Тепловая фазовая кривая", 23, weight="bold")
    label(855, 346, "Точки с погрешностями, первая гармоника и постоянная модель", 12, muted)

    def axes(left, bottom, width, height):
        ax = fig.add_axes((left / w, (h - bottom) / h, width / w, height / h), facecolor=panel)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.tick_params(colors=muted, length=0, pad=5, labelsize=10)
        ax.grid(axis="y", color=line, linewidth=0.55)
        ax.set_xlim(0, 1)
        for a, b in ((0, 0.04), (0.46, 0.54), (0.96, 1)):
            ax.axvspan(a, b, color="#718096", alpha=0.14)
        return ax

    phase, obs, sigma, predicted, constant, residual, _ = curve.T
    top = axes(934, 655, 522, 255)
    dense = np.linspace(0, 1, 401)
    matrix = thermal.operator(dense)
    central = matrix @ fit["coefficients"]
    width = 1.96 * np.sqrt(np.einsum("ni,ij,nj->n", matrix, covariance, matrix))
    valid = np.minimum.reduce([dense, 1 - dense, np.abs(dense - 0.5)]) >= 0.04
    top.fill_between(dense, central - width, central + width, where=valid, color=accent, alpha=0.2)
    top.plot(dense, np.where(valid, central, np.nan), color=accent, linewidth=1.3, label="Модель")
    top.axhline(constant[0], color="#ACBED4", alpha=0.75, linestyle="--", linewidth=0.9)
    top.errorbar(phase, obs, yerr=sigma, ls="none", marker="o", markersize=2.3, linewidth=0.55, color="#C3D0E0")
    top.set(xticks=[], ylabel="Поток / I₀")
    top.yaxis.label.set_color(muted)
    bottom = axes(934, 792, 522, 95)
    bottom.axhline(0, color=muted, linewidth=0.8)
    bottom.scatter(phase, residual, s=6, color=accent)
    bottom.set(xticks=[0, .25, .5, .75, 1], ylim=(-0.075, 0.075), ylabel="Остатки", xlabel="Орбитальная фаза")
    bottom.xaxis.label.set_color(muted)
    bottom.yaxis.label.set_color(muted)
    page.plot((74, 1525), (910, 910), color=line, linewidth=1)
    label(74, 936, "Продольный профиль распространён по широте  ·  Серым отмечены исключённые фазы", 11, muted)
    fig.savefig(path, facecolor=ground)


def atmosphere_plate(path):
    w, h = ART["size"]
    fig, page = page_figure(ART["size"], "#0A0C13")
    x, y = np.meshgrid(np.linspace(0, 1, 800), np.linspace(0, 1, 480))
    glow = np.exp(-((x - 0.69)**2 + (y - 0.53)**2) * 11)
    colors = np.array([0.030, 0.035, 0.058]) + glow[..., None] * [0.040, 0.054, 0.082]
    page.imshow(colors, extent=(0, w, h, 0), aspect="auto", zorder=0)
    rng = np.random.default_rng(31241)
    page.scatter(rng.uniform(0, w, 185), rng.uniform(0, h, 185), s=rng.uniform(0.15, 2.2, 185),
                 c="#BDCBDD", alpha=0.46, linewidths=0)
    page.plot((76, 550), (102, 102), color="#66768C", linewidth=0.9)
    for text, y_pos, size, color, weight in (
        ("EXODECODER   /   СИНТЕТИЧЕСКАЯ ПЛАНЕТА", 132, 11, "#F6BF91", "bold"),
        ("Горячий", 268, 55, "#F5ECE3", "bold"),
        ("юпитер", 367, 55, "#F5ECE3", "bold"),
        ("Атмосферный вид", 475, 23, "#F6BF91", "normal"),
        ("Крупномасштабное свечение", 544, 14, "#C6CDD9", "normal"),
        ("задано тепловой картой.", 574, 14, "#C6CDD9", "normal"),
        ("Палитра, облака и рассеяние", 626, 14, "#C6CDD9", "normal"),
        ("на лимбе иллюстративны.", 656, 14, "#C6CDD9", "normal"),
    ):
        page.text(76, y_pos, text, fontsize=size, color=color, fontweight=weight, va="center")
    fig.savefig(path, facecolor="#0A0C13")


def coordinates(layout, row, col, side):
    cols, rows = thermal.SHAPE[::-1]
    w, h = layout["size"]
    center_y, center_z = layout["center"]
    latitude = (row + 0.5) * 2 / rows - 1
    longitude = 2 * np.pi * ((col + 0.5) / cols - 0.5)
    y = side * np.sin(longitude) * np.sqrt(1 - latitude**2)
    factor = w / layout["width"]
    return (int(w / 2 + factor * (center_y + y * layout["radius"])),
            int(h / 2 - factor * (center_z + latitude * layout["radius"])))


def render_inputs(folder, brightness, curve, covariance, fit):
    Image.fromarray(palette(brightness)[::-1]).save(folder / "thermal-map.png")
    art_palette = matplotlib.colors.LinearSegmentedColormap.from_list(
        "thermal_proxy", ("#1e2c47", "#37405d", "#665473", "#8d5c61", "#c48158", "#f4c38e"))
    art = art_palette((brightness - SCALE[0]) / (SCALE[1] - SCALE[0]), bytes=True)[..., :3]
    Image.fromarray(art[::-1]).save(folder / "atmosphere-map.png")
    column = int(np.argmax(brightness[0]))
    markers = {**MARKERS, "meridian": (1, 18, 72, (244, 246, 245)),
               "hotspot": (1, 24, column, (255, 121, 51))}
    write_control_texture(folder, markers)
    scientific_plate(folder / "Scientific plate.png", curve, covariance, fit)
    atmosphere_plate(folder / "Atmosphere plate.png")
    return markers


def write_control_texture(folder, markers):
    image = np.full((*thermal.SHAPE, 3), (29, 34, 46), dtype=np.uint8)
    for _, row, col, rgb in markers.values():
        image[row, col] = rgb
    Image.fromarray(image[::-1]).save(folder / "control-map.png")


def verify_markers(folder, markers):
    controls = {side: read_pixels(folder / f"control-{side}.png", CONTROL["size"]) for side in (-1, 1)}
    checks = {}
    for label, (side, row, col, rgb) in markers.items():
        x, y = coordinates(CONTROL, row, col, side)
        actual = sample(controls[side], x, y)
        if np.max(np.abs(actual - rgb)) > 2:
            raise ValueError(f"{label}: thermal orientation marker {x, y} has color {actual.tolist()}, expected {rgb}")
        checks[label] = {"pixel": [x, y], "side": side, "row": row, "column": col, "rgb": actual.tolist()}
    return checks


def verify(folder, markers, brightness):
    checks = verify_markers(folder, markers)
    image = read_pixels(folder / VIEWS[0], SCIENCE["size"])
    row, col = markers["hotspot"][1:3]
    longitude = 360 * ((col + 0.5) / thermal.SHAPE[1] - 0.5)
    if abs(longitude - 30) > 360 / thermal.SHAPE[1]:
        raise ValueError("the rendered hotspot lies outside one column from the known eastward maximum")
    checked = []
    for index in range(49, 96):
        x, y = coordinates(SCIENCE, row, index, 1)
        checked.append(int(np.max(np.abs(sample(image, x, y) - palette(brightness[row, index])))))
    if max(checked) > 3:
        raise ValueError(f"thermal globe colors diverged from its numerical map by {max(checked)} RGB steps")
    return {"markers": checks, "hotspot_grid_longitude": longitude, "thermal_pixels_checked": len(checked),
            "max_rgb_error": max(checked)}


def render_portable(folder, executable, spec):
    write_json(folder / "job.json", spec)
    blender(executable, folder, "build", folder, worker=WORKER)
    portable = folder / "portable"
    portable.mkdir()
    copied = portable / "planet.blend"
    shutil.copyfile(folder / copied.name, copied)
    blender(executable, portable, "reopen", portable, blend=copied, worker=WORKER)
    pixels = {}
    for name, layout in zip(VIEWS, (spec["science"], spec["art"]), strict=True):
        image = read_pixels(folder / name, layout["size"])
        if not np.array_equal(image, read_pixels(portable / name, layout["size"])):
            raise ValueError(f"{name}: portable scene or switching views changed pixels")
        pixels[name] = hexdigest(image.astype(np.uint8).tobytes())
    return pixels


def execute(scene_path, output, executable):
    output = output.resolve()
    record, values, curve, covariance, fit, input_hashes = load(scene_path)
    spec = {"science": SCIENCE, "art": ART, "control": CONTROL, "samples": 24, "seed": 17, "threads": 4}
    with exclusive_operation(output):
        with TemporaryDirectory(prefix="thermal-blender-", dir=output) as pending:
            folder = Path(pending).resolve()
            if folder.parent != output:
                raise ValueError("invalid thermal render stage")
            markers = render_inputs(folder, values, curve, covariance, fit)
            pixels = render_portable(folder, executable, spec)
            checks = verify(folder, markers, values)
            if input_hashes != load(scene_path)[-1]:
                raise ValueError("the Blender render changed its numerical inputs")
            artifacts = ("planet.blend", *VIEWS)
            manifest = {"mode": "development", "field": record["field"], "blender": read_json(folder / "blender.json"),
                        "input_sha256": input_hashes, "output_sha256": {name: digest(folder / name) for name in artifacts},
                        "pixel_sha256": pixels, "orientation": checks, "standalone_switch_reproduced_pixels": True}
            write_json(folder / "render_manifest.json", manifest)
            for name in (*artifacts, "render_manifest.json"):
                os.replace(folder / name, output / name)
    return manifest
