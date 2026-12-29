"""Reproduce the portable WASP-43 b atmosphere and its measured render stages."""

import math
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates

from . import scene_preview, wasp43b_clouds as clouds, wasp43b_scene
from .artifacts import digest, hexdigest, read_json, write_json
from .marci_archive import exclusive_operation
from .scene_package import local_asset
from .scene_render import blender_command


WORKER = Path(__file__).with_name("blender_atmosphere_worker.py")
FREEZE_SHA = "5094c3df9afcee70f0f722569c9deff0fb580ddc110500a50618ba107356512b"
SCIENCE_PIXELS = "d1ec8c08e9daa55ae4eab238a5ed15775c1edde76d4f0a9e7533c7d9725ea6e8"
MIB = 1024**2
TEMP_LIMIT = 1024 * MIB
OUTPUT_LIMIT = 512 * MIB
VRAM_FRACTION = 0.80
VIEWS = ("day", "night", "terminator", "limb")
MARKERS = {
    "substellar": ("front", 23, 72, (249, 159, 49)),
    "east": ("front", 28, 94, (251, 80, 56)),
    "west": ("front", 18, 54, (84, 232, 150)),
    "side": ("side", 26, 109, (79, 159, 246)),
    "seam-east": ("back", 20, 143, (246, 139, 210)),
    "seam-west": ("back", 26, 0, (192, 154, 250)),
    "north": ("pole", 46, 88, (248, 225, 125)),
    "south": ("south", 1, 84, (131, 222, 234)),
}
SCENARIOS = {"A": "Relatively clear", "B": "Cloudy nightside", "C": "Patchy with larger vortices"}


def frozen_inputs(source):
    root = source.parent
    freeze = root / "freeze.json"
    if source.name != "planet_scene.json" or digest(freeze) != FREEZE_SHA:
        raise ValueError("the atmosphere preset requires the frozen WASP-43 b scientific package")
    hashes = read_json(freeze)["sha256"]
    for name in hashes:
        local_asset(root, name, hashes)
    replay_path = root / "replay.json"
    replay = read_json(replay_path)
    manifest_path = root / "render_manifest.json"
    if (replay["pixel_sha256"]["scientific_view.png"] != SCIENCE_PIXELS
            or replay["render_manifest_sha256"] != digest(manifest_path)):
        raise ValueError("the source render receipt does not match the scientific reference")
    scientific_blend = local_asset(root, "planet.blend", read_json(manifest_path)["outputs"])
    return {**hashes, "freeze.json": FREEZE_SHA, "replay.json": digest(replay_path),
            "render_manifest.json": digest(manifest_path), "planet.blend": digest(scientific_blend)}


def pose(longitude, latitude=0, scale=4.37, target=(0, 0, 0), roll=0):
    return {"longitude": longitude, "latitude": latitude, "scale": scale, "target": target, "roll": roll}


def recipe_for(metrics, protocol, hashes, values):
    ratio = protocol["priors"]["a"]["value"]
    return {
        "target": "WASP-43 b", "band_um": [5.0, 10.5], "longitude_positive": "east",
        "uv": {"first_row": "south", "latitude_axis": "sin_phi", "seam_degrees": -180},
        "frozen_map_sha256": hashes["brightness.npy"], "thermal_normalization_ppm": float(values.max()),
        "longitude_max_deg": metrics["estimates"]["longitude_degrees"],
        "disk_max_deg": metrics["estimates"]["disk_offset_degrees"],
        "a_over_rstar": ratio, "star_diameter": math.degrees(2*math.asin(1/ratio)),
        "star_rgb": (1.0, 0.74, 0.51), "star_energy": 3.5, "exposure": 0.0,
        "thermal_rgb": (1.0, 0.19, 0.058), "thermal_gain": 0.054,
        "outer_radius": 1.026, "volume_step_rate": 0.18,
        "fine_detail_stretch": (28, 28, 98), "fine_detail_seed": 12.43,
        "deep_palette": [(0.14, (0.105, 0.078, 0.064)), (0.52, (0.36, 0.249, 0.15)),
                         (0.89, (0.66, 0.56, 0.43))],
        "layers": {
            "gas": {"center": 1.0055, "half_width": 0.0055, "tau": 0.15,
                    "albedo": 0.86, "anisotropy": 0.05, "color": (0.52, 0.68, 0.87)},
            "haze": {"center": 1.0125, "half_width": 0.012, "tau": 0.075,
                     "albedo": 0.94, "anisotropy": 0.59, "color": (0.52, 0.72, 0.98)},
            "clouds": {"center": 1.006, "half_width": 0.006, "albedo": 0.91,
                       "anisotropy": 0.46, "color": (0.92, 0.78, 0.65)},
        },
        "seeds": clouds.SEEDS, "vortices_lon_lat_radius_degrees_and_rotation_radians": clouds.VORTICES,
        "field_size": clouds.FIELD_SIZE, "max_cloud_tau": clouds.MAX_CLOUD_TAU,
        "scenarios": SCENARIOS,
        "cameras": {"day": pose(4, 9), "night": pose(172, 8), "terminator": pose(72, 11),
                    "limb": pose(67, 9, 1.45, (0.632, -0.212, 0.69), -9),
                    "back": pose(180), "pole": pose(40, 78), "south": pose(40, -78)},
        "orientation": {"size": 680, "cameras": {
            "front": pose(0, 0, 2.52), "side": pose(90, 0, 2.52), "back": pose(180, 0, 2.52),
            "pole": pose(40, 78, 2.52), "south": pose(40, -78, 2.52),
        }},
        "profiles": {"final": {"size": [3840, 2160], "depth": 16, "samples": 48, "seed": 17, "denoise": True}},
    }


def preset_job(device, final):
    common = {"backend": device, "seed": 17, "denoise": True, "depth": 8}
    preview = {**common, "size": [960, 540], "samples": 18}
    finals = {**common, **final}
    return {
        "profiles": {"preview": preview, "reopen": preview,
                     "diagnostics": {**common, "size": [560, 560], "samples": 24, "denoise": False},
                     "1080p": {**finals, "size": [1920, 1080]}, "4k-probe": finals, "finals": finals},
        "frames": {
            "preview": [("Scientific", "", "scientific_view.png"),
                        *((name, "terminator", f"compare-{name}.png") for name in "ABC"),
                        *(("B", view, f"preview-{view}.png") for view in VIEWS if view != "terminator"),
                        ("B", "back", "review-back.png"), ("B", "pole", "review-pole.png"),
                        ("B", "south", "review-south.png")],
            "diagnostics": [],
            "1080p": [("B", "limb", "1080p-probe.png")],
            "4k-probe": [("B", "limb", "limb.png")],
            "finals": [("B", view, f"{view}.png") for view in VIEWS if view != "limb"],
            "reopen": [("Scientific", "", "reopened-science.png"), ("B", "terminator", "reopened.png")],
        },
    }


def passport(recipe):
    return f"""# WASP‑43 b · паспорт атмосферы

Цвет и объёмные детали представляют возможные статичные облики. В сцене `Scientific` приведён замороженный результат JWST/MIRI, 5–10,5 мкм. Максимум продольного профиля расположен на +{recipe['longitude_max_deg']:.2f}° к востоку, максимум дисковой кривой — на +{recipe['disk_max_deg']:.2f}°. Профиль распространён по широте по принятому допущению.

| Элемент | Статус | Основание |
| --- | --- | --- |
| Перепад ИК-яркости между днём и ночью | Наблюдается | Дисковые фазовые измерения JWST/MIRI. [Bell et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC11263128/) |
| Продольный профиль | Получено моделированием | Инверсия второго порядка. Исходная карта привязана к +X (к звезде), +Y (восток), +Z (север). SHA‑256 `{recipe['frozen_map_sha256']}`. |
| Видимый угловой диаметр звезды | Получено моделированием | {recipe['star_diameter']:.3f}° из a/R★ = {recipe['a_over_rstar']}. Цвет падающего света приближён RGB по звёздной эффективной температуре около 4300 K, интенсивность задана для рендера. [Bell et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC11263128/) |
| Ночные облака в B и направленные экваториальные структуры | Получено моделированием | Сравнение GCM с данными поддерживает облачную ночь. Циркуляционная модель мотивирует направление потоков. [Bell et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC11263128/) · [Kataria et al.](https://doi.org/10.1088/0004-637X/801/2/86) · [Fromont et al.](https://doi.org/10.3847/1538-4357/aeb9d0) |
| Палитра, видимая оптическая толщина, высоты, формы облаков и размеры вихрей | Неизвестно из исходных данных | Иллюстративные параметры. Экранное свечение масштабирует ИК-профиль от 0 до {recipe['thermal_normalization_ppm']:.1f} ppm эквивалента Fₚ/F★ и использует заданный цвет. Шкала температуры и видимой светимости для него не калибрована. |

`Atmosphere A` показывает прозрачную атмосферу с зональными деталями. `Atmosphere B` показывает более облачную ночь и неоднородный терминатор. `Atmosphere C` использует повышенную неоднородность и более крупные вихри. Совместимость каждого варианта с измеренным сигналом 5–10,5 мкм требует спектрального переноса.

В Blender сценарий выбирается в списке сцен. Камеры `Day`, `Night`, `Terminator` и `Limb` можно перемещать. Источник `WASP-43 · incident starlight` управляет падающим светом. Узел `Thermal gain` в материале `Deep gaseous boundary` регулирует экранное представление тепловой карты. Объект `Gas, haze and cloud volume` содержит рассеяние и поглощение.
"""


def prepare(folder, source, hashes):
    values, _, _, metrics, protocol, _ = wasp43b_scene.load(source)
    job = recipe_for(metrics, protocol, hashes, values)
    sampled = 360 * ((np.argmax(values[0]) + 0.5)/values.shape[1] - 0.5)
    if not (sampled > 0 and abs(sampled - job["longitude_max_deg"]) <= 360/values.shape[1]):
        raise ValueError("the sampled hot longitude differs from the frozen fit")
    job["hot_grid_longitude_deg"] = float(sampled)
    write_json(folder / "recipe.json", job)
    (folder / "passport.md").write_text(passport(job), encoding="utf-8")
    clouds.write_field(folder / "ir-field.png", values / job["thermal_normalization_ppm"])
    texture = np.full((*values.shape, 3), (29, 34, 46), dtype=np.uint8)
    for _, row, col, color in MARKERS.values():
        texture[row, col] = color
    Image.fromarray(texture[::-1]).save(folder / "orientation.png")
    clouds.build(folder)
    return job


def optical_depth(folder):
    width, height = clouds.FIELD_SIZE
    lon = math.pi * (2*(np.arange(96) + 0.5)/96 - 1)
    lat = np.arcsin(2*(np.arange(48) + 0.5)/48 - 1)
    lon, lat = np.meshgrid(lon, lat)
    x = np.cos(lon)*np.cos(lat)
    coords = [(0.5 + lat/math.pi)*(height - 1), (0.5 + lon/math.tau)*width - 0.5]
    stats = {}
    for name in SCENARIOS:
        with Image.open(folder / f"field-{name}.png") as image:
            data = np.asarray(image, dtype=float)[::-1] * (clouds.MAX_CLOUD_TAU/65535)
        depth = map_coordinates(data, coords, order=1, mode="grid-wrap", prefilter=False)
        q1, q3 = np.percentile(depth, [25, 75])
        stats[name] = {"day_median": float(np.median(depth[x > 0.5])), "night_median": float(np.median(depth[x < -0.5])),
                       "interquartile_range": float(q3 - q1)}
    if not (stats["B"]["night_median"] > max(stats["A"]["night_median"], stats["B"]["day_median"])
            and stats["C"]["interquartile_range"] > stats["A"]["interquartile_range"]):
        raise ValueError(f"the cloud optical depth scenarios did not separate: {stats}")
    return {"grid": [96, 48], "hemisphere_dot_cut": 0.5, "scenarios": stats}


def verify_orientation(folder, layout):
    size = layout["size"]
    result = {}
    for label, (view, row, col, rgb) in MARKERS.items():
        pose_ = layout["cameras"][view]
        lon, lat = map(math.radians, (pose_["longitude"], pose_["latitude"]))
        right = np.array([-math.sin(lon), math.cos(lon), 0])
        up = np.array([-math.cos(lon)*math.sin(lat), -math.sin(lon)*math.sin(lat), math.cos(lat)])
        longitude = math.tau*((col + 0.5)/144 - 0.5)
        latitude = math.asin(2*(row + 0.5)/48 - 1)
        point = clouds.direction(longitude, latitude)
        factor = size / pose_["scale"]
        x, y = int(size/2 + factor*(right @ point)), int(size/2 - factor*(up @ point))
        pixels = scene_preview.read_pixels(folder / f"orientation-{view}.png", (size, size))
        actual = scene_preview.sample(pixels, x, y)
        if np.max(np.abs(actual - rgb)) > 2:
            raise ValueError(f"{label} coordinate fixture: wanted {rgb} at {x, y}, received {actual.tolist()}")
        result[label] = {"view": view, "pixel": [x, y], "rgb": actual.tolist()}
    return result


def verify_physical(physical, recipe):
    values = physical["volume_on"]
    excess = min(values) - physical["volume_off"]
    if not (physical["ring_pixels"] >= 32 and physical["volume_off"] <= 1e-6
            and excess > max(1e-5, 3 * abs(values[0] - values[1]))
            and 0 <= physical["stellar_night"] < 0.05*physical["stellar_day"]
            and abs(physical["thermal_max_longitude"] - recipe["longitude_max_deg"]) <= 2.5):
        raise ValueError(f"atmospheric light diagnostics failed: {physical}")


def science_hash(path):
    pixels = scene_preview.read_pixels(path, (1600, 960))
    return hexdigest(pixels.astype(np.uint8).tobytes())


def compare_reopen(folder, size):
    if science_hash(folder / "scientific_view.png") != SCIENCE_PIXELS or science_hash(folder / "reopened-science.png") != SCIENCE_PIXELS:
        raise ValueError("the scientific pixels differ from the frozen CPU reference")
    read = scene_preview.read_pixels
    errors = abs(read(folder / "compare-B.png", size) - read(folder / "reopened.png", size))
    p99, maximum = float(np.percentile(errors, 99)), int(errors.max())
    if p99 > 1 or maximum > 4:
        raise ValueError(f"standalone render mismatch: p99={p99}, max={maximum}")
    return {"p99_8bit": p99, "max_8bit": maximum, "scientific_pixel_sha256": SCIENCE_PIXELS}


def comparisons(folder):
    sheet = Image.new("RGB", (1728, 460), "#0C1017")
    draw = ImageDraw.Draw(sheet)
    font = str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf")
    draw.text((34, 21), "WASP-43 b", fill="#ECE8E0", font=ImageFont.truetype(font, 30))
    draw.text((35, 65), "Three atmospheric scenarios · same camera and illumination",
              fill="#B5BDCA", font=ImageFont.truetype(font, 16))
    label = ImageFont.truetype(font, 17)
    for index, (name, title) in enumerate(SCENARIOS.items()):
        x = 33 + 558*index
        with Image.open(folder / f"compare-{name}.png") as image:
            sheet.paste(image.resize((546, 307), Image.Resampling.LANCZOS), (x, 103))
        draw.text((x+3, 425), f"{name}   {title}", fill="#E4D7C8", font=label)
    sheet.save(folder / "comparison.png")


def gpu_memory():
    command = shutil.which("nvidia-smi")
    if command is None:
        return None
    try:
        query = subprocess.run([command, "--query-gpu=memory.used,memory.total",
                                "--format=csv,noheader,nounits"], stdout=subprocess.PIPE,
                               text=True, timeout=3, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True)
        used, total = query.stdout.splitlines()[0].split(",")
        return int(used), int(total)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def temporary_bytes(folder):
    total = 0
    for path in folder.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except FileNotFoundError:
            # Blender may remove scratch files while the monitor walks the directory.
            continue
    return total


class DeviceLimit(ValueError):
    """A GPU stage exceeded the local resource profile."""


def stage(executable, folder, name, blend, device, cwd=None):
    command = blender_command(executable, name, folder, blend, worker=WORKER)
    log = folder / f"{name}.log"
    before = gpu_memory()
    if device != "CPU" and before is None:
        raise DeviceLimit("GPU telemetry unavailable")
    peak_disk, peak_vram = temporary_bytes(folder), before[0] if before else 0
    start = time.monotonic()
    budget_error = None
    with log.open("wb") as stream:
        with subprocess.Popen(command, cwd=cwd or folder, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                              env={**os.environ, "TEMP": str(folder), "TMP": str(folder)},
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
            while process.poll() is None:
                used = gpu_memory()
                if used:
                    peak_vram = max(peak_vram, used[0])
                peak_disk = max(peak_disk, temporary_bytes(folder))
                if peak_disk > TEMP_LIMIT:
                    budget_error = ValueError(f"{name} exceeded the {TEMP_LIMIT//MIB} MiB temporary limit")
                elif device != "CPU" and (used is None or peak_vram > VRAM_FRACTION*before[1]):
                    budget_error = DeviceLimit(f"{name} exceeded or could not verify the VRAM limit ({peak_vram} MiB)")
                elif time.monotonic() - start > 2400:
                    budget_error = ValueError(f"{name} exceeded the Blender runtime limit")
                if budget_error:
                    process.kill()
                    break
                time.sleep(0.38)
    if budget_error:
        raise budget_error
    if process.returncode:
        detail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-26:])
        if device != "CPU" and any(tag in detail.lower() for tag in ("optix", "cuda", "device error", "out of memory")):
            raise DeviceLimit(f"Blender {name} GPU failure:\n{detail}")
        raise ValueError(f"Blender {name} failed ({process.returncode}):\n{detail}")
    peak_disk = max(peak_disk, temporary_bytes(folder))
    if peak_disk > TEMP_LIMIT:
        raise ValueError(f"{name} exceeded the {TEMP_LIMIT//MIB} MiB temporary limit")
    return {"seconds": round(time.monotonic() - start, 2), "backend": device, "peak_temporary_bytes": peak_disk,
            "baseline_vram_mib": before[0] if before else None, "peak_vram_mib": peak_vram if before else None,
            "total_vram_mib": before[1] if before else None}


def render_all(executable, folder, recipe, device):
    job = preset_job(device, recipe["profiles"]["final"])
    write_json(folder / "render_job.json", job)
    scene_path = folder / "planet.blend"
    measurements = {}
    for name in ("preview", "diagnostics"):
        measurements[name] = stage(executable, folder, name, scene_path, device)
    physics = read_json(folder / "diagnostics-blender.json")["physical"]
    verify_physical(physics, recipe)
    markers = verify_orientation(folder, recipe["orientation"])
    if science_hash(folder / "scientific_view.png") != SCIENCE_PIXELS:
        raise ValueError("the packed scientific scene failed its reference CPU render")
    for name in ("1080p", "4k-probe"):
        measurements[name] = stage(executable, folder, name, scene_path, device)
    remaining_pixels_bytes = 3 * math.prod(job["profiles"]["finals"]["size"]) * 6
    upper_working_estimate = temporary_bytes(folder) + remaining_pixels_bytes
    if upper_working_estimate > TEMP_LIMIT or upper_working_estimate > OUTPUT_LIMIT:
        raise ValueError(f"the extrapolated 4K series needs {upper_working_estimate} bytes")
    preflight = {"gpu_fraction_limit": VRAM_FRACTION, "temporary_limit_bytes": TEMP_LIMIT,
                 "package_limit_bytes": OUTPUT_LIMIT, "estimated_series_bytes": upper_working_estimate,
                 "stages": measurements.copy(), "passed": True}
    # Commit the measured preflight before starting the other three 4K frames.
    write_json(folder / "render_preflight.json", preflight)
    measurements["finals"] = stage(executable, folder, "finals", scene_path, device)
    with TemporaryDirectory(prefix="portable-", dir=folder) as temporary:
        standalone = Path(temporary)
        copied = standalone / "planet.blend"
        shutil.copyfile(scene_path, copied)
        measurements["reopen"] = stage(executable, folder, "reopen", copied, device, cwd=standalone)
    comparisons(folder)
    return measurements, markers, physics, job, compare_reopen(folder, job["profiles"]["reopen"]["size"])


def execute(source, output, executable):
    source, output = source.resolve(strict=True), output.resolve()
    if output.is_relative_to(source.parent) or source.is_relative_to(output):
        raise ValueError("render output must be separate from the frozen scientific package")
    hashes = frozen_inputs(source)
    existing = next(parent for parent in (output, *output.parents) if parent.is_dir())
    if shutil.disk_usage(existing).free < TEMP_LIMIT + OUTPUT_LIMIT:
        raise ValueError("the atmospheric render needs 1.5 GiB of available disk space")
    with exclusive_operation(output):
        with TemporaryDirectory(prefix="atmosphere-", dir=output) as temporary:
            folder = Path(temporary)
            recipe = prepare(folder, source, hashes)
            depths = optical_depth(folder)
            build = stage(executable, folder, "build", source.parent / "planet.blend", "CPU")
            fallback = None
            try:
                measurement, orientation, physical, job, replay = render_all(executable, folder, recipe, "OPTIX")
            except DeviceLimit as error:
                fallback = str(error)
                measurement, orientation, physical, job, replay = render_all(executable, folder, recipe, "CPU")
            if frozen_inputs(source) != hashes:
                raise ValueError("the scientific package changed during rendering")
            manifest = {
                "mode": "development", "preset": "wasp43b-atmosphere", "input_sha256": hashes,
                "blender": read_json(folder / "reopen-blender.json"), "recipe": recipe, "settings": job,
                "code_sha256": {file.name: digest(file) for file in (Path(__file__), WORKER, Path(clouds.__file__))},
                "resources": {"build": build, **measurement}, "fallback": fallback, "orientation": orientation,
                "cloud_optical_depth": depths, "diagnostics": physical, "portable_replay": replay,
            }
            files = ("planet.blend", "scientific_view.png", "comparison.png", "passport.md", "render_preflight.json",
                     *(f"{name}.png" for name in VIEWS),
                     "review-back.png", "review-pole.png", "review-south.png")
            manifest["output_sha256"] = {name: digest(folder / name) for name in files}
            manifest["output_bytes"] = sum((folder / name).stat().st_size for name in files)
            write_json(folder / "render_manifest.json", manifest)
            if manifest["output_bytes"] + (folder / "render_manifest.json").stat().st_size > OUTPUT_LIMIT:
                raise ValueError("the final atmospheric package exceeds 512 MiB")
            for name in (*files, "render_manifest.json"):
                os.replace(folder / name, output / name)
    return {"output": str(output), "blender": manifest["blender"]["version"], "backend": manifest["blender"]["backend"],
            "output_bytes": manifest["output_bytes"], "portable_replay": replay}
