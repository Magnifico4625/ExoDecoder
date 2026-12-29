"""Staged, offline WASP-43 b V2 preview, release and detached replay."""

import ctypes
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import wasp43b_atmosphere as v1, wasp43b_v2_sources as sources
from .artifacts import digest, read_json, write_json
from .marci_archive import exclusive_operation
from .scene_render import blender_command, find_blender


ROOT = Path("data/wasp43b-blender-physical-v2")
WORKER = Path(__file__).with_name("blender_physical_v2_worker.py")
SCENE = "planet_v2.blend"
VIEWS = sources.VIEWS
PREVIEWS = [(name, view, f"{view}-{name}.png") for view in VIEWS for name in sources.MODELS]
REPLAY_PAIR = [frame for frame in PREVIEWS if frame[1] == "limb"]
MIN_FREE = 2 * 1024**3
SOURCE_RECIPE_FILES = ("recipe.json", "source_inventory.json", "passport.md", "orientation.png",
                       "ir-field.png", "gcm-B1.json", "gcm-B2.json", "gcm-B1.png", "gcm-B2.png",
                       "field-deep.png", "field-deep-rest.png", "field-legacy-rest.png",
                       "field-B1.png", "field-B1-rest.png", "field-B2.png", "field-B2-rest.png")


def memory_peak(proc):
    if not hasattr(proc, "_handle"):
        return None

    class ProcessMemory(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in
            ("peak", "current", "peak_pool", "pool", "peak_nonpage", "nonpage", "page", "peak_page")
        ]

    memory = ProcessMemory()
    memory.cb = ctypes.sizeof(memory)
    if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(int(proc._handle)), ctypes.byref(memory), memory.cb):
        return int(memory.peak)
    return None


def files_bytes(folder):
    total = 0
    for path in folder.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except FileNotFoundError:
            continue
    return total


def run_worker(executable, folder, action, *, profile, frames=(), blend=None, crop=None):
    if shutil.disk_usage(folder).free < MIN_FREE:
        raise ValueError("the drive has less than 2 GiB free before launch")
    write_json(folder / "job.json", {"profile": profile, "frames": frames, "crop": crop})
    command = blender_command(executable, action, folder, blend, worker=WORKER)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    peak_ram, peak_gpu, gpu_total = None, None, None
    peak_disk = files_bytes(folder)
    start = time.monotonic()
    log = folder / f"{action}.log"
    with log.open("wb") as handle, subprocess.Popen(command, cwd=folder, stdin=subprocess.DEVNULL,
                                                     stdout=handle, stderr=subprocess.STDOUT,
                                                     creationflags=flags) as proc:
        while proc.poll() is None:
            ram = memory_peak(proc)
            if ram is not None:
                peak_ram = max(peak_ram or 0, ram)
            if profile["backend"] != "CPU":
                gpu = v1.gpu_memory()
                if gpu:
                    used, total = gpu
                    peak_gpu = max(peak_gpu or 0, used)
                    gpu_total = total
            peak_disk = max(peak_disk, files_bytes(folder))
            if (peak_disk > v1.TEMP_LIMIT or
                    peak_gpu is not None and peak_gpu > gpu_total*v1.VRAM_FRACTION):
                proc.terminate()
                proc.wait(timeout=20)
                raise ValueError(f"{action} exceeded its resource limit: {peak_disk=} bytes, {peak_gpu=} MiB")
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                pass
        if proc.returncode:
            excerpt = log.read_text(encoding="utf-8", errors="replace").splitlines()[-24:]
            raise ValueError(f"Blender {action} exited with code {proc.returncode}\n" + "\n".join(excerpt))
    result = {} if action == "build" else read_json(folder / f"{action}-blender.json")
    return {**result, "seconds": round(time.monotonic() - start, 2),
            "peak_working_set_bytes": peak_ram, "peak_vram_mib": peak_gpu, "total_vram_mib": gpu_total,
            "peak_scratch_bytes": max(peak_disk, files_bytes(folder))}


def comparison_sheet(folder, final=None):
    if final is None:
        jobs = [(view, folder / f"{view}-B1.png", folder / f"{view}-B2.png") for view in VIEWS]
        headers = ("B1  /  RM-GCM №26", "B2  /  THOR №31")
        target = folder / "comparison-B1-B2.png"
    else:
        jobs = [(view, sources.V1 / f"{view}.png", final / f"v2-matched-{view}.png")
                for view in ("terminator", "limb")]
        headers = ("V1  /  атмосфера B", "V2  /  атмосфера B1")
        target = final / "comparison-V1-V2.png"
    row_height = 454
    sheet = Image.new("RGB", (1488, 118 + row_height*len(jobs)), "#151d25")
    draw = ImageDraw.Draw(sheet)
    font_path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    font = ImageFont.truetype(str(font_path), 28)
    title = ImageFont.truetype(str(font_path), 34)
    draw.text((25, 16), "WASP‑43 b   /   Атмосфера в Blender", font=title, fill="#ecf1f5")
    for column, header in enumerate(headers):
        draw.text((24 + column*732, 66), header, font=font, fill="#ffca98")
    names = dict(zip(VIEWS, ("День", "Ночь", "Утренний терминатор", "Вечерний терминатор",
                            "Край атмосферы", "Общий план"), strict=True))
    names["terminator"] = "Терминатор V1"
    for index, (view, left, right) in enumerate(jobs):
        y = 114 + index*row_height
        draw.text((24, y), names[view], font=font, fill="#e1e9ee")
        for column, picture in enumerate((left, right)):
            with Image.open(picture) as image:
                sheet.paste(image.convert("RGB").resize((708, 398), Image.Resampling.LANCZOS), (24+column*732, y+39))
    sheet.save(target)


def preview(executable, folder, backend):
    staging = folder / "staging"
    staging.mkdir(exist_ok=True)
    previews = folder / "previews"
    previews.mkdir(exist_ok=True)
    recipe = sources.prepare(staging, sources.verify_inputs(), backend)
    profiles = recipe["profiles"]
    resources = {"build": run_worker(executable, staging, "build", profile=profiles["preview"],
                                      blend=(sources.V1 / "planet.blend").resolve())}
    blend = staging / SCENE
    jobs = [("Scientific", "", "scientific_view.png"), ("GCM B1", "", "author-B1.png"),
            ("GCM B2", "", "author-B2.png"), *PREVIEWS]
    resources["preview"] = run_worker(executable, staging, "preview", profile=profiles["preview"],
                                     frames=jobs, blend=blend)
    resources["diagnostics"] = run_worker(executable, staging, "diagnostics", profile=profiles["diagnostics"], blend=blend)
    resources["orientation"] = v1.verify_orientation(staging, recipe["orientation"])
    if v1.science_hash(staging / "scientific_view.png") != v1.SCIENCE_PIXELS:
        raise ValueError("V2 changed the frozen scientific pixels")
    for _, _, filename in jobs:
        shutil.move(staging / filename, previews / filename)
    comparison_sheet(previews)
    write_json(folder / "preview_resources.json", resources)
    for filename in (SCENE, "recipe.json", "source_inventory.json", "passport.md"):
        shutil.copyfile(staging / filename, folder / filename)
    print(f"Preview files and build receipt in {previews}", flush=True)


def pixels(path):
    with Image.open(path) as image:
        if image.mode != "RGB":
            raise ValueError(f"{path.name} does not contain RGB pixels")
        return np.array(image)


def pixel_delta(original, repeat):
    a, b = pixels(original), pixels(repeat)
    if a.shape != b.shape:
        raise ValueError(f"raster size changed for {original.name}: {a.shape} vs {b.shape}")
    delta = abs(a.astype(np.int16) - b)
    return {"p99": float(np.percentile(delta, 99)), "max": int(delta.max())}


def release_fingerprint(folder):
    members = ("passport.md", "source_inventory.json", "recipe.json", "visual_review.json",
               "preview_resources.json", "parameter_origins.json", "build_assets.json", SCENE)
    result = {name: digest(folder / name) for name in members}
    for subfolder in ("previews", "renders", "technical"):
        result.update({item.relative_to(folder).as_posix(): digest(item)
                       for item in (folder / subfolder).glob("*.png")})
    return result


def crop_box(values, size):
    width, height = size
    left, right, bottom, top = values
    return int(left*width), height-int(top*height), int(right*width), height-int(bottom*height)


def validate_final(path, view, recipe):
    profile = recipe["profiles"]["final"]
    width, height = profile["size"]
    data = pixels(path)
    if data.shape != (height, width, 3) or path.read_bytes()[24:26] != bytes([16, 2]):
        raise ValueError(f"{path.name} has an unexpected raster format")
    camera = recipe["cameras"][view]
    lon, lat, roll = np.deg2rad([camera[k] for k in ("longitude", "latitude", "roll")])
    right = np.array([-np.sin(lon), np.cos(lon), 0])
    up = np.array([-np.cos(lon)*np.sin(lat), -np.sin(lon)*np.sin(lat), np.cos(lat)])
    center = -np.asarray(camera["target"])
    dx, dy = np.dot(right, center), np.dot(up, center)
    scale = width/camera["scale"]
    x = (np.arange(width) + .5 - width/2)/scale - (dx*np.cos(roll) + dy*np.sin(roll))
    y = (height/2 - np.arange(height) - .5)/scale - (-dx*np.sin(roll) + dy*np.cos(roll))
    inside = x[None, :]**2 + y[:, None]**2 <= 1
    # Pillow exports the upper 8 bits of the RGB16 PNG; count pixels that enter its maximum bin.
    ratio = float(np.mean(np.min(data[inside], axis=1) == 255))
    if ratio > .001:
        raise ValueError(f"{path.name} exceeds the clipping tolerance: {ratio:.3%}")
    return {"all_channels_top_8_bit_bin_inside_disk": ratio, "pixels_in_disk_mask": int(inside.sum())}


def technical_crops(finals, technical, recipe, slots):
    profile = recipe["profiles"]["final"]
    for label, (view, region) in slots.items():
        rect = crop_box(region, profile["size"])
        with Image.open(finals / f"{view}.png") as image:
            image.crop(rect).save(technical / f"crop-{label}.png")


def rendered_batch(executable, staging, destination, action, profile, frames, blend, *, crop=None):
    receipt = staging / f"{action}-receipt.json"
    signature = {"blend_sha256": digest(blend), "worker_sha256": digest(WORKER),
                 "profile": profile, "frames": [list(frame) for frame in frames], "crop": crop}
    if receipt.is_file():
        old = read_json(receipt)
        if signature == old["signature"] and all(
            (destination / name).is_file() and digest(destination / name) == checksum
            for name, checksum in old["sha256"].items()
        ):
            return old["resources"]
    resources = run_worker(executable, staging, action, profile=profile, frames=frames, blend=blend, crop=crop)
    for _, _, filename in frames:
        (staging / filename).replace(destination / filename)
    write_json(receipt, {"signature": signature, "resources": resources,
                         "sha256": {name: digest(destination / name) for _, _, name in frames}})
    return resources


def finalize(executable, folder):
    recipe = read_json(folder / "recipe.json")
    write_json(folder / "parameter_origins.json", sources.parameter_origins(recipe))
    review = read_json(folder / "visual_review.json")
    selections = review["selected"]
    if (set(selections) != set(VIEWS) or any(row["scenario"] not in sources.MODELS or not row["reason"].strip()
                                            for row in selections.values())):
        raise ValueError("the completed 1080p review must choose a scenario and rationale for each view")
    expected = {filename: digest(folder / "previews" / filename) for _, _, filename in PREVIEWS}
    if review["preview_sha256"] != expected or review["recipe_sha256"] != digest(folder / "recipe.json"):
        raise ValueError("the reviewed previews or their recipe changed")
    if recipe["input_sha256"] != sources.verify_inputs():
        raise ValueError("a source changed after preview")
    staging = folder / "staging"
    finals = folder / "renders"
    technical = folder / "technical"
    for directory in (staging, finals, technical):
        directory.mkdir(exist_ok=True)
    frames = [(selections[view]["scenario"], view, f"{view}.png") for view in VIEWS]
    profile = recipe["profiles"]["final"]
    blend = folder / SCENE
    probe = frames[VIEWS.index("limb")]
    resources = {"4k_probe": rendered_batch(executable, staging, finals, "probe", profile, [probe], blend)}
    resources["after_probe_estimate"] = {
        "remaining_frames": 5,
        "seconds_using_limb_wall_time": resources["4k_probe"]["seconds"] * 5,
        "bytes_using_limb_file_size": (finals / probe[2]).stat().st_size * 7,
    }
    write_json(folder / "final_resources.json", resources)
    print(f"4K probe complete. Remaining series estimate {resources['after_probe_estimate']}", flush=True)
    resources["4k_series"] = rendered_batch(executable, staging, finals, "series", profile,
                                            [frame for frame in frames if frame != probe], blend)
    matches = [(view, f"v2-matched-{view}.png") for view in ("terminator", "limb")]
    resources["v1_v2"] = rendered_batch(executable, staging, technical, "compare", recipe["profiles"]["preview"],
                                         [("B1", view, filename) for view, filename in matches], blend)
    comparison_sheet(folder / "previews", final=technical)
    crop = review["limb_crop_xy_normalized"]
    rect = crop_box(crop, profile["size"])
    detail_profile = {**profile, "samples": 2*profile["samples"]}
    resources["review_crop"] = rendered_batch(executable, staging, technical, "detail", detail_profile,
                                              [(probe[0], probe[1], "limb-96-samples.png")], blend, crop=crop)
    standard = technical / "limb-48-samples.png"
    control = technical / "limb-96-samples.png"
    box_width, box_height = rect[2]-rect[0], rect[3]-rect[1]
    with Image.open(finals / probe[2]) as image:
        image.crop(rect).save(standard)
    repeat = pixels(control)
    if repeat.shape[:2] != (box_height, box_width):
        raise ValueError(f"the validation crop differed from its frozen coordinates: {repeat.shape}")
    p95 = float(np.percentile(abs(pixels(standard).astype(np.int16) - repeat), 95))
    checks = {view: validate_final(finals / f"{view}.png", view, recipe) for view in VIEWS}
    checks["limb_crop"] = {"xy_box_pixels": rect, "absolute_difference_p95": p95,
                           "step_accepted": p95 <= 3}
    checks["visual_control_crops"] = {
        "north": ["day", [.4375, .5625, .8125, .9375]],
        "south": ["day", [.4375, .5625, .0625, .1875]],
        "night-seam": ["night", [.4375, .5625, .375, .625]],
        "morning-transition": ["morning", [.4375, .5625, .4375, .5625]],
        "evening-transition": ["evening", [.4375, .5625, .4375, .5625]],
        "hero-fine": ["hero", [.4375, .5625, .4375, .5625]],
    }
    technical_crops(finals, technical, recipe, checks["visual_control_crops"])
    write_json(folder / "technical_review.json", checks)
    write_json(folder / "final_resources.json", resources)
    if p95 > 3:
        raise ValueError(f"the high-sample limb crop differs by p95={p95}, above 3")
    write_json(folder / "build_assets.json", {name: digest(staging / name) for name in SOURCE_RECIPE_FILES})
    measured = release_fingerprint(folder)
    byte_count = sum((folder / item).stat().st_size for item in measured)
    if byte_count > v1.OUTPUT_LIMIT:
        raise ValueError("the V2 release exceeds 512 MiB")
    write_json(folder / "manifest.json", {"mode": "development", "status": "rendered",
                                          "bytes": byte_count, "frame_recipe": frames, "files_sha256": measured,
                                          "resources_sha256": digest(folder / "final_resources.json"),
                                          "technical_review_sha256": digest(folder / "technical_review.json"),
                                          "code_sha256": {file.name: digest(file) for file in
                                                          (Path(sources.fields.__file__),
                                                           Path(sources.__file__), WORKER, Path(__file__))},
                                          "scene_ir_validation": sources.IR_VALIDATION})


def replay(executable, folder, scratch):
    manifest = read_json(folder / "manifest.json")
    recipe = read_json(folder / "recipe.json")
    if manifest["files_sha256"] != release_fingerprint(folder):
        raise ValueError("the rendered release changed before detached replay")
    if recipe["input_sha256"] != sources.verify_inputs():
        raise ValueError("previous artifacts do not match their source receipts")
    with TemporaryDirectory(prefix="wasp43b-v2-detached-", dir=scratch) as directory:
        detached = Path(directory)
        shutil.copyfile(folder / SCENE, detached / SCENE)
        write_json(detached / "recipe.json", recipe)
        reopened = run_worker(executable, detached, "reopen", profile=recipe["profiles"]["preview"],
                              frames=[("Scientific", "", "scientific_view.png"),
                                      ("GCM B1", "", "author-B1.png"), ("GCM B2", "", "author-B2.png"),
                                      *REPLAY_PAIR], blend=detached / SCENE)
        science = v1.science_hash(detached / "scientific_view.png")
        if science != v1.SCIENCE_PIXELS:
            raise ValueError("the detached scientific scene changed")
        art = {name: pixel_delta(folder / "previews" / name, detached / name)
               for name in ("author-B1.png", "author-B2.png", *(frame[2] for frame in REPLAY_PAIR))}
        review_crops = reproduce_review_crops(executable, detached, folder, recipe, manifest)
        finals = run_worker(executable, detached, "rerender", profile=recipe["profiles"]["final"],
                            frames=manifest["frame_recipe"], blend=detached / SCENE)
        art.update({frame[2]: pixel_delta(folder / "renders" / frame[2], detached / frame[2])
                    for frame in manifest["frame_recipe"]})
        if any(value["p99"] > 1 or value["max"] > 4 for value in art.values()):
            raise ValueError(f"detached repeat exceeded its pixel limits: {art}")
    with TemporaryDirectory(prefix="wasp43b-v2-source-recipe-", dir=scratch) as directory:
        reproduced = Path(directory)
        rerendered = sources.prepare(reproduced, recipe["input_sha256"], recipe["profiles"]["final"]["backend"])
        if rerendered != recipe:
            # Serializing normalizes JSON tuples and array-like values.
            if digest(reproduced / "recipe.json") != digest(folder / "recipe.json"):
                raise ValueError("the detached source recipe changed")
        source_hashes = {name: digest(reproduced / name) for name in SOURCE_RECIPE_FILES}
        if read_json(folder / "build_assets.json") != source_hashes:
            raise ValueError("the detached source conversion changed")
    if recipe["input_sha256"] != sources.verify_inputs():
        raise ValueError("the previous artifacts changed during V2")
    write_json(folder / "replay.json", {"mode": "development", "status": "passed", "science_pixel_sha256": science,
                                       "maximum_differences": art, "source_recipe_sha256": source_hashes,
                                       "previews": reopened, "finals": finals, "high_sample_crops": review_crops,
                                       "previous_artifacts_unchanged": True, "manifest_sha256": digest(folder / "manifest.json")})


def reproduce_review_crops(executable, detached, released, recipe, manifest):
    profile = recipe["profiles"]["final"]
    profile = {**profile, "samples": 2*profile["samples"]}
    selected = {view: scenario for scenario, view, _ in manifest["frame_recipe"]}
    reference = released / "technical" / "reference-96"
    reference.mkdir(exist_ok=True)
    measurements = {}
    audit = read_json(released / "technical_review.json")
    for label, (view, region) in audit["visual_control_crops"].items():
        name = f"crop-{label}.png"
        resources = run_worker(executable, detached, "detail", profile=profile,
                               frames=[(selected[view], view, name)], blend=detached / SCENE, crop=region)
        actual = pixels(detached / name)
        baseline = pixels(released / "technical" / name)
        if actual.shape != baseline.shape:
            raise ValueError(f"{label} higher-sample crop does not align")
        delta = abs(baseline.astype(np.int16) - actual)
        shutil.copyfile(detached / name, reference / name)
        measurements[label] = {"p95": float(np.percentile(delta, 95)), "p99": float(np.percentile(delta, 99)),
                               "sha256": digest(reference / name), "seconds": resources["seconds"]}
    write_json(reference / "comparison.json", measurements)
    return measurements


def perform(action, output, blender, backend, scratch=None):
    executable = find_blender(blender)
    folder = output.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with exclusive_operation(folder):
        if action == "preview":
            preview(executable, folder, backend)
        elif action == "final":
            finalize(executable, folder)
        else:
            replay(executable, folder, scratch)
