"""Export and render the scientific comparison via a separate Blender process."""

import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from . import scene_package as package
from .artifacts import digest, hexdigest, read_json, write_json
from .marci_archive import exclusive_operation


WORKER = Path(__file__).with_name("blender_preview_worker.py")
OUTPUTS = ("planet.blend", "scientific_view.png", "render_manifest.json")


def add_arguments(parser):
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--from-sensitivity", type=Path)
    source.add_argument("--input", type=Path)
    parser.add_argument("--preset", choices=("preview", "thermal", "wasp43b", "wasp43b-atmosphere"), default="preview")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blender", type=Path)


def find_blender(explicit):
    found = explicit or shutil.which("blender")
    if found is None or not Path(found).is_file():
        raise ValueError("Blender executable not found; supply --blender or add Blender to PATH")
    return Path(found).resolve(strict=True)


def blender_command(executable, action, argument, blend=None, *, worker=WORKER):
    command = [str(executable), "--background", "--factory-startup", "--offline-mode", "--disable-autoexec",
               "--python-exit-code", "1"]
    if blend is not None:
        command.append(str(blend))
    command += ["--python", str(worker.resolve()), "--", action, str(argument)]
    return command


def blender(executable, cwd, action, argument, blend=None, *, worker=WORKER):
    command = blender_command(executable, action, argument, blend, worker=worker)
    try:
        result = subprocess.run(command, cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True,
                                text=True, encoding="utf-8", errors="replace", timeout=240,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired as error:
        raise ValueError(f"Blender {action} timed out") from error
    if result.returncode:
        trace = result.stdout.splitlines()[-12:] + result.stderr.splitlines()[-16:]
        raise ValueError(f"Blender {action} failed ({result.returncode}):\n" + "\n".join(trace))


def render(staging, scene_path, executable, preset):
    from . import scene_preview as preview

    maps, contrasts, turns, peaks, hashes = package.load(scene_path)
    job = {"science": preview.SCIENCE, "control": preview.CONTROL, "maps": preview.MAP_NAMES,
           "control_variants": preview.VARIANTS, "samples": 12, "seed": 17, "threads": 4}
    preview.write_graphics(staging, maps, contrasts, peaks)
    write_json(staging / "job.json", job)
    blender(executable, staging, "build", staging)
    orientation = preview.verify_pixels(staging, maps)
    info = read_json(staging / "blender.json")
    portable = staging / "portable"
    portable.mkdir()
    copied_scene = portable / "planet.blend"
    shutil.copyfile(staging / "planet.blend", copied_scene)
    reopened = portable / "reopened.png"
    blender(executable, portable, "reopen", reopened, blend=copied_scene)
    pixels = preview.read_pixels(staging / "scientific_view.png", preview.SCIENCE["size"])
    repeated = preview.read_pixels(reopened, preview.SCIENCE["size"])
    if not np.array_equal(pixels, repeated):
        raise ValueError("the standalone Blender scene renders different pixels")
    manifest = {"mode": "development", "preset": preset, "blender": info,
                "render": {key: job[key] for key in ("science", "samples", "seed", "threads")},
                "input_sha256": hashes, "contrasts": contrasts, "samples": package.EPOCHS * package.LEVEL**2,
                "flow": {"turns": turns, "peaks": peaks, "max_ratio": max(peaks)},
                "pixel_sha256": hexdigest(pixels.astype(np.uint8).tobytes()),
                "output_sha256": {name: digest(staging / name) for name in OUTPUTS[:2]},
                "orientation": orientation, "standalone_blend_pixel_replay": True}
    write_json(staging / "render_manifest.json", manifest)
    return manifest


def execute(options):
    if options.preset == "wasp43b-atmosphere":
        from .wasp43b_atmosphere import execute as render_atmosphere

        if options.input is None:
            raise ValueError("the WASP-43 b atmosphere preset requires --input")
        return render_atmosphere(options.input, options.output, find_blender(options.blender))
    if options.preset == "wasp43b":
        from .wasp43b_scene import execute as render_wasp

        if options.input is None:
            raise ValueError("the WASP-43 b preset requires --input")
        return render_wasp(options.input, options.output, find_blender(options.blender))
    if options.preset == "thermal":
        from .thermal_scene import execute as render_thermal

        if options.input is None:
            raise ValueError("the thermal preset requires --input")
        return render_thermal(options.input, options.output, find_blender(options.blender))
    output = options.output.resolve()
    source = options.from_sensitivity.resolve(strict=True) if options.from_sensitivity else None
    if source == output:
        raise ValueError("render output must be separate from the source experiment")
    executable = find_blender(options.blender)
    with exclusive_operation(output):
        with TemporaryDirectory(prefix="blender-", dir=output) as pending:
            staging = Path(pending).resolve()
            if staging.parent != output:
                raise ValueError("invalid render staging path")
            scene_path = package.export(source, staging) if source else options.input
            result = render(staging, scene_path, executable, options.preset)
            files = (*package.MAP_FILES, package.TABLE, package.SCENE) if source else ()
            for name in (*files, *OUTPUTS):
                os.replace(staging / name, output / name)
    return {"blender": result["blender"]["version"], "output": str(output), "max_ratio": result["flow"]["max_ratio"],
            "pixel_sha256": result["pixel_sha256"]}
