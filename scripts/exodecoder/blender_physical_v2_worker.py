"""Editable WASP-43 b V2 scenes, executed with Blender's bundled Python."""

import json
import math
from pathlib import Path
import sys
import time

import bpy
from mathutils import Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import blender_atmosphere_worker as legacy


CONTROLS = {
    "01 Thermal display": "Enable the fixed display-only infrared emission profile",
    "02 Incident starlight": "Enable direct illumination by WASP-43",
    "03 Atmospheric scattering": "Enable scattering by gas, haze and cloud volume",
    "04 Atmospheric absorption": "Enable absorption by gas, haze and cloud volume",
    "05 Clouds": "Enable both the scattering and absorption of cloud columns",
    "06 Directed structures": "Mix the body-fixed flow field with its undeformed counterpart",
    "07 Fine detail": "Enable small-scale gas structure at the deep boundary",
}
THERMAL, STARLIGHT, SCATTER, ABSORB, CLOUDS, FLOW, DETAIL = CONTROLS
SCENES = {"Scientific", "GCM B1", "GCM B2", *(f"Atmosphere {name}" for name in ("A", "B1", "B2", "C"))}


def drive(socket, key, scene, prop, scale=1):
    driver = socket.driver_add(key).driver
    variable = driver.variables.new()
    variable.name = "gain"
    variable.targets[0].id_type = "SCENE"
    variable.targets[0].id = scene
    variable.targets[0].data_path = f'["{prop}"]'
    driver.expression = f"{scale!r} * gain"


def gate(tree, destination, scene, prop, *, vector=False, scale=1):
    source = destination.links[0].from_socket
    node = tree.nodes.new("ShaderNodeVectorMath" if vector else "ShaderNodeMath")
    node.name = node.label = prop
    node.operation = "SCALE" if vector else "MULTIPLY"
    tree.links.new(source, node.inputs[0])
    drive(node.inputs["Scale"] if vector else node.inputs[1], "default_value", scene, prop, scale)
    tree.links.new(node.outputs[0], destination)


def flow_gate(tree, scene, node_label, rest):
    moving = next(node for node in tree.nodes if node.label == node_label)
    consumers = [link.to_socket for link in moving.outputs["Color"].links]
    reference = tree.nodes.new("ShaderNodeTexImage")
    reference.label = "Rest field · body-fixed Cartesian"
    reference.image = rest
    tree.links.new(moving.inputs["Vector"].links[0].from_socket, reference.inputs["Vector"])
    switch = tree.nodes.new("ShaderNodeMixRGB")
    switch.name = switch.label = FLOW
    tree.links.new(reference.outputs["Color"], switch.inputs[1])
    tree.links.new(moving.outputs["Color"], switch.inputs[2])
    drive(switch.inputs[0], "default_value", scene, FLOW)
    for socket in consumers:
        tree.links.new(switch.outputs[0], socket)


def controls(scene, name, folder):
    for prop, description in CONTROLS.items():
        scene[prop] = 0.0 if prop == CLOUDS and name == "A" else 1.0
        scene.id_properties_ui(prop).update(min=0.0, max=1.0, description=description)
    star, core, volume = (scene.objects[f"{role} · {name}"] for role in (legacy.STAR, legacy.CORE, legacy.VOLUME))
    star.data = star.data.copy()
    drive(star.data, "energy", scene, STARLIGHT, star.data.energy)
    core.active_material = core.active_material.copy()
    tree = core.active_material.node_tree
    gain = tree.nodes["Thermal gain"].outputs[0]
    drive(gain, "default_value", scene, THERMAL, gain.default_value)
    ramp = next(node for node in tree.nodes if node.label == "Illustrative deep scattering colors")
    addition = ramp.inputs[0].links[0].from_node
    gate(tree, addition.inputs[1], scene, DETAIL, scale=.48 if name in ("B1", "B2") else 1)
    if name in ("B1", "B2"):
        rest = legacy.packed_image(folder, "field-deep-rest.png", f"{name} · deep rest field")
    else:
        rest = legacy.packed_image(folder, "field-legacy-rest.png", f"{name} · undeformed gas detail")
    flow_gate(tree, scene, "Seeded Cartesian structure", rest)
    volume.active_material = volume.active_material.copy()
    tree = volume.active_material.node_tree
    output = next(node for node in tree.nodes if node.label == "Gas, haze and cloud optical coefficients")
    gate(tree, output.inputs["Scatter Coefficients"], scene, SCATTER, vector=True)
    gate(tree, output.inputs["Absorption Coefficients"], scene, ABSORB, vector=True)
    cloud = next(node for node in tree.nodes if node.label == "Clouds")
    gate(tree, cloud.inputs[1], scene, CLOUDS, scale=0 if name == "A" else 1)
    rest_file = f"field-{name}-rest.png" if name in ("B1", "B2") else "field-legacy-rest.png"
    rest = legacy.packed_image(folder, rest_file, f"{name} · cloud rest field")
    flow_gate(tree, scene, "Seeded cloud columns", rest)
    scene["Scene mode"] = "Illustrative RGB / development"


def plate(folder, name, recipe):
    scene = bpy.data.scenes.new(f"GCM {name}")
    legacy.activate(scene)
    scene.world = bpy.data.worlds[legacy.WORLD]
    legacy.common.configure({"seed": 17, "samples": 8, "threads": 4})
    scene.view_settings.view_transform = "Standard"
    scene.render.resolution_x = 1600
    scene.render.resolution_y = 900
    mesh = bpy.data.meshes.new(f"{name} model phase curve")
    mesh.from_pydata([(-2, -1.125, 0), (2, -1.125, 0), (2, 1.125, 0), (-2, 1.125, 0)], [], [(0, 1, 2, 3)])
    layer = mesh.uv_layers.new()
    for uv, value in zip(layer.data, ((0, 0), (1, 0), (1, 1), (0, 1)), strict=True):
        uv.uv = value
    material = legacy.common.unlit_texture(f"GCM {name} · Fp/Fs [ppm]", folder / f"gcm-{name}.png", pack=True)
    legacy.common.add_object(f"Published model {name} and MIRI measurements", mesh, material, (0, 0, 0))
    scene.camera = legacy.camera(scene, f"Plot camera {name}", legacy_pose())
    scene.camera.rotation_euler = (0, 0, 0)
    scene["GCM model"] = recipe["gcm"][name]["archive_label"]
    scene["Source"] = recipe["gcm"][name]["methods_source"]
    scene["Units"] = "planet-to-star flux ratio [ppm]"
    payload = bpy.data.texts.new(f"GCM {name} · archive samples and observations.json")
    payload.write((folder / f"gcm-{name}.json").read_text(encoding="utf-8"))
    scene["Numeric data"] = payload.name


def legacy_pose():
    return {"longitude": 0, "latitude": 90, "scale": 4, "target": (0, 0, 0), "roll": 0}


def build(folder, recipe):
    old_b = bpy.data.scenes["Atmosphere B"]
    globe = old_b.objects[f"{legacy.CORE} · B"].data
    shell = old_b.objects[f"{legacy.VOLUME} · B"].data
    core = legacy.deep_material(folder, recipe)
    for name in ("B1", "B2"):
        scene = legacy.atmosphere(name, globe, shell, core, folder, recipe)
        controls(scene, name, folder)
        legacy.set_quality(scene, recipe["profiles"]["final"])
    bpy.data.scenes.remove(old_b)
    for name in ("A", "C"):
        scene = bpy.data.scenes[f"Atmosphere {name}"]
        controls(scene, name, folder)
    for name in ("B1", "B2"):
        plate(folder, name, recipe)
    passage = bpy.data.texts.new("WASP-43 b V2 · evidence and controls")
    passage.write((folder / "passport.md").read_text(encoding="utf-8"))
    for scene in bpy.data.scenes:
        scene["V2 passport"] = passage.name
    legacy.activate(bpy.data.scenes["Atmosphere B1"])
    bpy.context.scene.camera = bpy.context.scene.objects["Hero · B1"]
    bpy.context.scene.render.filepath = "//hero.png"
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "planet_v2.blend"), compress=True)


def diagnostic(folder, recipe, profile):
    scene = bpy.data.scenes["Atmosphere B1"]
    legacy.activate(scene)
    requested = tuple(CONTROLS)
    # Evaluate real single-component controls, with the original component mix restored between probes.
    baseline = legacy.linear_pass(folder, profile, scene, "evening", "B1", "all")
    changes = {}
    for prop in requested:
        scene[prop] = 0.0
        scene.update_tag()
        bpy.context.view_layer.update()
        off = legacy.linear_pass(folder, profile, scene, "evening", "B1", "off")
        changes[prop] = float(np.mean(abs(baseline - off)))
        scene[prop] = 1.0
        scene.update_tag()
    restored = legacy.linear_pass(folder, profile, scene, "evening", "B1", "restored")
    if any(change <= 1e-8 for change in changes.values()) or float(np.max(abs(restored - baseline))) > 3e-3:
        raise ValueError(f"unresponsive component or failed restoration: {changes}, {np.max(abs(restored - baseline))}")
    scene[THERMAL] = 0.0
    scene.update_tag()
    width, height = profile["size"]
    central = np.s_[height//2-8:height//2+8, width//2-8:width//2+8]
    day = float(legacy.linear_pass(folder, profile, scene, "day", "B1", "star-day")[central].mean())
    night = float(legacy.linear_pass(folder, profile, scene, "night", "B1", "star-night")[central].mean())
    if day <= 0 or night/day >= .05:
        raise ValueError("the starlight control failed the deep night test")
    a = bpy.data.scenes["Atmosphere A"]
    if a[CLOUDS] != 0:
        raise ValueError("A has a nonzero cloud gain")
    legacy.fixtures(folder, recipe)
    return {"mean_linear_off_difference": changes, "restore_max": float(np.max(abs(restored - baseline))),
            "stellar_day": day, "stellar_night": night, "A_cloud_gain": a[CLOUDS],
            "static_controls_have_no_frame_variables": all(
                curve.driver.type == "SCRIPTED" and all(v.targets[0].data_path.startswith('["') for v in curve.driver.variables)
                for block in (scene.objects[f"{legacy.VOLUME} · B1"].active_material.node_tree,
                              scene.objects[f"{legacy.CORE} · B1"].active_material.node_tree,
                              scene.objects[f"{legacy.STAR} · B1"].data)
                for curve in block.animation_data.drivers)}


def render(folder, recipe, action):
    job = json.loads((folder / "job.json").read_bytes())
    if set(bpy.data.scenes.keys()) != SCENES:
        raise ValueError("incomplete V2 scene")
    if any(image.source == "FILE" and image.users and not image.packed_file for image in bpy.data.images):
        raise ValueError("a texture is missing its packed copy")
    devices = legacy.backend(job["profile"]["backend"])
    b1, b2 = (bpy.data.scenes[f"Atmosphere {name}"] for name in ("B1", "B2"))
    for label in recipe["cameras"]:
        ca, cb = (scene.objects[f"{label.capitalize()} · {name}"]
                  for scene, name in ((b1, "B1"), (b2, "B2")))
        if ((ca.location - cb.location).length > 1e-6
                or any(abs(a - b) > 1e-6 for a, b in zip(ca.rotation_euler, cb.rotation_euler, strict=True))
                or ca.data.ortho_scale != cb.data.ortho_scale):
            raise ValueError("paired cameras differ")
    for name in ("A", "B1", "B2", "C"):
        sun = bpy.data.scenes[f"Atmosphere {name}"].objects[f"{legacy.STAR} · {name}"]
        ray = sun.rotation_euler.to_matrix() @ Vector((0, 0, -1))
        if (ray - Vector((-1, 0, 0))).length > 2e-6 or abs(math.degrees(sun.data.angle) - recipe["star_diameter"]) > 1e-5:
            raise ValueError("stellar orientation or angular diameter changed")
    details = {"version": bpy.app.version_string, "build_hash": bpy.app.build_hash.decode(),
               "backend": job["profile"]["backend"], "devices": devices, "scenes": sorted(SCENES),
               "packed_images": sorted(img.name for img in bpy.data.images if img.packed_file), "frame_seconds": {}}
    for name, view, filename in job["frames"]:
        print(f"V2 rendering {filename}", flush=True)
        start = time.monotonic()
        if name in ("Scientific", "GCM B1", "GCM B2"):
            scene = bpy.data.scenes[name]
            legacy.activate(scene)
            legacy.common.render(scene, folder / filename)
        else:
            profile = job["profile"]
            scene = bpy.data.scenes[f"Atmosphere {name}"]
            if action == "detail":
                legacy.activate(scene)
                scene.camera = scene.objects[f"{view.capitalize()} · {name}"]
                legacy.set_quality(scene, profile)
                scene.cycles.device = "CPU" if profile["backend"] == "CPU" else "GPU"
                scene.render.use_border = True
                scene.render.use_crop_to_border = True
                scene.render.border_min_x, scene.render.border_max_x = job["crop"][:2]
                scene.render.border_min_y, scene.render.border_max_y = job["crop"][2:]
                legacy.common.render(scene, folder / filename)
            else:
                legacy.scene_render(folder, profile, scene, view, name, filename)
        details["frame_seconds"][filename] = round(time.monotonic() - start, 2)
    if action == "diagnostics":
        details["diagnostics"] = diagnostic(folder, recipe, job["profile"])
    (folder / f"{action}-blender.json").write_text(json.dumps(details), encoding="utf-8")


if __name__ == "__main__":
    action, path = sys.argv[sys.argv.index("--") + 1:]
    folder = Path(path)
    recipe = json.loads((folder / "recipe.json").read_bytes())
    if action == "build":
        build(folder, recipe)
    else:
        render(folder, recipe, action)
