"""Build and render the editable atmospheric scene with Blender's bundled Python."""

import json
import math
import sys
from pathlib import Path
import time

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).parent))
import blender_preview_worker as common


WORLD = "Starlight only · black background"
VOLUME = "Gas, haze and cloud volume"
STAR = "WASP-43 · incident starlight"
CORE = "Deep atmosphere · thermal display and scattering boundary"


def activate(scene):
    bpy.context.window.scene = scene


class Nodes:
    def __init__(self, material):
        material.use_nodes = True
        self.tree = material.node_tree
        self.tree.nodes.clear()
        self.count = 0

    def new(self, kind, label=""):
        node = self.tree.nodes.new(kind)
        node.label = label
        node.location = (235*(self.count//5), -220*(self.count % 5))
        self.count += 1
        return node

    def connect(self, source, target):
        if isinstance(source, bpy.types.NodeSocket):
            self.tree.links.new(source, target)
        else:
            target.default_value = source

    def math(self, operation, a, b=0, label=""):
        node = self.new("ShaderNodeMath", label)
        node.operation = operation
        self.connect(a, node.inputs[0])
        self.connect(b, node.inputs[1])
        return node.outputs[0]

    def vector(self, operation, coordinates):
        node = self.new("ShaderNodeVectorMath")
        node.operation = operation
        self.connect(coordinates, node.inputs[0])
        return node.outputs["Value" if operation == "LENGTH" else "Vector"]

    def texture(self, image, coords, label):
        node = self.new("ShaderNodeTexImage", label)
        node.image = image
        node.interpolation = "Linear"
        node.extension = "REPEAT"
        self.connect(coords, node.inputs["Vector"])
        return node.outputs["Color"]

    def combine(self, node_type, a, b):
        node = self.new(node_type)
        self.connect(a, node.inputs[0])
        self.connect(b, node.inputs[1])
        return node.outputs[0]

    def body_coordinates(self, height):
        coords = self.new("ShaderNodeTexCoord").outputs["Object"]
        xyz = self.new("ShaderNodeSeparateXYZ")
        self.connect(self.vector("NORMALIZE", coords), xyz.inputs[0])
        x, y, z = xyz.outputs
        longitude = self.math("ARCTAN2", y, x)
        latitude = self.math("ARCSINE", z)
        u = self.math("ADD", self.math("DIVIDE", longitude, math.tau), 0.5)
        v = self.math("ADD", self.math("DIVIDE", latitude, math.pi), 0.5)
        # The first and last image rows are the poles. Sample their centers.
        v = self.math("ADD", self.math("MULTIPLY", v, (height - 1)/height), 0.5/height)
        uv = self.new("ShaderNodeCombineXYZ")
        self.connect(u, uv.inputs["X"])
        self.connect(v, uv.inputs["Y"])
        return coords, uv.outputs[0]


def packed_image(folder, filename, name):
    image = bpy.data.images.load(str(folder / filename), check_existing=False)
    image.name = name
    image.colorspace_settings.name = "Non-Color"
    image.pack()
    image.filepath = f"//{filename}"
    return image


def deep_material(folder, recipe):
    material = bpy.data.materials.new("Deep gaseous boundary")
    nodes = Nodes(material)
    coords, uv = nodes.body_coordinates(recipe["field_size"][1])
    texture = nodes.texture(packed_image(folder, "field-deep.png", "Deep zonal structure"), uv,
                            "Seeded Cartesian structure")
    stretch = nodes.new("ShaderNodeVectorMath", "Small-scale zonal detail")
    stretch.operation = "MULTIPLY"
    nodes.connect(coords, stretch.inputs[0])
    stretch.inputs[1].default_value = recipe["fine_detail_stretch"]
    fine = nodes.new("ShaderNodeTexNoise", "Fine gaseous structure")
    fine.noise_dimensions = "4D"
    fine.inputs["W"].default_value = recipe["fine_detail_seed"]
    fine.inputs["Scale"].default_value = 1.65
    fine.inputs["Detail"].default_value = 2.0
    nodes.connect(stretch.outputs[0], fine.inputs["Vector"])
    variation = nodes.math("MULTIPLY", nodes.math("SUBTRACT", fine.outputs["Fac"], 0.5), 0.23)
    palette = nodes.new("ShaderNodeValToRGB", "Illustrative deep scattering colors")
    for stop, (position, color) in zip(palette.color_ramp.elements, recipe["deep_palette"][:2], strict=True):
        stop.position = position
        stop.color = (*color, 1)
    position, color = recipe["deep_palette"][2]
    palette.color_ramp.elements.new(position).color = (*color, 1)
    nodes.connect(nodes.math("ADD", texture, variation), palette.inputs[0])
    diffuse = nodes.new("ShaderNodeBsdfDiffuse", "Optically thick lower boundary")
    diffuse.inputs["Roughness"].default_value = 0.38
    nodes.connect(palette.outputs["Color"], diffuse.inputs["Color"])

    ir = packed_image(folder, "ir-field.png", "Frozen JWST/MIRI profile · normalized for display")
    equal_area = nodes.new("ShaderNodeTexCoord").outputs["UV"]
    field = nodes.texture(ir, equal_area, "5–10.5 μm · fixed east-positive UV")
    emission = nodes.new("ShaderNodeEmission", "Thermal display · independent intensity")
    emission.name = "Thermal display"
    emission.inputs["Color"].default_value = (*recipe["thermal_rgb"], 1)
    aov = nodes.new("ShaderNodeValue", "Thermal display gain (0 disables display)")
    aov.name = "Thermal gain"
    aov.outputs[0].default_value = recipe["thermal_gain"]
    nodes.connect(nodes.math("MULTIPLY", field, aov.outputs[0]), emission.inputs["Strength"])
    combined = nodes.combine("ShaderNodeAddShader", diffuse.outputs[0], emission.outputs[0])
    nodes.connect(combined, nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    return material


def volume_material(folder, name, recipe):
    material = bpy.data.materials.new(f"Atmosphere {name} · radial layers")
    nodes = Nodes(material)
    coords, uv = nodes.body_coordinates(recipe["field_size"][1])
    radius = nodes.vector("LENGTH", coords)
    cloud = packed_image(folder, f"field-{name}.png", f"Cloud optical-depth field {name}")
    cloud_tau = nodes.math("MULTIPLY", nodes.texture(cloud, uv, "Seeded cloud columns"),
                           recipe["max_cloud_tau"])

    def layer(label, config, tau):
        difference = nodes.math("ABSOLUTE", nodes.math("SUBTRACT", radius, config["center"]))
        ramp = nodes.math("SUBTRACT", 1, nodes.math("DIVIDE", difference, config["half_width"]))
        window = nodes.math("POWER", nodes.math("MAXIMUM", ramp, 0), 2)
        # Integrate the squared triangular window along a radial ray: 2w/3.
        density = nodes.math("MULTIPLY", window, nodes.math("MULTIPLY", tau, 1.5/config["half_width"]), label)
        weight = nodes.math("MULTIPLY", density, config["albedo"])
        scatter = nodes.new("ShaderNodeVectorMath", f"{label} scatter coefficients")
        scatter.operation = "SCALE"
        scatter.inputs[0].default_value = config["color"]
        nodes.connect(weight, scatter.inputs["Scale"])
        absorb = nodes.math("MULTIPLY", density, 1 - config["albedo"], f"{label} absorption")
        return scatter.outputs[0], absorb, weight, nodes.math("MULTIPLY", weight, config["anisotropy"])

    layers = recipe["layers"]
    gas, haze, cloud_layer = (layer(label, layers[key], tau)
                              for label, key, tau in (("Gas", "gas", layers["gas"]["tau"]),
                                                      ("Haze", "haze", layers["haze"]["tau"]),
                                                      ("Clouds", "clouds", cloud_tau)))
    scatter = nodes.new("ShaderNodeVectorMath")
    scatter.operation = "ADD"
    nodes.connect(gas[0], scatter.inputs[0])
    nodes.connect(haze[0], scatter.inputs[1])
    total_scatter = nodes.new("ShaderNodeVectorMath")
    total_scatter.operation = "ADD"
    nodes.connect(scatter.outputs[0], total_scatter.inputs[0])
    nodes.connect(cloud_layer[0], total_scatter.inputs[1])
    absorb, weight, weighted_g = (nodes.math("ADD", nodes.math("ADD", gas[i], haze[i]), cloud_layer[i])
                                  for i in (1, 2, 3))
    volume = nodes.new("ShaderNodeVolumeCoefficients", "Gas, haze and cloud optical coefficients")
    nodes.connect(total_scatter.outputs[0], volume.inputs["Scatter Coefficients"])
    nodes.connect(absorb, volume.inputs["Absorption Coefficients"])
    nodes.connect(nodes.math("DIVIDE", weighted_g, weight), volume.inputs["Anisotropy"])
    nodes.connect(volume.outputs[0], nodes.new("ShaderNodeOutputMaterial").inputs["Volume"])
    material.cycles.volume_sampling = "MULTIPLE_IMPORTANCE"
    material.cycles.volume_step_rate = recipe["volume_step_rate"]
    return material


def camera(scene, name, pose):
    data = bpy.data.cameras.new(name)
    data.type = "ORTHO"
    data.ortho_scale = pose["scale"]
    data.clip_end = 50
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    target = Vector(pose["target"])
    lon, lat = map(math.radians, (pose["longitude"], pose["latitude"]))
    direction = Vector((math.cos(lon)*math.cos(lat), math.sin(lon)*math.cos(lat), math.sin(lat)))
    obj.location = target + 9*direction
    obj.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
    if pose.get("roll"):
        obj.rotation_euler.rotate_axis("Z", math.radians(pose["roll"]))
    return obj


def atmosphere(name, globe, shell, core, folder, recipe):
    scene = bpy.data.scenes.new(f"Atmosphere {name}")
    activate(scene)
    scene.world = bpy.data.worlds.get(WORLD) or bpy.data.worlds.new(WORLD)
    scene.world.use_nodes = True
    scene.world.node_tree.nodes.get("Background").inputs["Strength"].default_value = 0
    scene.render.engine = "CYCLES"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = recipe["exposure"]
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 2
    scene.cycles.volume_bounces = 2
    scene.cycles.volume_step_rate = 1.0
    scene.cycles.volume_max_steps = 512
    common.add_object(f"{CORE} · {name}", globe, core, (0, 0, 0))
    volume = common.add_object(f"{VOLUME} · {name}", shell, volume_material(folder, name, recipe), (0, 0, 0))
    volume.display_type = "WIRE"

    data = bpy.data.lights.new(STAR, "SUN")
    data.angle = math.radians(recipe["star_diameter"])
    data.energy = recipe["star_energy"]
    data.color = recipe["star_rgb"]
    star = bpy.data.objects.new(f"{STAR} · {name}", data)
    scene.collection.objects.link(star)
    star.location = (5, 0, 0)
    star.rotation_euler = Vector((-1, 0, 0)).to_track_quat("-Z", "Y").to_euler()
    for label, pose in recipe["cameras"].items():
        obj = camera(scene, f"{label.capitalize()} · {name}", pose)
        if label == "terminator":
            scene.camera = obj
    scene["scenario"] = recipe["scenarios"][name]
    scene["evidence"] = "Read the Atmospheric evidence text in this blend."
    scene["thermal_band_um"] = [5.0, 10.5]
    scene["frozen_map_sha256"] = recipe["frozen_map_sha256"]
    return scene


def build(folder, recipe):
    science = bpy.data.scenes["Scientific"]
    activate(science)
    for scene in list(bpy.data.scenes):
        if scene != science:
            bpy.data.scenes.remove(scene)
    bpy.data.orphans_purge(do_recursive=True)
    globe = common.globe_mesh()
    shell = globe.copy()
    for vertex in shell.vertices:
        vertex.co *= recipe["outer_radius"]
    for data in (globe, shell):
        for polygon in data.polygons:
            polygon.use_smooth = True
    core = deep_material(folder, recipe)
    scenes = {name: atmosphere(name, globe, shell, core, folder, recipe) for name in "ABC"}
    evidence = bpy.data.texts.new("Atmospheric evidence")
    evidence.write((folder / "passport.md").read_text(encoding="utf-8"))
    science["evidence"] = evidence.name
    science["frozen_map_sha256"] = recipe["frozen_map_sha256"]
    activate(scenes["B"])
    set_quality(scenes["B"], recipe["profiles"]["final"])
    scenes["B"].render.filepath = "//terminator.png"
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.region_3d.view_perspective = "CAMERA"
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "planet.blend"), compress=True)


def set_quality(scene, profile):
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 4
    scene.render.resolution_x, scene.render.resolution_y = profile["size"]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = str(profile["depth"])
    scene.render.dither_intensity = 0
    scene.cycles.seed = profile["seed"]
    scene.cycles.samples = profile["samples"]
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = profile["denoise"]
    scene.cycles.denoiser = "OPENIMAGEDENOISE"


def backend(name):
    if name == "CPU":
        return []
    preferences = bpy.context.preferences.addons["cycles"].preferences
    preferences.compute_device_type = name
    preferences.refresh_devices()
    devices = [device for device in preferences.devices if device.type == name]
    if not devices:
        raise ValueError(f"No {name} rendering devices")
    for device in preferences.devices:
        device.use = device == devices[0]
    return [devices[0].name]


def scene_render(folder, profile, scene, label, name, output):
    activate(scene)
    scene.camera = scene.objects[f"{label.capitalize()} · {name}"]
    set_quality(scene, profile)
    scene.cycles.device = "CPU" if profile["backend"] == "CPU" else "GPU"
    common.render(scene, folder / output)


def fixtures(folder, recipe):
    control = bpy.data.scenes.new("Orientation check")
    control.world = bpy.data.worlds[WORLD]
    activate(control)
    common.configure({"seed": 17, "samples": 12, "threads": 4})
    globe = common.globe_mesh()
    material = common.unlit_texture("Marker fixture", folder / "orientation.png")
    common.add_object("Coordinates fixture", globe, material, (0, 0, 0))
    layout = recipe["orientation"]
    control.render.resolution_x = control.render.resolution_y = layout["size"]
    for label, pose in layout["cameras"].items():
        control.camera = camera(control, label, pose)
        common.render(control, folder / f"orientation-{label}.png")


def linear_pass(folder, profile, scene, label, name, filename):
    activate(scene)
    scene.camera = scene.objects[f"{label.capitalize()} · {name}"]
    set_quality(scene, profile)
    scene.cycles.device = "CPU" if profile["backend"] == "CPU" else "GPU"
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    path = folder / f"{filename}.exr"
    common.render(scene, path)
    image = bpy.data.images.load(str(path), check_existing=False)
    width, height = image.size
    pixels = np.empty(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    path.unlink()
    return pixels.reshape(height, width, 4)[..., 0]


def diagnostics(folder, recipe, profile):
    scene = bpy.data.scenes["Atmosphere B"]
    star, volume, core = (scene.objects[f"{key} · B"] for key in (STAR, VOLUME, CORE))
    tune = core.active_material.node_tree.nodes["Thermal gain"].outputs[0]
    for label, longitude in (("probe", 90), ("front", 0), ("back", 180)):
        camera(scene, f"{label.capitalize()} · B",
               {"longitude": longitude, "latitude": 0, "target": (0, 0, 0), "scale": 2.28})
    width, height = profile["size"]
    x, y = np.meshgrid((np.arange(width) + 0.5 - width/2)*2.28/width,
                       (np.arange(height) + 0.5 - height/2)*2.28/width)
    radius = np.hypot(x, y)
    ring = (radius >= 1.008) & (radius <= 1.018) & (x < -0.5)
    center = radius < 0.18
    tune.default_value = 0
    first = linear_pass(folder, profile, scene, "probe", "B", "star-ring")
    second = linear_pass(folder, {**profile, "seed": profile["seed"] + 1}, scene, "probe", "B", "star-ring-repeat")
    volume.hide_render = True
    off = linear_pass(folder, profile, scene, "probe", "B", "star-no-volume")
    volume.hide_render = False
    day = linear_pass(folder, profile, scene, "front", "B", "star-day")
    night = linear_pass(folder, profile, scene, "back", "B", "star-night")
    star.hide_render = volume.hide_render = True
    tune.default_value = recipe["thermal_gain"]
    thermal = linear_pass(folder, profile, scene, "front", "B", "thermal-front")
    band = thermal[height//2-2:height//2+2].mean(axis=0)
    coordinate = x[height//2, np.argmax(band)]
    return {"ring_pixels": int(ring.sum()), "volume_on": [float(data[ring].mean()) for data in (first, second)],
            "volume_off": float(off[ring].mean()), "stellar_day": float(day[center].mean()),
            "stellar_night": float(night[center].mean()), "thermal_max_longitude": math.degrees(math.asin(coordinate))}


def render(folder, recipe, action):
    settings = json.loads((folder / "render_job.json").read_bytes())
    profile = settings["profiles"][action]
    devices = backend(profile["backend"])
    expected = {"Scientific", "Atmosphere A", "Atmosphere B", "Atmosphere C"}
    if set(bpy.data.scenes.keys()) != expected:
        raise ValueError("the portable Blender scenes are incomplete")
    if any(img.source == "FILE" and img.users and not img.packed_file for img in bpy.data.images):
        raise ValueError("the portable Blender scene has unpacked dependencies")
    scientific = bpy.data.scenes["Scientific"]
    activate(scientific)
    checks = {"version": bpy.app.version_string, "build_hash": bpy.app.build_hash.decode(), "devices": devices,
              "backend": profile["backend"], "scenes": sorted(expected),
              "packed_images": sorted(img.name for img in bpy.data.images if img.packed_file),
              "frame_seconds": {}}
    for name in "ABC":
        scene = bpy.data.scenes[f"Atmosphere {name}"]
        star = scene.objects[f"{STAR} · {name}"]
        ray = star.rotation_euler.to_matrix() @ Vector((0, 0, -1))
        if (ray - Vector((-1, 0, 0))).length > 2e-6 or abs(math.degrees(star.data.angle) - recipe["star_diameter"]) > 1e-5:
            raise ValueError("stellar orientation or angular diameter is inconsistent with the frozen geometry")
        if len([obj for obj in scene.objects if obj.type == "CAMERA"]) != len(recipe["cameras"]):
            raise ValueError("incomplete editable camera rig")
    for name, view, filename in settings["frames"][action]:
        start = time.monotonic()
        if name == "Scientific":
            activate(scientific)
            common.render(scientific, folder / filename)
        else:
            scene_render(folder, profile, bpy.data.scenes[f"Atmosphere {name}"], view, name, filename)
        checks["frame_seconds"][filename] = round(time.monotonic() - start, 2)
    if action == "diagnostics":
        fixtures(folder, recipe)
        checks["physical"] = diagnostics(folder, recipe, profile)
    if action == "reopen":
        checks["final_frame_seconds"] = {
            filename: seconds
            for step in ("4k-probe", "finals")
            for filename, seconds in json.loads((folder / f"{step}-blender.json").read_bytes()).get("frame_seconds", {}).items()
        }
    (folder / f"{action}-blender.json").write_text(json.dumps(checks), encoding="utf-8")


if __name__ == "__main__":
    action, path = sys.argv[sys.argv.index("--") + 1:]
    folder = Path(path)
    recipe = json.loads((folder / "recipe.json").read_bytes())
    if action == "build":
        build(folder, recipe)
    else:
        render(folder, recipe, action)
