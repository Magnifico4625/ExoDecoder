"""Build and verify two portable Blender views of a thermal control."""

import json
import math
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).parent))
import blender_preview_worker as common


def select(scene):
    bpy.context.window.scene = scene


def setup(name, spec, layout, longitude=0):
    scene = bpy.context.scene
    scene.name = name
    if scene.world is None:
        scene.world = bpy.data.worlds.new(f"{name} world")
    scene = common.configure(spec)
    common.position_camera(scene, layout, 1)
    theta = math.radians(longitude)
    scene.camera.rotation_euler.z += theta
    scene.camera.location = (10 * math.cos(theta), 10 * math.sin(theta), 0)
    return scene


def rotate(point, theta):
    x, y, z = point
    return x * math.cos(theta) - y * math.sin(theta), x * math.sin(theta) + y * math.cos(theta), z


def plate(folder, layout, filename, theta=0):
    width = layout["width"] / 2
    w, h = layout["size"]
    height = width * h / w
    corners = [rotate((-5, y, z), theta) for y, z in
               ((-width, -height), (width, -height), (width, height), (-width, height))]
    mesh = common.mesh(filename, corners, [(0, 1, 2, 3)], [0, 0, 1, 0, 1, 1, 0, 1])
    panel = common.unlit_texture(filename, folder / f"{filename}.png", pack=True)
    common.add_object(filename, mesh, panel, (0, 0, 0))


def atmosphere(folder):
    material = common.unlit_texture("Atmosphere palette", folder / "atmosphere-map.png", "Linear", pack=True)
    nodes, links = material.node_tree.nodes, material.node_tree.links

    def connect(value, socket):
        if isinstance(value, bpy.types.NodeSocket):
            links.new(value, socket)
        else:
            socket.default_value = value

    def scalar(operation, x, y):
        node = nodes.new("ShaderNodeMath")
        node.operation = operation
        connect(x, node.inputs[0])
        connect(y, node.inputs[1])
        return node.outputs[0]

    def scale(color, factor):
        node = nodes.new("ShaderNodeVectorMath")
        node.operation = "SCALE"
        connect(color, node.inputs[0])
        connect(factor, node.inputs["Scale"])
        return node.outputs[0]

    def dot(first, second):
        node = nodes.new("ShaderNodeVectorMath")
        node.operation = "DOT_PRODUCT"
        connect(first, node.inputs[0])
        connect(second, node.inputs[1])
        return node.outputs["Value"]

    texture = next(node for node in nodes if node.type == "TEX_IMAGE")
    uv = next(node for node in nodes if node.type == "TEX_COORD")
    emission = next(node for node in nodes if node.type == "EMISSION")
    cloud_coords = nodes.new("ShaderNodeVectorMath")
    cloud_coords.operation = "MULTIPLY"
    links.new(uv.outputs["Generated"], cloud_coords.inputs[0])
    cloud_coords.inputs[1].default_value = (1.3, 1.3, 7.5)
    noise = nodes.new("ShaderNodeTexNoise")
    noise.noise_dimensions = "4D"
    noise.inputs["W"].default_value = 12.625
    noise.inputs["Scale"].default_value = 6.4
    noise.inputs["Detail"].default_value = 5
    noise.inputs["Roughness"].default_value = 0.71
    noise.inputs["Distortion"].default_value = 0.56
    links.new(cloud_coords.outputs[0], noise.inputs["Vector"])
    wave = nodes.new("ShaderNodeTexWave")
    wave.bands_direction = "Z"
    wave.inputs["Scale"].default_value = 4.3
    wave.inputs["Distortion"].default_value = 9.0
    wave.inputs["Detail"].default_value = 5.2
    links.new(uv.outputs["Generated"], wave.inputs["Vector"])
    geometry = nodes.new("ShaderNodeNewGeometry")
    day = scalar("MAXIMUM", 0.0, dot(geometry.outputs["Normal"], (1, 0, 0)))
    front = scalar("ABSOLUTE", dot(geometry.outputs["Normal"], geometry.outputs["Incoming"]), 0.0)
    rim = scalar("POWER", scalar("SUBTRACT", 1.0, front), 4.0)
    clouds = scalar("ADD", scalar("MULTIPLY", noise.outputs["Fac"], 0.95),
                    scalar("MULTIPLY", wave.outputs["Fac"], 0.48))
    sculpt = scalar("ADD", scalar("MULTIPLY", clouds, 0.78), 0.47)
    shade = scalar("MULTIPLY", sculpt, scalar("ADD", 0.46, scalar("MULTIPLY", 1.0, day)))
    body = scale(texture.outputs["Color"], shade)
    # Warm condensed structures towards the illuminated face and a cooler limb.
    scatter = scale((0.42, 0.13, 0.043), scalar("MULTIPLY", scalar("POWER", noise.outputs["Fac"], 2.4), day))
    halo = scale((0.20, 0.43, 0.68), scalar("MULTIPLY", rim, scalar("ADD", 0.11, day)))
    add = nodes.new("ShaderNodeVectorMath")
    add.operation = "ADD"
    connect(body, add.inputs[0])
    connect(scatter, add.inputs[1])
    final = nodes.new("ShaderNodeVectorMath")
    final.operation = "ADD"
    connect(add.outputs[0], final.inputs[0])
    connect(halo, final.inputs[1])
    links.new(final.outputs[0], emission.inputs["Color"])
    return material


def build(folder):
    spec = json.loads((folder / "job.json").read_bytes())
    science = setup("Scientific", spec, spec["science"])
    globe = common.globe_mesh()
    y, z = spec["science"]["center"]
    material = common.unlit_texture("Thermal radiance", folder / "thermal-map.png", pack=True)
    common.add_object("Longitudinal thermal radiance", globe, material, (0, y, z), spec["science"]["radius"])
    plate(folder, spec["science"], "Scientific plate")
    common.render(science, folder / "scientific_view.png")
    science.render.filepath = "//scientific_view.png"

    select(bpy.data.scenes.new("Atmosphere"))
    layout = spec["art"]
    theta = math.radians(layout["longitude"])
    art = setup("Atmosphere", spec, layout, layout["longitude"])
    y, z = layout["center"]
    common.add_object("Illustrative atmosphere", globe, atmosphere(folder), rotate((0, y, z), theta), layout["radius"])
    plate(folder, layout, "Atmosphere plate", theta)
    common.render(art, folder / "atmosphere_view.png")
    art.render.filepath = "//atmosphere_view.png"
    select(science)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.region_3d.view_perspective = "CAMERA"
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "planet.blend"))
    (folder / "blender.json").write_text(json.dumps({
        "version": bpy.app.version_string, "build_hash": bpy.app.build_hash.decode(),
        "packed_images": sorted(image.name for image in bpy.data.images if image.packed_file),
        "scenes": sorted(scene.name for scene in bpy.data.scenes),
    }), encoding="utf-8")

    select(bpy.data.scenes.new("Orientation"))
    control = setup("Orientation", spec, spec["control"])
    material = common.unlit_texture("Control markers", folder / "control-map.png")
    common.add_object("Orientation check", globe, material, (0, 0, 0), spec["control"]["radius"])
    for side in (-1, 1):
        common.position_camera(control, spec["control"], side)
        common.render(control, folder / f"control-{side}.png")


def reopen(folder):
    expected = ["Atmosphere palette", "Atmosphere plate", "Scientific plate", "Thermal radiance"]
    if sorted(image.name for image in bpy.data.images if image.packed_file) != expected:
        raise ValueError("the portable thermal scene has incomplete packed assets")
    for name, filename in (("Atmosphere", "atmosphere_view.png"), ("Scientific", "scientific_view.png")):
        scene = bpy.data.scenes[name]
        select(scene)
        common.render(scene, folder / filename)


if __name__ == "__main__":
    action, path = sys.argv[sys.argv.index("--") + 1:]
    (build if action == "build" else reopen)(Path(path))
