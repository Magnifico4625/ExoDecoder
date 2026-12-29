"""Build the comparison with Blender's bundled Python in a background process."""

import json
import math
import sys
from pathlib import Path

import bpy


def globe_mesh():
    rows, cols = 100, 192
    uv_rows = [(1 + math.sin(math.pi * (i / rows - 0.5))) / 2 for i in range(rows + 1)]
    vertices = [(0, 0, -1), (0, 0, 1)]
    for row in range(1, rows):
        z = 2 * uv_rows[row] - 1
        radius = math.sqrt(1 - z*z)
        for col in range(cols):
            longitude = math.tau * (col / cols - 0.5)
            vertices.append((radius * math.cos(longitude), radius * math.sin(longitude), z))

    def vertex(row, col):
        if row == 0:
            return 0
        if row == rows:
            return 1
        return 2 + (row - 1) * cols + col % cols

    faces, coordinates = [], []
    for row in range(rows):
        for col in range(cols):
            a, b = (row, col), (row, col + 1)
            c, d = (row + 1, col + 1), (row + 1, col)
            corners = (a, c, d) if row == 0 else (a, b, d) if row == rows - 1 else (a, b, c, d)
            faces.append(tuple(vertex(*corner) for corner in corners))
            for r, k in corners:
                # Poles have no unique longitude. Each triangle uses its own sector's midpoint.
                u = (col + 0.5 if r in (0, rows) else k) / cols
                coordinates.extend((u, uv_rows[r]))
    return mesh("Equal-area UV sphere", vertices, faces, coordinates)


def mesh(name, vertices, faces, coordinates):
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices, [], faces)
    data.uv_layers.new(name="Scene UV").data.foreach_set("uv", coordinates)
    data.update()
    return data


def unlit_texture(name, path, interpolation="Closest", pack=False):
    image = bpy.data.images.load(str(path), check_existing=False)
    image.name = name
    image.colorspace_settings.name = "sRGB"
    if pack:
        image.pack()
        image.filepath = f"//{path.name}"
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    uv = nodes.new("ShaderNodeTexCoord")
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = image
    texture.extension = "EXTEND"
    texture.interpolation = interpolation
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Strength"].default_value = 1
    output = nodes.new("ShaderNodeOutputMaterial")
    links.new(uv.outputs["UV"], texture.inputs["Vector"])
    links.new(texture.outputs["Color"], emission.inputs["Color"])
    links.new(emission.outputs["Emission"], output.inputs["Surface"])
    return material


def add_object(name, data, material, location, scale=1):
    item = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(item)
    item.location = location
    item.scale = (scale,) * 3
    if not data.materials:
        data.materials.append(material)
    item.material_slots[0].link = "OBJECT"
    item.material_slots[0].material = material
    return item


def configure(spec):
    scene = bpy.context.scene
    for item in list(scene.objects):
        bpy.data.objects.remove(item, do_unlink=True)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = spec["samples"]
    scene.cycles.seed = spec["seed"]
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.render.threads_mode = "FIXED"
    scene.render.threads = spec["threads"]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.dither_intensity = 0
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    scene.world.use_nodes = True
    background = next(n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND")
    background.inputs["Strength"].default_value = 0
    data = bpy.data.cameras.new("Orthographic")
    data.type = "ORTHO"
    camera = bpy.data.objects.new("Scientific camera", data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    return scene


def position_camera(scene, spec, side):
    scene.render.resolution_x, scene.render.resolution_y = spec["size"]
    scene.camera.data.ortho_scale = spec["width"]
    scene.camera.location = (10 * side, 0, 0)
    scene.camera.rotation_euler = (math.pi / 2, 0, side * math.pi / 2)


def render(scene, path):
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def build(job):
    folder = Path(job)
    spec = json.loads((folder / "job.json").read_bytes())
    scene = configure(spec)
    science = spec["science"]
    position_camera(scene, science, 1)
    globe = globe_mesh()
    for color_map, (y, z) in zip(spec["maps"], science["centers"], strict=True):
        material = unlit_texture(color_map, folder / f"{color_map}.png", pack=True)
        add_object(color_map, globe, material, (0, y, z), science["radius"])
    w, h = science["size"]
    dy, dz = science["width"] / 2, science["width"] * h / w / 2
    backdrop = mesh("Chart and labels", [(-2, -dy, -dz), (-2, dy, -dz), (-2, dy, dz), (-2, -dy, dz)],
                    [(0, 1, 2, 3)], [0, 0, 1, 0, 1, 1, 0, 1])
    panel = unlit_texture("Scientific chart and labels", folder / "chart.png", pack=True)
    add_object("Chart and labels", backdrop, panel, (0, 0, 0))
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.region_3d.view_perspective = "CAMERA"
    render(scene, folder / "scientific_view.png")
    scene.render.filepath = "//scientific_view.png"
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "planet.blend"))
    (folder / "blender.json").write_text(json.dumps({
        "version": bpy.app.version_string, "build_hash": bpy.app.build_hash.decode(),
        "engine": scene.render.engine, "view_transform": scene.view_settings.view_transform,
        "packed_images": sorted(img.name for img in bpy.data.images if img.packed_file),
    }), encoding="utf-8")

    for item in tuple(scene.objects):
        if item != scene.camera:
            bpy.data.objects.remove(item, do_unlink=True)
    control = spec["control"]
    variants = []
    for name in spec["control_variants"]:
        material = unlit_texture(name, folder / f"{name}.png")
        object_ = add_object(name, globe, material, (0, 0, 0), control["radius"])
        variants.append(object_)
    for side in (1, -1):
        position_camera(scene, control, side)
        for item, (y, z) in zip(variants, control["centers"], strict=True):
            item.location = (0, side * y, z)
        render(scene, folder / f"control-{side}.png")


def reopen(output):
    scene = bpy.context.scene
    images = [image for image in bpy.data.images if image.packed_file]
    if sorted(image.name for image in images) != ["Scientific chart and labels", "north-brighter", "south-brighter"]:
        raise ValueError("the standalone scene is missing one of its packed images")
    render(scene, Path(output))


if __name__ == "__main__":
    action, path = sys.argv[sys.argv.index("--") + 1:]
    (build if action == "build" else reopen)(path)
