"""Seeded cloud columns evaluated in body-fixed Cartesian coordinates."""

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates


FIELD_SIZE = (1536, 768)
MAX_CLOUD_TAU = 3.2
SEEDS = {"deep": 4300, "A": 4301, "B": 4302, "C": 4303}
VORTICES = {
    "A": [(39, 13, 6, 1.7), (-76, -23, 8, -1.6)],
    "B": [(56, -18, 11, -2.75), (112, 22, 14, 2.4), (-57, 14, 8, 2.0), (-136, -22, 13, -2.8)],
    "C": [(45, -19, 20, -3.4), (104, 17, 26, 3.2), (-55, -29, 13, -3.1), (-148, 29, 23, 2.6)],
}


def direction(longitude, latitude):
    return np.array([np.cos(latitude) * np.cos(longitude),
                     np.cos(latitude) * np.sin(longitude), np.sin(latitude)])


def noise(lattice, points, scales, offset):
    coordinates = points * np.asarray(scales)[:, None, None] + np.asarray(offset)[:, None, None]
    return map_coordinates(lattice, coordinates, order=3, mode="grid-wrap", prefilter=False)


def flow(points, lattice, vortices):
    x, y, z = points
    phase = (1 - z*z) * (0.30 * np.sin(12*z) + 0.095 * np.sin(29*z))
    sheared = np.array([x*np.cos(phase) - y*np.sin(phase), x*np.sin(phase) + y*np.cos(phase), z])
    for longitude, latitude, radius, rotation in vortices:
        axis = direction(*np.deg2rad([longitude, latitude]))
        dot = np.einsum("i,ijk->jk", axis, sheared)
        angle = rotation * np.exp((dot - 1) / (1 - np.cos(np.deg2rad(radius))))
        normal = axis[:, None, None]
        tangent = np.cross(normal, sheared, axisa=0, axisb=0, axisc=0)
        sheared = sheared*np.cos(angle) + tangent*np.sin(angle) + normal*dot*(1 - np.cos(angle))
    warp = noise(lattice, sheared, (3, 3, 6), (19, 4, 7))
    sheared[2] += 0.055 * (1 - z*z) * warp
    return sheared


def field(points, name):
    lattice = np.random.default_rng(SEEDS[name]).uniform(-1, 1, (80, 80, 80)).astype(np.float32)
    sheared = flow(points, lattice, VORTICES.get(name, VORTICES["B"]))
    z = sheared[2]
    coarse = noise(lattice, sheared, (5, 5, 15), (5, 29, 17))
    medium = noise(lattice, sheared, (12, 12, 39), (16, 8, 29))
    fine = noise(lattice, sheared, (27, 27, 73), (14, 17, 13))
    stream = np.sin(17*z + 1.7*coarse)
    filament = np.sin(43*z + 2.6*medium + coarse)
    texture = np.clip(0.43 + 0.18*stream + 0.10*filament + 0.46*coarse + 0.29*medium + 0.19*fine, 0, 1)
    if name == "deep":
        return texture
    if name == "A":
        return 0.06 + 0.48 * texture**1.65
    if name == "B":
        night = np.clip((0.18 - points[0]) / 0.62, 0, 1)
        night = night*night*(3 - 2*night)
        return 0.05 + (0.95 + 2.05*night) * texture**1.50
    return np.clip(0.03 + 3.45 * np.maximum(0, 1.35*texture - 0.24)**1.37, 0, MAX_CLOUD_TAU)


def write_field(path, values):
    pixels = np.rint(np.clip(values, 0, 1) * 65535).astype(np.uint16)
    Image.fromarray(pixels[::-1]).save(path)


def build(folder):
    width, height = FIELD_SIZE
    # Duplicate meridians at the poles numerically, with columns centered across the periodic seam.
    longitude = np.pi * (2*(np.arange(width) + 0.5)/width - 1)
    latitude = np.linspace(-np.pi/2, np.pi/2, height)
    lon, lat = np.meshgrid(longitude, latitude)
    points = direction(lon, lat)
    for name in SEEDS:
        values = field(points, name)
        write_field(folder / f"field-{name}.png", values / (1 if name == "deep" else MAX_CLOUD_TAU))
