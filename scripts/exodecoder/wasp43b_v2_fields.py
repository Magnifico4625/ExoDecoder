"""Body-fixed, illustrative cloud and gas fields for the WASP-43 b V2 scene."""

import numpy as np

from . import wasp43b_clouds as texture


FIELD_SIZE = texture.FIELD_SIZE
FIELD_SEED = 43026
MAX_TAU = texture.MAX_CLOUD_TAU
VORTICES = ((65, 24, 21, .91), (111, -24, 26, -.78), (-111, 34, 24, .69),
            (-71, -13, 19, .84), (163, 13, 21, -.67))


def warp(points, lattice):
    x, y, z = points
    meander = texture.noise(lattice, points, (2, 2, 3), (16, 23, 12))
    angle = (1 - z*z)**2 * (.66*np.sin(9*z + .6*meander) + .18*np.sin(16*z))
    warped = np.array([x*np.cos(angle) - y*np.sin(angle), x*np.sin(angle) + y*np.cos(angle), z])
    for longitude, latitude, radius, rotation in VORTICES:
        axis = texture.direction(*np.deg2rad((longitude, latitude)))[:, None, None]
        dot = np.sum(axis*warped, axis=0)
        weight = np.clip((dot - np.cos(np.deg2rad(radius))) / (1 - np.cos(np.deg2rad(radius))), 0, 1)
        angle = rotation * weight**2
        tangent = np.cross(axis, warped, axisa=0, axisb=0, axisc=0)
        warped = warped*np.cos(angle) + tangent*np.sin(angle) + axis*dot*(1 - np.cos(angle))
    return warped


def fields(points, lattice):
    shaped = warp(points, lattice)
    night = np.clip((.21 - points[0])/.87, 0, 1)
    night = night**2*(3 - 2*night)
    result = {}
    for suffix, coordinates in (("", shaped), ("-rest", points)):
        base = texture.noise(lattice, coordinates, (4, 4, 7), (15, 20, 32))
        plumes = texture.noise(lattice, coordinates, (9, 9, 26), (35, 29, 11))
        wisps = texture.noise(lattice, coordinates, (21, 21, 63), (33, 38, 21))
        scallop = .14*np.tanh(2.8*(base + .5*plumes))
        result["deep" + suffix] = np.clip(.51 + scallop + .39*plumes + .16*wisps, 0, 1)
        islands = np.clip(.54 + .83*base + .77*plumes + .19*wisps, 0, 1)
        result["B1" + suffix] = .045 + .17*islands + night*(.33 + 2.10*islands**1.55)
        result["B2" + suffix] = .055 + .11*islands + night*(1.12 + .45*islands)
    return result


def build(folder):
    width, height = FIELD_SIZE
    lon = np.pi*(2*(np.arange(width) + .5)/width - 1)
    lat = np.linspace(-np.pi/2, np.pi/2, height)
    points = texture.direction(*np.meshgrid(lon, lat))
    lattice = np.random.default_rng(FIELD_SEED).uniform(-1, 1, (80, 80, 80)).astype(np.float32)
    surfaces = fields(points, lattice)
    metrics = {}
    for label, values in surfaces.items():
        texture.write_field(folder / f"field-{label}.png", values / (1 if label.startswith("deep") else MAX_TAU))
        if label in ("B1", "B2"):
            # Use a fixed equal-area grid for the statistical check.
            rows = np.rint((np.arcsin(2*(np.arange(96)+.5)/96 - 1)/np.pi + .5)*(height-1)).astype(int)
            sample = values[rows, ::8]
            dot = points[0, rows, ::8]
            dark = sample[dot < -.5]
            median = np.median(dark)
            metrics[label] = {"day_median": float(np.median(sample[dot > .5])), "night_median": float(median),
                              "night_relative_iqr": float(np.subtract(*np.percentile(dark, [75, 25]))/median)}
    longitude, latitude = np.meshgrid(np.array([-186., -179., 5., 61., 174.]), [-90., -40., 15., 60., 90.])
    original = texture.direction(*np.deg2rad((longitude, latitude)))
    periodic = texture.direction(*np.deg2rad((longitude + 360, latitude)))
    error = max(float(np.max(abs(value - repeat))) for value, repeat in
                zip(fields(original, lattice).values(), fields(periodic, lattice).values(), strict=True))
    pole_shift = float(np.max(abs(warp(original, lattice)[:, [0, -1]] - original[:, [0, -1]])))
    if error > 1e-12 or pole_shift > 1e-12:
        raise ValueError("the illustration is not periodic or the pole moved")
    if not (all(item["night_median"] > item["day_median"] for item in metrics.values())
            and metrics["B1"]["night_relative_iqr"] > metrics["B2"]["night_relative_iqr"]):
        raise ValueError("the two cloud presets do not preserve their intended contrast")
    return {"tau": metrics, "periodic_error": error, "pole_shift": pole_shift, "static_field_seed": FIELD_SEED}
