"""Use the EPIC aperture to build four additive forward operators."""

from datetime import datetime, timedelta, timezone

import h5py
import numpy as np

import inspect_epic
from . import physics
from .artifacts import encoded, hexdigest


BANDS = (680, 780)
FIELDS = ("Mask", "Latitude", "Longitude", "SunAngleZenith")
SECTORS = ("NW", "NE", "SW", "SE")
SHAPE = (2048, 2048)
TOL = 1e-10


def array_stamp(array):
    return hexdigest(encoded({"dtype": array.dtype.str, "shape": list(array.shape)}) + array.tobytes())


def block_sums(values):
    return values.reshape(128, 16, 128, 16).sum(axis=(1, 3))


def sector_grid(area):
    east, south = np.indices(area.shape)
    total = int(area.sum())
    if total <= 0:
        raise ValueError("the geometry aperture is empty")
    center = (float(np.sum(east * area) / total), float(np.sum(south * area) / total))
    codes = (east >= center[0]).astype(np.int8) + 2 * (south >= center[1]).astype(np.int8)
    return center, codes


def orientation(latitude, longitude, aperture, center):
    x, y = (round(16 * (value + 0.5) - 0.5) for value in center)
    points = ((x - 300, y), (x + 300, y), (x, y - 300), (x, y + 300))
    if not all(0 <= i < SHAPE[0] and 0 <= j < SHAPE[1] and aperture[i, j] for i, j in points):
        raise ValueError("the EPIC aperture does not cover the orientation check")
    values = [[float(latitude[p]), float(longitude[p])] for p in points]
    eastward = (values[1][1] - values[0][1] + 180) % 360 - 180
    southward = values[2][0] - values[3][0]
    if not (eastward > 0 and southward > 0):
        raise ValueError("unexpected EPIC orientation; east and south must follow the first and second axes")
    return {"pixels": [list(point) for point in points], "latitude_longitude_deg": values,
            "eastward_longitude_deg": eastward, "southward_latitude_drop_deg": southward}


def moments(longitude, solar_zenith, codes, area):
    lon, zenith = np.deg2rad(longitude), np.deg2rad(solar_zenith)
    light = np.maximum(0, np.cos(zenith))
    fields = (light, light * np.cos(lon), light * np.sin(lon))
    return np.column_stack([np.bincount(codes, weights=field, minlength=len(SECTORS)) for field in fields]) / area


def extract_band(group, nm, verify_disk):
    earth = group["Geolocation/Earth"]
    fields = {name: earth[name] for name in FIELDS}
    for name in FIELDS:
        if fields[name].shape != SHAPE:
            raise ValueError(f"{name} must be on the 2048×2048 L1B grid")
        if name != "Mask" and inspect_epic.attributes(fields[name], "units")["units"] != "degrees":
            raise ValueError(f"{name} must use degrees")
    arrays = {name: field[...] for name, field in fields.items()}
    mask = arrays["Mask"]
    fill = inspect_epic.attributes(fields["Mask"], "_FillValue").get("_FillValue")
    aperture = mask == 1
    if not np.all((mask == 0) | aperture | (mask == fill)):
        raise ValueError("unrecognized EPIC mask flag")
    latitude = arrays["Latitude"]
    longitude = arrays["Longitude"]
    zenith = arrays["SunAngleZenith"]
    for values, lo, hi in ((latitude, -90, 90), (longitude, -180, 180), (zenith, 0, 180)):
        if not ((lo <= values[aperture]) & (values[aperture] <= hi)).all():
            raise ValueError("invalid native EPIC geometry in the aperture")
    area = block_sums(aperture).astype(np.uint16)
    center, grid = sector_grid(area)
    direction = orientation(latitude, longitude, aperture, center)
    ix, iy = np.nonzero(aperture)
    selected = grid[ix // 16, iy // 16]
    total = int(area.sum())
    q = moments(longitude[aperture].astype(float), zenith[aperture].astype(float), selected, total)
    delta = None
    if verify_disk:
        reference = physics.epic_moments(earth, aperture)
        if reference is None or not np.allclose(q.sum(axis=0), reference, atol=TOL, rtol=0):
            raise ValueError("sector moments do not reproduce the local 0A calculation")
        delta = (q.sum(axis=0) - reference).tolist()
    clock = inspect_epic.attributes(group["Image"], "time", "time_start_milliseconds")
    utc = datetime.fromisoformat(clock["time"]).replace(tzinfo=timezone.utc)
    utc += timedelta(milliseconds=clock.get("time_start_milliseconds", 0))
    return {"nm": nm, "utc": utc.isoformat(), "center": list(center), "area": total,
            "sector_areas": np.bincount(selected, minlength=len(SECTORS)).tolist(),
            "area_grid_sha256": array_stamp(area), "orientation": direction,
            "array_sha256": {name: array_stamp(array) for name, array in arrays.items()},
            "q": q.tolist(), "disk_delta": delta}


def geometry_chunks(granule):
    seen = set()
    chunks = []
    for nm in BANDS:
        for name in FIELDS:
            field = granule[f"Band{nm}nm/Geolocation/Earth/{name}"]
            address = h5py.h5o.get_info(field.id).addr
            if address in seen or field.chunks is None:
                continue
            seen.add(address)
            for index in range(field.id.get_num_chunks()):
                chunk = field.id.get_chunk_info(index)
                if chunk.size and chunk.byte_offset is not None:
                    chunks.append((chunk.byte_offset, chunk.size))
    return chunks


def extract(source, verify_disk=False, prefetch=None):
    with h5py.File(source, "r") as granule:
        product = inspect_epic.attributes(
            granule, "granule_version", "product_level", "calibration_file", "geolocation_algorithm",
        )
        if (product.get("granule_version"), product.get("product_level"), product.get("geolocation_algorithm")) != (
            "04", "1B", "r07",
        ):
            raise ValueError("the geometry input must be EPIC L1B V4 with r07 geolocation")
        if prefetch is not None:
            prefetch(geometry_chunks(granule))
        bands = [extract_band(granule[f"Band{nm}nm"], nm, verify_disk) for nm in BANDS]
    return {"product": product, "bands": bands}
