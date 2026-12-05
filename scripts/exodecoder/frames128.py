"""Flux-preserving projected-aperture frames for future resolved experiments."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np

import inspect_epic
from .artifacts import digest, encoded


FIELD_TYPES = {
    "signal": np.float64,
    "area": np.uint16,
    "valid_area": np.uint16,
    "unknown_area": np.uint16,
}


def bin_band(counts, mask, coefficient, fill=None, mask_fill=None):
    if counts.shape != (2048, 2048) or mask.shape != counts.shape:
        raise ValueError("the EPIC V4 export requires matching 2048×2048 grids")
    disk = mask == 1
    unknown = mask == mask_fill if mask_fill not in (0, 1, None) else np.zeros_like(disk)
    if not ((mask == 0) | disk | unknown).all():
        raise ValueError("unrecognized EPIC mask flag")
    valid = disk & np.isfinite(counts)
    if fill is not None:
        valid &= counts != fill
    signal = np.where(valid, counts, 0).astype(np.float64) * coefficient
    planes = {"signal": signal, "area": disk, "valid_area": valid, "unknown_area": unknown}
    return {
        key: values.reshape(128, 16, 128, 16).sum(axis=(1, 3), dtype=FIELD_TYPES[key])
        for key, values in planes.items()
    }, float(np.abs(signal).sum(dtype=np.float64))


def check_band(planes, band, scale):
    area = int(planes["area"].sum(dtype=np.int64))
    valid_area = int(planes["valid_area"].sum(dtype=np.int64))
    if area != band["area"] or valid_area != band["valid_area"]:
        raise ValueError("128×128 export changed the aperture or valid area")
    signal = float(planes["signal"].sum(dtype=np.float64))
    if abs(signal - band["signal"]) > 1e-12 * max(1.0, scale):
        raise ValueError("128×128 export changed the integrated signal")
    if band["y"] is not None and abs(signal / area - band["y"]) > 1e-12:
        raise ValueError("128×128 export changed the disk mean")
    return {"area": area, "valid_area": valid_area, "signal": signal,
            "limb_cells": int(np.count_nonzero((planes["area"] > 0) & (planes["area"] < 256)))}


def frame_path(work, granule_id):
    return work / "private" / "frames" / f"{granule_id}.npz"


def export(source, target, record):
    planes, scales, bands = [], [], record["result"]["bands"]
    with h5py.File(source, "r") as granule:
        for band in bands:
            wavelength = band["nm"]
            group = granule[f"Band{wavelength}nm"]
            image, earth = group["Image"], group["Geolocation/Earth"]
            mask = earth["Mask"]
            result, scale = bin_band(
                image[...], mask[...], inspect_epic.CHANNELS[wavelength][1],
                image.attrs.get("_FillValue"), inspect_epic.attributes(mask, "_FillValue").get("_FillValue"),
            )
            planes.append(result)
            scales.append(scale)

    metadata = {
        "format": "epic-l1b-v4-projected-aperture-128-v1", "native_pixels_per_side": 2048,
        "origin": [0, 0], "source": record["source"], "source_sha256": record["source_sha256"],
        "product": record["result"]["product"], "processing_sha256": record["processing_sha256"],
        "bands": [{
            "nm": band["nm"], "utc": band["utc"], "q": band["q"],
            "image": f"/Band{band['nm']}nm/Image",
            "earth": f"/Band{band['nm']}nm/Geolocation/Earth",
            "counts_per_second_to_reflectance": inspect_epic.CHANNELS[band["nm"]][1],
        } for band in bands],
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, suffix=".npz.part", delete=False) as pending:
        temporary = Path(pending.name)
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream, metadata=np.frombuffer(encoded(metadata), dtype=np.uint8),
                **{key: np.stack([plane[key] for plane in planes]) for key in FIELD_TYPES},
            )
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(target)
        with np.load(target, allow_pickle=False) as saved:
            if json.loads(saved["metadata"].tobytes()) != metadata:
                raise ValueError("128×128 export changed the source provenance")
            loaded = {key: saved[key] for key in FIELD_TYPES}
            for name, dtype in FIELD_TYPES.items():
                if loaded[name].shape != (2, 128, 128) or loaded[name].dtype != dtype:
                    raise ValueError(f"128×128 export has an invalid {name} field")
            checks = [
                check_band({key: value[index] for key, value in loaded.items()}, band, scales[index])
                for index, band in enumerate(bands)
            ]
        return {"sha256": digest(target), "bytes": target.stat().st_size, "checks": checks}
    finally:
        temporary.unlink(missing_ok=True)
