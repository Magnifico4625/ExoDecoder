"""Report an EPIC L1B observation from local HDF5 files."""

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import h5py
import numpy as np


CALIBRATION_URL = (
    "https://asdc.larc.nasa.gov/documents/dscovr/DSCOVR_EPIC_Calibration_Factors_V03.pdf"
)
CHANNELS = {680: (680.0, 9.300e-6), 780: (779.5, 1.435e-5)}
PRODUCT_DOI = "10.5067/EPIC/DSCOVR/L1B.004"
ANGLE_DATASETS = (
    "Latitude", "Longitude", "SunAngleAzimuth", "SunAngleZenith",
    "ViewAngleAzimuth", "ViewAngleZenith", "ViewAngleRefraction",
)


def attributes(obj, *keys):
    result = {}
    for key in keys:
        if key not in obj.attrs:
            continue
        value = np.asarray(obj.attrs[key]).item()
        if isinstance(value, bytes):
            value = value.decode("utf-8").strip("\x00 ")
        if isinstance(value, float) and not math.isfinite(value):
            value = str(value)
        result[key] = value
    return result


def dataset_info(dataset):
    return {
        "path": dataset.name,
        "shape": list(dataset.shape),
        "dtype": str(dataset.dtype),
        "units_in_file": attributes(dataset, "units").get("units"),
    }


def data_pixels(dataset, disk):
    if dataset.shape != disk.shape:
        raise ValueError(f"{dataset.name}: shape {dataset.shape} differs from mask {disk.shape}")
    values = dataset[...][disk]
    valid = np.isfinite(values)
    if "_FillValue" in dataset.attrs:
        valid &= values != np.asarray(dataset.attrs["_FillValue"]).item()
    return values[valid]


def calibration_units(band, legacy):
    units = attributes(band, "units").get("units")
    normalized = str(units).lower().replace(" ", "")
    if normalized in {"counts/second", "counts/sec", "counts/s", "count/s", "count/second"}:
        return "band units attribute"
    if legacy and normalized == "radiances":
        return "legacy AVDC radiances label interpreted as corrected counts/s"
    raise ValueError(f"{band.name}: unsupported units {units!r}; expected EPIC counts/s")


def aperture_integrals(values, areas=None):
    """Return weighted signal and aperture area in projected pixel units."""
    if areas is None:
        return float(np.sum(values, dtype=np.float64)), values.size
    return float(np.sum(values * areas, dtype=np.float64)), float(np.sum(areas, dtype=np.float64))


def observe_band(granule, wavelength, legacy, geometry_moments=None):
    channel = granule[f"/Band{wavelength}nm"]
    band = channel if legacy else channel["Image"]
    geolocation = (granule if legacy else channel)["Geolocation"]
    earth = geolocation["Earth"]
    mask = earth["Mask"]
    mask_values = mask[...]
    mask_fill = attributes(mask, "_FillValue").get("_FillValue")
    unknown = mask_values == mask_fill if mask_fill not in (0, 1, None) else False
    if mask_values.ndim != 2 or not (np.isin(mask_values, [0, 1]) | unknown).all():
        raise ValueError(f"{mask.name}: expected a two-dimensional binary disk mask")
    disk = mask_values == 1
    disk_count = int(np.count_nonzero(disk))
    unknown_count = int(np.count_nonzero(unknown))
    if not disk_count:
        raise ValueError(f"{mask.name}: no Earth disk pixels")
    frame_edge = bool(
        disk[0, :].any() or disk[-1, :].any() or disk[:, 0].any() or disk[:, -1].any()
    )

    unit_source = calibration_units(band, legacy)
    info = attributes(
        band, "time", "time_start_milliseconds", "exposure_actual",
        "_FillValue", "percent_bad_pixels",
    )
    if not info.get("time"):
        raise ValueError(f"{band.name}: missing acquisition time attribute")
    pixels = data_pixels(band, disk)
    count_sum, valid_count = aperture_integrals(pixels)
    center, coefficient = CHANNELS[wavelength]
    signal = count_sum * coefficient
    result = {
        "nominal_wavelength_nm": wavelength,
        "center_wavelength_nm": center,
        "dataset": dataset_info(band),
        "attributes": info,
        "acquisition_time_utc": info["time"],
        "disk_mask": {
            **dataset_info(mask),
            "fill_value": mask_fill,
            "disk_pixels": disk_count,
            "unknown_mask_pixels": unknown_count,
            "touches_frame_edge": frame_edge,
        },
        "geometry": {
            "earth_group": earth.name,
            "field_of_view": attributes(
                geolocation, "field_of_view_earth", "field_of_view_darkspace",
                "field_of_view_lunar",
            ),
            "earth_attributes": attributes(
                earth, "centroid_center_latitude", "centroid_center_longitude",
                "centroid_equatorial_pixel_size", "centroid_polar_pixel_size",
                "centroid_x_pixel_offset", "centroid_y_pixel_offset", "earth_north_direction",
                "solar_earth_dscovr_angle",
            ),
            "datasets": [
                {**dataset_info(earth[name]), "documented_units": "degrees"}
                for name in ANGLE_DATASETS if name in earth
            ],
        },
        "calibration": {
            "input_units": "counts/s",
            "input_units_source": unit_source,
            "counts_per_second_to_reflectance": coefficient,
            "source": CALIBRATION_URL,
            "reflectance_units": "1",
        },
        "valid_pixels": valid_count,
        "missing_disk_pixels": disk_count - valid_count,
        "disk_coverage": valid_count / disk_count,
        "sum_counts_per_second": count_sum,
        "sum_reflectance_times_pixel_area": signal,
        "valid_mean_denominator_pixels": valid_count,
        "full_mean_denominator_pixels": disk_count,
        "mean_reflectance_valid_disk": signal / valid_count if valid_count else None,
        "mean_reflectance_full_disk": (
            signal / disk_count
            if valid_count == disk_count and not frame_edge and not unknown_count else None
        ),
    }
    if geometry_moments is not None:
        result["moments"] = geometry_moments(earth, disk)
    return result


def inspect_granule(path, allow_legacy):
    granule_id = re.fullmatch(r"epic_1b_\d{14}_(04|00)\.h5", path.name)
    if granule_id is None:
        raise ValueError("expected a NASA EPIC L1B filename epic_1b_YYYYMMDDhhmmss_04.h5")
    legacy = granule_id[1] == "00"
    if legacy and not allow_legacy:
        raise ValueError("AVDC test product V00 requires --allow-legacy-avdc")

    with path.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()

    with h5py.File(path, "r") as granule:
        product = attributes(
            granule, "begin_time", "end_time", "image_set_date", "granule_version",
            "revision_number", "product_level", "title", "calibration_file",
            "geolocation_algorithm",
        )
        if not legacy and (
            product.get("granule_version") != "04" or product.get("product_level") != "1B"
        ):
            raise ValueError("the HDF5 metadata must identify EPIC L1B V4")
        inventory = []

        def append_dataset(name, link):
            if not isinstance(link, h5py.HardLink):
                return
            obj = granule[name]
            if not isinstance(obj, h5py.Dataset):
                return
            info = dataset_info(obj)
            if re.fullmatch(r"Band\d+nm(?:/Image)?", name):
                info["acquisition_time_utc"] = attributes(obj, "time").get("time")
            inventory.append(info)

        granule.visititems_links(append_dataset)
        return {
            "mode": "development",
            "granule_id": path.name,
            "sha256": sha256,
            "product": "NASA AVDC EPIC L1B test data V00" if legacy else "NASA EPIC L1B V4",
            "product_doi": None if legacy else PRODUCT_DOI,
            "product_attributes": product,
            "normalization": {
                "mask_rule": "Mask == 1. Validity also requires finite values other than _FillValue.",
                "pixel_area_units": "projected image pixel area (constant-area approximation)",
            },
            "datasets": inventory,
            "channels": [
                observe_band(granule, wavelength, legacy)
                for wavelength in CHANNELS
            ],
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("granule", type=Path, nargs="+", help="local NASA HDF5 file(s)")
    parser.add_argument("--allow-legacy-avdc", action="store_true", help="also accept AVDC V00")
    args = parser.parse_args(argv)
    reports = []
    for path in args.granule:
        try:
            reports.append(inspect_granule(path, args.allow_legacy_avdc))
        except (KeyError, OSError, TypeError, ValueError) as error:
            print(f"{path}: {error}", file=sys.stderr)
            return 1
    print(json.dumps({"granules": reports}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
