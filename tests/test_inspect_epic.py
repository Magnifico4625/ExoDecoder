import hashlib
import json

import h5py
import numpy as np
import pytest

from scripts.inspect_epic import main


@pytest.fixture
def granule_path(tmp_path):
    path = tmp_path / "epic_1b_20150613110250_04.h5"
    with h5py.File(path, "w") as granule:
        granule.attrs["granule_version"] = "04"
        granule.attrs["product_level"] = "1B"
        disk = np.zeros((4, 5), dtype=np.uint8)
        disk[1:3, 1:4] = 1
        for wavelength, time in [(680, "11:01:56"), (780, "11:02:50")]:
            group = granule.create_group(f"Band{wavelength}nm")
            values = np.full(disk.shape, 1e6)
            values[disk == 1] = [4000, 0, 8000, 12000, 16000, 20000]
            band = group.create_dataset("Image", data=values)
            band.attrs["units"] = "counts/second"
            band.attrs["time"] = f"2015-06-13 {time}"
            band.attrs["_FillValue"] = -9999
            earth = group.create_group("Geolocation/Earth")
            if wavelength == 680:
                earth["Mask"] = disk
                earth["Mask"].attrs["_FillValue"] = 2
                earth["Latitude"] = np.zeros_like(disk, dtype=np.float32)
            else:
                earth["Mask"] = granule["Band680nm/Geolocation/Earth/Mask"]
                earth["Latitude"] = granule["Band680nm/Geolocation/Earth/Latitude"]
    return path


def test_disjoint_disk_and_validity_masks(granule_path, capsys):
    with h5py.File(granule_path, "r+") as granule:
        granule["Band780nm/Image"][1, 3] = -9999
        granule["Band780nm/Image"][2, 1] = np.inf
    assert main([str(granule_path)]) == 0
    output = capsys.readouterr().out
    assert main([str(granule_path)]) == 0
    assert capsys.readouterr().out == output

    report, = json.loads(output)["granules"]
    assert report["granule_id"] == granule_path.name
    assert report["sha256"] == hashlib.sha256(granule_path.read_bytes()).hexdigest()
    red, infrared = report["channels"]
    assert red["dataset"]["path"] == "/Band680nm/Image"
    assert red["dataset"]["shape"] == [4, 5]
    assert red["disk_mask"]["disk_pixels"] == 6
    infrared_mask_path = "/Band780nm/Geolocation/Earth/Mask"
    assert infrared["disk_mask"]["path"] == infrared_mask_path
    assert infrared_mask_path in {dataset["path"] for dataset in report["datasets"]}
    assert red["acquisition_time_utc"] == "2015-06-13 11:01:56"
    assert infrared["acquisition_time_utc"] == "2015-06-13 11:02:50"
    assert red["disk_coverage"] == 1
    assert red["mean_reflectance_full_disk"] == pytest.approx(0.093)
    assert infrared["disk_coverage"] == pytest.approx(4 / 6)
    assert infrared["sum_counts_per_second"] == 40000
    assert infrared["mean_reflectance_valid_disk"] == pytest.approx(0.1435)
    assert infrared["mean_reflectance_full_disk"] is None


def test_edge_touch_suppresses_full_disk_mean(granule_path, capsys):
    with h5py.File(granule_path, "r+") as granule:
        granule["/Band680nm/Geolocation/Earth/Mask"][0, 2] = 1
    assert main([str(granule_path)]) == 0
    report, = json.loads(capsys.readouterr().out)["granules"]
    for channel in report["channels"]:
        assert channel["disk_mask"]["touches_frame_edge"]
        assert channel["disk_coverage"] == 1
        assert channel["mean_reflectance_full_disk"] is None


def test_unknown_aperture_pixel_is_band_specific(granule_path, capsys):
    with h5py.File(granule_path, "r+") as granule:
        earth = granule["Band780nm/Geolocation/Earth"]
        disk = earth["Mask"][...]
        disk[1, 1] = 2
        del earth["Mask"]
        earth["Mask"] = disk
        earth["Mask"].attrs["_FillValue"] = 2
    assert main([str(granule_path)]) == 0
    red, infrared = json.loads(capsys.readouterr().out)["granules"][0]["channels"]
    assert red["mean_reflectance_full_disk"] == pytest.approx(0.093)
    assert infrared["disk_mask"]["unknown_mask_pixels"] == 1
    assert infrared["disk_mask"]["disk_pixels"] == 5
    assert infrared["mean_reflectance_valid_disk"] == pytest.approx(0.16072)
    assert infrared["mean_reflectance_full_disk"] is None


@pytest.mark.parametrize(
    ("defect", "diagnostic"),
    [
        ("bad_units", "unsupported units"),
        ("mismatched_grid", "differs from mask"),
        ("missing_time", "missing acquisition time attribute"),
        ("non_binary_mask", "binary disk mask"),
    ],
)
def test_rejects_bad_inputs(granule_path, capsys, defect, diagnostic):
    with h5py.File(granule_path, "r+") as granule:
        if defect == "bad_units":
            granule["Band680nm/Image"].attrs["units"] = "W/m2/sr"
        elif defect == "mismatched_grid":
            del granule["Band680nm/Image"]
            band = granule.create_dataset("Band680nm/Image", shape=(3, 5), dtype=np.float32)
            band.attrs["units"] = "counts/second"
            band.attrs["time"] = "2015-06-13 11:01:56"
        elif defect == "missing_time":
            del granule["Band680nm/Image"].attrs["time"]
        else:
            granule["Band680nm/Geolocation/Earth/Mask"][1, 1] = 3
    assert main([str(granule_path)]) == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert diagnostic in output.err
