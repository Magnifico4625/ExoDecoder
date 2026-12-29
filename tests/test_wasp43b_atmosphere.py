import numpy as np
import pytest

from exodecoder import wasp43b_atmosphere as atmosphere
from exodecoder import wasp43b_clouds as clouds
from exodecoder.artifacts import digest, write_json


def test_frozen_package_rejects_tampered_asset(tmp_path, monkeypatch):
    source = tmp_path / "planet_scene.json"
    write_json(source, {"map": "brightness.npy"})
    brightness = tmp_path / "brightness.npy"
    np.save(brightness, np.ones((48, 144)))
    freeze = tmp_path / "freeze.json"
    write_json(freeze, {"sha256": {file.name: digest(file) for file in (source, brightness)}})
    monkeypatch.setattr(atmosphere, "FREEZE_SHA", digest(freeze))
    blend = tmp_path / "planet.blend"
    blend.write_bytes(b"fixture")
    receipt = tmp_path / "render_manifest.json"
    write_json(receipt, {"outputs": {blend.name: digest(blend)}})
    write_json(tmp_path / "replay.json", {"render_manifest_sha256": digest(receipt),
                                         "pixel_sha256": {"scientific_view.png": atmosphere.SCIENCE_PIXELS}})
    assert atmosphere.frozen_inputs(source)["brightness.npy"] == digest(brightness)
    np.save(brightness, np.zeros((48, 144)))
    with pytest.raises(ValueError, match="brightness.npy: asset SHA-256 mismatch"):
        atmosphere.frozen_inputs(source)


def test_cloud_columns_repeat_and_have_distinct_distributions(tmp_path, monkeypatch):
    monkeypatch.setattr(clouds, "FIELD_SIZE", (192, 96))
    clouds.build(tmp_path)
    initial = digest(tmp_path / "field-B.png")
    measured = atmosphere.optical_depth(tmp_path)["scenarios"]
    assert measured["B"]["night_median"] > 2 * measured["B"]["day_median"]
    assert measured["C"]["interquartile_range"] > 2 * measured["A"]["interquartile_range"]
    clouds.build(tmp_path)
    assert initial == digest(tmp_path / "field-B.png")


def test_cloud_field_is_periodic_at_antimeridian_and_pole():
    longitude = np.array([[-np.pi, np.pi, 0.3, 1.8]])
    latitude = np.array([[0.4, 0.4, np.pi/2, np.pi/2]])
    field = clouds.field(clouds.direction(longitude, latitude), "C")
    assert field[0, 0] == pytest.approx(field[0, 1], abs=1e-10)
    assert field[0, 2] == pytest.approx(field[0, 3], abs=1e-10)


@pytest.mark.parametrize("invalid", [
    {"volume_on": [0.0, 0.0]},
    {"volume_off": 0.01},
    {"stellar_night": 1.0},
    {"thermal_max_longitude": -6.25},
])
def test_diagnostics_detect_physical_regressions(invalid):
    baseline = {"ring_pixels": 100, "volume_on": [0.12, 0.121], "volume_off": 0.0,
                "stellar_day": 1.0, "stellar_night": 0.00001, "thermal_max_longitude": 6.25}
    recipe = {"longitude_max_deg": 6.47}
    atmosphere.verify_physical(baseline, recipe)
    with pytest.raises(ValueError, match="light diagnostics failed"):
        atmosphere.verify_physical({**baseline, **invalid}, recipe)
