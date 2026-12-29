import numpy as np
from PIL import Image
import pytest

from exodecoder import wasp43b_physical_v2 as v2, wasp43b_v2_fields as fields, wasp43b_v2_sources as sources
from exodecoder.wasp43b_clouds import direction


def test_body_fixed_fields_close_at_the_seam_and_keep_the_poles():
    longitude, latitude = np.meshgrid(np.deg2rad([-180, -167, 0, 60, 180]), np.deg2rad([-90, -26, 22, 90]))
    points = direction(longitude, latitude)
    repeat = direction(longitude + 2*np.pi, latitude)
    lattice = np.random.default_rng(fields.FIELD_SEED).uniform(-1, 1, (80, 80, 80))
    for key, actual in fields.fields(points, lattice).items():
        np.testing.assert_allclose(actual, fields.fields(repeat, lattice)[key], atol=1e-12)
        np.testing.assert_allclose(actual[[0, -1]], np.repeat(actual[[0, -1], :1], 5, axis=1), atol=1e-12)
    np.testing.assert_allclose(fields.warp(points, lattice)[:, [0, -1]], points[:, [0, -1]], atol=1e-12)


def test_cloud_presets_have_distinct_night_variability():
    longitude, latitude = np.meshgrid(np.deg2rad(np.arange(-175, 180, 5)), np.deg2rad(np.arange(-80, 81, 5)))
    points = direction(longitude, latitude)
    lattice = np.random.default_rng(fields.FIELD_SEED).uniform(-1, 1, (80, 80, 80))
    data = fields.fields(points, lattice)
    day, night = points[0] > .5, points[0] < -.5
    relative_width = {}
    for name in sources.MODELS:
        dark = data[name][night]
        assert np.median(dark) > np.median(data[name][day])
        relative_width[name] = np.subtract(*np.percentile(dark, [75, 25]))/np.median(dark)
    assert relative_width["B1"] > relative_width["B2"]


def test_detached_comparison_detects_a_changed_pixel(tmp_path):
    a = np.zeros((32, 32, 3), dtype=np.uint8)
    b = a.copy()
    b[0, 0, 0] = 9
    left, right = tmp_path / "left.png", tmp_path / "right.png"
    Image.fromarray(a).save(left)
    Image.fromarray(b).save(right)
    assert v2.pixel_delta(left, right) == {"p99": 0, "max": 9}
    Image.fromarray(b[:24]).save(right)
    with pytest.raises(ValueError, match="raster size changed"):
        v2.pixel_delta(left, right)


def test_archived_gcm_phase_keeps_night_at_transit_and_east_peak_before_eclipse():
    angle = np.arange(-180., 180., 360/78)
    brightness = 3600 + 2400*np.cos(np.deg2rad(angle - 170))
    expected_phase = angle[np.argmax(brightness)] / 360
    phase, original_angle, flux = sources.canonical_curve(angle, brightness, {"peak_phase": expected_phase})
    assert np.all(np.diff(phase) > 0)
    assert phase[np.argmin(flux)] > .95
    assert .45 < phase[np.argmax(flux)] < .5
    assert original_angle[np.argmax(flux)] > 0
    with pytest.raises(ValueError, match="peak differs"):
        sources.canonical_curve(angle, brightness, {"peak_phase": (expected_phase + .5) % 1})
