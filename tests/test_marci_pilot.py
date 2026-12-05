import numpy as np
import pytest
from PIL import Image

from exodecoder.marci_pilot import (
    PHASES,
    PRODUCT,
    SECTORS,
    SHAPE,
    decode_tiff,
    integrate,
    load_product,
    orthographic_integral,
    syrtis_registration,
)


def test_full_phase_uniform_map_matches_analytic_sphere():
    field = np.ones(SHAPE)
    rows = integrate(field, field != 0, (*PHASES, 0.05))
    for row in rows:
        assert row["disk_signal"] == pytest.approx(2 / 3, abs=2e-4)
        assert row["disk_projected_area"] == pytest.approx(np.pi, abs=2e-4)
        assert row["disk_coverage"] == pytest.approx(1, abs=1e-12)
        assert row["status"] == "accepted"
        assert row["sector_sum_residual"] < 1e-10
        for sector in SECTORS:
            assert row[f"{sector}_signal"] == pytest.approx(1 / 6, abs=5e-4)
            assert row[f"{sector}_coverage"] <= 1
    assert next(orthographic_integral(field, (0,))) == pytest.approx(2 / 3, abs=2e-4)


def test_mask_reduces_signal_and_projected_coverage_in_place():
    field = np.ones(SHAPE)
    valid = np.ones(SHAPE, dtype=bool)
    # Mask all northern pixels east of the disk center at 0 degrees.
    valid[:901, 1800:2700] = False
    row, = integrate(field, valid, (0,))
    assert row["status"] == "partial_coverage"
    assert row["NE_coverage"] == 0
    assert row["NE_signal"] == 0
    assert row["NE_projected_area"] == pytest.approx(np.pi / 4, abs=2e-3)
    assert row["disk_coverage"] == pytest.approx(0.75, abs=4e-4)
    assert row["disk_signal"] == pytest.approx(0.5, abs=5e-4)
    assert all(row[f"{sector}_coverage"] == pytest.approx(1) for sector in ("NW", "SW", "SE"))


def test_named_latitude_longitude_goes_east_then_west_and_wraps_seam():
    field = np.zeros(SHAPE)
    # Native north-up cells at 8.15..8.65 N and 69.25..69.75 E.
    field[813:820, 2487:2503] = 1
    east, west = integrate(field, np.ones(SHAPE, dtype=bool), (60, 75))
    for row, expected in ((east, "NE"), (west, "NW")):
        assert row[f"{expected}_signal"] > 0
        assert all(row[f"{sector}_signal"] == 0 for sector in SECTORS if sector != expected)
    projected = syrtis_registration()["projected_positions"]
    assert projected["60"]["east_x"] > 0
    assert projected["75"]["east_x"] < 0
    assert all(position["north_y"] > 0 for position in projected.values())
    # Rotate the landmark across the antimeridian and change the observer by the same angle.
    rolled = np.roll(field, 1140, axis=1)
    wrapped, repeat = integrate(rolled, np.ones(SHAPE, dtype=bool), (174, -186))
    assert {sector: wrapped[f"{sector}_signal"] for sector in SECTORS} == pytest.approx(
        {sector: east[f"{sector}_signal"] for sector in SECTORS}, abs=1e-14
    )
    assert repeat["disk_signal"] == wrapped["disk_signal"]
    assert tuple(orthographic_integral(rolled, (174, -186))) == pytest.approx(
        tuple(orthographic_integral(field, (60, 60))), abs=1e-14
    )


def test_tiff_bottom_left_is_decoded_once_and_longitude_stays_ascending(tmp_path):
    raw_south_first = np.arange(60, dtype=np.uint8).reshape((6, 10))
    path = tmp_path / "orientation.tiff"
    Image.fromarray(raw_south_first).save(path, tiffinfo={274: 4, 277: 1})
    np.testing.assert_array_equal(decode_tiff(path), raw_south_first[::-1])


def test_modified_bundle_is_rejected_before_projection(tmp_path):
    (tmp_path / f"{PRODUCT}.tiff").write_bytes(b"not the approved TIFF")
    with pytest.raises(ValueError, match="size or SHA-256"):
        load_product(tmp_path)
