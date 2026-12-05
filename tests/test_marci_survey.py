import csv
import io
from pathlib import Path
from urllib.request import Request

import numpy as np
import pytest

from exodecoder.artifacts import read_json
from exodecoder.marci_archive import Archive, BudgetExceeded
from exodecoder.marci_pilot import ARCHIVE, PHASES, SECTORS, SHAPE, below_coverage, decode_tiff
from exodecoder.marci_survey import choose_set, measure_mask, parse_index, pick_slot, source_orbits


def test_season_order_and_tie_break_at_zero():
    rows = parse_index("P16day06 29 352.5\nP16_day07 29 351.5\nP16day08 29 0\n"
                       "P16day09 29 8.5\nP16day10 29 7.5\nP16day11 30 8\n", "P16")
    available = {"P16_day06_band0004": {"start_utc": "2007-12-01", "lidvid": "two"},
                 "P16_day07_band0004": {"start_utc": "2007-11-30", "lidvid": "one"},
                 "P16_day09_band0004": {"start_utc": "2007-12-20", "lidvid": "three"}}
    assert pick_slot(rows, 29, 0, -1, available.get)["lidvid"] == "one"
    assert pick_slot(rows[::-1], 29, 0, -1, available.get)["lidvid"] == "one"
    assert pick_slot(rows, 29, 0, 1, available.get)["lidvid"] == "three"
    assert pick_slot(rows, 30, 0, -1, available.get) == {}
    zero = pick_slot(rows, 29, 0, 1, {"P16_day08_band0004": {"start_utc": "0", "lidvid": "zero"}}.get)
    assert zero["lidvid"] == "zero"


def test_selects_first_compatible_quartet_even_when_first_candidate_conflicts():
    # Position 1 would block both 2 and 3. Position 5 becomes the control.
    candidates = [
        {"position": position, "lidvid": str(position), "source_orbits": orbits}
        for position, orbits in enumerate(([1, 2], [1], [2], [3], [4], [2, 5]), 1)
    ]
    assert choose_set(candidates[::-1]) == {"training": ["2", "3", "4"], "control": "5"}
    assert choose_set(candidates[:4]) is None


def test_provenance_rejects_missing_and_duplicate_source_orbit():
    swaths = [f"mrom_0210/B01_{i:06d}_1207_MA_00N315W.IMG" for i in range(9838, 9851)]
    assert source_orbits("\n".join(swaths)) == (swaths, list(range(9838, 9851)))
    assert source_orbits("\n".join(swaths[:-1]))[1] == list(range(9838, 9850))
    with pytest.raises(ValueError, match="valid set"):
        source_orbits("")
    swaths[-1] = "mrom_0211/B02_009838_1207_MD_00N315W.IMG"
    with pytest.raises(ValueError, match="repeats"):
        source_orbits("\n".join(swaths))


def test_mask_projects_a_southern_hole_and_ignores_radiometry():
    dn = np.ones(SHAPE, dtype=np.uint8)
    rows, belts, failed = measure_mask(dn != 0)
    assert failed == []
    assert all(row["disk_coverage"] == pytest.approx(1) for row in rows)
    assert sum(row["spherical_area_sr"] for row in belts) == pytest.approx(4 * np.pi)
    dn[901:, 1800:2700] = 0
    changed = np.where(dn == 0, 0, 255)
    result = measure_mask(dn != 0)
    assert measure_mask(changed != 0) == result
    rows, belts, failures = result
    assert rows[0]["SE_coverage"] == 0
    assert rows[0]["SW_coverage"] == pytest.approx(1)
    assert rows[0]["disk_coverage"] == pytest.approx(0.75, abs=4e-4)
    assert failures[0] == {"observer_lon_east_deg": 0, "components": ["disk", "SE"]}
    assert belts[0]["missing_fraction"] == pytest.approx(0.25)
    assert belts[-1]["missing_fraction"] == 0
    assert all(not any("signal" in name for name in row) for row in rows)


def test_inclusive_threshold_and_one_quadrant_just_below():
    coverage = {f"{sector}_coverage": 0.90 for sector in SECTORS} | {"disk_coverage": 0.95}
    assert below_coverage(coverage) == []
    coverage["SW_coverage"] = np.nextafter(0.90, 0)
    assert f"{coverage['SW_coverage']:.2f}" == "0.90"
    assert below_coverage(coverage) == ["SW"]


def test_mask_measurement_reproduces_reference_pilot_when_available():
    pilot = Path("data/mars-marci-sector-pilot")
    raster = pilot / "input/B01_day01_band0004.tiff"
    curve = pilot / "result/curve.csv"
    if not raster.is_file() or not curve.is_file():
        pytest.skip("local MARCI pilot inputs unavailable")
    actual, _, rejected = measure_mask(decode_tiff(raster) != 0)
    assert len(rejected) == len(PHASES)
    with curve.open(newline="", encoding="utf-8") as stream:
        expected = list(csv.DictReader(stream))
    for row, original in zip(actual, expected, strict=True):
        assert row["observer_lon_east_deg"] == int(original["observer_lon_east_deg"])
        for area in ("disk", "NW", "NE", "SW", "SE"):
            assert row[f"{area}_coverage"] == pytest.approx(float(original[f"{area}_coverage"]), abs=1e-14)


class MockResponse(io.BytesIO):
    def __init__(self, path, body, declared):
        super().__init__(body)
        self.path = path
        self.headers = {"Content-Length": str(declared)}

    def geturl(self):
        return self.path


def test_interrupted_transfer_charges_received_bytes_and_resume_skips_verified_file(tmp_path):
    relative = "data/data_B01/index/color/B01_ls.txt"
    local = "metadata/index.txt"
    bodies = iter([b"a", b"abcd"])
    calls = []

    def opener(request: Request, timeout):
        calls.append(request.full_url)
        return MockResponse(request.full_url, next(bodies), 4)

    archive = Archive(tmp_path, opener=opener)
    with pytest.raises(OSError, match="truncated"):
        archive.get(relative, local, 4)
    assert read_json(tmp_path / "transfer.json")["charged_bytes"] == 1
    assert not (tmp_path / local).exists()
    resumed = Archive(tmp_path, opener=opener)
    receipt = resumed.get(relative, local, 4)
    assert receipt["bytes"] == 4
    assert resumed.get(relative, local, 4) == receipt
    assert read_json(tmp_path / "transfer.json")["charged_bytes"] == 5
    assert calls == [f"{ARCHIVE}/{relative}"] * 2
    (tmp_path / local).write_bytes(b"else")
    with pytest.raises(ValueError, match="SHA-256"):
        resumed.get(relative, local, 4)


def test_refuses_unapproved_size_before_any_request(tmp_path):
    def opener(*args, **kwargs):
        pytest.fail("byte cap must be checked before opening the connection")

    archive = Archive(tmp_path, limit=1024, opener=opener)
    with pytest.raises(BudgetExceeded):
        archive.get("data/data_B01/data/band0004/B01_day01_band0004.tiff", "a.tiff", 1025)


def test_read_interruption_keeps_the_reserved_charge(tmp_path):
    class InterruptedResponse(MockResponse):
        def read1(self, size):
            raise OSError("read interrupted before count was returned")

    def opener(request, timeout):
        return InterruptedResponse(request.full_url, b"", 4)

    archive = Archive(tmp_path, opener=opener)
    with pytest.raises(OSError, match="read interrupted"):
        archive.get("data/data_B01/index/color/B01_ls.txt", "a.txt", 4)
    assert read_json(tmp_path / "transfer.json")["charged_bytes"] == 4
    assert not (tmp_path / "a.txt.part").exists()
