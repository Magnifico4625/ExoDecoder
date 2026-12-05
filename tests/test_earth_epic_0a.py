import hashlib
import io
import math
import shutil
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import h5py
import numpy as np
import pytest

from exodecoder import epic_data, experiment, physics
from exodecoder.artifacts import digest, write_json
from inspect_epic import aperture_integrals


def test_uniform_radius_and_complete_aperture_binning():
    x, y = np.meshgrid(np.arange(20), np.arange(20))
    for radius in (3.0, 7.5):
        area = np.clip(radius + 0.5 - np.hypot(x - 9.2, y - 10.1), 0, 1)
        signal, aperture = aperture_integrals(np.full_like(area, 0.375), area)
        assert signal / aperture == pytest.approx(0.375, abs=1e-12)
        brightness = 0.1 + (x + y) / 100
        expected = aperture_integrals(brightness, area)
        bins = [
            aperture_integrals(brightness[i:i + 6, j:j + 6], area[i:i + 6, j:j + 6])
            for i in range(0, 20, 6) for j in range(0, 20, 6)
        ]
        assert np.sum(bins, axis=0) == pytest.approx(expected, abs=1e-12)


def test_full_phase_modes_and_east_positive_phase():
    p = 2 * (np.arange(512) + 0.5) / 512 - 1
    x, y = np.meshgrid(p, p)
    squared = 1 - x**2 - y**2
    disk = squared > 0
    z = np.sqrt(squared[disk])
    zenith = np.arccos(z)
    lon = np.arctan2(x[disk], z)
    uniform = physics.projected_signal(lon, zenith, np.ones_like)
    assert uniform == pytest.approx(2 / 3, abs=2e-4)
    assert physics.projected_signal(lon + 0.7, zenith, np.ones_like) == pytest.approx(uniform)
    third = physics.projected_signal(lon, zenith, lambda a: np.cos(3 * a))
    fourth = physics.projected_signal(lon, zenith, lambda a: np.cos(4 * a))
    assert third / uniform == pytest.approx(8 / (15 * np.pi), abs=2e-4)
    assert fourth / uniform == pytest.approx(0, abs=2e-4)
    plus = physics.projected_signal(lon, zenith, lambda a: 0.5 + 0.1 * np.cos(4 * a))
    minus = physics.projected_signal(lon, zenith, lambda a: 0.5 - 0.1 * np.cos(4 * a))
    assert plus == pytest.approx(minus, abs=2e-4)
    east = [
        physics.projected_signal(lon + np.deg2rad(meridian), zenith,
                                 lambda a: 0.5 + 0.1 * np.cos(a - np.pi / 6))
        for meridian in (-30, 0, 30, 60)
    ]
    assert int(np.argmax(east)) == 2


def capsule(work):
    training, geometry, controls = [], [], []
    for block in (0, 1, 2, 4):
        for index in range(12):
            angle = 2 * math.pi * index / 12
            q = [0.6, 0.3 * math.cos(angle), 0.3 * math.sin(angle)]
            for wavelength in (680, 780):
                row = {"epoch": block * 12 + index, "day": block, "nm": wavelength,
                       "t": block * 86400 + (1 + 2 * index) * 3600, "q": q}
                if block == 4:
                    geometry.append(row)
                    observed = (0.18 + 0.1 * q[1]) if wavelength == 680 else 0.18
                    controls.append({**row, "y": None if index == 5 else observed})
                else:
                    training.append({**row, "y": 0.18 + 0.1 * q[1]})
    manifest = write_json(work / "manifest.json", {"start_utc": "2026-11-22T00:00:00+00:00"})
    control = write_json(work / "private" / "control.json", controls)
    write_json(work / "private" / "diagnostics.json", [])
    write_json(work / "model-input.json", {
        "training": training, "geometry": geometry, "manifest_sha256": manifest, "control_sha256": control,
    })


def test_offline_freeze_and_repeat_from_compact_records(tmp_path, monkeypatch):
    work = tmp_path / "work"
    capsule(work)
    first, second = tmp_path / "first", tmp_path / "second"
    closed = work / "private" / "control.json"
    original_open = Path.open

    def checked_open(path, *args, **kwargs):
        if path == closed and (not first.joinpath("freeze.json").exists()):
            raise AssertionError("control was opened before freezing")
        return original_open(path, *args, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("offline forecast attempted HDF5 or network I/O")

    monkeypatch.setattr(h5py, "File", forbidden)
    monkeypatch.setattr(epic_data, "urlopen", forbidden)
    monkeypatch.setattr(Path, "open", checked_open)
    with pytest.raises(ValueError, match="must be frozen"):
        experiment.evaluate(work, first)
    result = experiment.run_experiment(work, first)
    assert result["bands_nm"]["680"]["observations"] == 11
    assert result["bands_nm"]["680"]["delta_rmse"] < -0.01
    assert result["bands_nm"]["780"]["delta_rmse"] > 0.01
    assert not result["harmonic_improved_both_on_this_block"]
    assert experiment.run_experiment(work, second) == result
    assert digest(first / "held-out.png") == digest(second / "held-out.png")
    (first / "predictions.json").write_text("[]")
    closed.unlink()
    with pytest.raises(ValueError, match="frozen artifact changed"):
        experiment.evaluate(work, first)


def test_rank_defect_is_reported():
    with pytest.raises(ValueError, match="not identifiable"):
        physics.fit([[1, 1, 1]] * 10, [0.2] * 10, 0.01)


def test_fit_recovers_a_physical_first_harmonic():
    phase = np.arange(12) * np.pi / 6
    design = np.column_stack((np.full(12, 0.6), 0.3 * np.cos(phase), 0.3 * np.sin(phase)))
    known = np.array([0.3, 0.1, -0.05])
    fitted, _ = physics.fit(design, design @ known, 0.0)
    assert fitted == pytest.approx(known, abs=1e-6)
    limited, _ = physics.fit(design, design @ [0.25, 0.8, 0], 0.0)
    assert np.hypot(*limited[1:]) <= min(limited[0], 1 - limited[0]) + 1e-8


def test_manifest_selects_only_science_hdf5_and_deduplicates():
    start = datetime(2026, 11, 22, tzinfo=timezone.utc)
    items = []
    for block in (*epic_data.BLOCKS, 3):
        for index in range(12):
            time = start + timedelta(days=block, hours=1 + 2 * index)
            name = f"epic_1b_{time:%Y%m%d%H%M%S}_04.h5"
            items.append({"umm": {
                "GranuleUR": name,
                "DataGranule": {"ArchiveAndDistributionInformation": [
                    {"Name": name + ".met", "SizeInBytes": 200},
                    {"Name": name, "Size": 0.5, "SizeUnit": "MB",
                     "Checksum": {"Algorithm": "MD5", "Value": "a" * 32}},
                ]},
                "RelatedUrls": [{"Type": "GET DATA", "URL":
                                 f"https://{epic_data.NASA_HOST}/DSCOVR_EPIC_L1B_4/2026.11/{name}"}],
            }})
    result = epic_data.build_manifest([*items, items[0]], start)
    assert len(result["rows"]) == 48
    assert {row["block"] for row in result["rows"]} == {0, 1, 2, 4}
    assert sum(row["bytes"] for row in result["rows"]) == 48 * 524288
    del items[0]["umm"]["DataGranule"]["ArchiveAndDistributionInformation"][1]["Size"]
    items[0]["umm"]["DataGranule"]["ArchiveAndDistributionInformation"][1].pop("SizeUnit")
    with pytest.raises(ValueError, match="no usable size"):
        epic_data.build_manifest(items, start)


@pytest.mark.parametrize("after_commit", [False, True])
def test_resume_cleans_only_owned_copy_after_durable_record(tmp_path, monkeypatch, after_commit):
    work, supplied = tmp_path / "work", tmp_path / "supplied"
    supplied.mkdir()
    granule_id = "epic_1b_20261122010000_04.h5"
    payload = b"small sample treated as a granule by the stub"
    original = supplied / granule_id
    original.write_bytes(payload)
    row = {"id": granule_id, "block": 0, "md5": hashlib.md5(payload).hexdigest(), "bytes": len(payload)}
    manifest = {"start_utc": "2026-11-22T00:00:00+00:00", "rows": [row]}
    monkeypatch.setattr(epic_data, "package_records", lambda *args: None)
    count = 0

    def fake_extract(path, row, sha, processing, start):
        nonlocal count
        count += 1
        if not after_commit and count == 1:
            raise KeyboardInterrupt
        result = {"bands": []}
        return {"source": row, "source_sha256": sha, "processing_sha256": processing,
                "collection": epic_data.COLLECTION, "result": result,
                "result_sha256": epic_data.hexdigest(epic_data.encoded(result))}

    monkeypatch.setattr(epic_data, "extract", fake_extract)
    work.mkdir()
    owned, owner = epic_data.temporary_source(work, row)
    shutil.copyfile(original, owned)
    file_open = epic_data.existing_record

    def interrupt(work, row, processing):
        record = file_open(work, row, processing)
        if record and after_commit:
            raise KeyboardInterrupt
        return None

    monkeypatch.setattr(epic_data, "existing_record", interrupt)
    with pytest.raises(KeyboardInterrupt):
        epic_data.prepare(work, manifest, (), 1024, 0)
    assert owned.exists() and owner.exists() and original.exists()
    monkeypatch.setattr(epic_data, "existing_record", file_open)
    epic_data.prepare(work, manifest, (), 1024, 0)
    assert count == (1 if after_commit else 2)
    assert not owned.exists() and not owner.exists()
    assert original.read_bytes() == payload


def test_transfer_and_raw_limits_count_partial_files(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "earlier.part").write_bytes(b"1234")
    filename = "epic_1b_20261122010000_04.h5"
    row = {
        "id": filename, "bytes": 12,
        "url": f"https://{epic_data.NASA_HOST}/DSCOVR_EPIC_L1B_4/2026.11/{filename}",
    }

    def request_body(request, timeout):
        assert request.unredirected_hdrs["Authorization"] == "Bearer synthetic"
        assert "Authorization" not in request.headers
        response = io.BytesIO(b"\x89HDF\r\n\x1a\n" + b"1234")
        response.headers = {"Content-Length": "12"}
        return response

    monkeypatch.setattr(epic_data, "urlopen", request_body)
    with pytest.raises(ValueError, match="raw-cache limit"):
        epic_data.download(row, raw / "test.part", tmp_path, 15, 20, "synthetic")
    with pytest.raises(ValueError, match="cumulative"):
        epic_data.download(row, raw / "test.part", tmp_path, 16, 11, "synthetic")
    epic_data.download(row, raw / "test.part", tmp_path, 16, 12, "synthetic")
    assert epic_data.raw_usage(tmp_path) == 16
    with pytest.raises(ValueError, match="cumulative"):
        epic_data.download(row, raw / "another.part", tmp_path, 28, 12, "synthetic")
    capacity = type(shutil.disk_usage(tmp_path))
    monkeypatch.setattr(shutil, "disk_usage", lambda path: capacity(100, 89, 11))
    with pytest.raises(ValueError, match="insufficient free disk"):
        epic_data.download(row, raw / "another.part", tmp_path, 28, 24, "synthetic")


def test_cache_writer_cannot_overlap(tmp_path):
    with epic_data.writer_lock(tmp_path):
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            with epic_data.writer_lock(tmp_path):
                pytest.fail("the second writer entered the shared cache")


def test_preflight_separates_transfer_from_raw_peak(tmp_path):
    work = tmp_path / "work"
    local = tmp_path / "local"
    local.mkdir()
    native = "epic_1b_20261122010000_04.h5"
    network = "epic_1b_20261122030000_04.h5"
    (local / native).touch()
    manifest = {"rows": [{"id": native, "bytes": 20}, {"id": network, "bytes": 34}]}
    (work / "raw").mkdir(parents=True)
    (work / "raw" / "uncompleted.part").write_bytes(b"012345")
    budget = epic_data.estimate(manifest, work, (local,), 100)
    assert budget["network_bytes"] == 34
    assert budget["raw_peak_bytes_upper_bound"] == 40
    assert budget["local_to_import"] == 1
    assert budget["free_bytes"] == shutil.disk_usage(work).free
