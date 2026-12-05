import hashlib
import io
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from exodecoder import epic_data, experiment, frames128, replication, replication_report, replication_transfer
from exodecoder.artifacts import digest, encoded, hexdigest, read_json, write_json
from test_earth_epic_0a import capsule


def test_manifest_restricts_cadence_and_leaves_the_gap_unfetched():
    day = datetime(2026, 6, 1, tzinfo=timezone.utc)
    rows = []
    for block in range(5):
        for hour in range(24):
            epoch = day + timedelta(days=block, hours=hour, minutes=30)
            rows.append({"id": f"epic_1b_{epoch:%Y%m%d%H%M%S}_04.h5", "block": block, "bytes": 100})
    manifest = {"start_utc": day.isoformat(), "rows": [*reversed(rows), rows[0]]}
    selected = replication.select_manifest(manifest)["rows"]
    assert len(selected) == 52
    assert {row["block"] for row in selected} == {0, 1, 2, 4}
    assert [epic_data.epoch_of(row["id"]).hour for row in selected if row["block"] == 0] == [
        0, 2, 4, 6, 8, 10, 11, 13, 15, 17, 19, 21, 23,
    ]


def test_replacement_is_preregistered_and_refused_after_control(tmp_path, monkeypatch):
    observed = []

    def manifest(root, start):
        observed.append(start)
        return {"rows": [{"bytes": 17}]}

    monkeypatch.setattr(replication, "read_manifest", manifest)
    with pytest.raises(ValueError, match="requires"):
        replication.replace_window(tmp_path, "2026-03-01", "fixture")
    replacement = replication.replace_window(tmp_path, "2026-02-01", "inadequate training coverage")
    assert replacement["reserve"] == "2026-02-06"
    assert replacement["reserve_bytes"] == 17
    assert replication.study(tmp_path)["active"] == ["2026-02-06", "2026-06-01", "2026-09-01"]
    write_json(tmp_path / "control-opened.json", {"event": "all_predictions_frozen"})
    with pytest.raises(ValueError, match="cannot change"):
        replication.replace_window(tmp_path, "2026-06-01", "fixture")
    assert observed == ["2026-02-06"]


def test_bin_conserves_edge_signal_area_and_valid_zero():
    counts = np.zeros((2048, 2048), dtype=np.float32)
    mask = np.zeros_like(counts, dtype=np.uint8)
    mask[100:102, 110:112] = 1
    mask[103, 110] = 2
    counts[100, 110] = 2
    counts[100, 111] = 0
    counts[101, 110] = -999
    counts[101, 111] = np.nan
    planes, scale = frames128.bin_band(counts, mask, 0.125, fill=-999, mask_fill=2)
    edge = (100 // 16, 110 // 16)
    assert [planes[key][edge] for key in frames128.FIELD_TYPES] == [0.25, 4, 2, 1]
    reference = {"area": 4, "valid_area": 2, "signal": 0.25, "y": None}
    assert frames128.check_band(planes, reference, scale)["limb_cells"] == 1
    planes["signal"][edge] = 0
    with pytest.raises(ValueError, match="integrated signal"):
        frames128.check_band(planes, reference, scale)


def test_resumed_range_keeps_budget_and_does_not_duplicate_bytes(tmp_path, monkeypatch):
    granule = "epic_1b_20260601010000_04.h5"
    payload = replication_transfer.HDF5_SIGNATURE + b"ABCDEFGHIJKL"
    row = {"id": granule, "bytes": len(payload),
           "url": f"https://{epic_data.NASA_HOST}/DSCOVR_EPIC_L1B_4/2026.06/{granule}"}
    target, _ = epic_data.temporary_source(tmp_path, row)
    target.write_bytes(payload[:12])
    ledger = replication_transfer.load_ledger(tmp_path)
    ledger["attempts"].append({"source": row, "offset": 0})
    replication_transfer.save_ledger(tmp_path, ledger)
    replication_transfer.settle_attempt(tmp_path, ledger)
    assert ledger["received_bytes"] == 12

    def reply(request, timeout):
        assert request.get_header("Range") == "bytes=12-19"
        assert request.unredirected_hdrs["Authorization"] == "Bearer synthetic"
        body = io.BytesIO(payload[12:])
        body.status = 206
        body.headers = {"Content-Range": "bytes 12-19/20", "Content-Length": "8"}
        return body

    monkeypatch.setattr(replication_transfer, "urlopen", reply)
    with pytest.raises(ValueError, match="cumulative"):
        replication_transfer.download(row, target, tmp_path, ledger, 19, "synthetic")
    replication_transfer.download(row, target, tmp_path, ledger, 20, "synthetic")
    assert target.read_bytes() == payload
    assert ledger["received_bytes"] == len(payload)


def test_frame_error_keeps_source_and_never_commits_record(tmp_path, monkeypatch):
    granule = "epic_1b_20260601010000_04.h5"
    source = tmp_path / "source.part"
    source.write_bytes(b"fixture")
    row = {"id": granule}
    start = datetime(2026, 6, 1, tzinfo=timezone.utc)
    monkeypatch.setattr(epic_data, "digests", lambda *_: "b" * 64)
    monkeypatch.setattr(epic_data, "extract", lambda *_: {"result": {"bands": []}})

    def fail_write(*args):
        raise OSError("disk write interrupted")

    monkeypatch.setattr(frames128, "export", fail_write)
    with pytest.raises(OSError, match="interrupted"):
        replication.commit_granule(tmp_path, source, row, "fixture", start)
    assert source.read_bytes() == b"fixture"
    assert not epic_data.record_path(tmp_path, granule).exists()


def test_window_resume_reuses_raw_source_and_verifies_both_products(tmp_path, monkeypatch):
    root = tmp_path / "study"
    start = "2026-06-01"
    granule_id = "epic_1b_20260601010000_04.h5"
    payload = b"fixture raw granule owned by the downloader"
    row = {"id": granule_id, "bytes": len(payload), "md5": hashlib.md5(payload).hexdigest()}
    manifest = {"start_utc": f"{start}T00:00:00+00:00", "rows": [row]}
    work = replication.window(root, start)
    work.mkdir(parents=True)
    downloads = []
    exports = []

    def fake_download(row, destination, *args):
        if not destination.exists():
            downloads.append(row["id"])
            destination.write_bytes(payload)

    def fake_extract(_, row, sha, version, epoch):
        result = {"bands": [], "product": {"calibration_file": "fixture", "geolocation_algorithm": "fixture"}}
        return {"source": row, "source_sha256": sha, "processing_sha256": version,
                "collection": epic_data.COLLECTION, "result": result,
                "result_sha256": hexdigest(encoded(result))}

    def interrupted_then_success(_, path, record):
        exports.append(path)
        if len(exports) == 1:
            raise OSError("disk write interrupted")
        path.parent.mkdir(parents=True)
        path.write_bytes(b"fixture frame")
        return {"sha256": digest(path), "bytes": path.stat().st_size}

    def package(work, manifest, records):
        assert len(records) == 1
        assert "frame" in records[0]
        write_json(work / "model-input.json", {"geometry": []})

    monkeypatch.setattr(replication_transfer, "download", fake_download)
    monkeypatch.setattr(epic_data, "extract", fake_extract)
    monkeypatch.setattr(frames128, "export", interrupted_then_success)
    monkeypatch.setattr(epic_data, "package_records", package)
    monkeypatch.setattr(epic_data, "check_coverage", lambda *args: None)
    with pytest.raises(OSError, match="interrupted"):
        replication.prepare_window(root, start, manifest, (), {}, len(payload), "fixture")
    assert epic_data.raw_usage(root) == len(payload)
    assert not epic_data.record_path(work, granule_id).exists()
    replication.prepare_window(root, start, manifest, (), {}, len(payload), "fixture")
    assert epic_data.raw_usage(root) == 0
    assert read_json(work / "prepared.json")["frames"] == 1
    assert downloads == [granule_id]
    assert exports == [frames128.frame_path(work, granule_id)] * 2


def test_frames_do_not_change_the_compact_forecast_input(tmp_path):
    dated = "2026-06-01T00:00:00+00:00"
    records = []
    for day in epic_data.BLOCKS:
        for i in range(12):
            seconds = day * 86400 + (1 + 2 * i) * 3600
            records.append({
                "source": {"id": f"fixture-{day}-{i}", "block": day},
                "result": {
                    "product": {"calibration_file": "fixture", "geolocation_algorithm": "fixture"},
                    "bands": [{"nm": nm, "t": seconds, "q": [0.5, 0.3, 0.2], "y": 0.22}
                              for nm in (680, 780)],
                },
            })
    manifest = {"start_utc": dated}
    original, exported = tmp_path / "original", tmp_path / "exported"
    epic_data.package_records(original, manifest, records)
    with_frames = [{**record, "frame": {"sha256": "f" * 64}} for record in records]
    epic_data.package_records(exported, manifest, with_frames)
    assert digest(original / "model-input.json") == digest(exported / "model-input.json")
    geometry = read_json(exported / "model-input.json")["geometry"]
    assert len(geometry) == 24
    assert all(set(row) == {"epoch", "day", "nm", "t", "q"} for row in geometry)


@pytest.mark.parametrize("defect", ["missing", "corrupt"])
def test_batch_requires_every_freeze_before_opening_any_control(tmp_path, monkeypatch, defect):
    root = tmp_path / "study"
    output = tmp_path / "result"
    dates = replication.study(root)["active"]
    for start in dates:
        work = replication.window(root, start)
        capsule(work)
        write_json(work / "prepared.json", {"model_input_sha256": digest(work / "model-input.json")})
    monkeypatch.setattr(replication, "read_manifest", lambda *_: None)
    monkeypatch.setattr(replication_report, "REFERENCE_SHA", {})
    freeze = experiment.freeze

    def damage_last_freeze(work, result):
        freeze(work, result)
        if work.name == dates[-1]:
            if defect == "missing":
                (result / "freeze.json").unlink()
            else:
                (result / "predictions.json").write_text("[]")

    def unexpected_open(*args):
        pytest.fail("one control was opened before the entire freeze batch was verified")

    monkeypatch.setattr(experiment, "freeze", damage_last_freeze)
    monkeypatch.setattr(experiment, "evaluate", unexpected_open)
    with pytest.raises(ValueError, match="frozen"):
        replication_report.run_study(root, output, tmp_path / "reference")
    assert not (root / "control-opened.json").exists()


def test_study_summary_reports_epoch_counts_and_offline_replay(tmp_path, monkeypatch):
    root = tmp_path / "study"
    reference = tmp_path / "november"
    capsule(tmp_path / "november-input")
    experiment.run_experiment(tmp_path / "november-input", reference)
    monkeypatch.setattr(replication_report, "REFERENCE_SHA", {
        key: digest(reference / key) for key in replication_report.REFERENCE_SHA
    })
    for start in replication.study(root)["active"]:
        work = replication.window(root, start)
        capsule(work)
        write_json(work / "prepared.json", {
            "window": start, "model_input_sha256": digest(work / "model-input.json"), "frames": 0,
            "calibration_file": "fixture", "geolocation_algorithm": "fixture",
        })
    monkeypatch.setattr(replication, "read_manifest", lambda *_: None)

    def forbidden(*args, **kwargs):
        pytest.fail("the offline study attempted source HDF5 or network I/O")

    monkeypatch.setattr(epic_data.h5py, "File", forbidden)
    monkeypatch.setattr(replication_transfer, "urlopen", forbidden)
    first, second = tmp_path / "first", tmp_path / "second"
    summary = replication_report.run_study(root, first, reference)
    assert len(summary["rows"]) == 8
    assert summary["rows"][0]["observations"] == 11
    assert summary["rows"][0]["delta_rmse"] < 0
    assert summary["rows"][1]["delta_rmse"] > 0
    assert summary["verdict"]["by_band_nm"]["780"]["losses"] == 3
    assert summary == replication_report.run_study(root, second, reference)
    assert digest(first / "summary.md") == digest(second / "summary.md")


def test_inference_uses_block_signs_instead_of_pooled_epochs():
    rows = []
    for (start, _), signs in zip(replication.PAIRS, [-1, 1, -1], strict=True):
        for nm, delta in ((680, -1e-3), (780, signs * 1e-2)):
            rows.append({"reference": False, "start_utc": start, "nm": nm,
                         "delta_rmse": delta, "gain_percent": -delta * 100})
    result = replication_report.assess(rows)
    assert result["by_band_nm"]["780"]["wins"] == 2
    assert result["by_band_nm"]["680"]["repeated"]
    assert result["priority"] == "time_variation"
