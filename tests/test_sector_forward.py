import io

import numpy as np
import pytest

from exodecoder import sector_forward as forward, sector_geometry as geometry, sector_range
from exodecoder.artifacts import write_json


def test_additive_illumination_and_east_positive_moments():
    actual = geometry.moments(np.array([0., 90., -90., 45.]), np.array([60., 60., 60., 120.]),
                              np.arange(4), area=4)
    expected = [[0.125, 0.125, 0], [0.125, 0, 0.125], [0.125, 0, -0.125], [0, 0, 0]]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
    assert actual.sum(axis=0) == pytest.approx([0.375, 0.125, 0.0], abs=1e-14)


def test_orientation_detects_an_axis_reversal_independently_of_the_sum():
    index = np.linspace(-75, 75, 2048)
    latitude = np.broadcast_to(-index[None, :], geometry.SHAPE)
    longitude = np.broadcast_to(index[:, None], geometry.SHAPE)
    aperture = np.broadcast_to(True, geometry.SHAPE)
    center, grid = geometry.sector_grid(np.ones((128, 128), dtype=np.uint16))
    assert grid[0, 127] == 2 and grid[127, 0] == 1
    result = geometry.orientation(latitude, longitude, aperture, center)
    assert result["eastward_longitude_deg"] > 0 and result["southward_latitude_drop_deg"] > 0
    with pytest.raises(ValueError, match="orientation"):
        geometry.orientation(latitude, longitude[::-1], aperture, center)


def test_geometry_projection_uses_only_fixed_coefficients_and_shared_denominator():
    q = [[0.10, 0.03, -0.01], [0.20, -0.03, -0.045], [0.10, 0.02, 0.01], [0.20, -0.02, 0.045]]
    baseline, harmonic = [0.4, 0, 0], [0.4, 0.3, -0.2]
    coefficients = {"baseline": baseline, "harmonic": harmonic}
    fixed = {"baseline": 0.24, "harmonic": 0.24}
    output = forward.project({"q": q}, fixed, coefficients)
    assert output["baseline"]["sectors"] == pytest.approx([0.04, 0.08, 0.04, 0.08])
    assert output["harmonic"]["sectors"] == pytest.approx([0.051, 0.08, 0.044, 0.065])
    assert forward.project({"q": q, "signal": [999] * 4}, fixed, coefficients) == output
    with pytest.raises(ValueError, match="frozen disk"):
        forward.project({"q": q}, {**fixed, "harmonic": 0.2}, coefficients)


def test_compensating_sector_errors_can_reverse_the_disk_conclusion():
    baseline = {"disk": 1.04, "sectors": [0.26] * 4}
    harmonic = {"disk": 1.0, "sectors": [0.30, 0.20, 0.30, 0.20]}
    results = forward.score([(np.full(4, 0.25), 1.0, {"baseline": baseline, "harmonic": harmonic})])
    assert results["outcome"] == "worsened"
    assert results["models"]["harmonic"]["cross_mse"] == pytest.approx(-0.01)
    assert results["models"]["harmonic"]["disk_mse"] == 0


def test_snapshot_guard_precedes_opening_frame(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("frame was opened before checking the forecast snapshot")

    monkeypatch.setattr(forward, "read_observation", forbidden)
    with pytest.raises(ValueError, match="freeze"):
        forward.evaluate(tmp_path / "source", tmp_path)
    plan_stamp = write_json(tmp_path / "protocol.json", {})
    pred_stamp = write_json(tmp_path / "predictions.json", {})
    write_json(tmp_path / "freeze.json", {"protocol_sha256": plan_stamp, "predictions_sha256": pred_stamp})
    write_json(tmp_path / "predictions.json", {"extra": []})
    with pytest.raises(ValueError, match="frozen predictions"):
        forward.evaluate(tmp_path / "source", tmp_path)


def range_row(size=8):
    return {"id": forward.SAMPLE.name, "bytes": size,
            "url": f"https://data.asdc.earthdata.nasa.gov/asdc-prod-protected/DSCOVR/DSCOVR_EPIC_L1B_4/2026.11/{forward.SAMPLE.name}"}


def test_range_response_requires_exact_range_and_same_validator():
    class Response(io.BytesIO):
        status = 206
        headers = {"Content-Range": "bytes 0-7/8", "Content-Length": "8", "ETag": '"A"'}

        def getheader(self, name):
            return self.headers.get(name)

    with sector_range.RangeFile(range_row(), "test token", 8) as source:
        response = Response(b"12345678")
        response.status = 200
        with pytest.raises(ValueError, match="did not confirm"):
            source.confirmed_body(response, 0, 7)
        assert response.tell() == source.received == 0
        response.status = 206
        assert source.confirmed_body(response, 0, 7) == b"12345678"
        assert source.received == source.charged == 8
        with pytest.raises(ValueError, match="limit"):
            source.fetch(0)
        invalid = Response(b"87654321")
        invalid.headers = {**invalid.headers, "ETag": '"B"'}
        with pytest.raises(ValueError, match="validator"):
            source.confirmed_body(invalid, 0, 7)
        assert invalid.tell() == 0


def test_prefetch_coalesces_adjacent_blocks_and_preserves_cached_reads(monkeypatch):
    monkeypatch.setattr(sector_range, "BLOCK", 4)
    sample = b"abcdefghijklmn"
    requested = []
    with sector_range.RangeFile(range_row(len(sample)), "test token", len(sample)) as source:
        def fake_span(start, end):
            requested.append((start, end))
            return sample[start:end + 1]

        monkeypatch.setattr(source, "fetch_span", fake_span)
        source.prefetch([(5, 6), (12, 2), (6, 1)])
        assert requested == [(4, 13)]
        source.seek(6)
        assert source.read(8) == sample[6:]
        source.prefetch([(5, 2), (0, 1)])
        assert requested == [(4, 13), (0, 3)]
