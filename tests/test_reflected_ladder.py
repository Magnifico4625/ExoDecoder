import numpy as np
import pytest

from exodecoder import ladder_optics as optics, ladder_report, ladder_role as role, reflected_ladder
from exodecoder.artifacts import write_json


def test_reflected_hemisphere_analytic_orientation_and_mirror():
    north = np.full(optics.SHAPE, 0.4)
    north[5:] += 0.2
    pair = np.array([north, north[::-1]])
    frames = optics.render([0], pair, pixels=32, separation=0)
    counts = optics.coarsen(frames, 2)
    totals = counts.sum(axis=(-1, -2))
    assert totals[:, 0] == pytest.approx([1 / 3, 1 / 3], abs=optics.PHYSICAL_TOL)
    assert counts[0, 0, 1].sum() - counts[0, 0, 0].sum() == pytest.approx(0.2 / 3, abs=optics.PHYSICAL_TOL)
    np.testing.assert_allclose(frames[0], frames[1, :, ::-1], atol=1e-14)
    fine = optics.operator([0], 4, separation=0)
    np.testing.assert_allclose((fine @ pair[0].ravel()).reshape(4, 4), optics.coarsen(frames[0, 0], 4), atol=1e-6)


def test_binning_conserves_integer_photons_and_matches_nested_routes():
    masters = np.arange(2 * 128**2, dtype=np.int64).reshape(2, 128, 128)
    for level in optics.LEVELS:
        binned = optics.coarsen(masters, level)
        assert binned.shape == (2, level, level)
        np.testing.assert_array_equal(binned, optics.coarsen(optics.coarsen(masters, 4), level))
        np.testing.assert_array_equal(binned.sum(axis=(1, 2)), masters.sum(axis=(1, 2)))
    assert optics.coarsen(masters, 2)[0, 0, 0] == masters[0, :64, :64].sum()


def test_disk_witnesses_are_generic_and_pass_independent_validation():
    turns = np.arange(13) / 13
    matrix = optics.operator(turns, 1)
    k = np.round(optics.EXPOSURE * (matrix @ np.full(np.prod(optics.SHAPE), 0.5))).astype(int)
    packet = {"id": "0"*32, "level": 1, "turns": turns.tolist(), "separation": optics.SEPARATION,
              "exposure": optics.EXPOSURE, "counts": k.reshape(-1, 1, 1).tolist(),
              "numerical_counts": np.full((13, 1, 1), 0.001).tolist()}
    result = role.decode(packet)
    assert result["status"] == "ambiguous"
    assert result["interval"][0] < -0.5 and result["interval"][1] > 0.5
    reference = optics.operator(turns, 1, order=144, projected=True)
    assert ladder_report.verify_witnesses(packet, result, reference)["rms_difference"] > 0.5
    packet["counts"][0][0][0] = 10000000
    assert role.decode(packet)["status"] == "incompatible"


def test_known_empty_bin_requires_zero_integer_photons():
    data = np.zeros((2, np.prod(optics.SHAPE)))
    data[0] = 1 / np.prod(optics.SHAPE)
    with pytest.raises(ValueError, match="geometric support"):
        role.infer(data, np.array([12, 1]), np.zeros(2))


def test_hidden_seed_unavailable_until_calibration_exists(tmp_path, monkeypatch):
    def forbidden(*args):
        pytest.fail("the hidden seed was read before establishing open calibration")

    monkeypatch.setattr(reflected_ladder.study, "new_seed", forbidden)
    with pytest.raises(FileNotFoundError, match="calibration"):
        reflected_ladder.prepare(tmp_path)


def test_one_missing_result_blocks_the_whole_opening(tmp_path, monkeypatch):
    records = [{"id": f"{i:032x}", "level": 1 << (i // 2)} for i in range(6)]
    monkeypatch.setattr(reflected_ladder, "checked_packages", lambda root: ({}, {"records": records}))

    def forbidden(*args):
        pytest.fail("the validator opened the maps before checking all results")

    monkeypatch.setattr(ladder_report, "opened_truth", forbidden)
    write_json(tmp_path / "image.json", {"image": "local"})
    artifacts = {name: "digest" for name in ("protocol.json", "packages.json", "image.json", "isolation.json")}
    artifacts.update({f"cases/{case['id']}/{name}": "digest"
                      for case in records for name in reflected_ladder.CASE_FILES})
    artifacts.pop(f"cases/{records[-1]['id']}/{reflected_ladder.INT_RESULT}")
    write_json(tmp_path / "freeze.json", {"mode": "blind", "image": "local", "cases": 6, "artifacts": artifacts})
    with pytest.raises(ValueError, match="batch freeze is incomplete"):
        ladder_report.evaluate(tmp_path)
    assert not (tmp_path / "opening.json").exists()
