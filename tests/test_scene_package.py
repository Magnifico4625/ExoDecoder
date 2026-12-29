import csv

import numpy as np
import pytest

from exodecoder import scene_package as package
from exodecoder.artifacts import digest, read_json, write_json


@pytest.fixture
def witnesses(tmp_path):
    source = tmp_path / "source"
    north = np.ones((10, 24)) * 0.4
    north[5:] += 0.2
    south = north[::-1]
    tolerances = np.arange(1, 209, dtype=float) * 1e-8
    expected_peaks = np.arange(2, 15, dtype=float) / 20
    predicted_ratios = np.zeros((13, 16))
    predicted_ratios[:, 5] = -expected_peaks
    delta = predicted_ratios.ravel() * tolerances
    half_diff = np.array([3e-7 - delta / 2, 3e-7 + delta / 2])
    write_json(source / "protocol.json", {"turns": (np.arange(13) / 14).tolist()})
    write_json(source / "geometry.json", {"4": {"padding_flux": tolerances.tolist()}})
    write_json(source / "noiseless.json", {"4": {"spot_north": {"fits": {"decoder_exact": {
        "verified": True, "maps": [south.tolist(), north.tolist()], "interval": [-0.2, 0.2],
        "residual_flux": {"projection_refined": half_diff.tolist()},
    }}}}})
    write_json(source / "replay.json", {"artifacts": {path.name: digest(path) for path in source.glob("*.json")}})
    output = tmp_path / "package"
    output.mkdir()
    return source, output, expected_peaks, delta


def test_export_derives_each_epoch_peak_from_its_own_sixteen_tolerances(witnesses):
    source, output, expected, delta = witnesses
    scene_path = package.export(source, output)
    _, contrasts, turns, peaks, hashes = package.load(scene_path)
    np.testing.assert_allclose(contrasts, [-0.2, 0.2], atol=1e-14)
    np.testing.assert_allclose(turns, np.arange(13) / 14)
    np.testing.assert_allclose(peaks, expected, atol=1e-14)
    with (output / "flow-difference.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 208
    np.testing.assert_allclose([float(row["delta_flux"]) for row in rows], delta, atol=1e-20)
    assert hashes["planet_scene.json"] == digest(scene_path)


def test_export_rejects_source_that_differs_from_replay_receipt(witnesses):
    source, output, *_ = witnesses
    with (source / "noiseless.json").open("ab") as file:
        file.write(b"\n")
    with pytest.raises(ValueError, match="offline replay receipt"):
        package.export(source, output)
    assert not list(output.iterdir())


@pytest.mark.parametrize("filename", ["../outside.npy", "/outside.npy", "C:/outside.npy"])
def test_load_rejects_assets_outside_the_package(witnesses, filename):
    source, output, *_ = witnesses
    path = package.export(source, output)
    scene = read_json(path)
    scene["sha256"][filename] = scene["sha256"].pop(scene["map"])
    scene["map"] = filename
    write_json(path, scene)
    with pytest.raises(ValueError, match="inside the scene package"):
        package.load(path)


def test_load_checks_hash_and_albedo_separately(witnesses):
    source, output, *_ = witnesses
    path = package.export(source, output)
    scene = read_json(path)
    first_map = output / scene["map"]
    np.save(first_map, np.ones((10, 24)) * 1.01, allow_pickle=False)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        package.load(path)
    scene["sha256"][scene["map"]] = digest(first_map)
    write_json(path, scene)
    with pytest.raises(ValueError, match="albedo"):
        package.load(path)


def test_load_rejects_an_individual_pixel_exceeding_its_tolerance(witnesses):
    source, output, *_ = witnesses
    path = package.export(source, output)
    scene = read_json(path)
    filename = scene["comparison"]["flow_difference"]
    table = output / filename
    rows = table.read_text(encoding="utf-8").splitlines()
    last = rows[-1].split(",")
    last[-2] = str(float(last[-1]) * 1.01)
    rows[-1] = ",".join(last)
    table.write_text("\n".join(rows) + "\n", encoding="utf-8")
    scene["sha256"][filename] = digest(table)
    write_json(path, scene)
    with pytest.raises(ValueError, match="outside its finite positive tolerance"):
        package.load(path)


def test_legend_scalar_and_map_texel_share_the_same_palette_color():
    from exodecoder.scene_preview import colors

    assert colors(0.5).tolist() == [124, 123, 120]
    np.testing.assert_array_equal(colors(0.5), colors(np.array([[0.5]]))[0, 0])
