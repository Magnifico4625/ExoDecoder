"""Numerical input and provenance for the Blender comparison preview."""

import csv
from pathlib import Path
import re

import numpy as np

from .artifacts import digest, read_json, write_json


MAP_SHAPE = (10, 24)
EPOCHS = 13
LEVEL = 4
CASE = ("4", "spot_north", "fits", "decoder_exact")
PROJECTION = "projection_refined"
SCENE = "planet_scene.json"
MAP_FILES = ("south-brighter.npy", "north-brighter.npy")
TABLE = "flow-difference.csv"
COLUMNS = ("epoch", "turn", "row", "column", "delta_flux", "tolerance")
SOURCE_FILES = ("protocol.json", "geometry.json", "noiseless.json")
METADATA = {
    "schema_version": 1, "field": "effective_reflectance", "unit": "1",
    "channel": "synthetic_reflected", "origin": "model_inferred", "mode": "development",
    "range": [0, 1], "shape": list(MAP_SHAPE), "resolution": [LEVEL, LEVEL],
    "longitude_positive": "east", "uv": {"first_row": "south", "seam_degrees": -180, "latitude_axis": "sin_phi"},
}


def contrast(values):
    south, north = np.split(values, 2, axis=0)
    return float(north.mean() - south.mean())


def check_maps(values, expected):
    measured = []
    for array in values:
        if (not isinstance(array, np.ndarray) or array.shape != MAP_SHAPE or array.dtype.kind not in "iuf"
                or not np.isfinite(array).all() or np.any(array < 0) or np.any(array > 1)):
            raise ValueError("the scene requires finite 10x24 maps with albedo in [0, 1]")
        measured.append(contrast(array))
    expected = np.asarray(expected, dtype=float)
    if (expected.shape != (2,) or not np.isfinite(expected).all()
            or not np.allclose(measured, expected, rtol=0, atol=1e-12)
            or not measured[0] < 0 < measured[1]):
        raise ValueError("scene contrast values disagree with the maps or have the wrong signs")
    return measured


def export(source, output):
    receipt = read_json(source / "replay.json")
    provenance = {name: digest(source / name) for name in SOURCE_FILES}
    if any(receipt["artifacts"][name] != value for name, value in provenance.items()):
        raise ValueError("the 4x4 source artifacts differ from their offline replay receipt")
    protocol = read_json(source / "protocol.json")
    geometry = read_json(source / "geometry.json")
    record = read_json(source / "noiseless.json")
    for field in CASE:
        record = record[field]
    if record["verified"] is not True:
        raise ValueError("the selected witness maps lack independent verification")
    maps = np.asarray(record["maps"], dtype=float)
    measured = check_maps(maps, record["interval"])
    residuals = np.asarray(record["residual_flux"][PROJECTION], dtype=float)
    epsilon = np.asarray(geometry[str(LEVEL)]["padding_flux"], dtype=float)
    if residuals.shape != (2, EPOCHS * LEVEL**2) or epsilon.shape != (EPOCHS * LEVEL**2,):
        raise ValueError("the input projection must contain exactly 208 pixel samples per map")
    for name, values in zip(MAP_FILES, maps, strict=True):
        np.save(output / name, values, allow_pickle=False)
    with (output / TABLE).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(COLUMNS)
        for index, (delta, tolerance) in enumerate(zip(residuals[1] - residuals[0], epsilon, strict=True)):
            epoch, pixel = divmod(index, LEVEL**2)
            row, col = divmod(pixel, LEVEL)
            writer.writerow((epoch, protocol["turns"][epoch], row, col, float(delta), float(tolerance)))
    scene = {**METADATA, "map": MAP_FILES[0], "contrast": measured[0],
             "comparison": {"map": MAP_FILES[1], "contrast": measured[1], "flow_difference": TABLE,
                            "labels": ["Юг ярче", "Север ярче"]},
             "provenance": {"experiment": "reflected-4x4-sensitivity", "case": list(CASE),
                            "projection": PROJECTION, "sha256": provenance},
             "sha256": {name: digest(output / name) for name in (*MAP_FILES, TABLE)}}
    write_json(output / SCENE, scene)
    return output / SCENE


def local_asset(root, name, hashes):
    relative = Path(name)
    if relative.anchor or ".." in relative.parts:
        raise ValueError(f"{name}: asset path must stay inside the scene package")
    target = (root / relative).resolve(strict=True)
    if not target.is_relative_to(root) or not target.is_file():
        raise ValueError(f"{name}: asset path must stay inside the scene package")
    if digest(target) != hashes[name]:
        raise ValueError(f"{name}: asset SHA-256 mismatch")
    return target


def load_flows(path):
    turns, peaks = [], []
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        if tuple(next(reader, ())) != COLUMNS:
            raise ValueError("invalid flow difference table header")
        rows = list(reader)
    if len(rows) != EPOCHS * LEVEL**2:
        raise ValueError("the comparison table must contain all 208 samples")
    for epoch in range(EPOCHS):
        group = rows[epoch * LEVEL**2:(epoch + 1) * LEVEL**2]
        peak = 0.0
        phase = float(group[0][1]) if len(group[0]) == len(COLUMNS) else float("nan")
        for pixel, row in enumerate(group):
            if len(row) != len(COLUMNS):
                raise ValueError("invalid length of a flow difference row")
            index, turn, y, x, delta, tolerance = row
            if (int(index), int(y), int(x)) != (epoch, *divmod(pixel, LEVEL)) or float(turn) != phase:
                raise ValueError("flow differences are not ordered by epoch and pixel")
            delta, tolerance = float(delta), float(tolerance)
            if (not np.isfinite([delta, tolerance]).all() or tolerance <= 0 or abs(delta) > tolerance):
                raise ValueError("a flow difference is outside its finite positive tolerance")
            peak = max(peak, abs(delta) / tolerance)
        turns.append(phase)
        peaks.append(peak)
    if turns[0] != 0 or turns[-1] >= 1 or not np.all(np.diff(turns) > 0):
        raise ValueError("invalid observing epoch sequence")
    return turns, peaks


def load(scene_path):
    scene_path = scene_path.resolve(strict=True)
    scene = read_json(scene_path)
    if (not isinstance(scene, dict) or type(scene.get("schema_version")) is not int
            or any(scene.get(name) != expected for name, expected in METADATA.items())):
        raise ValueError("unsupported schema or geometry for the scientific preview")
    comparison = scene["comparison"]
    if not isinstance(comparison, dict) or comparison.get("labels") != ["Юг ярче", "Север ярче"]:
        raise ValueError("comparison labels disagree with contrast convention")
    provenance = scene["provenance"]
    if (not isinstance(provenance, dict) or provenance.get("experiment") != "reflected-4x4-sensitivity"
            or provenance.get("case") != list(CASE) or provenance.get("projection") != PROJECTION
            or not isinstance(provenance.get("sha256"), dict) or set(provenance["sha256"]) != set(SOURCE_FILES)
            or any(not isinstance(sha, str) or not re.fullmatch(r"[a-f0-9]{64}", sha)
                   for sha in provenance["sha256"].values())):
        raise ValueError("the preview requires the verified 4x4 sensitivity provenance")
    names = (scene["map"], comparison["map"], comparison["flow_difference"])
    if not all(isinstance(name, str) and name for name in names) or len(set(names)) != 3:
        raise ValueError("scene requires two separate maps and a comparison table")
    asset_hashes = scene["sha256"]
    if not isinstance(asset_hashes, dict) or set(asset_hashes) != set(names):
        raise ValueError("scene requires SHA-256 for both maps and the comparison table")
    paths = [local_asset(scene_path.parent, name, asset_hashes) for name in names]
    maps = [np.load(path, allow_pickle=False) for path in paths[:2]]
    measured = check_maps(maps, [scene["contrast"], comparison["contrast"]])
    turns, peaks = load_flows(paths[2])
    hashes = {**asset_hashes, "planet_scene.json": digest(scene_path)}
    return maps, measured, turns, peaks, hashes
