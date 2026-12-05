"""Staged sector holdout with a validator that alone integrates control brightness."""

import csv
import os
import secrets
from itertools import combinations
from pathlib import Path

import numpy as np

from . import marci_holdout_role as role, resolved_modulation
from .artifacts import digest, hexdigest, read_json
from .holdout_role import rotate
from .marci_archive import exclusive_operation
from .marci_pilot import DISK_MIN, PHASES, SECTOR_MIN, SECTORS, SHAPE, STEP_DEG, UNIT, decode_tiff, integrate, read_label
from .marci_survey import source_orbits, verify_input
from .physics import RIDGES
from .sector_forward import keep


ROOT = Path("data/mars-marci-sector-holdout")
SELECTION = Path("data/mars-marci-equinox-coverage-extension")
SELECTION_SHA = "8b46583e84d3d54fe6db08f30128ddba5d569eca4b86b80d97bbc21ab9e7675b"
PRODUCTS = ("G14_day25_band0004", "G04_day31_band0004", "D04_day31_band0004", "D14_day33_band0004")
COMPONENTS = ("disk", *SECTORS)
CODE = ("marci_holdout.py", "marci_holdout_role.py", "marci_holdout_docker.py", "marci_pilot.py",
        "marci_survey.py", "physics.py", "holdout_role.py", "holdout_docker.py", "artifacts.py", "sector_forward.py",
        "resolved_modulation.py")
DECODER_INPUT = "roles/decoder/input.json"
FORECAST = "roles/decoder/result/forecast.json"
INTERPRETER_INPUT = "roles/interpreter/input.json"
INTERPRETATION = "roles/interpreter/result/interpretation.json"
FROZEN = ("protocol.json", "packages.json", DECODER_INPUT, FORECAST, INTERPRETER_INPUT, INTERPRETATION)


def verify_code(protocol):
    if protocol["science_sha256"] != {name: digest(Path(__file__).with_name(name)) for name in CODE}:
        raise ValueError("the implementation differs from the preregistered MARCI protocol")


def register(root, catalog):
    manifest_path = catalog / "result/selection.json"
    seal = read_json(catalog / "close-receipt.json")
    if digest(manifest_path) != SELECTION_SHA or seal["selection_sha256"] != SELECTION_SHA:
        raise ValueError("the MARCI selection differs from the preregistered quartet")
    selected = read_json(manifest_path)
    geometry = {"observer_lat_deg": 0, "sun_lat_deg": 0, "phase_angle_deg": 0,
                "longitudes_east_deg": list(PHASES), "disk_min": DISK_MIN, "sector_min": SECTOR_MIN}
    sources = selected["selected_mosaics"]
    if (selected["band_nm"] != 653 or selected["geometry"] != geometry
            or tuple(row["product"] for row in sources) != PRODUCTS
            or [row["role"] for row in sources] != ["training"] * 3 + ["control"]
            or any(row["accepted_views"] != len(PHASES) for row in sources)):
        raise ValueError("the MARCI selection has unexpected roles or geometry")
    input_rows = []
    for row in sources:
        base = (catalog / selected["input_roots"][row["series"]]).resolve()
        source = row["source_list"]
        list_path = verify_input(base, source["path"], source)
        swaths, orbits = source_orbits(list_path.read_text(encoding="ascii"))
        if swaths != row["source_swaths"] or orbits != row["source_orbits"]:
            raise ValueError(f"{row['product']}: source orbits differ from the selection")
        label = verify_input(base, row["label"]["path"], row["label"])
        fields, lidvid, _ = read_label(label, row["product"])
        if lidvid != row["lidvid"] or int(fields["center_wavelength"]) != 653:
            raise ValueError(f"{row['product']}: unexpected band or product label")
        verify_input(base, row["raster"]["path"], row["raster"])
        input_rows.append({key: row[key] for key in ("product", "role", "lidvid", "label", "source_list", "raster",
                                                       "min_coverage", "start_utc", "stop_utc")}
                          | {"root": Path(os.path.relpath(base, root)).as_posix(), "orbits": orbits})
    for first, second in combinations(input_rows, 2):
        if set(first["orbits"]) & set(second["orbits"]):
            raise ValueError("training and control mosaics share a source orbit")
    protocol = {
        "selection_sha256": SELECTION_SHA, "selection_seal_sha256": digest(catalog / "close-receipt.json"),
        "science_sha256": {name: digest(Path(__file__).with_name(name)) for name in CODE},
        "band_nm": 653, "geometry": geometry, "sources": input_rows, "signal_unit": UNIT,
        "scale": role.SCALE, "sector_order": list(SECTORS), "tolerance": role.TOL,
        "ridge_candidates": list(RIDGES), "ridge_tie_tolerance": 1e-12,
        "ridge_rule": "minimum mean disk RMSE in normalized units over three leave-one-mosaic-out folds",
        "primary": "sum of four sector MSE: uniform minus harmonic; strict sign",
    }
    return keep(root / "protocol.json", protocol)


def geometry_moments(valid, phases=PHASES):
    lons = np.deg2rad(-180 + (np.arange(valid.shape[1]) + 0.5) * STEP_DEG)
    integrated = [integrate(np.broadcast_to(basis, valid.shape), valid, phases)
                  for basis in (1.0, np.cos(lons), np.sin(lons))]
    moments = np.stack([
        np.array([[row[f"{part}_signal"] for part in COMPONENTS] for row in table])
        for table in integrated
    ], axis=-1)
    if not np.allclose(moments[:, 1:, :].sum(axis=1), moments[:, 0, :], rtol=0, atol=role.TOL):
        raise ValueError("sector moments do not reproduce the independent disk moments")
    return moments, integrated[0]


def read_raster(root, source):
    base = (root / source["root"]).resolve()
    data = decode_tiff(verify_input(base, source["raster"]["path"], source["raster"]))
    if data.shape != SHAPE:
        raise ValueError(f"{source['product']}: MARCI TIFF has the wrong grid")
    return data


def observation_values(data, valid):
    rows = integrate(data * (role.SCALE / 255), valid)
    values = np.asarray([[row[f"{part}_signal"] for part in COMPONENTS] for row in rows])
    if not np.allclose(values[:, 1:].sum(axis=1), values[:, 0], rtol=0, atol=role.TOL):
        raise ValueError("sector observations do not reproduce the independent disk signal")
    return values


def prepare(root):
    protocol = read_json(root / "protocol.json")
    verify_code(protocol)
    binding_path = root / "private/bindings.json"
    if binding_path.exists():
        bindings = read_json(binding_path)
    else:
        bindings = {"origin": 2 * np.pi * secrets.randbelow(2**32) / 2**32,
                    "ids": {name: secrets.token_hex(16) for name in PRODUCTS}}
        keep(binding_path, bindings)
    training, control = [], []
    mask_sha = {}
    for source in protocol["sources"]:
        data = read_raster(root, source)
        valid = data != 0
        mask_sha[source["product"]] = hexdigest(np.packbits(valid).tobytes())
        moments, rows = geometry_moments(valid)
        for part in COMPONENTS:
            actual = min(row[f"{part}_coverage"] for row in rows)
            if abs(actual - source["min_coverage"][part]) > role.TOL:
                raise ValueError(f"{source['product']}: recalculated coverage differs from selection")
        if len(rows) != len(PHASES) or any(row["status"] != "accepted" for row in rows):
            raise ValueError(f"{source['product']}: insufficient coverage")
        moments = rotate(moments, bindings["origin"])
        key = bindings["ids"][source["product"]]
        if source["role"] == "training":
            disk = observation_values(data, valid)[:, 0] / role.SCALE
            training.extend({"id": key, "phase": index, "q": vectors[0].tolist(), "y": disk[index]}
                            for index, vectors in enumerate(moments))
        else:
            control.extend({"id": key, "phase": index, "q": vectors[0].tolist(), "sector_q": vectors[1:].tolist()}
                           for index, vectors in enumerate(moments))
    allowed = {"training": training, "control": control}
    role.checked_packet(allowed)
    mask_binding = keep(root / "private/masks.json", mask_sha)
    package_sha = keep(root / DECODER_INPUT, allowed)
    return keep(root / "packages.json", {"protocol_sha256": digest(root / "protocol.json"),
                                         "allowed_sha256": package_sha, "mask_sha256": mask_binding,
                                         "bindings_sha256": digest(binding_path)})


def checked_packages(root):
    protocol = read_json(root / "protocol.json")
    verify_code(protocol)
    packages = read_json(root / "packages.json")
    for field, path in (("protocol_sha256", "protocol.json"), ("allowed_sha256", DECODER_INPUT),
                        ("mask_sha256", "private/masks.json"), ("bindings_sha256", "private/bindings.json")):
        if packages[field] != digest(root / path):
            raise ValueError(f"{path}: prepared input differs from its manifest")
    return protocol


def run(root, mode):
    if (root / "freeze.json").exists():
        existing = checked_freeze(root)
        if existing["mode"] != mode:
            raise ValueError("the frozen study already has a different mode")
        return existing
    checked_packages(root)
    files = list(FROZEN)
    image = None
    if mode == "blind":
        from . import marci_holdout_docker as runtime

        image = runtime.image_for(root)["image"]
        with runtime.internal_probe_network(image) as (network, host):
            logs = {"decoder": runtime.execute_role(root, image, "decoder", "forecast", "forecast.json", network, host)}
            keep(root / INTERPRETER_INPUT, read_json(root / FORECAST))
            logs["interpreter"] = runtime.execute_role(
                root, image, "interpreter", "interpret", "interpretation.json", network, host
            )
        keep(root / "isolation.json", logs)
        files.extend(("isolation.json", "image.json"))
    elif mode == "development":
        result = role.forecast(read_json(root / DECODER_INPUT))
        keep(root / FORECAST, result)
        keep(root / INTERPRETER_INPUT, result)
        keep(root / INTERPRETATION, role.interpret(result))
    else:
        raise ValueError("choose blind or development explicitly")
    receipt = {"mode": mode, "image": image, "artifacts": {name: digest(root / name) for name in files}}
    keep(root / "freeze.json", receipt)
    return receipt


def checked_freeze(root):
    path = root / "freeze.json"
    if not path.is_file():
        raise ValueError("forecast and interpretation must be frozen before reading control brightness")
    receipt = read_json(path)
    artifacts = receipt["artifacts"]
    mode = receipt["mode"]
    expected = set(FROZEN)
    if mode == "blind":
        expected.update(("image.json", "isolation.json"))
    if mode not in ("blind", "development") or set(artifacts) != expected:
        raise ValueError("the MARCI freeze receipt is incomplete")
    for name, fingerprint in artifacts.items():
        if digest(root / name) != fingerprint:
            raise ValueError(f"frozen MARCI artifact changed: {name}")
    checked_packages(root)
    if mode == "blind":
        from . import marci_holdout_docker as runtime

        proof = read_json(root / "isolation.json")
        if receipt["image"] != read_json(root / "image.json")["image"]:
            raise ValueError("isolated image differs from the freeze")
        for name in ("decoder", "interpreter"):
            item = proof[name]
            profile = item["profile"]
            if (not all(item[flag] for flag in runtime.FLAGS) or profile["network"] != "none"
                    or profile["image"] != receipt["image"] or not profile["readonly_root"]
                    or profile["mounts"] != {"/allowed/input.json": False, "/out": True}
                    or item["input_sha256"] != artifacts[f"roles/{name}/input.json"]
                    or item["positive_sha256"] != digest(root / "private/probes" / name / "positive.json")
                    or item["isolated_sha256"] != digest(root / "roles" / name / "result/isolation-probe.json")):
                raise ValueError(f"{name}: isolation proof differs from the actual profile")
    return receipt


def score(observed, predictions):
    models = {}
    for model in role.MODELS:
        disk_error = np.asarray([row[model]["disk"] for row in predictions]) - observed[:, 0]
        sector_error = np.asarray([row[model]["sectors"] for row in predictions]) - observed[:, 1:]
        terms = resolved_modulation.error_terms(sector_error, disk_error)
        models[model] = {"sector_mse": dict(zip(SECTORS, np.mean(sector_error**2, axis=0).tolist(), strict=True)),
                         "sector_mse_sum": terms["sector_mse_sum"], "disk_mse": terms["disk_mse"],
                         "cross_mse": terms["cross_mse"]}
    uniform = models["uniform"]["sector_mse_sum"]
    delta = uniform - models["harmonic"]["sector_mse_sum"]
    return {"models": models, "primary_delta": delta,
            "sector_improvement_percent": 100 * delta / uniform if uniform > 0 else None,
            "outcome": "improved" if delta > 0 else "worsened" if delta < 0 else "tie"}


def write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(output, metrics, phases):
    write_table(output / "phases.csv", phases)
    rows = [{"model": model, **terms["sector_mse"], **{key: terms[key] for key in
             ("sector_mse_sum", "disk_mse", "cross_mse")}} for model, terms in metrics["models"].items()]
    write_table(output / "scores.csv", rows)
    verdict = {"improved": "Первая гармоника снизила сумму четырёх секторных MSE.",
               "tie": "Обе модели дали одинаковую сумму четырёх секторных MSE.",
               "worsened": "Первая гармоника увеличила сумму четырёх секторных MSE."}
    lines = [
        "# Марс · секторный контроль MARCI", "",
        f"**{verdict[metrics['outcome']]}** Режим `{metrics['mode']}`. Полоса 653 нм. "
        f"Контроль `{metrics['control']}` содержит 24 ракурса одного сола.", "",
        f"Первичная разность MSE (однородная минус гармоника) `{metrics['primary_delta']:.12g}`. "
        "Обе модели обучены только на дисковом сигнале трёх мозаик. "
        "Прогноз и интерпретация зафиксированы до интегрирования контрольного сигнала.", "",
        "| Модель | СЗ MSE | СВ MSE | ЮЗ MSE | ЮВ MSE | Сумма | Диск MSE | Перекрёстный вклад |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        label = "Однородная" if row["model"] == "uniform" else "Первая гармоника"
        data = (row[key] for key in (*SECTORS, "sector_mse_sum", "disk_mse", "cross_mse"))
        lines.append("| " + label + " | " + " | ".join(f"{value:.8g}" for value in data) + " |")
    lines += [
        "", f"Выбранная по обучающим мозаикам регуляризация `{metrics['ridge']}`. "
        "Ошибки приведены в квадрате относительных единиц нормированной мозаики. "
        "В каждой фазе наблюдения и прогнозы используют одну маску и общую нормировку на π. "
        "Вывод относится к моделируемому диску и квадрантам этого контрольного сола.", "",
        "[Ракурсы](phases.csv) · [Численная оценка](metrics.json) · [Фиксация](../freeze.json)", "",
    ]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def evaluate(root, output=None):
    frozen = checked_freeze(root)
    protocol = read_json(root / "protocol.json")
    bindings = read_json(root / "private/bindings.json")
    control, = [source for source in protocol["sources"] if source["role"] == "control"]
    forecast = read_json(root / FORECAST)
    predictions = sorted(forecast["predictions"], key=lambda row: row["phase"])
    key = bindings["ids"][control["product"]]
    if [(row["id"], row["phase"]) for row in predictions] != [(key, phase) for phase in range(len(PHASES))]:
        raise ValueError("the frozen forecast does not cover the expected control phases")
    freeze_sha = digest(root / "freeze.json")
    keep(root / "control-opened.json", {"freeze_sha256": freeze_sha, "raster_sha256": control["raster"]["sha256"]})
    data = read_raster(root, control)
    valid = data != 0
    expected_mask = read_json(root / "private/masks.json")[control["product"]]
    if hexdigest(np.packbits(valid).tobytes()) != expected_mask:
        raise ValueError("the validator control mask differs from the frozen geometry")
    observed = observation_values(data, valid)
    metrics = {"mode": frozen["mode"], "band_nm": 653, "control": control["product"],
               "control_sols": 1, "views": len(PHASES), "signal_unit": UNIT,
               "freeze_sha256": freeze_sha, "ridge": forecast["ridge"], **score(observed, predictions)}
    table = []
    for angle, actual, prediction in zip(PHASES, observed, predictions, strict=True):
        row = {"longitude_east_deg": angle, **{f"observed_{name}": float(value)
               for name, value in zip(COMPONENTS, actual, strict=True)}}
        for model in role.MODELS:
            values = [prediction[model]["disk"], *prediction[model]["sectors"]]
            row.update({f"{model}_{part}": value for part, value in zip(COMPONENTS, values, strict=True)})
        table.append(row)
    output = output or root / "result"
    keep(output / "metrics.json", metrics)
    report(output, metrics, table)
    return metrics


def add_arguments(parser):
    parser.add_argument("--root", type=Path, default=ROOT)
    actions = parser.add_subparsers(dest="marci_holdout_action", required=True)
    actions.add_parser("register").add_argument("--selection", type=Path, default=SELECTION)
    actions.add_parser("prepare")
    actions.add_parser("run").add_argument("--mode", choices=("blind", "development"), required=True)
    actions.add_parser("evaluate").add_argument("--output", type=Path)


def execute(options):
    root = options.root.resolve()
    with exclusive_operation(root):
        if options.marci_holdout_action == "register":
            return {"protocol_sha256": register(root, options.selection.resolve())}
        if options.marci_holdout_action == "prepare":
            return {"packages_sha256": prepare(root)}
        if options.marci_holdout_action == "run":
            return run(root, options.mode)
        return evaluate(root, options.output)
