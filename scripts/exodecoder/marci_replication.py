"""Batch MARCI replication with one validator gate and the fixed holdout models."""

import os
import re
import secrets
import shutil
from itertools import combinations
from pathlib import Path

import numpy as np

from . import marci_holdout as holdout, marci_holdout_docker as runtime
from . import marci_replication_role as role
from .artifacts import digest, encoded, hexdigest, read_json, write_json
from .holdout_role import rotate
from .marci_archive import exclusive_operation
from .marci_holdout import DECODER_INPUT, FORECAST, INTERPRETATION, INTERPRETER_INPUT
from .marci_pilot import PHASES, SECTORS, UNIT, read_label
from .marci_survey import source_orbits, verify_input
from .sector_forward import keep


ROOT = Path("data/mars-marci-sector-replication")
PRODUCTS = ("F05_day18_band0004", "J15_day05_band0004", "J05_day04_band0004")
INITIAL_FREEZE = "2dd563bff40697e54752de2de3fd9c0672746e1d5e990726177652c1befbf97e"
INITIAL_FORECAST = "6ed53a383c3c182f720fdd19b90c50ffd34fb24c804ff86787c8b707d5083c6a"
CODE = ("marci_replication.py", "marci_replication_role.py")
FROZEN = ("protocol.json", "packages.json", DECODER_INPUT, FORECAST, INTERPRETER_INPUT, INTERPRETATION,
          "image.json", "isolation.json")


def original(root):
    if digest(root / "freeze.json") != INITIAL_FREEZE:
        raise ValueError("the original freeze differs from the preregistered source")
    receipt = holdout.checked_freeze(root)
    if receipt["mode"] != "blind" or receipt["artifacts"][FORECAST] != INITIAL_FORECAST:
        raise ValueError("the original forecast differs from the preregistered source")
    forecast = read_json(root / FORECAST)
    model = {name: forecast[name] for name in ("coefficients", "ridge")}
    role.checked_coefficients(model)
    binding_path = root / "private/bindings.json"
    if read_json(root / "packages.json")["bindings_sha256"] != digest(binding_path):
        raise ValueError("the original basis binding changed")
    return model, read_json(binding_path)["origin"], receipt["image"]


def checked_orbits(sources):
    for first, second in combinations(sources, 2):
        if set(first["orbits"]) & set(second["orbits"]):
            raise ValueError(f"{first['product']} and {second['product']} share an orbit")


def register(root, initial_root, selection_root):
    model, _, image = original(initial_root)
    selection_path = selection_root / "result/selection.json"
    initial_protocol = read_json(initial_root / "protocol.json")
    if (digest(selection_path) != holdout.SELECTION_SHA
            or read_json(selection_root / "close-receipt.json")["selection_sha256"] != holdout.SELECTION_SHA
            or initial_protocol["selection_sha256"] != holdout.SELECTION_SHA):
        raise ValueError("the original source selection changed")
    selection = read_json(selection_path)
    if selection["band_nm"] != 653 or selection["geometry"] != initial_protocol["geometry"]:
        raise ValueError("the source geometry differs from the original protocol")
    unused = [row for row in selection["candidates"] if row["status"] == "eligible"
              and row["product"] not in holdout.PRODUCTS]
    if tuple(row["product"] for row in unused) != PRODUCTS:
        raise ValueError("the three unused controls differ from the preregistered series")
    new = []
    for row in unused:
        base = (selection_root / selection["input_roots"][row["series"]]).resolve()
        verified = {name: verify_input(base, row[name]["path"], row[name])
                    for name in ("label", "source_list", "raster")}
        fields, lidvid, _ = read_label(verified["label"], row["product"])
        swaths, orbits = source_orbits(verified["source_list"].read_text(encoding="ascii"))
        if (lidvid != row["lidvid"] or int(fields["center_wavelength"]) != 653
                or orbits != row["source_orbits"] or swaths != row["source_swaths"]
                or row["accepted_views"] != len(PHASES)):
            raise ValueError(f"{row['product']}: source metadata or coverage differs from selection")
        new.append({name: row[name] for name in ("product", "mars_year", "solar_longitude_deg", "position",
                                                "lidvid", "label", "raster", "source_list", "min_coverage")}
                   | {"root": Path(os.path.relpath(base, root)).as_posix(), "orbits": orbits})
    old = initial_protocol["sources"]
    for row in old:
        base = (initial_root / row["root"]).resolve()
        for field in ("label", "raster"):
            verify_input(base, row[field]["path"], row[field])
        source = row["source_list"]
        path = verify_input(base, source["path"], source)
        if source_orbits(path.read_text(encoding="ascii"))[1] != row["orbits"]:
            raise ValueError(f"{row['product']}: original source orbits changed")
    checked_orbits(old + new)
    metrics_path = initial_root / "result/metrics.json"
    metrics = read_json(metrics_path)
    if (metrics["freeze_sha256"] != INITIAL_FREEZE
            or digest(metrics_path) != read_json(initial_root / "result/replay.json")["byte_identical_outputs"]["metrics.json"]):
        raise ValueError("the original reference score changed")
    protocol = {
        "mode": "blind", "band_nm": 653, "geometry": initial_protocol["geometry"], "controls": new,
        "original_root": Path(os.path.relpath(initial_root, root)).as_posix(), "original_image": image,
        "original_freeze_sha256": INITIAL_FREEZE, "original_forecast_sha256": INITIAL_FORECAST,
        "original_binding_sha256": digest(initial_root / "private/bindings.json"),
        "selection_sha256": holdout.SELECTION_SHA, "reference_metrics_sha256": digest(metrics_path),
        "reference_improvement_percent": metrics["sector_improvement_percent"],
        "model_sha256": hexdigest(encoded(model)), "original_orbits": {row["product"]: row["orbits"] for row in old},
        "code_sha256": {name: digest(Path(__file__).with_name(name)) for name in CODE},
        "primary": "strictly smaller summed sector MSE on each of three new sols", "required_wins": 3,
    }
    return keep(root / "protocol.json", protocol)


def checked_protocol(root):
    protocol = read_json(root / "protocol.json")
    if protocol["code_sha256"] != {name: digest(Path(__file__).with_name(name)) for name in CODE}:
        raise ValueError("replication code differs from the frozen protocol")
    initial_root = (root / protocol["original_root"]).resolve()
    model, origin, image = original(initial_root)
    if (protocol["model_sha256"] != hexdigest(encoded(model)) or image != protocol["original_image"]
            or protocol["original_forecast_sha256"] != INITIAL_FORECAST
            or protocol["original_freeze_sha256"] != INITIAL_FREEZE
            or protocol["original_binding_sha256"] != digest(initial_root / "private/bindings.json")):
        raise ValueError("the fixed model or longitude basis differs from the replication protocol")
    return protocol, model, origin


def prepare(root):
    protocol, model, origin = checked_protocol(root)
    binding_path = root / "private/controls.json"
    if binding_path.exists():
        ids = read_json(binding_path)
    else:
        ids = {product: secrets.token_hex(16) for product in PRODUCTS}
        keep(binding_path, ids)
    rows, masks = [], {}
    for source in protocol["controls"]:
        valid = holdout.read_raster(root, source) != 0
        product = source["product"]
        masks[product] = hexdigest(np.packbits(valid).tobytes())
        moments, coverage = holdout.geometry_moments(valid)
        if len(coverage) != len(PHASES) or any(row["status"] != "accepted" for row in coverage):
            raise ValueError(f"{product}: less than 24 eligible control phases")
        for component in holdout.COMPONENTS:
            minimum = min(row[f"{component}_coverage"] for row in coverage)
            if abs(minimum - source["min_coverage"][component]) > role.TOL:
                raise ValueError(f"{product}: calculated coverage differs from the frozen plan")
        rows.extend({"id": ids[product], "phase": index, "q": vectors[0].tolist(),
                     "sector_q": vectors[1:].tolist()}
                    for index, vectors in enumerate(rotate(moments, origin)))
    packet = {"model": model, "control": rows}
    role.checked_packet(packet)
    keep(root / "private/masks.json", masks)
    keep(root / DECODER_INPUT, packet)
    return keep(root / "packages.json", {name: digest(root / name) for name in
                ("protocol.json", DECODER_INPUT, "private/masks.json", "private/controls.json")})


def checked_packages(root):
    protocol, model, _ = checked_protocol(root)
    packages = read_json(root / "packages.json")
    if set(packages) != {"protocol.json", DECODER_INPUT, "private/masks.json", "private/controls.json"}:
        raise ValueError("incomplete replication package receipt")
    for path, fingerprint in packages.items():
        if digest(root / path) != fingerprint:
            raise ValueError(f"{path}: replication input changed")
    packet = read_json(root / DECODER_INPUT)
    if packet["model"] != model:
        raise ValueError("the supplied coefficient vector differs from the original fit")
    expected = {(key, phase) for key in read_json(root / "private/controls.json").values()
                for phase in range(len(PHASES))}
    if role.checked_packet(packet) != expected:
        raise ValueError("geometry does not cover the expected three controls")
    return protocol, model, expected


def image_for(root, base):
    registration = root / "image.json"
    source = Path(role.__file__)
    source_sha = digest(source)
    if registration.exists():
        pinned = read_json(registration)
        if (pinned["base"] != base or pinned["role_sha256"] != source_sha
                or runtime.docker("image", "inspect", pinned["image"], "--format", "{{.Id}}") != pinned["image"]):
            raise ValueError("the local replication image differs from its receipt")
        return pinned["image"]
    if runtime.docker("image", "inspect", base, "--format", "{{.Id}}") != base:
        raise ValueError("the verified MARCI base image is unavailable locally")
    staging = root / "private/code"
    staging.mkdir(parents=True, exist_ok=True)
    staged_code = staging / source.name
    shutil.copyfile(source, staged_code)
    cid = runtime.docker("create", "--pull=never", "--network", "none", base)
    try:
        runtime.docker("cp", staged_code, f"{cid}:/app/exodecoder/{source.name}")
        entry = 'ENTRYPOINT ["python","-m","exodecoder.marci_replication_role"]'
        image = runtime.docker("commit", "--change", entry, cid, "exodecoder-marci-sector-replication:0b")
    finally:
        runtime.docker("rm", "-f", cid)
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise ValueError("Docker did not return a local replication image ID")
    keep(registration, {"image": image, "base": base, "role_sha256": source_sha})
    return image


def verified_predictions(root, model, expected):
    forecast = read_json(root / FORECAST)
    if role.checked_forecast(forecast) != expected or forecast["model"] != model:
        raise ValueError("the frozen forecast does not match the fixed model and all 72 expected phases")
    if read_json(root / INTERPRETER_INPUT) != forecast:
        raise ValueError("the interpreter package differs from the frozen forecasts")
    if read_json(root / INTERPRETATION) != role.interpret(forecast):
        raise ValueError("the interpretation does not cover the frozen forecast")
    return {(row["id"], row["phase"]): row for row in forecast["predictions"]}


def run(root):
    if (root / "freeze.json").exists():
        return checked_freeze(root)[0]
    protocol, model, expected = checked_packages(root)
    image = image_for(root, protocol["original_image"])
    with runtime.internal_probe_network(image) as (network, host):
        decoder = runtime.execute_role(root, image, "decoder", "forecast", "forecast.json", network, host)
        keep(root / INTERPRETER_INPUT, read_json(root / FORECAST))
        interpreter = runtime.execute_role(
            root, image, "interpreter", "interpret", "interpretation.json", network, host
        )
    keep(root / "isolation.json", {"decoder": decoder, "interpreter": interpreter})
    verified_predictions(root, model, expected)
    receipt = {"mode": "blind", "image": image, "original_freeze_sha256": INITIAL_FREEZE,
               "model_sha256": protocol["model_sha256"], "views": len(expected),
               "artifacts": {name: digest(root / name) for name in FROZEN}}
    keep(root / "freeze.json", receipt)
    return receipt


def checked_freeze(root):
    path = root / "freeze.json"
    if not path.is_file():
        raise ValueError("all 72 forecasts and their interpretation must be frozen before any control signal")
    receipt = read_json(path)
    artifacts = receipt["artifacts"]
    if (receipt["mode"] != "blind" or set(artifacts) != set(FROZEN) or receipt["views"] != 72
            or receipt["original_freeze_sha256"] != INITIAL_FREEZE):
        raise ValueError("the replication freeze is incomplete")
    for name, fingerprint in artifacts.items():
        if digest(root / name) != fingerprint:
            raise ValueError(f"{name}: the replication freeze changed")
    protocol, model, expected = checked_packages(root)
    if (receipt["model_sha256"] != protocol["model_sha256"]
            or receipt["image"] != read_json(root / "image.json")["image"]):
        raise ValueError("the model or isolated image does not match the freeze")
    proof = read_json(root / "isolation.json")
    for name in ("decoder", "interpreter"):
        entry = proof[name]
        profile = entry["profile"]
        if (not all(entry[flag] for flag in runtime.FLAGS) or profile["network"] != "none"
                or profile["image"] != receipt["image"] or not profile["readonly_root"]
                or profile["mounts"] != {"/allowed/input.json": False, "/out": True}
                or entry["input_sha256"] != artifacts[f"roles/{name}/input.json"]
                or entry["positive_sha256"] != digest(root / "private/probes" / name / "positive.json")
                or entry["isolated_sha256"] != digest(root / "roles" / name / "result/isolation-probe.json")):
            raise ValueError(f"{name}: isolation proof differs from the actual replication profile")
    return receipt, protocol, verified_predictions(root, model, expected)


def summarize(sols):
    wins = sum(row["outcome"] == "improved" for row in sols)
    evaluated = sum(row["outcome"] in ("improved", "worsened", "tie") for row in sols)
    return {"wins": wins, "required": len(PRODUCTS), "evaluated": evaluated,
            "outcome": ("full_replication" if wins == len(PRODUCTS) else
                        "partial_or_no_replication" if evaluated == len(PRODUCTS) else "incomplete")}


def report(output, metrics, phases):
    if phases:
        holdout.write_table(output / "phases.csv", phases)
    rows = []
    for sol in metrics["sols"]:
        row = {name: sol.get(name) for name in (
            "product", "mars_year", "solar_longitude_deg", "outcome", "views", "primary_delta",
            "sector_improvement_percent", "reason",
        )}
        for model in role.MODELS:
            terms = sol.get("models", {}).get(model, {})
            row.update({f"{model}_{part}": terms.get("sector_mse", {}).get(part) for part in SECTORS})
            row.update({f"{model}_{name}": terms.get(name) for name in ("sector_mse_sum", "disk_mse", "cross_mse")})
        rows.append(row)
    holdout.write_table(output / "scores.csv", rows)
    lines = [
        "# Марс · слепая репликация MARCI", "",
        f"**Выигрыш первой гармоники на {metrics['wins']} из {metrics['required']} новых солов.** "
        f"Оценено солов: {metrics['evaluated']}. Полоса 653 нм. На каждом соле использованы те же модели "
        "и замороженные коэффициенты первого опыта.", "",
        "| Мозаика | MY | Ls | Ракурсы | Сумма MSE однородной | Сумма MSE гармоники | Снижение |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        first = row["uniform_sector_mse_sum"]
        second = row["harmonic_sector_mse_sum"]
        change = row["sector_improvement_percent"]
        values = [f"{value:.8g}" if value is not None else "—" for value in (first, second)]
        change_text = f"{change:.2f}%" if change is not None else "—"
        lines.append(f"| {row['product']} | {row['mars_year']} | {row['solar_longitude_deg']:.1f}° | "
                     f"{row['views']} | {values[0]} | {values[1]} | {change_text} |")
    for sol in metrics["sols"]:
        if sol["outcome"] == "not_evaluated":
            lines += ["", f"`{sol['product']}` остался без оценки. {sol['reason']}."]
        else:
            first = sol["models"]["uniform"]["sector_mse"]
            second = sol["models"]["harmonic"]["sector_mse"]
            parts = [part for part in SECTORS if second[part] >= first[part]]
            if parts:
                lines += ["", f"На `{sol['product']}` MSE не снизилась в квадрантах {', '.join(parts)}."]
    lines += [
        "", f"Отдельный референс первого опыта — снижение на {metrics['reference_improvement_percent']:.2f}%. "
        "Единица сравнения — контрольный сол. Результат относится к относительной яркости моделируемых дисков "
        "MARCI и к трём выбранным мозаикам у равноденствий.", "",
        " · ".join(["[Метрики по солам](scores.csv)"] + (["[Ракурсы](phases.csv)"] if phases else [])
                   + ["[Общая фиксация](../freeze.json)"]), "",
    ]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def evaluate(root, output=None):
    frozen, protocol, predictions = checked_freeze(root)
    masks = read_json(root / "private/masks.json")
    ids = read_json(root / "private/controls.json")
    inputs = []
    for source in protocol["controls"]:
        data = holdout.read_raster(root, source)
        valid = data != 0
        if hexdigest(np.packbits(valid).tobytes()) != masks[source["product"]]:
            raise ValueError(f"{source['product']}: the validator mask differs from the frozen geometry")
        inputs.append((source, data, valid))
    freeze_sha = digest(root / "freeze.json")
    keep(root / "control-opened.json", {"freeze_sha256": freeze_sha, "views": frozen["views"],
         "rasters": {source["product"]: source["raster"]["sha256"] for source, _, _ in inputs}})

    sols, phases = [], []
    for source, data, valid in inputs:
        product = source["product"]
        base = {name: source[name] for name in ("product", "mars_year", "solar_longitude_deg")}
        predicted = [predictions[(ids[product], phase)] for phase in range(len(PHASES))]
        try:
            observed = holdout.observation_values(data, valid)
            if observed.shape != (len(PHASES), len(holdout.COMPONENTS)) or not np.isfinite(observed).all():
                raise ValueError("control brightness has missing or nonfinite phases")
            score = holdout.score(observed, predicted)
        except ValueError as error:
            sols.append(base | {"outcome": "not_evaluated", "views": 0, "reason": str(error)})
            continue
        sols.append(base | {"views": len(PHASES), **score})
        for angle, actual, prediction in zip(PHASES, observed, predicted, strict=True):
            row = base | {"longitude_east_deg": angle, **{f"observed_{name}": float(value)
                         for name, value in zip(holdout.COMPONENTS, actual, strict=True)}}
            for model in role.MODELS:
                values = [prediction[model]["disk"], *prediction[model]["sectors"]]
                row.update({f"{model}_{part}": value
                            for part, value in zip(holdout.COMPONENTS, values, strict=True)})
            phases.append(row)
    metrics = {"mode": "blind", "band_nm": 653, "signal_unit": UNIT, "freeze_sha256": freeze_sha,
               "reference_improvement_percent": protocol["reference_improvement_percent"],
               "ridge": role.RIDGE, "sols": sols, **summarize(sols)}
    output = output or root / "result"
    keep(output / "metrics.json", metrics)
    report(output, metrics, phases)
    return metrics


def add_arguments(parser):
    parser.add_argument("--root", type=Path, default=ROOT)
    actions = parser.add_subparsers(dest="marci_replication_action", required=True)
    prereg = actions.add_parser("register")
    prereg.add_argument("--initial", type=Path, default=holdout.ROOT)
    prereg.add_argument("--selection", type=Path, default=holdout.SELECTION)
    actions.add_parser("prepare")
    actions.add_parser("run")
    actions.add_parser("evaluate").add_argument("--output", type=Path)


def execute(options):
    root = options.root.resolve()
    stage = options.marci_replication_action
    with exclusive_operation(root):
        try:
            if stage == "register":
                return {"protocol_sha256": register(root, options.initial.resolve(), options.selection.resolve())}
            if stage == "prepare":
                return {"packages_sha256": prepare(root)}
            if stage == "run":
                return run(root)
            return evaluate(root, options.output)
        except (ValueError, KeyError, OSError) as exc:
            write_json(root / "result/failure.json", {"mode": "blind", "stage": stage, "status": "incomplete",
                                                     "reason": str(exc), "required": len(PRODUCTS)})
            raise
