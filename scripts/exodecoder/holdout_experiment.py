"""Staged, explicitly blinded or development evaluation of one EPIC block."""

import csv
import json
import secrets
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from . import epic_data, holdout_data as data, holdout_role as role, sector_forward
from .artifacts import digest, read_json


FILES = ("protocol.json", "packages.json", "roles/decoder/input.json", "roles/decoder/result/forecast.json",
         "roles/interpreter/input.json", "roles/interpreter/result/interpretation.json")


def keep(root, path, value):
    return sector_forward.keep(root / path, value)


def verify_code(protocol):
    for name, stamp in protocol["science_sha256"].items():
        if digest(Path(__file__).with_name(name)) != stamp:
            raise ValueError(f"{name}: implementation differs from the preregistered version")


def identifiers(root, rows):
    path = root / "private" / "bindings.json"
    if path.exists():
        return read_json(path)
    document = {"longitude_origin_rad": 2 * np.pi * secrets.randbelow(2**32) / 2**32,
                "ids": {row["id"]: secrets.token_hex(16) for row in rows}}
    keep(root, "private/bindings.json", document)
    return document


def seal(root):
    protocol = read_json(root / "protocol.json")
    verify_code(protocol)
    start = datetime.fromisoformat(protocol["start_utc"])
    bindings = identifiers(root, protocol["rows"])
    phi = bindings["longitude_origin_rad"]
    training, control, closed, missing = [], [], [], []
    for row in protocol["rows"]:
        granule_name = row["id"]
        record = read_json(root / "private" / "records" / f"{granule_name}.json")
        if record["source"] != row or record["protocol_sha256"] != digest(root / "protocol.json"):
            raise ValueError("the prepared record differs from its manifest")
        if "excluded" in record:
            missing.append({"source": granule_name, "reason": record["excluded"]})
            continue
        bands = [record["bands"][str(nm)] for nm in data.CHANNELS]
        turns = [(datetime.fromisoformat(band["utc"]) - start).total_seconds() / epic_data.DAY for band in bands]
        if not all(row["block"] <= t < row["block"] + 1 for t in turns):
            missing.append({"source": granule_name, "reason": "one passband time falls outside its block"})
            continue
        usable = all(band["y"] is not None for band in bands)
        if not usable:
            missing.append({"source": granule_name, "reason": "at least one band has incomplete photometry"})
        if row["block"] < 3 and not usable:
            continue
        key = bindings["ids"][granule_name]
        for channel, (band, turn) in enumerate(zip(bands, turns, strict=True)):
            q = role.rotate(np.sum(band["q"], axis=0), phi)
            common = {"id": key, "channel": channel, "t": turn, "q": q.tolist()}
            if row["block"] < 3:
                training.append({**common, "day": row["block"], "y": band["y"]})
            else:
                control.append({**common, "sector_q": role.rotate(band["q"], phi).tolist()})
                closed.append({"id": key, "channel": channel, "paired_usable": usable,
                               "disk": band["y"], "sectors": band["observed"]})
    for channel in (0, 1):
        epic_data.check_coverage([(row["t"] * epic_data.DAY, row["day"]) for row in training
                                  if row["channel"] == channel], (0, 1, 2), "holdout training")
    if not control:
        raise ValueError("insufficient_data: no accepted control geometry")
    allowed = {"training": training, "control": control}
    allowed_sha = keep(root, "roles/decoder/input.json", allowed)
    closed_sha = keep(root, "private/control.json", {"observations": closed, "excluded": missing})
    return keep(root, "packages.json", {"allowed_sha256": allowed_sha, "closed_sha256": closed_sha,
                "bindings_sha256": digest(root / "private" / "bindings.json")})


def run(root, mode, image):
    protocol = read_json(root / "protocol.json")
    verify_code(protocol)
    packages = read_json(root / "packages.json")
    input_path = root / "roles" / "decoder" / "input.json"
    if digest(input_path) != packages["allowed_sha256"]:
        raise ValueError("the allowed input was altered")
    decoder_result = "roles/decoder/result/forecast.json"
    if mode == "blind":
        from . import holdout_docker

        proof = holdout_docker.run_role(root, image, "decoder", "forecast", "forecast.json")
    else:
        keep(root, decoder_result, role.forecast(read_json(input_path)))
        proof = {}
    keep(root, "roles/interpreter/input.json", read_json(root / decoder_result))
    if mode == "blind":
        proof.update(holdout_docker.run_role(root, image, "interpreter", "interpret", "interpretation.json"))
        keep(root, "isolation.json", proof)
    else:
        keep(root, "roles/interpreter/result/interpretation.json",
             role.interpret(read_json(root / "roles/interpreter/input.json")))
    stamps = {name: digest(root / name) for name in FILES}
    if mode == "blind":
        stamps["isolation.json"] = digest(root / "isolation.json")
    receipt = {"mode": mode, "artifacts": stamps, "image": image if mode == "blind" else None}
    keep(root, "freeze.json", receipt)
    return receipt


def checked_freeze(root):
    path = root / "freeze.json"
    if not path.is_file():
        raise ValueError("forecast and interpretation must be frozen before opening the control")
    receipt = read_json(path)
    mode = receipt["mode"]
    expected = set(FILES)
    if mode == "blind":
        expected.add("isolation.json")
    if mode not in ("blind", "development") or set(receipt["artifacts"]) != expected:
        raise ValueError("the holdout freeze is incomplete")
    for path, stamp in receipt["artifacts"].items():
        if digest(root / path) != stamp:
            raise ValueError(f"frozen holdout artifact changed: {path}")
    if mode == "blind":
        proof = read_json(root / "isolation.json")
        for name in ("decoder", "interpreter"):
            test = proof[name]
            flags = ("allowed_read", "control_blocked", "network_blocked", "network_positive", "control_positive")
            if (not all(test[flag] for flag in flags) or test["image"] != receipt["image"]
                    or test["input_sha256"] != receipt["artifacts"][f"roles/{name}/input.json"]):
                raise ValueError(f"{name}: the isolated profile no longer matches the frozen input")
    return receipt


def evaluate(root):
    receipt = checked_freeze(root)
    packages = read_json(root / "packages.json")
    path = root / "private" / "control.json"
    if packages["closed_sha256"] != digest(path):
        raise ValueError("the validator's closed control has changed")
    keep(root, "control-opened.json", {"freeze_sha256": digest(root / "freeze.json"),
                                      "control_sha256": packages["closed_sha256"]})
    closed = read_json(path)
    archived = {(row["id"], row["channel"]): row for row in closed["observations"]}
    forecasts = read_json(root / "roles/decoder/result/forecast.json")["predictions"]
    if len(archived) != len(forecasts) or set(archived) != {(row["id"], row["channel"]) for row in forecasts}:
        raise ValueError("forecast epochs differ from the final geometry package")
    rows = []
    for channel, nm in enumerate(data.CHANNELS):
        samples, times = [], []
        for prediction in forecasts:
            if prediction["channel"] != channel:
                continue
            row = archived[(prediction["id"], channel)]
            if row["paired_usable"]:
                samples.append((row["sectors"], row["disk"], prediction))
                times.append((prediction["t"] * epic_data.DAY, 4))
        try:
            epic_data.check_coverage(times, (4,), f"control {nm} nm")
        except ValueError as exc:
            rows.append({"nm": nm, "epochs": len(samples), "insufficient": str(exc)})
        else:
            rows.append({"nm": nm, "epochs": len(samples), **sector_forward.score(samples)})
    protocol = read_json(root / "protocol.json")
    day = (datetime.fromisoformat(protocol["start_utc"]) + timedelta(days=4)).date().isoformat()
    result = {"mode": receipt["mode"], "day_utc": day, "primary_nm": protocol["primary_nm"], "bands": rows,
              "excluded": closed["excluded"], "freeze_sha256": digest(root / "freeze.json")}
    keep(root, "metrics.json", result)
    report(root, result)
    return result


def report(root, result):
    path = root / "scores.csv"
    fields = ("nm", "epochs", "baseline_sector_mse", "harmonic_sector_mse", "sector_gain", "gain_percent",
              "baseline_disk_mse", "harmonic_disk_mse", "baseline_cross", "harmonic_cross")
    paragraph = [
        "# Секторный контроль EPIC на новом окне",
        "",
        f"Контрольный день — {result['day_utc']} UTC. Режим — {result['mode']}. Первичная полоса — 780 нм.",
        "",
        "| нм | Эпохи | Σ MSE однородной | Σ MSE гармоники | Выигрыш по секторам | MSE диска одн. / гарм. | Перекрёстный вклад одн. / гарм. |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv_out = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        csv_out.writeheader()
        for row in result["bands"]:
            if "insufficient" in row:
                paragraph.append(f"| {row['nm']} | {row['epochs']} | — | — | недостаточно данных | — | — |")
                csv_out.writerow({"nm": row["nm"], "epochs": row["epochs"]})
                continue
            base, harmonic = (row["models"][key] for key in role.MODELS)
            prefix = f"| {row['nm']} | {row['epochs']} | {base['sector_mse_sum']:.7g} | {harmonic['sector_mse_sum']:.7g} |"
            gain = f"{row['gain_percent']:+.1f}%" if row["gain_percent"] is not None else "—"
            paragraph.append(prefix + f" {gain} | {base['disk_mse']:.7g} / {harmonic['disk_mse']:.7g} | "
                             f"{base['cross_mse']:+.7g} / {harmonic['cross_mse']:+.7g} |")
            csv_out.writerow(dict(zip(fields, (row["nm"], row["epochs"], base["sector_mse_sum"],
                harmonic["sector_mse_sum"], row["sector_gain"], row["gain_percent"], base["disk_mse"],
                harmonic["disk_mse"], base["cross_mse"], harmonic["cross_mse"]), strict=True)))
    paragraph += ["", "## Ошибки по секторам",
                  "", "| нм | Модель | NW | NE | SW | SE |", "| ---: | --- | ---: | ---: | ---: | ---: |"]
    for row in result["bands"]:
        for name, model in row.get("models", {}).items():
            four = " | ".join(f"{value:.7g}" for value in model["sector_mse"])
            paragraph.append(f"| {row['nm']} | {name} | {four} |")
    paragraph += ["", "Положительный выигрыш соответствует снижению ошибки гармоники. Контроль состоит из одного дня.",
                  "", f"Исключённых гранул — {len(result['excluded'])}. Причины указаны в метриках.",
                  "", "[Полная оценка](metrics.json) · [Фиксация](freeze.json) · [Таблица](scores.csv)", ""]
    (root / "report.md").write_text("\n".join(paragraph), encoding="utf-8")


def add_arguments(parser):
    parser.add_argument("action", choices=("plan", "probe", "collect", "seal", "run", "evaluate", "image"))
    parser.add_argument("--output", type=Path, default=data.WORKSPACE)
    parser.add_argument("--sample", type=Path, default=sector_forward.SAMPLE)
    parser.add_argument("--max-transfer-bytes", type=int, default=0)
    parser.add_argument("--mode", choices=("blind", "development"))
    parser.add_argument("--image")


def execute(options):
    root = options.output.resolve()
    with epic_data.writer_lock(root):
        if options.action == "plan":
            result = data.plan(root)
        elif options.action == "probe":
            result = data.probe(root, options.sample.resolve(), options.max_transfer_bytes)
            if not result["matched_local"]:
                raise ValueError("the captured range pilot did not match the local reference")
        elif options.action == "collect":
            result = data.collect(root, options.max_transfer_bytes)
            if result["failures"]:
                raise ValueError(f"incomplete retrieval: {result['failures']}")
        elif options.action == "seal":
            result = seal(root)
        elif options.action == "run":
            if options.mode is None:
                raise ValueError("choose a launch mode explicitly")
            result = run(root, options.mode, options.image)
        elif options.action == "image":
            from . import holdout_docker

            result = holdout_docker.build(root, options.image)
        else:
            result = evaluate(root)
    print(json.dumps(result, indent=2))
