import csv
import os
from collections import defaultdict, deque
from itertools import combinations, groupby, zip_longest
from pathlib import Path
from urllib.error import HTTPError

from . import marci_survey as survey
from .artifacts import digest, encoded, hexdigest, read_json, write_json
from .marci_archive import Archive, exclusive_operation


ROOT = Path("data/mars-marci-equinox-coverage-extension")
BASELINE = Path("data/mars-marci-coverage-survey")
LIMIT_BYTES = 96 * 1024**2
CENTERS = (0, 180)
# PDS4 V2 bundle inventory ends at K11 and omits B13–B15.
SUBPHASES = survey.SUBPHASES + tuple(
    f"{prefix}{number:02d}"
    for prefix, first, last in (("D", 2, 22), ("F", 1, 23), ("J", 1, 22), ("K", 1, 11))
    for number in range(first, last + 1)
)
BASELINE_OUTPUTS = ("selection.json", "coverage.csv", "latitudes.csv")


def baseline_snapshot(baseline):
    plan, plan_sha = survey.checked_plan(baseline)
    replay_path = baseline / "result/replay.json"
    replay = read_json(replay_path)
    if replay["plan_sha256"] != plan_sha:
        raise ValueError("the baseline replay uses a different MARCI plan")
    fingerprints = {"plan.json": plan_sha, "result/replay.json": digest(replay_path)}
    for name in BASELINE_OUTPUTS:
        relative = f"result/{name}"
        fingerprints[relative] = digest(baseline / relative)
        if fingerprints[relative] != replay["byte_identical_outputs"][name]:
            raise ValueError(f"{relative} differs from the baseline replay")
    result = read_json(baseline / "result/selection.json")
    if (result["plan_sha256"] != plan_sha or result["geometry"] != plan["geometry"]
            or result["band_nm"] != 653 or result["roles"] is not None):
        raise ValueError("the baseline survey differs from the MARCI coverage protocol")
    return plan, result, fingerprints


def old_pool(baseline, plan, result):
    slots = {slot["position"]: slot for slot in plan["slots"]}
    if list(slots) != list(range(1, 17)) or [row["position"] for row in result["candidates"]] != list(slots):
        raise ValueError("the baseline MARCI positions are incomplete or out of order")
    candidates = []
    for candidate in result["candidates"]:
        slot = slots[candidate["position"]]
        source = slot.get("provenance", {}).get("file")
        if candidate["status"] == "eligible":
            if not source or not candidate.get("raster"):
                raise ValueError("the baseline eligible mosaic has no provenance or raster receipt")
            local = survey.verify_input(baseline, source["path"], source)
            swaths, orbits = survey.source_orbits(local.read_text(encoding="ascii"))
            if orbits != candidate["source_orbits"] or swaths != candidate["source_swaths"]:
                raise ValueError("the baseline MARCI orbits changed")
            raster = candidate["raster"]
            if slot["tiff"]["path"] != raster["path"] or slot["tiff"]["url"] != raster["url"]:
                raise ValueError("the baseline MARCI raster differs from its plan")
            survey.verify_input(baseline, slot["label"]["path"], slot["label"])
            survey.verify_input(baseline, raster["path"], raster)
        candidates.append(candidate | {"series": "baseline", "source_list": source,
                                       "label": slot.get("label")})
    eligible = [row for row in candidates if row["status"] == "eligible"]
    if len(eligible) != 2 or not set(eligible[0]["source_orbits"]).isdisjoint(eligible[1]["source_orbits"]):
        raise ValueError("the extension expects two compatible baseline candidates")
    return candidates


def catalog_indexes(root, archive, baseline, first_plan):
    existing = {Path(index["path"]).stem[:3]: index for index in first_plan["indexes"]}
    rows, indexes, missing = [], [], []
    for subphase in SUBPHASES:
        relative = f"data/data_{subphase}/index/color/{subphase}_ls.txt"
        local = f"preparation/index/{subphase}_ls.txt"
        if subphase in existing:
            index = existing[subphase]
            path = survey.verify_input(baseline, index["path"], index)
            indexes.append(index | {"series": "baseline"})
        else:
            try:
                index = archive.get(relative, local) | {"path": local}
            except HTTPError as error:
                if error.code not in (403, 404):
                    raise
                missing.append({"url": f"{survey.ARCHIVE}/{relative}", "status": error.code})
                continue
            path = root / local
            indexes.append(index | {"series": "extension"})
        rows.extend(survey.parse_index(path.read_text(encoding="ascii"), subphase))
    return rows, indexes, missing


def product_candidates(entries, lookup):
    for _, distance_group in groupby(sorted(entries, key=lambda item: item[:2]), lambda item: item[0]):
        available = []
        for _, name, row in distance_group:
            detail = lookup(name)
            if detail:
                available.append(row | detail)
        yield from sorted(available, key=lambda item: (item["start_utc"], item["lidvid"]))


def equinox_slots(rows, excluded, lookup, known_intervals=()):
    products = {}
    for row in rows:
        name = row["product"]
        if name in excluded:
            continue
        if name in products and products[name] != row:
            raise ValueError(f"contradictory solar longitude entries: {name}")
        products[name] = row
    used_intervals = set(known_intervals)
    queues = []
    for center in CENTERS:
        by_year = defaultdict(list)
        for row in products.values():
            distance = abs((row["solar_longitude_deg"] - center + 180) % 360 - 180)
            if distance <= 15:
                by_year[row["mars_year"]].append((round(distance, 9), row["product"], row))
        turns = deque(iter(product_candidates(by_year[year], lookup)) for year in sorted(by_year))
        chosen = []
        while turns and len(chosen) < 6:
            turn = turns.popleft()
            for candidate in turn:
                interval = (candidate["start_utc"], candidate["stop_utc"])
                if interval not in used_intervals:
                    used_intervals.add(interval)
                    chosen.append(candidate | {"season_center_deg": center})
                    turns.append(turn)
                    break
        queues.append(chosen)
    return [candidate | {"position": position}
            for position, candidate in enumerate(
                (item for pair in zip_longest(*queues) for item in pair if item is not None), 17
            )]


def make_plan(root, baseline, archive):
    first_plan, result, fingerprints = baseline_snapshot(baseline)
    old_pool(baseline, first_plan, result)
    rows, indexes, missing = catalog_indexes(root, archive, baseline, first_plan)
    rejected = {}

    def lookup(name):
        return survey.probe_mosaic(root, archive, rejected, name)

    slots = equinox_slots(
        rows, {slot["product"] for slot in first_plan["slots"] if "product" in slot}, lookup,
        {(slot["start_utc"], slot["stop_utc"]) for slot in first_plan["slots"] if "start_utc" in slot},
    )
    unfilled = {str(center): 6 - sum(row["season_center_deg"] == center for row in slots) for center in CENTERS}
    return {
        "mode": "development", "band_nm": 653, "archive": survey.ARCHIVE, "geometry": first_plan["geometry"],
        "baseline": {"root": Path(os.path.relpath(baseline, root)).as_posix(), "sha256": fingerprints,
                     "positions": [slot["position"] for slot in first_plan["slots"]]},
        "equinox_centers_deg": list(CENTERS), "max_distance_deg": 15, "max_per_equinox": 6,
        "indexes": indexes, "missing_indexes": missing, "metadata_exclusions": rejected,
        "unfilled_positions": unfilled,
        **({"unfilled_reason": "no_matching_band4_metadata"} if any(unfilled.values()) else {}),
        "slots": slots, "estimate": survey.estimate_plan(root, archive, slots),
    }


def selection(candidates):
    eligible = [row for row in candidates if row["status"] == "eligible"]
    roles = survey.choose_set(eligible)
    conflicts = []
    for first, second in combinations(eligible, 2):
        shared = sorted(set(first["source_orbits"]) & set(second["source_orbits"]))
        if shared:
            conflicts.append({"positions": [first["position"], second["position"]], "orbits": shared})
    decision = "selected" if roles else ("insufficient_eligible" if len(eligible) < 4 else "overlapping_orbits")
    selected = []
    if roles:
        by_lidvid = {row["lidvid"]: row for row in eligible}
        selected = [by_lidvid[lidvid] | {"role": role}
                    for role, lidvids in (("training", roles["training"]), ("control", [roles["control"]]))
                    for lidvid in lidvids]
    return {"decision": decision, "roles": roles, "selected_mosaics": selected, "orbit_conflicts": conflicts,
            "eligible_count": len(eligible)}


def read_table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def report(path, result):
    status_text = {
        "selected": "Найдены три обучающие мозаики и одна контрольная с попарно непересекающимися орбитами.",
        "insufficient_eligible": "В объединённой выборке пригодных мозаик меньше четырёх.",
        "overlapping_orbits": "Пригодные мозаики не образуют четвёрку без пересечений исходных орбит.",
    }
    new = [row for row in result["candidates"] if row["series"] == "extension"]
    measured = [row for row in new if "accepted_views" in row]
    eligible = [row for row in new if row["status"] == "eligible"]
    lines = [
        "# Марс · добор покрытия у равноденствий", "",
        f"**{status_text[result['decision']]}** Режим `development`.", "",
        f"Из {len(new)} новых позиций измерены {len(measured)}, допущены {len(eligible)}. "
        f"Первый обзор добавил две пригодные мозаики. Учтённый трафик добора "
        f"{result['charged_bytes'] / 1024**2:.2f} МиБ при лимите {LIMIT_BYTES / 1024**2:.0f} МиБ. "
        "Порог применяется к каждому из 24 ракурсов по прежней геометрии, "
        "≥95% для диска и ≥90% для каждого квадранта.", "",
        "| Позиция | Мозаика | Год Марса | Ls | Ракурсы | Диск, мин. | Причина |",
        "| ---: | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in new:
        minimum = f"{row['min_coverage']['disk']:.2%}" if "min_coverage" in row else "—"
        lines.append(f"| {row['position']} | {row['product']} | {row['mars_year']} | "
                     f"{row['solar_longitude_deg']:.2f}° | {row.get('accepted_views', '—')} | {minimum} | "
                     f"{row.get('reason', 'Прошла отбор')} |")
    if result["selected_mosaics"]:
        lines += ["", "| Роль | Позиция | Мозаика | Исходные орбиты |",
                  "| --- | ---: | --- | --- |"]
        for row in result["selected_mosaics"]:
            role = "Контроль" if row["role"] == "control" else "Обучение"
            orbits = ", ".join(map(str, row["source_orbits"]))
            lines.append(f"| {role} | {row['position']} | {row['product']} | {orbits} |")
    if result["orbit_conflicts"]:
        lines += ["", "Конфликты пригодных позиций по орбитам."]
        lines.extend(f"- Позиции {a} и {b}, общие орбиты {', '.join(map(str, conflict['orbits']))}."
                     for conflict in result["orbit_conflicts"] for a, b in [conflict["positions"]])
    lines += ["", "Детализация неудачных фаз и пропусков по широте сохранена в таблицах. "
                    "Каждая контрольная мозаика представляет один сол в данной геометрии.", "",
              "Повтор из корня проекта в PowerShell.", "",
              "```powershell", r".\.venv\Scripts\python.exe -m exodecoder mars-marci-equinox analyse",
              "```", ""]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def analyse(root, output=None):
    plan, plan_sha = survey.checked_plan(root)
    download_path = root / "download.json"
    if not download_path.exists():
        raise ValueError("the MARCI download pass has no complete receipt")
    receipt_sha = digest(download_path)
    closed_path = root / "close-receipt.json"
    closed = read_json(closed_path) if closed_path.exists() else None
    if closed and (closed["plan_sha256"] != plan_sha or closed["download_sha256"] != receipt_sha):
        raise ValueError("the closed MARCI study has a different plan or download receipt")
    received = read_json(download_path)
    if [row["position"] for row in received["rows"]] != [row["position"] for row in plan["slots"]]:
        raise ValueError("the MARCI download pass has not classified every planned position")

    baseline = (root / plan["baseline"]["root"]).resolve()
    old_plan, old_result, fingerprints = baseline_snapshot(baseline)
    if fingerprints != plan["baseline"]["sha256"] or old_plan["geometry"] != plan["geometry"]:
        raise ValueError("the baseline MARCI survey differs from the frozen extension plan")
    old = old_pool(baseline, old_plan, old_result)
    for index in plan["indexes"]:
        if index["series"] == "baseline":
            survey.verify_input(baseline, index["path"], index)
    new_plan = plan | {"indexes": [index for index in plan["indexes"] if index["series"] == "extension"]}
    new_coverage, new_latitudes, measured = survey.survey_measurements(root, new_plan, plan_sha, received)
    slots = {row["position"]: row for row in plan["slots"]}
    new = [row | {"series": "extension", "source_list": slots[row["position"]]["provenance"].get("file"),
                  "label": slots[row["position"]]["label"]} for row in measured]
    candidates = old + new
    result = {
        "mode": "development", "band_nm": plan["band_nm"], "geometry": plan["geometry"],
        "plan_sha256": plan_sha, "download_sha256": receipt_sha, "charged_bytes": received["charged_bytes"],
        "input_roots": {"baseline": plan["baseline"]["root"], "extension": "."},
        "unfilled_positions": plan["unfilled_positions"], "candidates": candidates, **selection(candidates),
    }
    seal = {"plan_sha256": plan_sha, "download_sha256": receipt_sha, "selection_sha256": hexdigest(encoded(result))}
    if closed is not None and closed != seal:
        raise ValueError("the repeated MARCI selection differs from the closed decision")
    output = output or root / "result"
    output.mkdir(parents=True, exist_ok=True)
    survey.export_csv(output / "coverage.csv", read_table(baseline / "result/coverage.csv") + new_coverage)
    survey.export_csv(output / "latitudes.csv", read_table(baseline / "result/latitudes.csv") + new_latitudes)
    write_json(output / "selection.json", result)
    report(output / "report.md", result)
    if closed is None:
        write_json(closed_path, seal)
    return {"decision": result["decision"], "eligible": result["eligible_count"],
            "new_measured": sum("accepted_views" in row for row in new), "roles": result["roles"]}


def add_arguments(parser):
    parser.add_argument("--root", type=Path, default=ROOT)
    actions = parser.add_subparsers(dest="marci_equinox_action", required=True)
    actions.add_parser("plan").add_argument("--baseline", type=Path, default=BASELINE)
    actions.add_parser("fetch").add_argument("--plan-sha256", required=True)
    actions.add_parser("analyse").add_argument("--output", type=Path)


def execute(options):
    root = options.root.resolve()
    with exclusive_operation(root):
        if options.marci_equinox_action == "plan":
            baseline = options.baseline.resolve()
            if baseline == root:
                raise ValueError("use a separate root for the MARCI extension")
            if (root / "plan-receipt.json").exists():
                plan, sha = survey.checked_plan(root)
                if (root / plan["baseline"]["root"]).resolve() != baseline:
                    raise ValueError("the frozen plan refers to a different baseline MARCI survey")
            else:
                plan = make_plan(root, baseline, Archive(root, limit=LIMIT_BYTES))
                sha = write_json(root / "plan.json", plan)
                write_json(root / "plan-receipt.json", {"sha256": sha})
            return {"plan_sha256": sha, "candidates": len(plan["slots"]), **plan["estimate"]}
        if options.marci_equinox_action == "fetch":
            plan, sha = survey.checked_plan(root, options.plan_sha256)
            if (root / "close-receipt.json").exists():
                seal = read_json(root / "close-receipt.json")
                if seal["plan_sha256"] != sha or seal["download_sha256"] != digest(root / "download.json"):
                    raise ValueError("the closed MARCI study has a different plan or download receipt")
                receipt = read_json(root / "download.json")
            else:
                receipt = survey.fetch(root, Archive(root, limit=LIMIT_BYTES), plan, sha)
            return {"charged_bytes": receipt["charged_bytes"],
                    "received": sum("file" in row for row in receipt["rows"]),
                    "unavailable": [row for row in receipt["rows"] if "reason" in row]}
        return analyse(root, options.output)
