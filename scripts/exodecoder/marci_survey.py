import csv
import re
import xml.etree.ElementTree as ET
from itertools import combinations, product
from pathlib import Path
from urllib.error import HTTPError, URLError

import numpy as np

from .artifacts import digest, read_json, write_json
from .marci_archive import Archive, BudgetExceeded, OUTPUT_RESERVE, exclusive_operation, stored_bytes
from .marci_pilot import ARCHIVE, DISK_MIN, PHASES, PRODUCT, SECTOR_MIN, SECTORS, SHAPE, decode_tiff, integrate
from .marci_pilot import below_coverage, latitude_cells, read_label


YEARS = (29, 30)
SEASONS = (0, 90, 180, 270)
# P/B/G contain MY29–30. The first D collection supplies the upper boundary check.
SUBPHASES = tuple(
    f"{prefix}{number:02d}"
    for prefix, numbers in (("P", range(1, 23)), ("B", (*range(1, 13), *range(16, 23))),
                            ("G", range(1, 24)), ("D", (1,)))
    for number in numbers
)
SWATH = re.compile(r"(?:[\w/]+/)?[A-Z]\d{2}_(\d{5,6})_\d{4}_M[A-Z]_\d{2}[NS]\d{3}[EW]\.IMG", re.I)


def parse_index(text, subphase):
    rows = []
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = re.fullmatch(rf"\s*{subphase}_?day(\d+)\s+(\d+)\s+([0-9.]+)\s*", line)
        if not match:
            raise ValueError(f"{subphase}: unrecognized solar longitude index row {line!r}")
        day, year, longitude = int(match[1]), int(match[2]), float(match[3])
        if not 0 <= longitude <= 360:
            raise ValueError(f"{subphase}: invalid solar longitude {longitude}")
        name = f"{subphase}_day{day:02d}_band0004"
        if name != PRODUCT:
            rows.append({"product": name, "mars_year": year, "solar_longitude_deg": longitude % 360})
    return rows


def rank_slot(rows, year, center, side):
    ranked = []
    for row in rows:
        offset = (row["solar_longitude_deg"] - center + 180) % 360 - 180
        inside = -15 <= offset < 0 if side < 0 else 0 <= offset <= 15
        if row["mars_year"] == year and inside:
            ranked.append((round(abs(offset - 8 * side), 9), row["product"], row))
    return sorted(ranked, key=lambda match: match[:2])


def pick_slot(rows, year, center, side, lookup):
    nearest = []
    for distance, _, row in rank_slot(rows, year, center, side):
        if nearest and distance != nearest[0][0]:
            break
        details = lookup(row["product"])
        if details:
            nearest.append((distance, details["start_utc"], details["lidvid"], row | details))
    return min(nearest, key=lambda match: match[:3])[-1] if nearest else {}


def source_orbits(text):
    swaths = [line.strip() for line in text.splitlines() if line.strip()]
    matches = [SWATH.fullmatch(swath) for swath in swaths]
    if not 1 <= len(matches) <= 13 or any(not match for match in matches):
        raise ValueError("the .list does not contain a valid set of source swaths")
    orbits = sorted({int(match[1]) for match in matches})
    if len(orbits) != len(matches):
        raise ValueError("the .list repeats a source orbit")
    return swaths, orbits


def probe_mosaic(root, archive, rejected, name):
    directory = f"data/data_{name[:3]}"
    prefix = f"{directory}/data/band0004/{name}"
    local = f"preparation/metadata/{name}"
    try:
        label = archive.get(f"{prefix}.xml", f"{local}.xml") | {"path": f"{local}.xml"}
    except HTTPError as error:
        if error.code != 404:
            raise
        rejected[name] = "band4_label_absent"
        return None
    try:
        values, lidvid, _ = read_label(root / label["path"], name)
    except (ValueError, KeyError, ET.ParseError):
        rejected[name] = "label_mismatch"
        return None
    try:
        size, etag = archive.size(f"{prefix}.tiff")
    except HTTPError as error:
        if error.code != 404:
            raise
        rejected[name] = "tiff_absent"
        return None
    provenance = {}
    try:
        source = archive.get(f"{directory}/index/band0004/{name}.list", f"{local}.list")
        provenance["file"] = source | {"path": f"{local}.list"}
        swaths, orbits = source_orbits((root / f"{local}.list").read_text(encoding="ascii"))
        provenance.update({"swaths": swaths, "orbits": orbits})
    except HTTPError as error:
        if error.code != 404:
            raise
        provenance["reason"] = "source_list_absent"
    except ValueError as error:
        if "file" not in provenance:
            raise
        provenance["reason"] = str(error)
    return {
        "lidvid": lidvid, "start_utc": values["start_date_time"], "stop_utc": values["stop_date_time"],
        "label": label, "provenance": provenance,
        "tiff": {"relative_url": f"{prefix}.tiff", "url": f"{ARCHIVE}/{prefix}.tiff",
                 "path": f"preparation/rasters/{name}.tiff", "bytes": size, "etag": etag},
    }


def make_plan(root, archive):
    rows, indexes, missing = [], [], []
    for subphase in SUBPHASES:
        relative = f"data/data_{subphase}/index/color/{subphase}_ls.txt"
        local = f"preparation/index/{subphase}_ls.txt"
        try:
            indexes.append(archive.get(relative, local) | {"path": local})
        except HTTPError as error:
            if error.code != 404:
                raise
            missing.append(relative)
            continue
        rows.extend(parse_index((root / local).read_text(encoding="ascii"), subphase))
    if not set(YEARS) <= {row["mars_year"] for row in rows}:
        raise ValueError("solar longitude indexes do not cover the planned Mars years")

    rejected = {}

    def lookup(name):
        return probe_mosaic(root, archive, rejected, name)

    slots = []
    for position, (year, center, side) in enumerate(product(YEARS, SEASONS, (-1, 1)), 1):
        slot = {"position": position, "mars_year": year, "season_center_deg": center, "target_offset_deg": 8 * side}
        match = pick_slot(rows, year, center, side, lookup)
        slots.append(slot | match if match else slot | {"reason": "no_matching_band4_metadata"})
    return {
        "mode": "development", "band_nm": 653, "archive": ARCHIVE, "indexes": indexes,
        "missing_indexes": missing, "metadata_exclusions": rejected, "slots": slots,
        "geometry": {"observer_lat_deg": 0, "sun_lat_deg": 0, "phase_angle_deg": 0,
                     "longitudes_east_deg": list(PHASES), "disk_min": DISK_MIN, "sector_min": SECTOR_MIN},
        "estimate": estimate_plan(root, archive, slots),
    }


def estimate_plan(root, archive, slots):
    tiff_bytes = sum(slot.get("tiff", {}).get("bytes") or 0 for slot in slots)
    return {
        "tiff_bytes": tiff_bytes, "metadata_transfer_bytes": archive.state["charged_bytes"],
        "total_transfer_bytes": archive.state["charged_bytes"] + tiff_bytes,
        "peak_additional_disk_bytes": stored_bytes(root) + tiff_bytes + OUTPUT_RESERVE,
        "network_limit_bytes": archive.limit, "disk_limit_bytes": archive.limit,
        "unknown_tiff_sizes": [slot["product"] for slot in slots
                               if slot.get("tiff") and slot["tiff"]["bytes"] is None],
    }


def checked_plan(root, expected_sha=None):
    plan_path = root / "plan.json"
    actual_sha = digest(plan_path)
    if read_json(root / "plan-receipt.json")["sha256"] != actual_sha or expected_sha not in (None, actual_sha):
        raise ValueError("plan SHA-256 differs from the frozen plan")
    return read_json(plan_path), actual_sha


def fetch(root, archive, plan, plan_sha):
    pending = {}
    for slot in plan["slots"]:
        tiff = slot.get("tiff")
        if tiff and tiff["bytes"] and tiff["path"] not in archive.state["files"]:
            pending[tiff["path"]] = tiff["bytes"]
    # Enforce the announced budget before any raster request. During resume the
    # store also checks each actual response and all previous transfer charges.
    refusal = None
    try:
        archive.check_budget(sum(pending.values()))
    except BudgetExceeded as error:
        refusal = str(error)
    rows = []
    for slot in plan["slots"]:
        tiff = slot.get("tiff")
        receipt = {"position": slot["position"]}
        if not tiff:
            receipt["reason"] = slot["reason"]
        elif tiff["bytes"] is None:
            receipt["reason"] = "unknown_tiff_size"
        elif refusal and tiff["path"] in pending:
            receipt["reason"] = refusal
        else:
            try:
                receipt["file"] = archive.get(tiff["relative_url"], tiff["path"], tiff["bytes"], tiff["etag"])
            except (OSError, ValueError, URLError) as error:
                receipt["reason"] = str(error)
        rows.append(receipt)
    result = {"plan_sha256": plan_sha, "charged_bytes": archive.state["charged_bytes"], "rows": rows}
    write_json(root / "download.json", result)
    return result


def measure_mask(valid):
    rows = integrate(None, valid)
    failures = [
        {"observer_lon_east_deg": row["observer_lon_east_deg"], "components": below_coverage(row)}
        for row in rows if row["status"] != "accepted"
    ]
    latitude, area = latitude_cells(valid.shape[0])
    bands = np.minimum((np.rint((latitude + 90) * 10).astype(int)) // 100, 17)
    missing_per_row = valid.shape[1] - np.count_nonzero(valid, axis=1)
    full_area = np.bincount(bands, weights=area * valid.shape[1])
    missing_area = np.bincount(bands, weights=area * missing_per_row)
    belts = [
        {"south_deg": 10 * index - 90, "north_deg": 10 * index - 80,
         "spherical_area_sr": float(total), "missing_spherical_area_sr": float(missing),
         "missing_fraction": float(missing / total)}
        for index, (total, missing) in enumerate(zip(full_area, missing_area, strict=True))
    ]
    return rows, belts, failures


def choose_set(eligible):
    for group in combinations(sorted(eligible, key=lambda row: row["position"]), 4):
        if all(set(first["source_orbits"]).isdisjoint(second["source_orbits"])
               for first, second in combinations(group, 2)):
            return {"training": [row["lidvid"] for row in group[:3]], "control": group[3]["lidvid"]}
    return None


def verify_input(root, path, info):
    local = root / path
    if local.stat().st_size != info["bytes"] or digest(local) != info["sha256"]:
        raise ValueError(f"saved input differs from its manifest: {path}")
    return local


def export_csv(path, rows):
    fields = list(rows[0]) if rows else ["position"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_report(path, result, coverages, belts):
    seen = result["candidates"]
    measured = [row for row in seen if "accepted_views" in row]
    accepted = [row for row in seen if row["status"] == "eligible"]
    incomplete = [row for row in seen if row["status"] == "untested"]
    reason = {"selected": "Найден независимый набор из трёх обучающих и одной контрольной мозаики.",
              "insufficient_eligible": "В проверенной выборке пригодных мозаик меньше четырёх.",
              "overlapping_orbits": "Пригодные мозаики не образуют четвёрку без общих исходных орбит."}
    lines = [
        "# Марс · обзор покрытия MARCI на 653 нм", "",
        "Режим `development`. Судим о проекционной площади по бинарным маскам, "
        "с геометрией пилота и порогами ≥95% для диска и ≥90% для каждого квадранта во всех 24 ракурсах.", "",
        "Проекционная площадь измеряется в единицах квадрата радиуса Марса. "
        "Площадь широтных поясов на единичной сфере дана в стерадианах.", "",
        f"**{reason[result['decision']]}** Проверено покрытие у {len(measured)} из {len(seen)} сезонных позиций. "
        f"Пригодны {len(accepted)}, не проверены {len(incomplete)}. Вывод ограничен зафиксированной выборкой.", "",
        "| Год Марса | Центр сезона по Ls | Проверено | Пригодно | Диапазон покрытия диска |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for year, season in product(YEARS, SEASONS):
        group = [row for row in measured if row["mars_year"] == year and row["season_center_deg"] == season]
        positions = {row["position"] for row in group}
        per_phase = [row["disk_coverage"] for row in coverages if row["position"] in positions]
        coverage = f"{min(per_phase):.2%}–{max(per_phase):.2%}" if per_phase else "—"
        lines.append(f"| {year} | {season}° | {len(group)} | {sum(row['status'] == 'eligible' for row in group)} | "
                     f"{coverage} |")
    lines += ["", "| Мозаика | Ls | Прошедшие ракурсы | Минимум покрытия диска | Причина |",
              "| --- | ---: | ---: | ---: | --- |"]
    for row in seen:
        minimum = f"{row['min_coverage']['disk']:.2%}" if "min_coverage" in row else "—"
        solar = f"{row['solar_longitude_deg']:.2f}°" if "solar_longitude_deg" in row else "—"
        name = row.get("product", f"Позиция {row['position']}")
        diagnosis = row.get("reason", "Прошла отбор")
        lines.append(f"| {name} | {solar} | {row.get('accepted_views', '—')} | {minimum} | {diagnosis} |")
    if coverages:
        grouped = {component: sum(row[f"{component}_coverage"] < (DISK_MIN if component == "disk" else SECTOR_MIN)
                                  for row in coverages) for component in ("disk", *SECTORS)}
        worst = max(belts, key=lambda row: row["missing_fraction"])
        lines += ["", "Число ракурсов ниже порога по компонентам "
                  + ", ".join(f"{key} — {value}" for key, value in grouped.items()) + ".",
                  f"Максимальная доля пропущенной сферической площади {worst['missing_fraction']:.2%} "
                  f"в широтном поясе {worst['south_deg']}…{worst['north_deg']}° "
                  f"мозаики {worst['product']}. Полные проекционные и широтные ряды приведены в CSV."]
    if result["roles"]:
        lines += ["", "Контрольная мозаика `" + result["roles"]["control"] + "`. Роли и орбиты записаны в манифесте."]
    lines += ["", "Для повтора используйте локальный манифест и сохранённые входы.",
              "", "```powershell", r".\.venv\Scripts\python.exe -m exodecoder mars-marci-survey analyse", "```", ""]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def survey_measurements(root, plan, plan_sha, download):
    if download["plan_sha256"] != plan_sha:
        raise ValueError("downloads do not belong to the frozen plan")
    for index in plan["indexes"]:
        verify_input(root, index["path"], index)
    receipts = {item["position"]: item for item in download["rows"]}
    rows, belts, candidates = [], [], []
    for slot in plan["slots"]:
        description = {key: value for key, value in slot.items()
                       if key in {"position", "mars_year", "season_center_deg", "solar_longitude_deg", "product",
                                  "lidvid", "start_utc", "stop_utc"}}
        receipt = receipts[slot["position"]]
        if "file" not in receipt:
            candidates.append(description | {"status": "untested", "reason": receipt["reason"]})
            continue
        verify_input(root, slot["label"]["path"], slot["label"])
        if (receipt["file"]["url"] != slot["tiff"]["url"]
                or receipt["file"]["bytes"] != slot["tiff"]["bytes"]):
            raise ValueError(f"{slot['product']}: raster receipt does not match the plan")
        verify_input(root, slot["tiff"]["path"], receipt["file"])
        provenance = slot["provenance"]
        if "file" in provenance:
            verify_input(root, provenance["file"]["path"], provenance["file"])
        try:
            valid = decode_tiff(root / slot["tiff"]["path"]) != 0
            if valid.shape != SHAPE:
                raise ValueError("MARCI TIFF shape differs from its scientific label")
        except (ValueError, OSError, KeyError) as error:
            candidates.append(description | {"status": "untested", "reason": str(error)})
            continue
        phase_rows, latitude_rows, failures = measure_mask(valid)
        rows.extend(description | row for row in phase_rows)
        belts.extend(description | row for row in latitude_rows)
        description |= {
            "accepted_views": len(phase_rows) - len(failures), "failed_views": failures,
            "min_coverage": {name: min(row[f"{name}_coverage"] for row in phase_rows) for name in ("disk", *SECTORS)},
            "source_orbits": provenance.get("orbits", []), "source_swaths": provenance.get("swaths", []),
            "raster": receipt["file"] | {"path": slot["tiff"]["path"]},
        }
        reasons = []
        if failures:
            reasons.append("ниже порога покрытия")
        if "reason" in provenance:
            reasons.append(f"не подтверждено происхождение ({provenance['reason']})")
        candidates.append(description | ({"status": "rejected", "reason": ", ".join(reasons)}
                                         if reasons else {"status": "eligible"}))

    return rows, belts, candidates


def analyse(root, output=None):
    plan, plan_sha = checked_plan(root)
    download = read_json(root / "download.json")
    rows, belts, candidates = survey_measurements(root, plan, plan_sha, download)

    eligible = [row for row in candidates if row["status"] == "eligible"]
    roles = choose_set(eligible)
    decision = "selected" if roles else ("insufficient_eligible" if len(eligible) < 4 else "overlapping_orbits")
    result = {"mode": "development", "plan_sha256": plan_sha, "band_nm": plan["band_nm"],
              "geometry": plan["geometry"], "decision": decision, "roles": roles, "candidates": candidates}
    output = output or root / "result"
    output.mkdir(parents=True, exist_ok=True)
    export_csv(output / "coverage.csv", rows)
    export_csv(output / "latitudes.csv", belts)
    write_json(output / "selection.json", result)
    write_report(output / "report.md", result, rows, belts)
    return {"decision": decision, "eligible": len(eligible), "measured": len(rows) // len(PHASES),
            "positions": len(candidates), "roles": roles}


def add_arguments(parser):
    parser.add_argument("--root", type=Path, default=Path("data/mars-marci-coverage-survey"))
    actions = parser.add_subparsers(dest="marci_survey_action", required=True)
    actions.add_parser("plan")
    actions.add_parser("fetch").add_argument("--plan-sha256", required=True)
    actions.add_parser("analyse").add_argument("--output", type=Path)


def execute(options):
    root = options.root.resolve()
    with exclusive_operation(root):
        if options.marci_survey_action == "plan":
            if (root / "plan-receipt.json").exists():
                plan, sha = checked_plan(root)
            else:
                plan = make_plan(root, Archive(root))
                sha = write_json(root / "plan.json", plan)
                write_json(root / "plan-receipt.json", {"sha256": sha})
            return {"plan_sha256": sha, "candidates": sum("tiff" in slot for slot in plan["slots"]), **plan["estimate"]}
        if options.marci_survey_action == "fetch":
            plan, sha = checked_plan(root, options.plan_sha256)
            receipt = fetch(root, Archive(root), plan, sha)
            return {"charged_bytes": receipt["charged_bytes"], "received": sum("file" in row for row in receipt["rows"]),
                    "unavailable": [row for row in receipt["rows"] if "reason" in row]}
        return analyse(root, options.output)
