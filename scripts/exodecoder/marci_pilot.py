import csv
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

from .artifacts import digest, write_json


PRODUCT = "B01_day01_band0004"
LIDVID = f"urn:nasa:pds:mars_mro_marci_dailyglobalmosaics_wang_2023:b01:{PRODUCT.lower()}::2.0"
ARCHIVE = "https://dwjtvz5c9xobz.cloudfront.net/mars_mro_marci_dailyglobalmosaics_wang_2023"
BUNDLE = {
    f"{PRODUCT}.tiff": ("data/band0004", 6491228, "9e5da2133eb13502912275b37ac76664b81a484369a17a18dbf247273be6800a"),
    f"{PRODUCT}.xml": ("data/band0004", 11808, "94079e495d667048bb77c84ff327acd97a6431b8c03f267b6a6af1f30a3b2e32"),
    f"{PRODUCT}.list": ("index/band0004", 546, "30f1e8ce31b4d93867f048b7eec928bb25dad55aeb6c88c8c18f269b5648a2eb"),
    "photoparam_band0004.txt": ("photoparam", 238, "6df29553513b2f7cc8417f3dfb7c5d37c625123ed0c026021e48e7dc065bf7e6"),
}
SHAPE = (1801, 3600)
STEP_DEG = 0.1
PHASES = range(0, 360, 15)
SECTORS = ("NW", "NE", "SW", "SE")
DISK_MIN = 0.95
SECTOR_MIN = 0.90
ADDITIVITY_TOL = 1e-10
REFERENCE_TOL = 0.01
UNIT = "relative_mosaic_units"


def decode_tiff(path):
    with Image.open(path) as image:
        if image.format != "TIFF":
            raise ValueError(f"{path.name}: expected TIFF")
        tags = image.tag_v2
        if image.mode != "L" or image.n_frames != 1 or (
            tags.get(258), tags.get(259), tags.get(262), tags.get(274), tags.get(277)
        ) != ((8,), 1, 1, 4, 1):
            raise ValueError(f"{path.name}: expected a single uncompressed 8-bit bottom-left grayscale TIFF")
        # Pillow applies Orientation=4. Read marker rows directly from the
        # uncompressed strips to check its vertical and horizontal behavior.
        width, height = image.size
        offsets, rows_per_strip = tags[273], tags[278]
        raster = np.asarray(image)
        matches = 0
        with path.open("rb") as stream:
            for row in np.linspace(0, height - 1, min(height, 25), dtype=int):
                strip, within = divmod(row, rows_per_strip)
                stream.seek(offsets[strip] + within * width)
                raw = stream.read(width)
                if raster[-row - 1].tobytes() != raw:
                    raise ValueError(f"{path.name}: strip comparison did not confirm north-up, east-right decoding")
                if raw != raw[::-1] and raw != raster[row].tobytes():
                    matches += 1
        if matches < 2:
            raise ValueError(f"{path.name}: insufficient asymmetric markers to confirm TIFF orientation")
    return raster


def load_product(inputs):
    files = {}
    for name, (directory, size, sha256) in BUNDLE.items():
        path = inputs / name
        if path.stat().st_size != size or digest(path) != sha256:
            raise ValueError(f"{path}: size or SHA-256 differs from the approved PDS V2 product")
        files[name] = {
            "bytes": size, "sha256": sha256, "url": f"{ARCHIVE}/data/data_B01/{directory}/{name}",
        }

    values, lidvid, radius = read_label(inputs / f"{PRODUCT}.xml", PRODUCT)
    raster = decode_tiff(inputs / f"{PRODUCT}.tiff")
    if raster.shape != SHAPE:
        raise ValueError("MARCI TIFF shape differs from its PDS label")

    swaths = (inputs / f"{PRODUCT}.list").read_text(encoding="ascii").splitlines()
    photo = (inputs / "photoparam_band0004.txt").read_text(encoding="ascii").splitlines()
    passport = {
        "mode": "development", "lidvid": lidvid, "files": files,
        "acquisition_start_utc": values["start_date_time"], "acquisition_stop_utc": values["stop_date_time"],
        "source_swaths": swaths, "source_orbits": [int(Path(swath).stem.split("_")[1]) for swath in swaths],
        "band": "band4", "center_wavelength_nm": int(values["center_wavelength"]),
        "bandwidth_nm": int(values["bin_width_wavelength"]),
        "grid": {"shape_rows_columns": list(raster.shape), "projection": values["map_projection_name"],
                 "latitude_type": values["latitude_type"], "longitude_direction": values["longitude_direction"],
                 "radius_km": radius, "step_deg": STEP_DEG, "tiff_orientation": 4,
                 "decoded_orientation": "north up, east right; verified against native TIFF strips",
                 "northwest_cell_center_deg_lon_lat": [-179.95, 90.0], "longitude_wrap_deg": [-180, 180],
                 "latitude_extent_deg": [-90, 90]},
        "radiometry": {
            "unit": UNIT, "missing_dn": 0, "scale": 3 / 255, "offset": 0, "upper_endpoint_dn": 255,
            "missing_cell_fraction": float(np.mean(raster == 0)),
            "upper_endpoint_fraction_of_valid_cells": float(np.count_nonzero(raster == 255) / np.count_nonzero(raster)),
            "pds_label_has_explicit_scale_offset_or_missing_code": False,
            "published_steps": ["swath radiometric and photometric processing", "division by mean swath",
                                "mosaic median scaled to 1.5", "linear 0–3 to 0–255 encoding"],
            "photometric_parameters": {key: float(value) for key, value in (line.split("=") for line in photo)},
            "absolute_calibration_available": False,
            "absolute_calibration_missing": ["per-mosaic median scale", "mean-swath raster"],
            "processing_notes": f"{ARCHIVE}/document/processing.pdf",
            "missing_data_notes": f"{ARCHIVE}/document/readme.pdf",
        },
    }
    return raster, passport


def read_label(path, product):
    label = ET.parse(path).getroot()
    values = {element.tag.rsplit("}", 1)[-1]: element.text.strip() for element in label.iter()
              if len(element) == 0 and element.text}
    spectrum = label.find(".//{*}Array_3D_Spectrum")
    axes = {axis.findtext("{*}axis_name"): int(axis.findtext("{*}elements"))
            for axis in spectrum.findall("{*}Axis_Array")} if spectrum is not None else {}
    lidvid = "::".join((values["logical_identifier"], values["version_id"]))
    radius = float(values["a_axis_radius"])
    origin = np.rad2deg(np.array([float(values["upperleft_corner_x"]), float(values["upperleft_corner_y"])])
                       / (radius * 1000))
    expected_lid = f"urn:nasa:pds:mars_mro_marci_dailyglobalmosaics_wang_2023:{product[:3].lower()}:{product.lower()}::2.0"
    if (lidvid != expected_lid or values["title"] != f"{product}.tiff"
            or axes != {"band": 1, "Line": SHAPE[0], "Sample": SHAPE[1]}
            or (values["data_type"], values["map_projection_name"], values["latitude_type"],
                values["longitude_direction"]) != ("UnsignedByte", "Equirectangular", "Planetocentric", "Positive East")
            or not np.allclose(origin, (-180.0, 90.05), atol=1e-6, rtol=0)
            or any(float(values[f"pixel_scale_{axis}"]) != 1 / STEP_DEG for axis in "xy")
            or float(values["center_wavelength"]) != 653 or float(values["bin_width_wavelength"]) != 42):
        raise ValueError("the PDS label does not match the approved MARCI band, sphere and grid")
    return values, lidvid, radius


def latitude_cells(count):
    latitude = 90 - np.arange(count) * STEP_DEG
    area = np.deg2rad(STEP_DEG) * (
        np.sin(np.deg2rad(np.minimum(90, latitude + STEP_DEG / 2)))
        - np.sin(np.deg2rad(np.maximum(-90, latitude - STEP_DEG / 2)))
    )
    return latitude, area


def below_coverage(row):
    return [name for name in ("disk", *SECTORS)
            if row[f"{name}_coverage"] < (DISK_MIN if name == "disk" else SECTOR_MIN)]


def integrate(field, valid, phases=PHASES):
    latitude, area = latitude_cells(valid.shape[0])
    longitude = -180 + (np.arange(valid.shape[1]) + 0.5) * STEP_DEG
    lat_cos = np.cos(np.deg2rad(latitude))
    signal = np.where(valid, field, 0) if field is not None else None
    north = np.searchsorted(-latitude, 0, side="right")
    latitude_parts = (slice(None), slice(0, north), slice(north, None))
    rings = []
    for part in latitude_parts:
        projected = area[part] * lat_cos[part]
        ring_signal = (projected * lat_cos[part]) @ signal[part] if signal is not None else None
        rings.append((ring_signal, projected @ valid[part], float(projected.sum())))

    rows = []
    for phase in phases:
        delta = (longitude - phase + 180) % 360 - 180
        mu_lon = np.maximum(0, np.cos(np.deg2rad(delta)))
        row = {
            "observer_lon_east_deg": phase, "sun_lon_east_deg": phase, "observer_lat_deg": 0,
            "sun_lat_deg": 0, "phase_angle_deg": 0,
        }
        if signal is not None:
            row["unit"] = UNIT
        for name, idx, selector in (("disk", 0, True), ("NW", 1, delta < 0), ("NE", 1, delta >= 0),
                                    ("SW", 2, delta < 0), ("SE", 2, delta >= 0)):
            ring_signal, ring_valid, ring_area = rings[idx]
            weight = mu_lon * selector
            projected_area = float(ring_area * weight.sum())
            valid_area = min(projected_area, float(ring_valid @ weight))
            if ring_signal is not None:
                row[f"{name}_signal"] = float(ring_signal @ (weight * mu_lon) / np.pi)
            row[f"{name}_projected_area"] = projected_area
            row[f"{name}_valid_projected_area"] = valid_area
            row[f"{name}_coverage"] = valid_area / projected_area
        if signal is not None:
            contributions = [row[f"{name}_signal"] for name in SECTORS]
            row["sector_sum_residual"] = abs(sum(contributions) - row["disk_signal"]) / max(
                1.0, sum(map(abs, contributions))
            )
        row["status"] = "partial_coverage" if below_coverage(row) else "accepted"
        rows.append(row)
    return rows


def orthographic_integral(field, phases=PHASES):
    # Uniform samples in projected area (r squared, azimuth), independent of the spherical cell weights.
    radial_count, angular_count = 512, 1536
    radius_squared = (np.arange(radial_count)[:, None] + 0.5) / radial_count
    angle = 2 * np.pi * (np.arange(angular_count)[None, :] + 0.5) / angular_count
    x = np.sqrt(radius_squared) * np.cos(angle)
    y = np.sqrt(radius_squared) * np.sin(angle)
    mu = np.sqrt(1 - radius_squared)
    latitude = np.rad2deg(np.arcsin(y))
    relative_longitude = np.rad2deg(np.arctan2(x, mu))
    row_index = np.floor((90.05 - latitude) * 10).astype(int)
    for phase in phases:
        col_index = np.floor(((relative_longitude + phase + 180) % 360) * 10).astype(int)
        yield float(np.mean(field[row_index, col_index] * mu))


def syrtis_registration():
    latitude, longitude = 8.40, 69.50
    lat_rad = np.deg2rad(latitude)
    xy = {}
    for phase in (60, 75):
        x = float(np.cos(lat_rad) * np.sin(np.deg2rad(longitude - phase)))
        y = float(np.sin(lat_rad))
        xy[str(phase)] = {"east_x": x, "north_y": y}
    return {
        "landmark": "Syrtis Major Planum", "url": "https://planetarynames.wr.usgs.gov/Feature/5796",
        "latitude_deg": latitude, "longitude_east_deg": longitude, "projected_positions": xy,
    }


def plot_curve(path, rows):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    figure = Figure(figsize=(10.5, 6.8), layout="constrained")
    FigureCanvasAgg(figure)
    signal, coverage = figure.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    phase = np.array([row["observer_lon_east_deg"] for row in rows])
    accepted = np.array([row["status"] == "accepted" for row in rows])
    figure.suptitle("Марс · MARCI 653 нм · модель вращения по одной мозаике")
    colors = {"disk": "#17212f", "NW": "#2166ac", "NE": "#b0530a", "SW": "#5c478e", "SE": "#168073"}
    labels = {"disk": "Диск", "NW": "СЗ", "NE": "СВ", "SW": "ЮЗ", "SE": "ЮВ"}
    for name in ("disk", *SECTORS):
        style = {"color": colors[name], "linewidth": 2 if name == "disk" else 1.3, "label": labels[name]}
        signal.plot(phase, [row[f"{name}_signal"] for row in rows], **style)
        coverage.plot(phase, [row[f"{name}_coverage"] for row in rows], **style)
    if accepted.any():
        disk = np.array([row["disk_signal"] for row in rows])
        signal.scatter(phase[accepted], disk[accepted], color=colors["disk"], s=20, zorder=3, label="Прошёл порог")
    for phase_value in phase[~accepted]:
        for axis in (signal, coverage):
            axis.axvspan(phase_value - 7.5, phase_value + 7.5, color="#eaecef", zorder=-1)
    signal.legend(ncols=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.14), fontsize=9)
    coverage.axhline(DISK_MIN, color="#17212f", linewidth=1, linestyle="--")
    coverage.axhline(SECTOR_MIN, color="#727781", linewidth=1, linestyle=":")
    signal.set(ylabel="Моделируемый сигнал\n(отн. ед. мозаики)")
    coverage.yaxis.set_major_formatter(PercentFormatter(1))
    axis_label = f"Долгота наблюдателя и Солнца, ° в. д. · пороги прошли {accepted.sum()} из {len(rows)}"
    coverage.set(xlabel=axis_label, ylabel="Покрытие", xlim=(-7.5, 352.5),
                 xticks=np.arange(0, 360, 30))
    for axis in (signal, coverage):
        axis.grid(axis="y", alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(path, dpi=145)


def write_report(path, passport, summary):
    coverage_ranges = summary["coverage_ranges"]
    minimum, maximum = coverage_ranges["disk"]
    judgment = ("Нормированная шкала подходит для симуляции относительной яркости. "
                "Пригодные ракурсы сохранены с отметкой `accepted`." if summary["accepted_views"] else
                "Нормированная шкала подходит для симуляции относительной яркости. "
                "Эта мозаика при выбранной геометрии не прошла проверку покрытия для следующего опыта. "
                "Все 24 строки содержат частичный сигнал и подходят для диагностики оператора.")
    lines = [
        "# Марс · секторный пилот MARCI", "",
        f"Режим `development`. Мозаика `{PRODUCT}`, продукт PDS4 V2. Центр полосы 653 нм, ширина 42 нм. "
        f"Исходная карта объединяет {len(passport['source_swaths'])} полос.", "",
        "Поле `M ≈ 3 DN / 255` выражено в относительных единицах нормированной мозаики. "
        "Нулевой код маскируется. Код 255 обозначает верхний конец шкалы и встречается у "
        f"{passport['radiometry']['upper_endpoint_fraction_of_valid_cells']:.2%} валидных ячеек. "
        "Возврат к абсолютному I/F требует общего поля полосы и множителя медианы.", "",
        "Сигнал моделируется для удалённого наблюдателя и Солнца над экватором при фазовом угле 0°. "
        "Ламбертовская модель использует множители проекции и освещения, точную сферическую площадь клетки "
        "и общую нормировку на π. Пропуски исключаются из числителя, площади и покрытие записываются отдельно.", "",
        f"Пороги покрытия прошли **{summary['accepted_views']} из {summary['views']}** ракурсов "
        f"(диск ≥ {DISK_MIN:.0%}, каждый сектор ≥ {SECTOR_MIN:.0%}). "
        f"Покрытие диска от {minimum:.2%} до {maximum:.2%}. Серые полосы на рисунке отмечают частичные измерения.", "",
        "| Сектор | Покрытие по 24 ракурсам |", "| --- | ---: |",
        *[f"| {label} | {coverage_ranges[name][0]:.2%}–{coverage_ranges[name][1]:.2%} |"
          for name, label in zip(SECTORS, ("СЗ", "СВ", "ЮЗ", "ЮВ"), strict=True)], "",
        f"Максимальная нормированная невязка секторной суммы `{summary['max_sector_residual']:.3g}`. "
        f"Максимальное относительное расхождение с независимым ортографическим расчётом "
        f"`{summary['max_reference_relative_error']:.3%}` по всем {summary['views']} ракурсам. "
        "Syrtis Major Planum проецируется в СВ при 60° и в СЗ при 75°. Порядок строк проверен по байтам TIFF.", "",
        judgment, "",
        "Для следующего опыта понадобятся целые обучающие и контрольные мозаики с достаточным покрытием "
        "и непересекающимися исходными полосами.", "",
        "Повтор из корня проекта в PowerShell.", "",
        "```powershell", r".\.venv\Scripts\python.exe -m exodecoder mars-marci", "```", "",
        "[Таблица](curve.csv) · [Рисунок](rotation.png) · [Паспорт](passport.json)", "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def run(inputs, output):
    dn, passport = load_product(inputs)
    field = dn * (3 / 255)
    rows = integrate(field, dn != 0)
    for row, reference in zip(rows, orthographic_integral(field), strict=True):
        row["orthographic_disk_signal"] = reference
        row["orthographic_relative_error"] = abs(row["disk_signal"] - reference) / reference
        if (row["sector_sum_residual"] > ADDITIVITY_TOL
                or row["status"] == "accepted" and row["orthographic_relative_error"] > REFERENCE_TOL):
            raise ValueError(f"physical check failed at longitude {row['observer_lon_east_deg']}°")
    summary = {
        "mode": "development", "views": len(rows),
        "accepted_views": sum(row["status"] == "accepted" for row in rows),
        "coverage_ranges": {name: [min(row[f"{name}_coverage"] for row in rows),
                                   max(row[f"{name}_coverage"] for row in rows)] for name in ("disk", *SECTORS)},
        "max_sector_residual": max(row["sector_sum_residual"] for row in rows),
        "max_reference_relative_error": max(row["orthographic_relative_error"] for row in rows),
    }
    passport["simulation"] = {
        "model": "unit-sphere Lambertian full phase", "normalization": "1/pi",
        "rotation_phases_east_deg": list(PHASES), "projected_area_unit": "unit_radius_squared",
        "acceptance": {"disk_coverage_min": DISK_MIN, "sector_coverage_min": SECTOR_MIN,
                       "sector_sum_tolerance": ADDITIVITY_TOL, "orthographic_relative_tolerance": REFERENCE_TOL},
        "syrtis_registration": syrtis_registration(), "results": summary,
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "curve.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "passport.json", passport)
    plot_curve(output / "rotation.png", rows)
    write_report(output / "report.md", passport, summary)
    return summary
