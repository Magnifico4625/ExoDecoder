"""Verify the frozen WASP-43 b inputs and prepare the V2 scientific plates."""

import csv
from io import BytesIO
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

from . import wasp43b_atmosphere as v1, wasp43b_clouds, wasp43b_gcm_data as gcm, wasp43b_v2_fields as fields
from .artifacts import digest, read_json, write_json
from .wasp43b_data import ARCHIVE, PREFIX


V1 = Path("data/wasp43b-atmospheric-visualization")
SOURCE = Path("data/wasp43b-jwst-reconstruction/planet_scene.json")
MODELS = {"B1": 26, "B2": 31}
VIEWS = ("day", "night", "morning", "evening", "limb", "hero")
IR_VALIDATION = {
    "performed": False,
    "status": "radiometric_spatial_fields_unavailable",
    "published_curves": "archived Fp/Fs [ppm]",
    "display": "illustrative RGB",
    "requirements_for_future_test": ["separate calibrated linear IR channel", "known spectral weights and units",
                                     "direct integration over the visible disk", "uniform sphere reference"],
}


def verify_inputs():
    history = gcm.original_artifacts()
    receipt = gcm.ROOT / "replay.json"
    previous = read_json(receipt)
    comparison = {name: digest(gcm.ROOT / name) for name in previous["result_sha256"]}
    if comparison != previous["result_sha256"] or history != previous["prior_sha256"]:
        raise ValueError("the GCM comparison or its frozen inputs changed")
    manifest_path = V1 / "render_manifest.json"
    manifest = read_json(manifest_path)
    atmosphere = {name: digest(V1 / name) for name in manifest["output_sha256"]}
    if atmosphere != manifest["output_sha256"]:
        raise ValueError("the V1 atmosphere does not match its release")
    return {**history, "v1": {**atmosphere, "render_manifest.json": digest(manifest_path)},
            "gcm_comparison": {**comparison, "replay.json": digest(receipt)},
            "local_archive_sha256": digest(ARCHIVE)}


def source_inventory(package):
    results = {}
    for member in package.archive.namelist():
        name = member.removeprefix(PREFIX)
        if name.startswith(gcm.MODEL_DIR) and name.endswith(".nc"):
            with package.hdf(name) as nc:
                results[name] = {key: {"shape": list(dataset.shape),
                                       "archive_units": str(dataset.attrs.get("units", "").decode()
                                                            if isinstance(dataset.attrs.get("units"), bytes)
                                                            else dataset.attrs.get("units", ""))}
                                 for key, dataset in nc.items() if isinstance(dataset, h5py.Dataset)}
        if (name.startswith("3_Models/Retrievals/data/") and name.endswith(".npz")
                and name.split("/")[-1].startswith(("gcm_data", "contribution_functions_", "temperature_posterior_"))):
            with np.load(BytesIO(package.read(name)), allow_pickle=False) as data:
                results[name] = {key: {"shape": list(data[key].shape), "dtype": str(data[key].dtype)}
                                 for key in data.files}
    return {
        "archive": ARCHIVE.name, "archive_sha256": digest(ARCHIVE),
        "members": {name: {**package.receipts[name], "arrays": arrays} for name, arrays in results.items()},
        "axes": {
            "broadband": "31 models × 96 time-ordered orbital angles; Fp/Fs in ppm; canonical angles −180 ≤ angle < 180°",
            "phase_spectra": "wavelength (m) × four phases; specific intensity and model brightness temperature where supplied",
            "gcm_temperature": "4 representative phases × pressure, temperature in K, pressure in bar; no B1/B2 run identifier",
            "temperature_posteriors": "4 phases × 3 posterior summaries × pressure; K and bar; retrieval products",
            "contribution_functions": "4 phases × 11 wavelength bins × pressure; relative contribution; pressure in bar",
        },
        "spectral_links": {name: path for name, path in (("B1", "RMGCMCloudy.nc"), ("B2", "THORCloudy.nc"))},
        "global_temperature_cloud_pressure_wind_fields": "absent from audited archive members",
        "scene_ir_validation": IR_VALIDATION,
    }


def canonical_curve(timings, signal, row):
    keep = (-180 <= timings) & (timings < 180)
    if int(keep.sum()) != 78:
        raise ValueError("the archived canonical orbit must contain 78 nodes")
    angle, flux = timings[keep], signal[keep]
    phase = (angle/360) % 1
    order = np.argsort(phase)
    if abs(phase[np.argmax(flux)] - row["peak_phase"]) > 1e-10:
        raise ValueError("the rendered chart's peak differs from the frozen model catalog")
    return phase[order], angle[order], flux[order]


def curve_plates(folder, package):
    catalog = {row["table_number"]: row for row in read_json(gcm.ROOT / "models.json")}
    ranking = read_json(gcm.ROOT / "ranking.json")
    pairs = read_json(gcm.ROOT / "cloud_pairs.json")
    with (gcm.ROOT / "phase_metrics.csv").open(newline="", encoding="utf-8") as handle:
        metric_columns = next(csv.reader(handle))
    with package.hdf(gcm.NODES) as nc, np.load(gcm.ROOT / "phase_residuals.npz", allow_pickle=False) as obs:
        timings = nc["orbital_phase_deg"][:]
        labels = list(nc["gcm_labels"].asstr()[:])
        if nc["Fp"].attrs["units"].decode() != "ppm":
            raise ValueError("unexpected units for the archived phase curves")
        observed_phase = np.mod(obs["phase"], 1)
        mask = obs["native_valid"][0]
        y = obs["observed_ppm"][0]
        error = obs["errors_ppm"][0]
        observed_rows = np.stack((observed_phase[mask], y[mask], error[mask]), axis=-1).tolist()
        payload = {}
        for name, number in MODELS.items():
            row = catalog[number]
            phase, angle, flux = canonical_curve(timings, nc["Fp"][labels.index(row["archive_label"])], row)
            row = {**row, "eureka_v1_primary": ranking["primary"]["metrics"][row["model"]],
                   "model_member": gcm.NODES, "observed_member": gcm.FIGURE,
                   "closest_primary": ranking["primary"]["closest_set"],
                   "matched_cloud_pair": [
                       {key: pair[key] for key in ("reference", "variant", "robust_night_gain", "night_flux_change_ppm")}
                       for pair in pairs if pair.get("variant") == row["model"] and pair.get("status") == "evaluated"]}
            payload[name] = row
            write_json(folder / f"gcm-{name}.json",
                       {**row, "phase_units": "fraction of period, transit 0 / eclipse .5",
                        "nodes_phase_angle_flux_ppm": np.column_stack((phase, angle, flux)).tolist(),
                        "observed_phase_flux_error_ppm": observed_rows, "comparison_metric_columns": metric_columns})
            fig, ax = plt.subplots(figsize=(16, 9), dpi=100, layout="constrained")
            fig.patch.set_facecolor("#101820")
            ax.set_facecolor("#101820")
            ax.scatter(observed_phase[mask], y[mask], label="JWST/MIRI · Eureka v1", c="#a7bac8",
                       alpha=.23, s=5, linewidths=0)
            ax.plot(phase, flux, label=f"Архивная кривая · {row['family']} №{number}", color="#ffba7c", lw=3)
            ax.set(xlim=(0, 1), ylim=(-900, 8000), xticks=np.linspace(0, 1, 9),
                   xlabel="Орбитальная фаза   ·   транзит 0   /   затмение 0,5", ylabel="Поток планета / звезда, ppm")
            ax.set_title(f"WASP-43 b  /  {name}  ·  {row['family']} №{number}\n"
                         f"День {row['day_ppm']:.0f} ppm     Ночь {row['night_ppm']:.0f} ppm     "
                         f"Максимум диска +{row['peak_east_degrees']:.2f}° к востоку",
                         color="#edf2f5", fontsize=24, loc="left", pad=23)
            ax.tick_params(colors="#b9c9d4", labelsize=13)
            for label in (ax.xaxis.label, ax.yaxis.label):
                label.set(color="#dce6ee", fontsize=15)
            ax.grid(color="#374954", alpha=.55, lw=.7)
            for spine in ax.spines.values():
                spine.set_color("#435361")
            ax.legend(loc="upper left", labelcolor="#edf2f5", facecolor="#101820", fontsize=14)
            fig.savefig(folder / f"gcm-{name}.png")
            plt.close(fig)
    return payload


def passport(recipe):
    rows = []
    for name, row in recipe["gcm"].items():
        difference = row["archive_minus_table_max_min_east"]
        rows.append(f"| {name} | {row['family']} №{row['table_number']} | {row['day_ppm']:.2f} | {row['night_ppm']:.2f} |"
                    f" +{row['peak_east_degrees']:.2f}° | {difference[0]:+.1f} / {difference[1]:+.1f} ppm / {difference[2]:+.2f}° |")
    return """# WASP‑43 b V2 · паспорт физических параметров

Режим выпуска `development`. Сцена `Scientific` хранит оригинальную реконструкцию ExoDecoder в относительных ИК-единицах для 5–10,5 мкм. Широтная протяжённость профиля задана допущением. Температурная калибровка ExoDecoder сохраняет статус отказа в допуске. Собственная карта хранится в ppm.

`GCM B1` и `GCM B2` содержат отдельные авторские кривые и точки Eureka v1 вне контактов. Источник чисел и фазовых спектров указан в `source_inventory.json`. B1 и B2 входят в близкую группу основного сравнения. Место в рейтинге зависит от редукции и способа обработки систематик.

| Сценарий | Модель | День, ppm | Ночь, ppm | Восточный максимум диска | Архив минус табл. 1 по максимуму, минимуму и долготе |
| --- | --- | ---: | ---: | ---: | --- |
""" + "\n".join(rows) + """

| Параметр | Статус | Основание |
| --- | --- | --- |
| Перепад дисковой ИК-яркости день–ночь | Поддержан наблюдениями | Точки JWST/MIRI, относительный поток Fₚ/F★ в ppm. |
| Облачная ночь в B1 и B2 | Поддержана атмосферным моделированием | Парные сравнения внутри семейства. В B1 восемь конденсатов, солнечная металличность, предел протяжения облаков 3H. В B2 серые ночные облака, солнечная металличность, состав и размер частиц не установлены. |
| Высота облаков в километрах, широтные структуры и скорость ветра | Слабо ограничены | В локальном архиве есть фазовые спектры, профили давления и температуры и функции вклада. Глобальные поля для B1 и B2 отсутствуют. |
| Тип облачной завесы | Художественное допущение | B1 более неоднородная, B2 более цельная. Положение облаков и оптические коэффициенты для RGB задаёт рецепт. |
| Палитра, видимая высота дымки, вихри и мелкие детали | Художественное допущение | Семена фиксированы. Координаты привязаны к телу планеты, +X к звезде, +Y на восток, +Z на север. |
| A и C | Сравнительный безоблачный и художественный сценарии | A имеет нулевой облачный вклад. C при включённых переключателях воспроизводит исходные поля V1. |

Количественная ИК-проверка RGB-сцены не выполнялась. Для неё требуется отдельный линейный радиометрический канал с единицами, спектральными весами и проверенным интегрированием видимого диска. Профили температуры авторов в K и художественная RGB-палитра имеют отдельные шкалы.

Управление семью компонентами находится в свойствах каждой атмосферной сцены, раздел Custom Properties. Значение 0 выключает компонент, 1 возвращает пресет. Для A облачный вклад конструктивно равен нулю. Камеры и материалы редактируются в каждой сцене. Авторские числовые точки доступны в текстовых блоках GCM.

[Bell et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC11263128/) · [Архив данных](https://zenodo.org/records/10525170)
"""


def parameter_origins(recipe):
    return {
        "schema_version": 1,
        "parameters": [
            {"parameter": "day-to-night MIRI broadband contrast", "status": "supported_by_observations",
             "unit": "planet-to-star flux ratio [ppm]", "source": gcm.FIGURE},
            {"parameter": "eastward broadband maximum", "status": "supported_by_observations",
             "unit": "east-positive degrees", "source": "frozen JWST/MIRI disk fit",
             "value": recipe["disk_max_deg"]},
            {"parameter": "fixed Scientific latitude dependence", "status": "weakly_constrained",
             "value": "longitude profile propagated across latitudes"},
            {"parameter": "B1 and B2 night cloud scenarios", "status": "supported_by_atmospheric_modelling",
             "model_ids": MODELS, "source": gcm.PAPER},
            {"parameter": "spatial temperature, cloud pressure and wind speed", "status": "weakly_constrained",
             "reason": "no three-dimensional atmospheric fields linked to models #26 or #31"},
            {"parameter": "visible shell thickness, RGB palette and brightness gain", "status": "artistic_assumption",
             "relative_outer_radius": recipe["outer_radius"], "relative_thermal_gain": recipe["thermal_gain"]},
            {"parameter": "color and morphology of clouds or vortices", "status": "artistic_assumption",
             "source": "body-fixed procedural illustration", "seed": recipe["field_seed"]},
        ],
        "scene_ir_validation": IR_VALIDATION,
    }


def prepare(folder, fingerprints, backend):
    source = SOURCE.resolve(strict=True)
    recipe = v1.prepare(folder, source, v1.frozen_inputs(source))
    (folder / "field-deep.png").replace(folder / "field-legacy-rest.png")
    fields_audit = fields.build(folder)
    recipe["field_audit"] = fields_audit
    recipe["field_seed"] = fields.FIELD_SEED
    recipe["vortices_lon_lat_radius_degrees_and_rotation_radians"] = fields.VORTICES
    recipe["scenarios"] = {"A": "Cloud-free control", "B1": "RM-GCM #26, illustrative patchy nightside",
                           "B2": "THOR #31, illustrative continuous nightside", "C": "V1 artistic comparison"}
    latitude = 90 - 82.33
    recipe["cameras"].update({
        "day": v1.pose(0, latitude), "night": v1.pose(180, latitude),
        "morning": v1.pose(-90, latitude), "evening": v1.pose(90, latitude),
        "hero": v1.pose(56, 13, 3.93),
    })
    recipe["profiles"]["final"]["backend"] = backend
    recipe["profiles"]["preview"] = {**recipe["profiles"]["final"], "size": [1920, 1080], "samples": 20, "depth": 8}
    recipe["profiles"]["diagnostics"] = {**recipe["profiles"]["preview"], "size": [256, 256], "denoise": False}
    package = gcm.Package(ARCHIVE)
    try:
        inventory = source_inventory(package)
        recipe["gcm"] = curve_plates(folder, package)
    finally:
        package.archive.close()
    recipe["mode"] = "development"
    recipe["input_sha256"] = fingerprints
    recipe["scene_ir_validation"] = IR_VALIDATION
    write_json(folder / "source_inventory.json", inventory)
    write_json(folder / "recipe.json", recipe)
    (folder / "passport.md").write_text(passport(recipe), encoding="utf-8")
    return recipe
