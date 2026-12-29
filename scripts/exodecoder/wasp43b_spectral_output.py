"""Numerical and graphical exports for the WASP-43 b spectral experiment."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from . import thermal_validation as thermal, wasp43b_physics as physics, wasp43b_spectral_data as data
from .artifacts import digest, write_json
from .wasp43b import csv_file


LONGITUDE = np.linspace(-180 + 1.25, 180 - 1.25, 144)
ESTIMATES = ("longitude_degrees", "disk_peak_phase", "dayside_ppm", "nightside_ppm",
             "disk_amplitude_ppm", "day_night_ppm")


def save_figures(folder, rows, maps, uncertainty):
    wave = data.EDGES[:data.SCIENCE] + .25
    up = np.arange(data.SCIENCE)
    colors = ("#ae4f32", "#385a91")

    def figure(title, xlabel, ylabel):
        image = Figure(figsize=(9.2, 4.7), dpi=150, layout="constrained")
        FigureCanvasAgg(image)
        axis = image.subplots()
        axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
        return image, axis

    image, axis = figure("WASP-43 b · продольная ИК-яркость", "Восточная долгота, °", "Длина волны, мкм")
    layer = axis.pcolormesh(np.linspace(-180, 180, len(LONGITUDE)+1), data.EDGES[:data.SCIENCE+1],
                            np.ma.masked_invalid(maps), cmap="inferno", shading="flat")
    axis.set_xticks(np.arange(-180, 181, 60))
    for k in up[~np.isfinite(maps).any(axis=1)]:
        axis.text(0, wave[k], "нет абсолютной карты", ha="center", va="center", color="#3f4854")
    image.colorbar(layer, ax=axis, label="ИК-яркость, эквивалент ppm Fₚ/F★")
    image.savefig(folder / "longitude-wavelength.png")

    image, axis = figure("WASP-43 b · максимум продольного профиля", "Длина волны, мкм", "Восточная долгота, °")
    axis.axhline(0, color="#9aa3ae", lw=.9)
    for k in up:
        angles = rows[k].get("estimates", {})
        interval = uncertainty[k]["interval_95"]["longitude_degrees"] if uncertainty[k] else None
        if interval is None or angles.get("longitude_degrees") is None:
            axis.scatter(wave[k], .08, color="#576274", marker="x", transform=axis.get_xaxis_transform())
            continue
        lo, hi = interval["ends"]
        if lo > hi:
            axis.vlines(wave[k], [-180, lo], [hi, 180], color=colors[1], lw=1.5)
        else:
            axis.vlines(wave[k], lo, hi, color=colors[1], lw=1.5)
        axis.scatter(wave[k], angles["longitude_degrees"], color=colors[1], s=23, zorder=3)
    axis.set_xlim(5, 10.5)
    axis.set_ylim(-180, 180)
    axis.text(.015, .96, "Дуги 95% · × угол не определён", transform=axis.transAxes, ha="left", va="top",
              fontsize=9, color="#576274")
    image.savefig(folder / "longitude-maxima.png")

    image, axis = figure("WASP-43 b · дисковые спектры", "Длина волны, мкм", "Fₚ/F★, ppm")
    for key, label, color in zip(("dayside_ppm", "nightside_ppm"), ("День", "Ночь"), colors, strict=True):
        values = np.array([row.get("estimates", {}).get(key, np.nan) for row in rows[:data.SCIENCE]])
        bounds = [uncertainty[k]["interval_95"][key] if uncertainty[k] else None for k in up]
        for k, interval in enumerate(bounds):
            if interval is not None:
                axis.vlines(wave[k], *interval, color=color, alpha=.7, lw=1.4)
        axis.plot(wave, values, "o-", color=color, label=label, markersize=4)
    axis.legend(frameon=False)
    axis.set_xlim(5, 10.5)
    axis.grid(color="#e1e4ea", lw=.7)
    image.savefig(folder / "dayside-nightside.png")


def export(folder, protocol, phase, series, masks, use, cal, rows, prediction, coeff, ensembles, variables):
    basis = thermal.basis(np.deg2rad(LONGITUDE), 2)
    maps = coeff @ basis.T * 1e6
    main = ensembles["0.03"]
    summaries = main[1]["bands"]
    bounds = np.full((2, data.SCIENCE, len(LONGITUDE)), np.nan)
    for k in range(data.SCIENCE):
        draw = main[0][:, k]
        valid = np.isfinite(draw).all(axis=1)
        if valid.mean() > .95:
            bounds[:, k] = np.quantile(draw[valid] @ basis.T * 1e6, [.025, .975], axis=0)
    np.savez_compressed(folder / "profiles.npz", longitude_degrees=LONGITUDE, band_edges_um=data.EDGES[:data.SCIENCE+1],
                        coefficients=coeff, radiance_ppm=maps, radiance_bounds_95_ppm=bounds)
    np.savez_compressed(folder / "replicates.npz", **{f"coefficients_{label}": row[0] for label, row in ensembles.items()},
                        **{f"geometry_{label}": array for label, array in variables.items()})
    np.savez_compressed(folder / "observations.npz", bmjd_tdb=series.time, phase=phase, flux=series.flux,
                        sigma=series.sigma, archive_mask=series.flags, mask_reasons=masks,
                        planet_used=use, star_used=cal, **series.covariates)
    fold_predictions = np.full((data.SCIENCE, len(phase), 3), np.nan)
    stellar = np.full((data.SCIENCE, len(phase)), np.nan)
    all_fit = stellar.copy()
    for k, row in enumerate(prediction):
        if row is not None:
            stellar[k], fold_predictions[k], all_fit[k] = row
    np.savez_compressed(folder / "predictions.npz", bmjd_tdb=series.time, phase=phase, oof_system_flux=fold_predictions,
                        oof_residual=series.flux[:data.SCIENCE, :, None] - fold_predictions,
                        stellar_level=stellar, fit_system_flux=all_fit,
                        fit_residual=series.flux[:data.SCIENCE] - all_fit)
    csv_file(folder / "channels.csv", ("channel", "wave_low_um", "wave_hi_um", "status", "reason",
                                      "planet_rows", "star_rows", "order", *ESTIMATES, "rank_ratio",
                                      "wrmse_order0_ppm", "wrmse_order1_ppm", "wrmse_order2_ppm",
                                      "confidence_95_json"),
             ((k, *row["band_um"], row["status"], row.get("reason"),
               row["planet_integrations"], row["stellar_integrations"], row.get("order"),
               *(row.get("estimates", {}).get(name) for name in ESTIMATES), row.get("rank_ratio"),
               *row.get("oof_wrmse_ppm", (None, None, None)),
               folder_confidence(summaries[k]) if k < data.SCIENCE and summaries[k] else None)
              for k, row in enumerate(rows)))
    save_figures(folder, rows, maps, summaries)
    parts = ("profiles.npz", "observations.npz", "replicates.npz", "predictions.npz", "protocol.json",
             "archive.json", "metrics.json", "channels.csv")
    write_json(folder / "multispectral_scene.json", {
        "schema_version": 1, "type": "multi_band_longitudinal_thermal_radiance", "target": "WASP-43 b",
        "mode": "development", "radiance_unit": "ppm_equivalent_Fp_over_Fs", "coefficient_unit": "Fp/Fs",
        "axis": ["band", "longitude"], "map_shape": list(maps.shape), "longitude_positive": "east",
        "latitude_assumption": "constant_over_latitude", "longitude_seam_deg": -180,
        "axes": {"X": "substellar", "Y": "east", "Z": "north"}, "priors": protocol["priors"],
        "secondary_center": protocol["secondary_center"], "mask_reason_bits": data.EXCLUSIONS,
        "bands": [{"index": row["index"], "band_um": row["band_um"], "status": row["status"],
                   "order": row.get("order"), "coefficients": row.get("coefficients")} for row in rows],
        "data": "profiles.npz", "uncertainty": "replicates.npz", "source": series.metadata,
        "sha256": {name: digest(folder / name) for name in parts},
    })


def folder_confidence(item):
    import json

    return json.dumps(item["interval_95"], sort_keys=True, ensure_ascii=False)


def fiducial_prediction(coefficient, protocol, phase):
    incl = protocol["priors"]["inc"]["value"]
    phase = np.asarray(phase, dtype=float)
    design = physics.visibility(phase, incl, 2)
    return design @ coefficient.T * 1e6
