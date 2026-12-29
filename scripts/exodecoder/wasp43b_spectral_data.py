"""Local archive, observation masks and registered geometry for the MIRI channels."""

from dataclasses import dataclass
import io
from pathlib import Path

import h5py
import numpy as np

from . import wasp43b_data as archive_data, wasp43b_fit as fit, wasp43b_physics as physics
from .artifacts import digest, hexdigest, read_json
from .wasp43b_atmosphere import frozen_inputs


ROOT = Path("data/wasp43b-multispectral-reconstruction")
ATMOSPHERE = Path("data/wasp43b-atmospheric-visualization")
PRIMARY = "eureka_v1"
ALTERNATIVES = ("sparta", "eureka_v2", "teatro")
FIDUCIAL = "2_Planetary_Spectra/fiducial_combined.h5"
SETTINGS = tuple(archive_data.STAGES + name for name in (
    "S4_WASP-43b.ecf", "S5_WASP-43b.ecf", "S5_WASP-43b_fitpar_starry.epf"))
EDGES = 5 + np.arange(15) / 2
SCIENCE = 11
EXCLUSIONS = {"initial_ramp": 1, "archive_flag": 2, "invalid_photometry": 4,
              "invalid_covariates": 8, "transit_or_contact": 16, "eclipse_or_contact": 32,
              "shadowed_region": 64, "unmatched_epoch": 128}


@dataclass
class Series:
    name: str
    time: np.ndarray
    flux: np.ndarray
    sigma: np.ndarray
    flags: np.ndarray
    covariates: dict
    metadata: dict


def historical(science, atmosphere):
    source = (science / "planet_scene.json").resolve(strict=True)
    receipts = read_json(atmosphere / "render_manifest.json")
    known = frozen_inputs(source)
    if known != receipts["input_sha256"]:
        raise ValueError("the atmospheric package refers to different science inputs")
    for name, sha in receipts["output_sha256"].items():
        if digest(atmosphere / name) != sha:
            raise ValueError(f"historical atmosphere output differs: {name}")
    return {
        "science": {path.name: digest(path) for path in sorted(science.iterdir())
                    if path.is_file() and not path.name.startswith("operation.sqlite")},
        "atmosphere": {path.name: digest(path) for path in sorted(atmosphere.iterdir())
                       if path.is_file() and not path.name.startswith("operation.sqlite")},
    }


def load(archive, name):
    path = f"1_Light_Curves/{name}.h5"
    payload = archive_data.member(archive, path)
    with h5py.File(io.BytesIO(payload), "r") as source:
        grid = [source[key][()] for key in ("wave_low", "wave_hi", "wavelength")]
        if any(source[key].attrs["wave_units"] != "microns" for key in ("wave_low", "wave_hi", "wavelength")):
            raise ValueError(f"{name}: wrong wavelength units")
        for observed, expected in zip(grid, (EDGES[:-1], EDGES[1:], EDGES[:-1] + .25), strict=True):
            if not np.array_equal(observed, expected):
                raise ValueError(f"{name}: incompatible channel edges or centers")
        time = source["time"][()]
        if (time.shape != (9216,) or not np.isfinite(time).all() or np.any(np.diff(time) <= 0)
                or source["time"].attrs["time_units"] != "BMJD_TDB"):
            raise ValueError(f"{name}: invalid integration axis")
        for key in ("flux", "err", "mask"):
            dataset = source[key]
            if (dataset.shape != (len(EDGES) - 1, time.size)
                    or [list(dim.keys()) for dim in dataset.dims] != [["wavelength"], ["time"]]):
                raise ValueError(f"{name}: incompatible axes for {key}")
        if any(source[key].attrs["flux_units"] != "Median Normalized" for key in ("flux", "err")):
            raise ValueError(f"{name}: incompatible flux units")
        flux, sigma, flags = (source[key][()] for key in ("flux", "err", "mask"))
        if not np.isin(flags, (0, 1)).all() or source["mask"].attrs.get("dtype") != "bool":
            raise ValueError(f"{name}: invalid archive flags")
        covariates = {key: source[key][()] for key in ("centroid_y", "psf_width_y")}
        if any(col.shape != time.shape for col in covariates.values()):
            raise ValueError(f"{name}: invalid instrument covariate dimensions")
        keys = sorted(source.keys())
    return Series(name, time, flux, sigma, flags, covariates,
                  {"path": path, "sha256": hexdigest(payload), "arrays": keys,
                   "time_unit": "BMJD_TDB", "flux_unit": "median-normalized system flux"})


def registered(archive, source, previous):
    _, priors, _ = archive_data.read_setup(archive)
    if priors != previous["priors"]:
        raise ValueError("archive orbital priors differ from the frozen broadband protocol")
    settings = {name: archive_data.member(archive, name) for name in SETTINGS}
    s5 = archive_data.words(settings[SETTINGS[1]].decode("utf-8"))
    if ["manual_clip", "[[None,779]]"] not in s5:
        raise ValueError("the spectral archive does not confirm the registered ramp excision")
    return {**previous, "source": source.metadata["path"], "bands_um": EDGES.tolist(),
            "bootstrap_repeats": 999, "bootstrap_seed": 430527, "minimum_planet_blocks": 8,
            "minimum_stellar_blocks": 4, "minimum_fold_rows": 5, "shape_alpha": .05,
            "correlation_shrinkage": .1, "covariance_min_rows_per_channel": 10,
            "gap_cadences": 3, "minimum_absolute_channels": 2, "peak_arc_max_deg": 180,
            "peak_undefined_fraction": .05, "comparable_peak_delta_ppm": 0.0001,
            "rank_basis": "original harmonic coefficients with Fp/Fs scale",
            "alternative_priority": list(ALTERNATIVES),
            "comparison_family": "original adjacent science bands; simultaneous max-T",
            "sensitivity": "omit PSF width; one full eclipse at a time; block lengths 0.015 and 0.06",
            "spectral_settings_sha256": {name: hexdigest(payload) for name, payload in settings.items()}}


def geometry(time, protocol):
    period = protocol["priors"]["per"]["value"]
    t0 = protocol["priors"]["t0"]["value"]
    elapsed = (time - t0) / period
    phase = elapsed % 1
    width = protocol["transit_and_eclipse_outer_halfwidth"]
    half = protocol["full_eclipse_halfwidth"]
    sec = protocol["secondary_center"]
    duration = protocol["exposure_days"] / period
    transit = physics.masks(phase, -width, width, 0, duration)
    eclipse = physics.masks(phase, -width, width, sec, duration)
    full = physics.masks(phase, -half, half, sec, 0)
    columns = fit.design_for(phase, protocol, full)
    return phase, np.floor(elapsed).astype(int), columns, transit, eclipse, full


def masks(series, protocol, transit, eclipse, full, matched=None):
    mask = np.zeros(series.flux.shape, np.uint8)
    mask[:, :protocol["early_ramp_rows"]] |= EXCLUSIONS["initial_ramp"]
    mask[series.flags != 0] |= EXCLUSIONS["archive_flag"]
    bad = ~np.isfinite(series.flux) | (series.flux <= 0) | ~np.isfinite(series.sigma) | (series.sigma <= 0)
    mask[bad] |= EXCLUSIONS["invalid_photometry"]
    mask[:, ~np.isfinite(np.array(list(series.covariates.values()))).all(axis=0)] |= EXCLUSIONS["invalid_covariates"]
    mask[:, transit] |= EXCLUSIONS["transit_or_contact"]
    mask[:, eclipse & ~full] |= EXCLUSIONS["eclipse_or_contact"]
    mask[SCIENCE:] |= EXCLUSIONS["shadowed_region"]
    if matched is not None:
        mask[~matched] |= EXCLUSIONS["unmatched_epoch"]
    return mask, (mask == 0) & ~full, (mask == 0) & full


def folds(phase, protocol):
    edges = protocol["fold_edges"]
    return [((phase >= left) & (phase < right),
             fit.phase_distance(phase, left, right) > protocol["fold_guard"])
            for left, right in zip(edges[:-1], edges[1:], strict=True)]


def blocks(time, protocol, active, full, length):
    """Keep simultaneous errors together without moving data or filling gaps."""
    ids = np.full(time.size, -1, dtype=int)
    cadence = protocol["exposure_days"]
    cuts = np.flatnonzero((np.diff(time) > protocol["gap_cadences"] * cadence)
                          | (active[:-1] != active[1:]) | (full[:-1] != full[1:])) + 1
    segments = [group for group in np.split(np.arange(time.size), cuts) if active[group[0]]]
    stars = [group for group in segments if full[group[0]]]
    period = protocol["priors"]["per"]["value"]
    width = max(1, round(length * period / cadence))
    eclipse_width = max(1, min((len(group)//2 for group in stars), default=1))
    counts = {"planet": 0, "star": 0}
    for group in segments:
        stellar = full[group[0]]
        size = min(width, eclipse_width) if stellar else width
        # Merge a very short remainder into the preceding contiguous block.
        n = max(1, round(len(group) / size))
        for block in np.array_split(group, n):
            ids[block] = sum(counts.values())
            counts["star" if stellar else "planet"] += 1
    return ids, counts
