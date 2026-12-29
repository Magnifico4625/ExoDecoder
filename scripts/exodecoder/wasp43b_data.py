"""Verify the Bell archive and prepare the Eureka v1 white-light measurements."""

import csv
import hashlib
import io
from pathlib import Path, PurePosixPath
import zipfile

import h5py
import numpy as np

from . import wasp43b_physics as physics
from .artifacts import digest
from .sector_forward import keep


ROOT = Path("data/wasp43b-jwst-reconstruction")
ARCHIVE = ROOT / "input/WASP43b_MIRI_Data.zip"
DOI = "10.5281/zenodo.10525170"
FILENAME = "WASP43b_MIRI_Data.zip"
URL = f"https://zenodo.org/api/records/10525170/files/{FILENAME}/content"
SIZE = 11533870
MD5 = "d14c633b7cdc15a9c990a92cc4fc9b86"
PREFIX = "WASP43b_MIRI_Data/"
LIGHT = "1_Light_Curves/eureka_v1.h5"
STAGES = "0_ECFs/Eureka_v1/"
S4 = STAGES + "S4_WASP-43b_white.ecf"
S5 = STAGES + "S5_WASP-43b_white.ecf"
PRIORS = STAGES + "S5_WASP-43b_fitpar_starry_white.epf"
README = "3_Models/Retrievals/README.md"
NAMES = ("time", "flux_white", "err_white", "mask_white", "centroid_y", "psf_width_y")
PLANET_NAMES = ("per", "t0", "inc", "a", "rp", "ecc")
TYPE = {
    "0_ECFs": "reduction_and_fit_configuration",
    "1_Light_Curves": "author_reduced_observations",
    "2_Planetary_Spectra": "derived_emission_spectra",
    "3_Models": "retrievals_and_simulations",
    "4_Figures": "figure_data_and_models",
}


def member(archive, name):
    return archive.read(PREFIX + name)


def verify_archive(path):
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "md5").hexdigest()
    if path.stat().st_size != SIZE or checksum != MD5:
        raise ValueError("the local Bell archive differs from Zenodo record 10525170")
    return {"doi": DOI, "url": URL, "filename": FILENAME, "version": "v1", "bytes": SIZE,
            "md5": checksum, "sha256": digest(path)}


def inventory(archive):
    contents = []
    for row in archive.infolist():
        if row.is_dir():
            continue
        path = PurePosixPath(row.filename)
        if len(path.parts) < 3 or path.parts[0] != PREFIX[:-1] or ".." in path.parts or path.parts[1] not in TYPE:
            raise ValueError("unexpected member path in Bell archive")
        with archive.open(row) as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        contents.append({"path": "/".join(path.parts[1:]), "bytes": row.file_size,
                         "sha256": sha, "category": TYPE[path.parts[1]]})
    return contents


def words(text):
    return [group for line in text.splitlines() if (group := line.split("#", 1)[0].split())]


def read_setup(archive):
    headers = {n: member(archive, n).decode("utf-8") for n in (S4, S5, PRIORS)}
    settings = {row[0]: row[1] for row in words(headers[S4]) if row[0] in ("wave_min", "wave_max")}
    band = [float(settings["wave_min"]), float(settings["wave_max"])]
    clipping = next(row for row in words(headers[S5]) if row[0] == "manual_clip")
    if band != [5.0, 10.5] or clipping != ["manual_clip", "[[None,779]]"]:
        raise ValueError("the white-light configuration does not match the documented band or clipping")
    priors = {}
    for row in words(headers[PRIORS]):
        if row[0] in PLANET_NAMES:
            # Use the prior columns, not the initial/fit values or the published phase-curve model.
            if row[2] == "'free'":
                priors[row[0]] = {"value": float(row[3]), "sigma": float(row[4])}
            elif row[2] == "'fixed'":
                priors[row[0]] = {"value": float(row[1]), "sigma": 0}
    if set(priors) != set(PLANET_NAMES) or priors["ecc"]["value"] != 0:
        raise ValueError("the circular-orbit ephemeris is incomplete")
    return band, priors, 779


def contacts(a, inclination, radius, outer):
    b = np.cos(np.deg2rad(inclination))
    separation = 1 + radius if outer else 1 - radius
    ratio = ((separation / a)**2 - b**2) / (1 - b**2)
    if not 0 < ratio < 1:
        raise ValueError("geometry does not admit the requested contacts")
    return float(np.arcsin(np.sqrt(ratio)) / (2 * np.pi))


def read_curve(archive):
    with h5py.File(io.BytesIO(member(archive, LIGHT)), "r") as source:
        if (source["time"].attrs["time_units"] != "BMJD_TDB"
                or source["flux_white"].attrs["flux_units"] != "Median Normalized"
                or source["err_white"].attrs["flux_units"] != "Median Normalized"):
            raise ValueError("the archive changed its declared white-light units")
        columns = {name: source[name][:] for name in NAMES}
    return columns


def prepare(path, output):
    receipt = verify_archive(path)
    with zipfile.ZipFile(path) as archive:
        contents = inventory(archive)
        readme = member(archive, README).decode("utf-8")
        band, priors, clip = read_setup(archive)
        try:
            columns = read_curve(archive)
        except (KeyError, ValueError, OSError) as exc:
            keep(output / "archive.json", {**receipt, "members": contents, "retrieval_readme": readme,
                                           "status": "blocked", "diagnostic": str(exc),
                                           "alternative": "1_Light_Curves/eureka_v2.h5, inspect flux, mask and errors"})
            raise
    keep(output / "archive.json", {**receipt, "members": contents, "expanded_bytes": sum(x["bytes"] for x in contents),
                                   "retrieval_readme": readme, "status": "admitted", "light_curve": LIGHT,
                                   "band_um": band, "read_in_memory": True,
                                   "selected_columns": list(NAMES),
                                   "note": "The input is median-normalized system photometry with no astrophysical model subtracted."})
    time, flux, sigma, quality, centroid, width = (columns[name] for name in NAMES)
    rows = len(time)
    if (any(values.shape != (rows,) for values in columns.values()) or not np.isfinite(time).all()
            or not np.all(np.diff(time) > 0) or not np.all(np.isin(quality, (0, 1)))):
        raise ValueError("Eureka observations have incompatible timestamps or flags")
    cadence = float(np.median(np.diff(time)))
    per, t0, i, a, r, _ = [priors[field]["value"] for field in PLANET_NAMES]
    duration = cadence / per
    canonical = (time - t0) / per
    phases = canonical % 1
    # Use the observing dayside divided by the stellar level. The stellar
    # calibration rows are reserved, carry no visible planetary contribution
    # and are never scored in planetary phase-block validation.
    outer = contacts(a, i, r, True)
    inner = contacts(a, i, r, False)
    light_time_seconds = 15.0
    secondary = 0.5 + light_time_seconds / 86400 / per
    transit = physics.masks(phases, -outer, outer, 0, duration)
    eclipse = physics.masks(phases, -outer, outer, secondary, duration)
    # Exclude an extra two integrations on each edge of the full eclipse.
    full = physics.masks(phases, -inner + 2.5 * duration, inner - 2.5 * duration, secondary, 0)
    good = (np.arange(rows) >= clip) & (quality == 0) & np.isfinite(flux) & (flux > 0)
    good &= np.isfinite(sigma) & (sigma > 0) & np.isfinite(centroid) & np.isfinite(width)
    usable = good & ~transit & ~eclipse
    calibration = good & full
    if usable.sum() == 0 or calibration.sum() == 0:
        raise ValueError("no atmospheric observations or no full eclipse for stellar calibration")
    protocol = {"mode": "development", "source": LIGHT, "source_time_units": "BMJD_TDB",
                "source_flux_units": "median-normalized system flux", "canonical_planet_units": "Fp/Fs",
                "band_um": band, "prior_columns": PRIORS, "priors": priors,
                "exposure_days": cadence, "exposure_source": "nominal integration cadence from time vector",
                "early_ramp_rows": clip, "time_origin_definition": "mid-transit",
                "positive_longitude": "east", "obliquity_assumption": 0, "rotation": "circular_synchronous",
                "transit_and_eclipse_outer_halfwidth": outer, "full_eclipse_halfwidth": inner - 2.5*duration,
                "secondary_center": secondary, "secondary_light_time_seconds": light_time_seconds,
                "secondary_light_time_note": "Approximate 2 a/c with a about 0.015 AU. Contacts have integration padding.",
                "fold_edges": np.linspace(0, 1, 6).tolist(), "fold_guard": 0.02,
                "ramp_rates_per_day": [2, 4, 8, 16, 32, 64], "wrmse_improvement": 0.05,
                "required_block_wins": [3, 4], "rank_ratio": 1e-3, "bootstrap_blocks": [0.015, 0.03, 0.06],
                "bootstrap_repeats": 500, "bootstrap_seed": 431250,
                "star_calibration": "Joint multiplicative instrument fit, full secondary eclipses reserved for calibration"}
    keep(output / "protocol.json", protocol)
    export = io.StringIO(newline="")
    table = csv.writer(export, lineterminator="\n")
    table.writerow(("integration", "bmjd_tdb", "phase", "system_flux", "sigma", "original_mask", "centroid_y",
                    "psf_width_y", "use", "mask_reason"))
    for index in range(rows):
        status = "planet" if usable[index] else "stellar-calibration" if calibration[index] else "excluded"
        reasons = [reason for match, reason in ((index < clip, "author_ramp_clip"), (quality[index] != 0, "author_flag"),
                   (not np.isfinite(flux[index]) or flux[index] <= 0 or not np.isfinite(sigma[index]) or sigma[index] <= 0,
                    "invalid_photometry"), (transit[index], "transit"), (eclipse[index], "secondary_eclipse")) if match]
        table.writerow((index, time[index], phases[index], flux[index], sigma[index], quality[index], centroid[index],
                        width[index], status, "|".join(reasons)))
    (output / "observations.csv").write_bytes(export.getvalue().encode("utf-8"))
    return columns, phases, usable, calibration, protocol
