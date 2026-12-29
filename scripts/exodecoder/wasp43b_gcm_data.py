"""Read the archived GCM products and retain the boundaries of their provenance."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np
from scipy.interpolate import PchipInterpolator, make_interp_spline

from . import wasp43b_data as archive_data, wasp43b_physics as physics
from .artifacts import digest, hexdigest, read_json
from .wasp43b_photometric_data import ROOT as PHOTOMETRY, frozen_history


ROOT = Path("data/wasp43b-gcm-model-comparison")
REDUCTIONS = ("eureka_v1", "eureka_v2", "sparta", "teatro")
PAPER = "https://pmc.ncbi.nlm.nih.gov/articles/PMC11263128/"
TABLE = "https://www.nature.com/articles/s41550-024-02230-x.pdf#page=28"
RELEASE = "https://zenodo.org/records/10525170"
MODEL_DIR = "3_Models/GCMs/"
NODES = MODEL_DIR + "gcm_phase_curves.nc"
FIGURE = "4_Figures/SuppFig1.h5"
FIDUCIAL = "2_Planetary_Spectra/fiducial_combined.h5"
MJD_SHIFT = 2_400_000.5

# Extended Data Table 1, in its publication order: maximum, minimum, eastward offset.
REFERENCE = {
    1: (5603, 2898, 31.0), 2: (5900, 2246, 16.6), 3: (5081, 998, 16.2), 4: (5800, 744, 9.7),
    5: (5246, 965, 18.0), 6: (5807, 697, 10.1), 7: (5470, 925, 16.2), 8: (5816, 670, 10.8),
    9: (5563, 990, 23.0), 10: (5864, 810, 14.0), 11: (5586, 1152, 25.9), 12: (5880, 910, 14.8),
    13: (5833, 2732, 29.9), 14: (5775, 543, 11.5), 15: (5725, 533, 15.1), 16: (5785, 638, 17.3),
    17: (5987, 1914, 28.8), 18: (5883, 2170, 29.2), 19: (5504, 2616, 34.6), 20: (5808, 2158, 19.4),
    21: (5974, 2681, 28.1), 22: (6048, 1828, 19.1), 23: (5839, 1638, 16.2), 24: (6974, 1441, 16.9),
    25: (6007, 1919, 16.6), 26: (5843, 1395, 11.2), 27: (5109, 1040, 10.4), 28: (6520, 1421, 18.7),
    29: (7274, 1503, 15.5), 30: (5248, 3471, 19.1), 31: (5474, 1843, 7.6),
}
SPECTRA = {
    "GenericPCMCloudless.nc": 1, "GenericPCMCloudy.nc": 3, "SPARCMITgcmCloudless.nc": 13,
    "SPARCMITgcmCloudy.nc": 17, "expeRTGCMCloudless.nc": 20, "RMGCMCloudless.nc": 21,
    "RMGCMCloudy.nc": 26, "THORCloudless.nc": 30, "THORCloudy.nc": 31,
}
METHODS = {
    "Generic PCM": ("non-grey correlated-k", "Pytmosph3R", "no Rayleigh drag; Mg2SiO4 cloud experiments"),
    "SPARC/MITgcm": ("non-grey correlated-k", "gCMCRT", "local chemical equilibrium; settling and transported cloud tracers"),
    "expeRT/GCM": ("non-grey correlated-k", "petitRADTRANS / prt_phasecurve", "cloud-free; hydrostatic deep atmosphere to 700 bar"),
    "RM-GCM": ("double-grey", "published spectral post-processing", "radiatively active condensates with a prescribed vertical extent"),
    "THOR": ("double-grey", "HELIOS", "non-hydrostatic; fixed grey night cloud prescription in the cloudy experiment"),
}
RM8 = ("KCl", "Cr2O3", "SiO2", "Mg2SiO4", "VO", "Ca2SiO4", "CaTiO2", "Al2O3")
RM13 = RM8 + ("ZnS", "Na2S", "MnS", "Fe", "Ni")


def model_sources():
    rows = {}

    def add(label, number, family, metal=1, cloud=None, species=(), radius=None, height=None):
        radiative, post, assumptions = METHODS[family]
        rows[label] = {"table_number": number, "family": family, "metallicity_solar": metal,
                       "cloudy": cloud is not None, "cloud_prescription": cloud or "cloudless",
                       "cloud_composition": (list(species) if species else (None if cloud else [])),
                       "cloud_composition_status": "published" if species else ("unknown" if cloud else "not_applicable"),
                       "particle_radius_um": radius,
                       "particle_size_definition": ("prescribed reference radius of lognormal distribution" if family == "SPARC/MITgcm"
                                                    else "prescribed particle radius") if radius else
                                                   ("varies with height" if height else ("unknown" if cloud else "not_applicable")),
                       "vertical_extent_scale_heights": height, "radiative_transfer": radiative,
                       "postprocessing": post, "assumptions": assumptions, "table_source": TABLE,
                       "methods_source": PAPER, "broadband_available": True,
                       "spectral_file": next((name for name, key in SPECTRA.items() if key == number), None)}

    for metal, suffix, first in ((1, "", 1), (10, "_10x", 2)):
        add(f"Teinturier_cloudless_MIRI_LRS{suffix}", first, "Generic PCM", metal)
        for i, size in enumerate((.1, .5, 1, 3, 5), start=1):
            add(f"Teinturier_silicate_{size}um_MIRI_LRS{suffix}", first+2*i, "Generic PCM", metal,
                "silicate", ("Mg2SiO4",), size)
    add("Tan_cf_wlc", 13, "SPARC/MITgcm")
    for number, size in ((14, 1), (15, 1.5), (16, 2), (17, 3)):
        archive_silicate = "MgSiO" if number in (14, 17) else "MgSiO3"
        add(f"Tan_MnS+Na2S+{archive_silicate}_{size}micron_wlc", number, "SPARC/MITgcm",
            cloud="condensate tracers", species=("MnS", "Na2S", "MgSiO3"), radius=size)
    add("Tan_MnS+Na2S_3micron_wlc", 18, "SPARC/MITgcm", cloud="condensate tracers", species=("MnS", "Na2S"), radius=3)
    for number, metal in ((19, 1), (20, 10)):
        add(f"carone_cf_phase_wlc_{metal}xsolar", number, "expeRT/GCM", metal)
    rm = "RMGCM_W43b_WLC_DATA_WASP-43b-"
    add(rm+"clear", 21, "RM-GCM")
    for i, height in enumerate((2, 3, 7)):
        add(rm+f"ALL-core{height}", 22+i, "RM-GCM", cloud="13 condensates", species=RM13, height=height)
    for i, height in enumerate((2, 3, 5, 7, 9)):
        add(rm+f"core{height}", 25+i, "RM-GCM", cloud="8 condensates", species=RM8, height=height)
    add("Mendonca_2018_W43b_1xsolar_Cloudfree_WLC", 30, "THOR")
    add("Mendonca_2018_W43b_1xsolar_Greycld_WLC", 31, "THOR", cloud="fixed nightside grey clouds")
    return rows


class Package:
    def __init__(self, path):
        self.archive = ZipFile(path)
        self.receipts = {}

    def read(self, relative):
        payload = archive_data.member(self.archive, relative)
        self.receipts[relative] = {"zip_path": archive_data.PREFIX+relative, "bytes": len(payload), "sha256": hexdigest(payload)}
        return payload

    def hdf(self, relative):
        return h5py.File(BytesIO(self.read(relative)), "r")


def original_artifacts():
    previous = frozen_history()
    proof = PHOTOMETRY/"replay.json"
    receipt = read_json(proof)
    actual = {name: digest(PHOTOMETRY/name) for name in receipt["result_sha256"]}
    if actual != receipt["result_sha256"] or previous != receipt["history_sha256"]:
        raise ValueError("a frozen photometry artifact no longer matches its receipt")
    return {**previous, "photometric_calibration": {**actual, "replay.json": digest(proof)}}


def wrap(angle):
    return (np.asarray(angle) + 180) % 360 - 180


def model_curve(angle, flux, method="linear"):
    """Use a periodic extension of only the canonical set of phase nodes."""
    inside = (angle >= -180) & (angle < 180)
    nodes, signal = angle[inside], flux[..., inside]
    x = np.r_[nodes[-2:]-360, nodes, nodes[:2]+360]
    y = np.concatenate((signal[..., -2:], signal, signal[..., :2]), axis=-1)
    if method == "pchip":
        return PchipInterpolator(x, y, axis=-1)
    return make_interp_spline(x, y, k=1, axis=-1)


def exposure_average(interpolant, angle, width):
    points = wrap(angle)
    primitive = interpolant.antiderivative()
    return (primitive(points+width/2)-primitive(points-width/2))/width


def inventory(package):
    with package.hdf(NODES) as f:
        labels = tuple(f["gcm_labels"].asstr()[:])
        angle, flux = f["orbital_phase_deg"][:], f["Fp"][:]
        if f["Fp"].attrs["units"] != b"ppm":
            raise ValueError("unexpected GCM flux units")
    sources = model_sources()
    if len(labels) != 31 or set(labels) != sources.keys() or flux.shape != (31, 96) or angle.shape != (96,):
        raise ValueError("archive differs from the 31 reference labels and their registered grid")
    inside = (angle >= -180) & (angle < 180)
    if not np.all(np.diff(angle) > 0) or not np.isfinite(flux).all() or inside.sum() != 78:
        raise ValueError("invalid or unexpected canonical grid")
    predicted = model_curve(angle, flux)
    order = np.argsort([sources[label]["table_number"] for label in labels])
    overlap = np.max(np.abs(predicted(wrap(angle[~inside]))-flux[:, ~inside]), axis=1)
    width = np.diff(np.r_[angle[inside], angle[inside][0]+360]).max()
    models = []
    for index in order:
        label = labels[index]
        origin = sources[label]
        number = origin["table_number"]
        sample = flux[index, inside]
        maximum, minimum = float(sample.max()), float(sample.min())
        peak = angle[inside][sample.argmax()]
        east = float(wrap(180-peak))
        expected = np.array(REFERENCE[number]); difference = np.array([maximum, minimum, east])-expected
        models.append({"model": f"gcm-{number:02}", "archive_label": label, **origin,
                       "spectrum_link": "unique_family_cloud_case_marked_for_figure_3" if origin["spectral_file"] else "not_available",
                       "day_ppm": float(predicted(-180)[index]), "night_ppm": float(predicted(0)[index]),
                       "max_ppm": maximum, "min_ppm": minimum, "amplitude_ppm": maximum-minimum,
                       "peak_phase": float((peak/360) % 1), "peak_east_degrees": east, "max_phase_spacing_degrees": float(width),
                       "overlap_discrepancy_ppm": float(overlap[index]), "phase_compatible": bool(overlap[index] <= 10),
                       "table_reference_max_min_east": expected.tolist(), "archive_minus_table_max_min_east": difference.tolist(),
                       "table_extrema_status": ("archive_table_difference" if np.any(np.abs(difference) > [20, 20, width])
                                                else "within_grid_and_flux_tolerances")})
    anchor = next(row for row in models if row["table_number"] == 19)
    if anchor["table_extrema_status"] != "within_grid_and_flux_tolerances" or anchor["peak_east_degrees"] <= 0:
        raise ValueError("the independent expeRT 1x phase reference did not validate the archive convention")
    return models, angle, flux[order]


def aligned_time(published, raw):
    shifted = published - MJD_SHIFT
    index = np.searchsorted(raw, shifted, side="left").clip(1, len(raw)-1)
    index = np.where(np.abs(raw[index-1]-shifted) < np.abs(raw[index]-shifted), index-1, index)
    error = float(np.max(np.abs(raw[index]-shifted)))
    if error > 1e-8 or not np.all(np.diff(index) > 0):
        raise ValueError("BJD/BMJD conversion did not establish unique source integration IDs")
    return raw[index], index, error


@dataclass
class Observations:
    time: np.ndarray
    index: np.ndarray
    orbit: np.ndarray
    angle: np.ndarray
    values: np.ndarray
    sigma: np.ndarray
    native: np.ndarray
    window: np.ndarray
    safe: np.ndarray
    nominal_safe: np.ndarray
    wider_safe: np.ndarray
    complete_eclipses: np.ndarray
    duration: float
    period: float
    receipt: dict

    @property
    def common(self):
        return self.safe & self.native.all(axis=0)


def contact_limits(protocol, orbit, factor):
    priors = protocol["priors"]

    def parameter(name, sign):
        return priors[name]["value"] + sign*factor*priors[name].get("sigma", 0.)

    clock = factor*(priors["t0"].get("sigma", 0.)+np.abs(orbit).max()*priors["per"].get("sigma", 0.))/priors["per"]["value"]
    outer = archive_data.contacts(parameter("a", -1), parameter("inc", 1), parameter("rp", 1), True)
    inner = archive_data.contacts(parameter("a", 1), parameter("inc", -1), parameter("rp", 1), False)
    return (float(max(protocol["transit_and_eclipse_outer_halfwidth"], outer)+clock),
            float(min(protocol["full_eclipse_halfwidth"], inner)-clock))


def observations(package, protocol):
    with package.hdf(FIGURE) as published:
        published_time = published["time"][:]
        array = []
        provenance = {}
        for name in REDUCTIONS:
            with package.hdf(f"1_Light_Curves/{name}.h5") as raw:
                time, index, error = aligned_time(published_time, raw["time"][:])
                if name == REDUCTIONS[0]:
                    anchor_time, anchor_index = time, index
                if not np.array_equal(index, anchor_index) or not np.allclose(time, anchor_time, rtol=0, atol=1e-8):
                    raise ValueError(f"different integration IDs for {name}")
                paths = [f"{name}_{kind}" for kind in ("flux", "err")]
                if any(published[key].attrs["units"] != "Fp/Fs" for key in paths):
                    raise ValueError(f"unknown observing units for {name}")
                flux, sigma = (published[k][:]*1e6 for k in paths)
                white_flags = raw["mask_white"][index] != 0
                published_flags = ~np.isfinite(flux) | ~np.isfinite(sigma) | (sigma <= 0)
                array.append((flux, sigma))
                provenance[name] = {"observation_and_sigma": paths, "unused_author_fit": f"{name}_model",
                                    "alignment_residual_days": error,
                                    "archive_white_flags_on_matched_rows": int(white_flags.sum()),
                                    "published_vs_archive_flag_disagreements": int(np.count_nonzero(white_flags != published_flags))}
        source_time_label = published["time"].attrs["time_units"]
    values, sigma = np.swapaxes(np.array(array), 0, 1)
    native = np.isfinite(values) & np.isfinite(sigma) & (sigma > 0)
    period = protocol["priors"]["per"]["value"]
    duration = protocol["exposure_days"]/period
    orbit = (anchor_time - protocol["priors"]["t0"]["value"])/period
    eclipse = protocol["secondary_center"]
    delay_phase = protocol["secondary_light_time_seconds"]/(86400*period)
    outer = protocol["transit_and_eclipse_outer_halfwidth"]
    guarded, interior = contact_limits(protocol, orbit, 1)
    widest, _ = contact_limits(protocol, orbit, 2)
    candidates = eclipse + np.arange(np.floor(orbit[0])-1, np.ceil(orbit[-1])+1)
    visible = candidates[(candidates-widest >= orbit[0]) & (candidates+widest <= orbit[-1])]
    if len(visible) != 2 or not np.isclose(visible[1]-visible[0], 1):
        raise ValueError("this exposure does not contain two successive complete secondary eclipses")
    window = (orbit >= visible[0]) & (orbit < visible[1])

    def outside(width):
        return window & ~physics.masks(orbit, -width, width, 0, duration) & ~physics.masks(orbit, -width, width, eclipse, duration)

    nominal, safe, wide = (outside(width) for width in (outer, guarded, widest))
    full_eclipse = np.array([np.abs(orbit-center) <= interior-duration/2 for center in visible])
    record = {"time_metadata": source_time_label, "subtracted_days": MJD_SHIFT, "archive_first_index": int(anchor_index[0]),
              "archive_last_index": int(anchor_index[-1]), "window_unwrapped_phase": visible.tolist(),
              "window_count": int(window.sum()), "off_event_count": int(safe.sum()),
              "nominal_contact_mask_count": int(nominal.sum()), "wider_contact_mask_count": int(wide.sum()),
              "nominal_outer_halfwidth_phase": outer, "primary_outer_halfwidth_phase": guarded,
              "wider_outer_halfwidth_phase": widest, "primary_inner_halfwidth_phase": interior,
              "secondary_center": eclipse,
              "common_count": int((safe & native.all(axis=0)).sum()), "reductions": provenance,
              "native_counts": dict(zip(REDUCTIONS, (native & safe).sum(axis=1).tolist(), strict=True)),
              "wider_common_count": int((wide & native.all(axis=0)).sum())}
    return Observations(anchor_time, anchor_index, orbit, wrap((orbit-delay_phase)*360), values, sigma, native,
                        window, safe, nominal, wide, full_eclipse, duration, period, record)


def spectral_coverage(wavelength, flux, low, high):
    finite_samples = wavelength[np.isfinite(wavelength)]
    if len(finite_samples) > 1 and finite_samples[0] > finite_samples[-1]:
        wavelength, flux = wavelength[::-1], flux[::-1]
    finite_wave = np.isfinite(wavelength)
    x = wavelength[finite_wave]
    if len(x) < 2 or not np.all(np.diff(x) > 0) or x[0] > low or x[-1] < high:
        return False
    lower = max(0, np.searchsorted(x, low, side="right")-1)
    upper = np.searchsorted(x, high, side="left")
    selected = np.flatnonzero(finite_wave)
    rows = slice(selected[lower], selected[upper]+1)
    return bool(np.isfinite(wavelength[rows]).all() and np.isfinite(flux[rows]).all())


def spectral_audit(package):
    with package.hdf(FIDUCIAL) as f:
        phase, wave = f["phase"][:], f["wavelength"][:]
        observer, sigma = f["fp_fs"][:], f["fp_fs_error"][:]
        if (observer.shape != (4, 14) or sigma.shape != observer.shape or phase.tolist() != [0, .25, .5, .75] or
                not np.array_equal(wave, np.arange(5.25, 12, .5)) or f["fp_fs"].attrs["units"] != "Fp/Fs (ppm)" or
                f["fp_fs_error"].attrs["units"] != "Fp/Fs (ppm)"):
            raise ValueError("unexpected published spectrum axes or units")
    profiles, bands = [], []
    reasons = ["stellar_spectrum_not_supplied", "spectral_response_not_supplied", "radius_and_radiance_convention_unverified"]
    for name, number in SPECTRA.items():
        with package.hdf(MODEL_DIR+name) as f:
            model_wave = f["wavelength_m"][:]*1e6
            intensity, temp = f["spectrum"][:], f["Tb_spectrum"][:]
            if (not np.array_equal(f["orbital_phase"][:], phase) or intensity.shape != (len(model_wave), 4) or
                    temp.shape != intensity.shape or f["spectrum"].attrs["units"] != b"Wm-2 m-1 sr-1" or
                    f["Tb_spectrum"].attrs["units"] != b"K"):
                raise ValueError(f"unexpected model spectrum units or axes in {name}")
        sample = model_wave[np.isfinite(model_wave)]
        profiles.append({"model": f"gcm-{number:02}", "archive_spectrum": name, "axis_unit": "um",
                         "intensity_unit": "W m-2 m-1 sr-1", "Tb_provenance": "published_GCM_kelvin",
                         "samples": len(model_wave), "finite_wavelengths": len(sample),
                         "native_wavelength_direction": "descending" if sample[0] > sample[-1] else "ascending",
                         "native_range_um": [float(sample.min()), float(sample.max())],
                         "phases": phase.tolist(), "link": "unique_family_cloud_case_marked_for_figure_3"})
        for i, q in enumerate(phase):
            for j, middle in enumerate(wave[:11]):
                low, high = float(middle-.25), float(middle+.25)
                covered = spectral_coverage(model_wave, intensity[:, i], low, high)
                good_observation = np.isfinite(observer[i, j]) and np.isfinite(sigma[i, j]) and sigma[i, j] > 0
                bands.append({"model": f"gcm-{number:02}", "phase": float(q), "low_um": low, "high_um": high,
                              "covered_by_native_samples": covered, "observed_ppm": float(observer[i, j]) if good_observation else None,
                              "observed_error_ppm": float(sigma[i, j]) if good_observation else None,
                              "status": "radiometry_unavailable" if covered else "incomplete_native_bin",
                              "reasons": reasons + ([] if covered else ["bin_edges_or_valid_samples_not_covered"])})
    return {"profiles": profiles, "bands": bands, "absolute_available": False, "relative_phase_available": False,
            "reason": reasons, "excluded_um": [10.5, 12], "observation_units": "planet_to_star_ppm"}
