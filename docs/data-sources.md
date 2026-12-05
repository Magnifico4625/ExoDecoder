# Data Sources, Reproducibility & Attribution

## 1. What Works Offline vs. What Requires External Downloads

- **Offline after `pip install .` (no NASA archives or tokens required):**
  - Running the synthetic Quickstart demo: `exodecoder demo --output exodecoder-demo`
  - Running the full unit & integration test suite (`84` tests): `pytest`
  - Rebuilding the three scientific figures in `docs/assets/` from the shipped derived tables under [results/](../results/README.md): `python scripts/build_release_assets.py`
  *(Note: installing Python dependencies via `pip install .` itself requires PyPI/network access unless wheels are already cached locally.)*
- **Requires external NASA downloads (not shipped in Git):**
  - **Recomputing Mars MARCI tables from raw mosaics:** requires downloading **~100–200 MiB** of NASA PDS4 MRO MARCI V2.0 TIFFs, labels, and swath lists (`mars-marci-survey fetch`, `mars-marci-equinox fetch`), plus Linux Docker for `--mode blind`.
  - **Recomputing Earth EPIC tables from raw granules:** requires a free **NASA Earthdata Login** token (`EARTHDATA_TOKEN`) and downloading **~20–54 GiB** of DSCOVR EPIC L1B V4 HDF5 granules across each study window.

## 2. Datasets & Versions

### Earth: NASA DSCOVR EPIC Level 1B Version 4
- **Collection:** `DSCOVR_EPIC_L1B_4` (CMR concept ID `C4025357058-LARC_CLOUD`)
- **DOI:** `https://doi.org/10.5067/EPIC/DSCOVR/L1B.004`
- **Bands used:** 680 nm (calibration factor `9.300e-6`) and 780 nm (nominal 779.5 nm; calibration factor `1.435e-5`)
- **Calibration / Geolocation:** `EPIC_CalFile_v26.txt`, geolocation `r07`
- **Format & Calibration Docs:**
  - [EPIC Data Format Control Book](https://asdc.larc.nasa.gov/documents/dscovr/EPIC_Data_Format_Control_Book_2025-12-19.pdf)
  - [EPIC Calibration Factors V03](https://asdc.larc.nasa.gov/documents/dscovr/DSCOVR_EPIC_Calibration_Factors_V03.pdf)
- **Access & Terms:**
  - Protected ASDC HTTPS downloads require a free **NASA Earthdata Login** token (`EARTHDATA_TOKEN` environment variable or Windows DPAPI wrapper `scripts/earthdata.ps1`).
  - Publicly funded NASA Earth science data is openly available with attribution to the NASA Langley ASDC / DSCOVR EPIC science team; cite the dataset DOI above when publishing results. The MIT code license does not apply to NASA data.

### Mars: NASA PDS4 MRO MARCI Daily Global Mosaics V2.0
- **Bundle / Collection:** `urn:nasa:pds:mars_mro_marci_dailyglobalmosaics_wang_2023` (PDS4 V2.0)
- **Band used:** `band0004` (653 nm center wavelength, 42 nm bandwidth)
- **Archive mirror used in manifests:** `https://dwjtvz5c9xobz.cloudfront.net/mars_mro_marci_dailyglobalmosaics_wang_2023`
- **USGS / PDS4 Reference:** [MRO MARCI Daily Global Weather Maps PDS4 Archive](https://astrogeology.usgs.gov/search/map/mars_mro_marci_daily_global_weather_maps_pds4_archive)
- **Mosaics used:**
  - Pilot: `B01_day01_band0004`
  - Holdout training: `G14_day25_band0004`, `G04_day31_band0004`, `D04_day31_band0004`
  - Holdout control: `D14_day33_band0004`
  - Blind replication controls: `F05_day18_band0004`, `J15_day05_band0004`, `J05_day04_band0004`
  - Full LIDVIDs, orbit lists, SHA-256 checksums, and URLs are archived in [holdout/sources-and-protocol.json](../results/mars-marci/holdout/sources-and-protocol.json) and [replication/sources-and-protocol.json](../results/mars-marci/replication/sources-and-protocol.json).
- **Access & Terms:**
  - NASA Planetary Data System (PDS4) open archival data; cite the MRO MARCI team / Wang (2023) PDS4 bundle LIDVIDs and acknowledge NASA PDS. The MIT code license does not apply to PDS4 data or metadata.
  - Note: published mosaics encode normalized relative brightness (`M ≈ 3 DN / 255`); absolute $I/F$ conversion fields are absent from the PDS labels.

## 3. Reproducing Scientific Runs From Raw Spacecraft Archives

### Earth EPIC 0A & Sector Holdout (requires ~20–54 GiB Earthdata transfers)
See [earth-epic-0a.md](earth-epic-0a.md) for full PowerShell setup. Core sequence for the initial 0A window (`2026-11-22` to `2026-11-26`):

```powershell
.\.venv\Scripts\exodecoder.exe plan --from-dir . --from-dir data/epic
& .\scripts\earthdata.ps1 prepare --from-dir . --from-dir data/epic --max-transfer-bytes 22548578304
.\.venv\Scripts\exodecoder.exe run --output data/earth-epic-0a/result
```

Expected artifacts in `data/earth-epic-0a/result/`: `report.md`, `metrics.json`, `held-out.png`, `control-forecast.csv`, `predictions.json`, `freeze.json`.

For the 3-window EPIC replication (`2026-02-01`, `2026-06-01`, `2026-09-01`) and blind sector holdout (`2026-10-21` to `2026-10-25`):

```powershell
.\.venv\Scripts\exodecoder.exe replication plan
& .\scripts\earthdata.ps1 replication prepare --from-dir . --from-dir data/epic --max-transfer-bytes 57443034848
.\.venv\Scripts\exodecoder.exe replication run --output data/earth-epic-0a-replication/result

.\.venv\Scripts\exodecoder.exe sector-holdout plan
.\.venv\Scripts\exodecoder.exe sector-holdout prepare --from-dir . --from-dir data/epic --max-transfer-bytes 18981229757
.\.venv\Scripts\exodecoder.exe sector-holdout run --mode blind
.\.venv\Scripts\exodecoder.exe sector-holdout evaluate
```

### Mars MARCI Holdout & Blind Replication (requires ~100–200 MiB PDS4 download + Docker for `--mode blind`)

```powershell
# 1. Coverage survey & equinox selection
.\.venv\Scripts\exodecoder.exe mars-marci-survey fetch
.\.venv\Scripts\exodecoder.exe mars-marci-survey analyse
.\.venv\Scripts\exodecoder.exe mars-marci-equinox fetch --plan-sha256 <sha256>
.\.venv\Scripts\exodecoder.exe mars-marci-equinox analyse

# 2. First blind holdout (D14_day33_band0004)
.\.venv\Scripts\exodecoder.exe mars-marci-holdout register
.\.venv\Scripts\exodecoder.exe mars-marci-holdout prepare
.\.venv\Scripts\exodecoder.exe mars-marci-holdout run --mode blind
.\.venv\Scripts\exodecoder.exe mars-marci-holdout evaluate

# 3. Blind replication across 3 new sols (F05_day18, J15_day05, J05_day04)
.\.venv\Scripts\exodecoder.exe mars-marci-replication register
.\.venv\Scripts\exodecoder.exe mars-marci-replication prepare
.\.venv\Scripts\exodecoder.exe mars-marci-replication run
.\.venv\Scripts\exodecoder.exe mars-marci-replication evaluate
```

Expected artifacts:
- Holdout: `data/mars-marci-sector-holdout/result/{report.md,metrics.json,scores.csv,phases.csv}` + `isolation.json`, `freeze.json`
- Replication: `data/mars-marci-sector-replication/result/{report.md,metrics.json,scores.csv,phases.csv}` + `isolation.json`, `freeze.json`
