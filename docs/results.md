# Summary of Results (v0.1 Research Preview)

All numbers below come directly from the recorded experiment validator outputs (`metrics.json`, `scores.csv`, `report.md`, and `summary.json`). Derived MARCI tables and protocol hashes are shipped directly in [results/mars-marci/](../results/mars-marci/holdout/metrics.json) so readers can inspect every figure and table without downloading raw NASA mosaics.

## 1. Mars MRO/MARCI — Blind Quadrant Forecast (653 nm)

> **Scope note:** MARCI results evaluate projected quadrant brightness across **24 modeled viewing longitudes per mosaic at 0° phase angle** (equatorial geometry, `relative_mosaic_units`). Each mosaic represents **1 control sol**—not 24 independent observations, not a telescope-measured exoplanet light curve, and not 2D geographic reconstruction.

### Blind Replication Across 3 New Sols (Primary Release Highlight)

- **Status:** Completed (`outcome: "full_replication"`, `3 / 3` wins, `0` losses, `mode: "blind"`, Docker `--network none`).
- **Protocol:** Frozen harmonic coefficients, longitude basis, and `ridge = 0.001` carried unchanged from the first holdout; pairwise-disjoint source orbits across all 7 training and control mosaics.
- **Shipped artifacts:** [scores.csv](../results/mars-marci/replication/scores.csv) · [phases.csv](../results/mars-marci/replication/phases.csv) · [metrics.json](../results/mars-marci/replication/metrics.json) · [sources-and-protocol.json](../results/mars-marci/replication/sources-and-protocol.json)

| Control Mosaic | MY | $L_s$ | Modeled Views (0° phase) | Uniform Σ MSE | Harmonic Σ MSE | Δ Σ MSE | Reduction | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `F05_day18_band0004` | 32 | 179.9° | 24 | 0.00085374 | 0.00055147 | 0.00030227 | **35.41%** | improved |
| `J15_day05_band0004` | 33 | 359.9° | 24 | 0.00114292 | 0.00062475 | 0.00051816 | **45.34%** | improved |
| `J05_day04_band0004` | 33 | 179.8° | 24 | 0.00148406 | 0.00086234 | 0.00062171 | **41.89%** | improved |

![Mars MRO/MARCI Blind Replication](assets/mars-marci-replication-sols.png)

### Separate Initial Blind Holdout (`D14_day33_band0004`)

- **Mode:** `blind` (verified Docker isolation, freeze-before-open)
- **Training:** 3 mosaics (`G14_day25_band0004`, `G04_day31_band0004`, `D04_day31_band0004`), disk-only signal, leave-one-mosaic-out CV selected `ridge = 0.001`
- **Control:** **1 control sol** (`D14_day33_band0004`, MY 32, $L_s = 0.00^\circ$) evaluated at **24 modeled viewing longitudes** ($0^\circ\text{–}345^\circ\text{ E}$, $15^\circ$ steps, $0^\circ$ phase angle) from that single mosaic.
- **Primary outcome:** The first longitudinal harmonic reduced the sum of four quadrant MSEs by **44.60%** (`0.001325198` → `0.000734207`; Δ = `0.000590992` relative mosaic units²).
- **Shipped artifacts:** [scores.csv](../results/mars-marci/holdout/scores.csv) · [phases.csv](../results/mars-marci/holdout/phases.csv) · [metrics.json](../results/mars-marci/holdout/metrics.json) · [sources-and-protocol.json](../results/mars-marci/holdout/sources-and-protocol.json)

| Model | NW MSE | NE MSE | SW MSE | SE MSE | Sum (4 Sectors) | Disk MSE | Cross Term |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform baseline | 0.00027223 | 0.00027063 | 0.00038924 | 0.00039310 | **0.00132520** | 0.00304861 | 0.00172341 |
| First harmonic | 0.00016458 | 0.00016408 | 0.00020115 | 0.00020440 | **0.00073421** | 0.00114440 | 0.00041020 |

![Mars MRO/MARCI Blind Holdout](assets/mars-marci-holdout-sectors.png)

## 2. Earth DSCOVR/EPIC — Real Spacecraft Granules (680 & 780 nm)

### Disk-Mean Reflectance Holdouts (0A & Replication, `development` mode)

Models were trained on 3 days of EPIC L1B V4 disk-mean reflectance, separated by a 1-day gap before a 1-day held-out control window.

| Control Day (UTC) | Band | Epochs | Uniform RMSE | Harmonic RMSE | ΔRMSE | Improvement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `2026-11-26` (initial) | 680 nm | 13 | 0.010641 | 0.010287 | -0.000354 | +3.32% |
| `2026-11-26` (initial) | 780 nm | 13 | 0.016394 | 0.009370 | -0.007024 | +42.85% |
| `2026-02-05` (repl.) | 680 nm | 13 | 0.012421 | 0.008041 | -0.004381 | +35.27% |
| `2026-02-05` (repl.) | 780 nm | 13 | 0.018336 | 0.009496 | -0.008840 | +48.21% |
| `2026-06-05` (repl.) | 680 nm | 13 | 0.008274 | 0.003076 | -0.005198 | +62.82% |
| `2026-06-05` (repl.) | 780 nm | 13 | 0.017888 | 0.004605 | -0.013283 | +74.25% |
| `2026-09-05` (repl.) | 680 nm | 12 | 0.012711 | 0.004893 | -0.007818 | +61.50% |
| `2026-09-05` (repl.) | 780 nm | 12 | 0.020425 | 0.005711 | -0.014714 | +72.04% |

*(Note: 1 granule `epic_1b_20260905203419_04.h5` lacked `/Band680nm` and was excluded from both bands in the September window.)*

### Earth Blind Sector Holdout (`2026-10-25` UTC, `blind` mode)

Using disk-only training (`2026-10-21` to `2026-10-23`) and verified Docker isolation:

| Band | Epochs | Uniform Σ Sector MSE | Harmonic Σ Sector MSE | Sector MSE Reduction | Disk MSE (Uniform / Harmonic) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 780 nm (primary) | 13 | 0.00036899 | 0.00022348 | **+39.4%** | 0.00060155 / 0.00011870 |
| 680 nm | 13 | 0.00019968 | 0.00014460 | **+27.6%** | 0.00027085 / 0.00009347 |

In the accompanying development resolved-modulation check across `2026-02-05`, `2026-06-05`, and `2026-09-05`, signed sector modulation shares inverted between February and June (cross-date cosine `-0.883` at 780 nm, `-0.973` at 680 nm), reflecting seasonal illumination and cloud shifts rather than a static map.

## 3. Synthetic Reflected-Light Identifiability (`development` mode)

Evaluated across 24 synthetic inputs (13 epochs each on an EPIC-like cadence):

| Scenario | Passed | Threshold | Measured Key Diagnostic |
| --- | ---: | ---: | --- |
| Exact mirror pair (`tilt = 0°`) | 8 / 8 | 7 / 8 | True map RMS `0.06588`, noiseless max flux diff `0.0`; witness RMS `0.1397`, `D = 1.6e-14` |
| Near-degenerate pair (`tilt 1.3°–1.8°`) | 8 / 8 | 7 / 8 | True pair whitened distance `D = 0.101`; witness RMS `0.1130`, `D = 0.204` |
| Positive control (longitudinal shift) | 8 / 8 | 7 / 8 | Shift detected with correct sign and phase error `≤ 15°` (`0.08°–9.92°`) |

Shipped witness bundle for the mirror-pair figure: [mirror-pair-witness.json](../results/synthetic-identifiability/mirror-pair-witness.json).

![Synthetic Mirror Pair Identifiability](assets/synthetic-identifiability-pair.png)
