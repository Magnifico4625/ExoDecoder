# ExoDecoder (`v0.1 Research Preview`)

**What can a planet’s light curve tell us about what it looks like?**

ExoDecoder is a local, CPU-only scientific benchmark and inverse-modeling CLI that measures how much spatial brightness information a disk-integrated planetary light curve carries—and where geometric degeneracies prevent unique mapping. In v0.1, it evaluates **Earth** (NASA DSCOVR/EPIC L1B V4 granules), **Mars** (MRO/MARCI daily global mosaics evaluated at **24 modeled viewing longitudes per mosaic at 0° phase angle, not 24 independent observations**), and **synthetic reflected-light benchmarks**.

![Mars MRO/MARCI Blind Holdout Quadrant Comparison](docs/assets/mars-marci-holdout-sectors.png)

> **Key takeaways (Mars MRO/MARCI · 653 nm, blind Docker-isolated runs):**
> - **Blind replication (`3 / 3` sols won, `0` losses):** Using frozen harmonic coefficients and `ridge = 0.001` on three new equinox-era control mosaics with pairwise-disjoint orbits, the first longitudinal harmonic reduced summed 4-quadrant MSE by **35.41%** (`F05_day18`), **45.34%** (`J15_day05`), and **41.89%** (`J05_day04`) vs. the uniform baseline (`24` modeled viewing longitudes per sol at 0° phase angle).
> - **Separate initial blind holdout (`D14_day33`):** On the first control sol (`1` mosaic, `24` modeled viewing longitudes at 0° phase angle), the first harmonic reduced summed 4-quadrant MSE by **44.60%** (`0.001325 → 0.000734` relative mosaic units²).

Jump straight to [Quickstart (Synthetic Demo)](#quickstart-synthetic-demo) · [Shipped MARCI Results](results/README.md) · [Full Results](docs/results.md) · [Methodology](docs/methodology.md) · [Data Sources](docs/data-sources.md) · [Limitations](docs/limitations.md)

---

## Scope & Scientific Guardrails

- **Quadrant brightness forecasting is not geographic reconstruction.** Predicting mean brightness in four projected quadrants (`NW`, `NE`, `SW`, `SE`) tests whether low-order longitudinal asymmetry learned from unresolved light curves transfers to coarse directional brightness. It does not recover continents or 2D surface maps.
- **MARCI tests use modeled views of daily mosaics, not telescope exoplanet light curves.** Each MARCI control mosaic represents **1 sol** integrated over **24 modeled viewing longitudes at 0° phase angle**—not 24 independent observations, and not a telescope-measured exoplanet phase curve.
- **Synthetic Quickstart vs. MARCI results:** The one-command Quickstart runs a self-contained **synthetic reflected-light identifiability benchmark**; the Mars/MARCI and Earth/EPIC metrics come from separate spacecraft-data experiments summarized in [results/](results/README.md) and [docs/results.md](docs/results.md).
- **Non-uniqueness is explicit.** Even noiseless disk-integrated light curves admit distinct 2D albedo maps with identical signals.

![Why One Light Curve Cannot Recover Full Geography — Synthetic Mirror Pair](docs/assets/synthetic-identifiability-pair.png)

---

## Quickstart (Synthetic Demo)

Run a self-contained **synthetic reflected-light identifiability demo** (13-epoch EPIC-like cadence, ~5 seconds). Installing Python dependencies (`pip install .`) may require internet access unless wheels are already cached locally; **once installed, running `exodecoder demo` works completely offline with no NASA downloads or tokens.**

**Prerequisites:** Python 3.12+.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\exodecoder.exe demo --output exodecoder-demo
```

*(On Linux/macOS, use `python3.12 -m venv .venv`, `./.venv/bin/python -m pip install .`, and `./.venv/bin/exodecoder demo --output exodecoder-demo`.)*

### Expected Output

The command prints a JSON summary to `stdout` and writes `report.md`, `metrics.json`, and `demo.png` inside `exodecoder-demo/result/`:

```json
{
  "demo": "synthetic-reflected-identifiability",
  "mode": "development",
  "passed": true,
  "counts": {
    "exact": 8,
    "near": 8,
    "positive": 8
  },
  "mirror_pair_map_rms": 0.06501,
  "mirror_pair_max_flux_diff": 0.0,
  "near_pair_distance_d": 0.107,
  "outputs": {
    "report": "exodecoder-demo/result/report.md",
    "metrics": "exodecoder-demo/result/metrics.json",
    "figure": "exodecoder-demo/result/demo.png"
  }
}
```

![ExoDecoder Quickstart Demo Run](docs/assets/quickstart-demo-run.gif)

---

## Results Overview

| Domain | Experiment & Mode | Evaluation Basis | Key Observed Outcome |
| --- | --- | --- | --- |
| **Mars (MRO/MARCI 653 nm)** | Blind replication (`blind`, Docker isolated) | 3 new equinox sols (`F05_day18`, `J15_day05`, `J05_day04`), frozen fit, 24 modeled views/sol @ 0° phase | **3 / 3 wins, 0 losses** (`−35.41%`, `−45.34%`, `−41.89%`) · [CSV](results/mars-marci/replication/scores.csv) |
| **Mars (MRO/MARCI 653 nm)** | Initial blind holdout (`blind`, Docker isolated) | 1 control sol (`D14_day33`), disk-only fit on 3 mosaics, 24 modeled views @ 0° phase | **−44.60%** sum of 4 quadrant MSE (`0.001325 → 0.000734`) · [CSV](results/mars-marci/holdout/scores.csv) |
| **Earth (DSCOVR/EPIC 680/780 nm)** | Disk reflectance 0A + 3-window repl. (`development`) | Real spacecraft L1B V4 granules across 4 held-out days | **4 / 4 windows improved** in both bands (`+3.3%–+62.8%` @ 680 nm, `+42.8%–+74.3%` @ 780 nm) |
| **Earth (DSCOVR/EPIC 680/780 nm)** | Blind sector holdout (`blind`, Docker isolated) | `2026-10-25` UTC (13 epochs), disk-only training | **+39.4%** sector MSE gain @ 780 nm, **+27.6%** @ 680 nm |
| **Synthetic Reflected Light** | Identifiability benchmark (`development`) | 24 inputs × 13 epochs (mirror, near-degenerate, positive shift) | **Passed:** `8/8` exact, `8/8` near, `8/8` positive control |

See [docs/results.md](docs/results.md) for full tables and [results/README.md](results/README.md) for the shipped derived MARCI tables, source metadata, and protocol SHA-256 hashes.

---

## Documentation & Reproducibility

- [Shipped Derived Results](results/README.md) — MARCI holdout & replication tables (`scores.csv`, `phases.csv`, `metrics.json`) and `sources-and-protocol.json` hashes included directly in this repository.
- [Methodology](docs/methodology.md) — forward/inverse model, ridge selection, null-space witnesses, and Docker `--network none` blind protocol.
- [Results](docs/results.md) — full numerical breakdown across Mars/MARCI, Earth/EPIC, and synthetic benchmarks.
- [Data Sources & Scientific Runs](docs/data-sources.md) — what rebuilds offline (`scripts/build_release_assets.py` from `results/`) vs. which external NASA downloads are required to recompute tables from raw pixels (MARCI PDS4 V2.0 ~100–200 MiB; EPIC L1B V4 ~20–54 GiB + `EARTHDATA_TOKEN`).
- [Limitations](docs/limitations.md) — static-profile assumptions, geometric degeneracies, seasonal cloud shifts, and Phase 1 status.
- [v0.1 Release Notes Draft](docs/releases/v0.1-research-preview.md) — release summary and GitHub metadata.

---

## Roadmap (Not Yet Implemented in v0.1)

- **Real exoplanet phase curves (Phase 1 — JWST/MIRI WASP-43 b):** thermal emission forward/inverse operator and validation against published JWST/MIRI observations (specified in [docs/ExoDecoder_CODEX.md](docs/ExoDecoder_CODEX.md), not yet implemented).
- **Blender (`bpy`) scientific scene renderer:** deterministic 3D visualization export from scene contracts with explicit uncertainty layers (specified in [docs/ExoDecoder_CODEX.md](docs/ExoDecoder_CODEX.md), not yet implemented).

---

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pip install '.[test]'
.\.venv\Scripts\python.exe -m pytest
```

## License, Citation & Third-Party Data

- **Original code (`ExoDecoder`):** Licensed under the [MIT License](LICENSE) (`pyproject.toml`). If you use this software, please cite it via [CITATION.cff](CITATION.cff).
- **Third-party NASA datasets & materials:** The MIT License applies only to original ExoDecoder code and does **not** extend to NASA DSCOVR EPIC or NASA PDS4 MRO MARCI data, metadata, or external publications. Raw NASA archives are excluded from this repository; see [docs/data-sources.md](docs/data-sources.md) for official sources and attribution terms.
