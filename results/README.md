# Derived Release Results (`results/`)

This directory contains selected derived tables, protocol records and provenance for inspecting the scientific results without downloading upstream archives.

- **License scope:** The MIT License for ExoDecoder code does **not** override or replace the original NASA / PDS4 terms on upstream spacecraft products or metadata. See [docs/data-sources.md](../docs/data-sources.md) for source citations.
- **Original data untouched:** Files under `mars-marci/holdout/` and `mars-marci/replication/` (`metrics.json`, `scores.csv`, `phases.csv`) are verbatim copies of the frozen blind validator outputs; `sources-and-protocol.json` records the exact protocol/freeze SHA-256 fingerprints and public NASA PDS4 source metadata.
- **Rebuilding plots vs. recomputing tables:**
  - `python scripts/build_release_assets.py` rebuilds the three scientific figures in `docs/assets/` offline from these shipped `results/` files.
  - Recomputing the CSV/JSON tables from raw observations requires downloading NASA PDS4 MRO MARCI V2.0 (~100–200 MiB) or NASA DSCOVR EPIC L1B V4 (~20–54 GiB with Earthdata Login) as documented in [docs/data-sources.md](../docs/data-sources.md).

## WASP-43 b

| File | Source in the local development run |
| --- | --- |
| [Broadband fit metrics](wasp43b/broadband-metrics.json) | `data/wasp43b-jwst-reconstruction/metrics.json` |
| [Broadband replay receipt](wasp43b/broadband-replay.json) | `data/wasp43b-jwst-reconstruction/replay.json` |
| [Calibration decisions](wasp43b/calibration-channels.csv) | `data/wasp43b-photometric-calibration-validation/channels.csv` |
| [Blender V2 parameter provenance](wasp43b/blender-v2-provenance.md) | `data/wasp43b-blender-physical-v2/passport.md` |
| [Blender V2 visual review](wasp43b/blender-v2-visual-review.json) | `data/wasp43b-blender-physical-v2/visual_review.json` |

These are inspection records. See the [WASP-43 b pipeline](../docs/data-sources.md#wasp-43-b-thermal-and-atmospheric-studies) for the frozen input requirements. The README image is a WebP preview derived from the local B1 `renders/hero.png` frame.
