# Derived Release Results (`results/`)

This directory contains curated, non-private derived outputs shipped with **ExoDecoder v0.1 Research Preview** so readers can inspect the exact numbers, tables, protocol hashes, and source references cited in `README.md` without downloading multi-gigabyte raw NASA archives.

- **License scope:** The MIT License for ExoDecoder code does **not** override or replace the original NASA / PDS4 terms on upstream spacecraft products or metadata. See [docs/data-sources.md](../docs/data-sources.md) for source citations.
- **Original data untouched:** Files under `mars-marci/holdout/` and `mars-marci/replication/` (`metrics.json`, `scores.csv`, `phases.csv`) are verbatim copies of the frozen blind validator outputs; `sources-and-protocol.json` records the exact protocol/freeze SHA-256 fingerprints and public NASA PDS4 source metadata.
- **Rebuilding plots vs. recomputing tables:**
  - `python scripts/build_release_assets.py` rebuilds the three scientific figures in `docs/assets/` offline from these shipped `results/` files.
  - Recomputing the CSV/JSON tables from raw observations requires downloading NASA PDS4 MRO MARCI V2.0 (~100–200 MiB) or NASA DSCOVR EPIC L1B V4 (~20–54 GiB with Earthdata Login) as documented in [docs/data-sources.md](../docs/data-sources.md).
