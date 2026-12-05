# Scientific & Technical Limitations (v0.1)

ExoDecoder v0.1 is an early **Research Preview**. Keep the following constraints in mind when interpreting results:

1. **Quadrant brightness forecasting is not geographic mapping.**
   Fitting a 1st longitudinal harmonic to disk-integrated light curves and predicting quadrant averages tests whether low-order longitudinal asymmetry carries predictive power. It does **not** recover continents, craters, cloud fields, or 2D surface maps.

2. **MARCI runs evaluate 24 modeled viewing longitudes per mosaic at 0° phase angle, not telescope light curves.**
   In the Mars experiments, equatorial views ($\text{phase angle } 0^\circ$, $\text{sub-observer lat } 0^\circ$) are numerically integrated from MRO/MARCI daily global mosaics at 24 longitudes ($15^\circ$ steps).
   - Each control mosaic represents **1 control sol** evaluated at 24 modeled viewing longitudes — **not** 24 independent time-series observations.
   - All 4 MARCI control mosaics (`D14_day33`, `F05_day18`, `J15_day05`, `J05_day04`) were selected near Mars equinoxes ($L_s \approx 0^\circ$ or $180^\circ$) to meet strict $\ge 95\%$ disk and $\ge 90\%$ quadrant coverage; polar/solstice seasons with larger missing-data gaps were excluded by design.
   - Mosaics encode relative normalized units (`M ≈ 3 DN / 255`), not absolute $I/F$ reflectance, and combine swaths from ~13 consecutive orbits with potential dust/cloud evolution.

3. **Static profile vs. weather and seasonal shifts on Earth.**
   The 1st longitudinal harmonic assumes a static longitudinal profile across a 3-day training window and 1-day holdout. Residual autocorrelation persists around the ~26-hour gap in Earth EPIC 0A, and signed quadrant shares invert across seasons (`2026-02-05` vs `2026-06-05`) due to solar declination and dynamic weather/cloud changes.

4. **Fundamental geometric degeneracies.**
   As demonstrated in `reflected-map-identifiability`, disk-integrated reflected-light curves are blind to North/South mirror symmetry at zero tilt and remain weakly constrained under small tilts (`D = 0.101–0.204`). Spatial claims require reporting compatible null-space witnesses rather than a single point-estimate map.

5. **Scope not yet implemented in v0.1.**
   - **Thermal phase-curve operator & JWST/MIRI WASP-43 b (Phase 1):** specified in [ExoDecoder_CODEX.md](ExoDecoder_CODEX.md), not yet implemented or validated.
   - **Blender `bpy` scene renderer:** specified in [ExoDecoder_CODEX.md](ExoDecoder_CODEX.md), not yet implemented in code.
   - **Blind Docker mode requires Linux container support:** offline runs without Docker must run in explicit `development` mode (no silent downgrade from `--mode blind`).
