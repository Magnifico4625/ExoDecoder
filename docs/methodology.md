# Methodology

ExoDecoder is a local scientific engine built to measure **what a disk-integrated planetary light curve can and cannot constrain** under controlled geometry, noise, and isolation guarantees.

## 1. Physical Forward & Inverse Model

- **Lambertian reflection kernel:** Surface elements with unit normal $\mathbf{n}$, star direction $\mathbf{s}$, and observer direction $\mathbf{o}$ contribute proportionally to $a(\mathbf{n}) \max(0, \mathbf{n}\cdot\mathbf{s}) \max(0, \mathbf{n}\cdot\mathbf{o})\,\mathrm{d}\Omega / \pi$, where $a(\mathbf{n})$ is effective reflectance.
- **Baselines vs. first longitudinal harmonic:**
  - *Uniform baseline:* constant disk-mean reflectance (plus geometric mask projection for sector tests).
  - *First longitudinal harmonic:* 1D periodic longitudinal profile $a(\lambda) = c_0 + c_1 \cos\lambda + s_1 \sin\lambda$ fitted with ridge regularization (`ridge ∈ {0.0, 0.001, 0.01}` selected via cross-validation on training blocks/mosaics only).
- **Projected quadrant (sector) forecasting:** Using only disk-integrated training measurements, the fitted longitudinal profile is projected onto the four visible quadrants (`NW`, `NE`, `SW`, `SE`) at held-out epochs using the known viewing/illumination geometry and valid-pixel mask.
  - This tests whether low-order longitudinal structure learned from unresolved light curves carries predictive signal for quadrant brightness asymmetries.
  - It is **not** 2D geographic map reconstruction.

## 2. Identifiability & Null-Space Witnesses

A central result of ExoDecoder's synthetic reflected-light suite (`reflected`) is explicit witness generation for non-uniqueness:
- **Exact mirror degeneracy:** Under equatorial viewing (`tilt = 0°`), North/South symmetric spots produce identical disk-integrated curves (`max |Flux A − Flux B| = 0`), while differing in albedo space (`map RMS ≥ 0.04`).
- **Near-degeneracy:** Under small observer tilt (`1.3°–1.8°`), distinct maps can still produce curves within a small whitened distance $D$ (`near_d ∈ [0.05, 0.5]`) and remain indistinguishable inside measurement covariance.
- **Positive control:** A longitudinal phase shift (`~45°–49°`) yields a detectable shift (`phase error ≤ 15°`) with the correct sign.

## 3. Blind Protocol & Container Isolation

To prevent accidental data leakage between preparation and evaluation:

1. **Data separation:** Preparation stores raw inputs, channel-wavelength mappings, identity bindings, and held-out control measurements in `private/`. The decoder and interpreter receive only anonymized packets (`roles/decoder/input.json`) with randomized IDs, neutral longitude origins, and relative turns/phases.
2. **Freeze-before-open gate:** Predictions and deterministic interpretations are hashed and written to `freeze.json` *before* the independent validator reads control brightness (`control-opened.json` / `opened.json`). Any tampering with frozen artifacts aborts evaluation.
3. **Docker isolation (`--mode blind`):** Both `decoder` and `interpreter` run inside a read-only Linux container (`--network none`, non-root user `65532:65532`) mounting only `/allowed/input.json` (read-only) and `/out` (read-write). Positive and negative probes verify that host files and external network endpoints are unreachable during the blind step (`isolation.json`).

For the full Russian engineering specification and design docs, see [ExoDecoder_CODEX.md](ExoDecoder_CODEX.md) and `openspec/changes/`.
