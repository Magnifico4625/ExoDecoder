# WASP-43 b · Blender V2

The generated `planet_v2.blend` contains seven editable scenes. `Scientific` preserves the earlier relative infrared brightness reconstruction. `GCM B1` and `GCM B2` show the published RM-GCM #26 and THOR #31 phase curves in planet-to-star ppm. `Atmosphere A/B1/B2/C` offers a clear control, two model-informed scenarios and the earlier illustrative atmosphere. Seven component weights are accessible under **Scene Properties → Custom Properties**.

The audited archive supplies phase curves, spectra and pressure profiles. The global temperature, cloud and wind fields needed for scene radiometry are unavailable in the audited members. Visible colors and fine structure are illustrative. See the [parameter provenance](../results/wasp43b/blender-v2-provenance.md) and [verification report](../openspec/changes/wasp43b-blender-physical-v2/verification.md).

## Build and review with the frozen inputs

The preview verifies the preceding local MIRI, atmosphere, calibration and GCM packages. Their paths and dependencies are listed in the [WASP-43 b pipeline](data-sources.md#wasp-43-b-thermal-and-atmospheric-studies). The recorded run used Blender 5.2.1, Cycles/OptiX for RGB, and CPU for the scientific reference. With those inputs in place, run from the repository root in PowerShell:

```powershell
$exo = '.\.venv\Scripts\exodecoder.exe'
$env:MPLBACKEND = 'Agg'
$blender = 'C:/Program Files/Blender Foundation/Blender 5.2/blender.exe'
& $exo wasp43b-blender-physical-v2 preview --blender $blender
```

Inspect the comparison sheet and twelve PNGs in `data/wasp43b-blender-physical-v2/previews/`. Write `visual_review.json` at the output root using the [recorded review](../results/wasp43b/blender-v2-visual-review.json) as a template. Record B1 or B2 and a rationale for each of the six views, the normalized limb crop, the SHA-256 of `recipe.json`, and the hashes of all twelve newly reviewed previews. Use lowercase SHA-256 strings. Then generate and check the final frames:

```powershell
& $exo wasp43b-blender-physical-v2 final --blender $blender
& $exo wasp43b-blender-physical-v2 replay --blender $blender
```

The V2 preview accepts `--backend OPTIX`, `CUDA` or `CPU`. The replay stage accepts `--scratch` with a writable directory outside the project. The render and replay receipts record Blender version, backend, resource use and pixel tolerances. The `renders/` directory contains the six clean PNGs.
