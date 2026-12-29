# ExoDecoder

What can an unresolved planetary light curve reveal about a planet's brightness?

ExoDecoder is an offline-first research CLI for testing which spatial signals survive disk integration. It uses synthetic controls, Earth DSCOVR/EPIC observations, simulated Mars MRO/MARCI views, and JWST/MIRI phase curves of WASP-43 b. Optional Blender tools turn the measured and modeled constraints into clearly labeled visualizations.

![Illustrative Blender render of WASP-43 b with a sunlit atmosphere and dark limb](docs/assets/wasp43b-blender-v2.webp)

*WASP-43 b, Blender V2, scenario B1. The visible colors, haze and cloud patterns are illustrative. [Scene provenance and workflow](docs/wasp43b-blender-physical-v2.md)*

[Quickstart](#quickstart) · [WASP-43 b results](docs/results.md#4-wasp-43-b--jwstmiri) · [Data and reproduction](docs/data-sources.md) · [Limitations](docs/limitations.md)

## Research results

| Study | Mode | Result |
| --- | --- | --- |
| WASP-43 b, JWST/MIRI | Development | The 5–10.5 μm broadband fit gives a 4,158 ppm peak-to-trough modulation. Of three tested bands, none passed ExoDecoder's temperature-calibration gate. |
| WASP-43 b, atmospheric simulations | Development | Compared 31 published model curves across four data reductions. RM-GCM #26 and THOR #31 lead on different reductions. |
| Mars, MRO/MARCI 653 nm | Blind, Docker isolated | A first longitudinal harmonic reduced summed quadrant MSE by 44.60% in the first control mosaic and improved all three replication mosaics. Each mosaic supplies 24 simulated views of one sol. |
| Earth, DSCOVR/EPIC 680 and 780 nm | Blind sector holdout, Docker isolated | The harmonic reduced summed sector MSE by 27.6% and 39.4% respectively on 13 held-out epochs. |
| Synthetic reflected light | Development | Eight exact mirror pairs produce identical light curves. All eight near-degenerate cases and eight positive controls passed their respective tests. |

The reflected-light tests measure projected quadrant averages. The thermal work estimates longitudinal brightness under explicit geometric and calibration assumptions. See the [full results](docs/results.md) and [methodology](docs/methodology.md).

## Quickstart

Use Python 3.12. The demo uses a bundled synthetic fixture and runs without NASA data, a GPU or Blender.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\exodecoder.exe demo --output exodecoder-demo
```

On Linux or macOS:

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install .
./.venv/bin/exodecoder demo --output exodecoder-demo
```

Look for `"passed": true` in the JSON output. The demo writes a report, metrics and a figure under `exodecoder-demo/result/`.

## Development

Install the test extra and run `python -m pytest` in the environment. The portable suite exercises the CLI and scientific controls. Two MARCI integration tests require local inputs. Blender and isolated blind experiments have separate reproduction procedures.

- [Data sources and scientific commands](docs/data-sources.md)
- [Blender V2 reproduction](docs/wasp43b-blender-physical-v2.md)
- [Public result files](results/README.md)
- [Scientific specification](docs/ExoDecoder_SPEC.md) and [OpenSpec changes](openspec/changes/)

## License and citation

Code is released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for software citation and [data sources](docs/data-sources.md) for attribution of upstream research and observations.
