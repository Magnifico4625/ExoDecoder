"""One-command offline Quickstart demo for ExoDecoder."""

import json
from importlib import resources
from pathlib import Path

from . import reflected_experiment as experiment


DEFAULT_OUTPUT = Path("exodecoder-demo")
CADENCE_RESOURCE = "epic_cadence_2026_02_05.json"


def add_arguments(parser):
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Directory for generated offline demo artifacts (default: exodecoder-demo)",
    )


def run_demo(output):
    """Run the deterministic synthetic reflected-light identifiability demo offline."""
    run = Path(output).resolve()
    cadence_file = resources.files("exodecoder").joinpath("data", CADENCE_RESOURCE)
    with resources.as_file(cadence_file) as cadence_path:
        with experiment.locked(run):
            experiment.prepare(run, cadence_path, open_example=True)
            experiment.decode(run)
            metrics = experiment.evaluate(run)
    display_dir = Path(output) / "result"
    return {
        "demo": "synthetic-reflected-identifiability",
        "mode": metrics["mode"],
        "passed": metrics["passed"],
        "counts": metrics["counts"],
        "mirror_pair_map_rms": round(metrics["preflight"]["map_rms"], 5),
        "mirror_pair_max_flux_diff": metrics["preflight"]["exact_max_abs"],
        "near_pair_distance_d": round(metrics["preflight"]["near_d"], 3),
        "outputs": {
            "report": (display_dir / "report.md").as_posix(),
            "metrics": (display_dir / "metrics.json").as_posix(),
            "figure": (display_dir / "demo.png").as_posix(),
        },
    }


def execute(options):
    summary = run_demo(options.output)
    print(json.dumps(summary, indent=2))
    return summary
