import argparse
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import demo, epic_data, holdout_experiment, reflected_experiment, replication, resolved_modulation, sector_forward
from .artifacts import read_json, write_json


def main(argv=None):
    from . import marci_equinox, marci_holdout, marci_replication, marci_survey, reflected_ladder, scene_render

    parser = argparse.ArgumentParser(description="ExoDecoder scientific CLI")
    parser.add_argument("--work", type=Path, default=Path("data/earth-epic-0a"))
    stages = parser.add_subparsers(dest="stage", required=True)
    for name in ("plan", "prepare"):
        stage = stages.add_parser(name)
        stage.add_argument("--from-dir", type=Path, action="append", default=[])
        stage.add_argument("--raw-limit-bytes", type=int, default=epic_data.RAW_LIMIT)
        if name == "plan":
            stage.add_argument("--start", default="2026-11-22")
        else:
            stage.add_argument("--max-transfer-bytes", type=int, default=0)
    run = stages.add_parser("run")
    run.add_argument("--output", type=Path, required=True)
    scene_render.add_arguments(stages.add_parser("render", help="Render the scientific comparison with Blender"))
    thermal = stages.add_parser("thermal-validation", help="Validate the equatorial thermal emission operator")
    thermal.add_argument("--output", type=Path)
    wasp = stages.add_parser("wasp43b", help="Reconstruct WASP-43 b from the verified local Bell archive")
    wasp.add_argument("--archive", type=Path)
    wasp.add_argument("--output", type=Path)
    spectral = stages.add_parser("wasp43b-multispectral", help="Run the local WASP-43 b spectral reconstruction")
    spectral.add_argument("--archive", type=Path)
    spectral.add_argument("--output", type=Path)
    robustness = stages.add_parser("wasp43b-spectral-robustness", help="Diagnose the local WASP-43 b spectral fits")
    robustness.add_argument("--archive", type=Path)
    robustness.add_argument("--output", type=Path)
    robustness.add_argument("--workers", type=int, default=4)
    calibration = stages.add_parser("wasp43b-photometric-calibration-validation", help="Validate MIRI photometry offline")
    calibration.add_argument("calibration_action", choices=("pilot", "run", "replay"))
    calibration.add_argument("--archive", type=Path)
    calibration.add_argument("--output", type=Path)
    calibration.add_argument("--freeze", type=Path)
    calibration.add_argument("--workers", type=int, default=4)
    gcm = stages.add_parser("wasp43b-gcm-model-comparison", help="Compare published atmospheric simulations with MIRI offline")
    gcm.add_argument("--archive", type=Path)
    gcm.add_argument("--output", type=Path)
    physical = stages.add_parser("wasp43b-blender-physical-v2", help="Build and verify the WASP-43 b V2 Blender release")
    physical.add_argument("physical_action", choices=("preview", "final", "replay"))
    physical.add_argument("--output", type=Path)
    physical.add_argument("--blender", type=Path)
    physical.add_argument("--backend", choices=("OPTIX", "CUDA", "CPU"), default="OPTIX")
    physical.add_argument("--scratch", type=Path, help="Parent for the empty detached replay directories")
    replication.add_arguments(stages.add_parser("replication"))
    demo.add_arguments(stages.add_parser("demo", help="Run the offline synthetic identifiability demo"))
    reflected_experiment.add_arguments(stages.add_parser("reflected"))
    reflected_ladder.add_arguments(stages.add_parser("reflected-ladder", help="Run the blind reflected resolution ladder"))
    sensitivity = stages.add_parser("reflected-sensitivity", help="Measure the open 4x4 contrast sensitivity")
    sensitivity.add_argument("sensitivity_action", choices=("noiseless", "run", "replay"))
    sensitivity.add_argument("--output", type=Path)
    resolved_modulation.add_arguments(stages.add_parser("resolved"))
    sector_forward.add_arguments(stages.add_parser("sector-forward"))
    holdout_experiment.add_arguments(stages.add_parser("sector-holdout"))
    marci_root = Path("data/mars-marci-sector-pilot")
    marci = stages.add_parser("mars-marci", help="Run the offline MARCI sector pilot")
    marci.add_argument("--inputs", type=Path, default=marci_root / "input")
    marci.add_argument("--output", type=Path, default=marci_root / "result")
    marci_survey.add_arguments(stages.add_parser("mars-marci-survey", help="Survey PDS MARCI mosaic coverage"))
    marci_equinox.add_arguments(stages.add_parser("mars-marci-equinox", help="Extend MARCI coverage near equinox"))
    marci_holdout.add_arguments(stages.add_parser("mars-marci-holdout", help="Validate the MARCI sector forecast"))
    marci_replication.add_arguments(stages.add_parser("mars-marci-replication", help="Replicate the fixed MARCI forecasts"))
    options = parser.parse_args(argv)
    work = options.work.resolve()
    try:
        if options.stage == "render":
            print(json.dumps(scene_render.execute(options), indent=2))
            return 0
        if options.stage == "thermal-validation":
            from .thermal_validation import ROOT, run as validate_thermal

            result = validate_thermal((options.output or ROOT).resolve())
            print(json.dumps({"accepted": result["accepted"], "noise_trials": result["noise_trials"]}, indent=2))
            return 0 if result["accepted"] else 1
        if options.stage == "wasp43b":
            from .wasp43b import run as reconstruct
            from .wasp43b_data import ARCHIVE, ROOT

            result = reconstruct((options.archive or ARCHIVE).resolve(), (options.output or ROOT).resolve())
            print(json.dumps({key: result[key] for key in ("selected_order", "estimates", "forward_check")}, indent=2))
            return 0
        if options.stage == "wasp43b-multispectral":
            from .wasp43b_multispectral import run as reconstruct_spectra
            from .wasp43b_data import ARCHIVE
            from .wasp43b_spectral_data import ROOT

            print(json.dumps(reconstruct_spectra(options.archive or ARCHIVE, options.output or ROOT), indent=2))
            return 0
        if options.stage == "wasp43b-spectral-robustness":
            from .wasp43b_data import ARCHIVE
            from .wasp43b_spectral_robustness import ROOT, run as test_robustness

            print(json.dumps(test_robustness(options.archive or ARCHIVE, options.output or ROOT, options.workers),
                             indent=2))
            return 0
        if options.stage == "wasp43b-photometric-calibration-validation":
            from .wasp43b_data import ARCHIVE
            from .wasp43b_photometric_validation import ROOT, run as validate_photometry, run_pilot

            source = options.archive or ARCHIVE
            target = options.output or ROOT
            if options.workers < 1:
                parser.error("--workers must be positive")
            if options.calibration_action == "replay" and (options.output is None or options.freeze is None):
                parser.error("replay requires --output and --freeze")
            if options.calibration_action == "pilot":
                result = run_pilot(source, target, options.workers)
            else:
                result = validate_photometry(source, target, options.workers, options.freeze)
            print(json.dumps(result, indent=2))
            return 0
        if options.stage == "wasp43b-gcm-model-comparison":
            from .wasp43b_data import ARCHIVE
            from .wasp43b_gcm_comparison import ROOT, run as compare_gcm

            print(json.dumps(compare_gcm(options.archive or ARCHIVE, options.output or ROOT), indent=2))
            return 0
        if options.stage == "wasp43b-blender-physical-v2":
            from .wasp43b_physical_v2 import ROOT, perform

            perform(options.physical_action, options.output or ROOT, options.blender, options.backend, options.scratch)
            return 0
        if options.stage == "replication":
            replication.execute(options)
            return 0
        if options.stage == "demo":
            demo.execute(options)
            return 0
        if options.stage == "reflected":
            reflected_experiment.execute(options)
            return 0
        if options.stage == "reflected-ladder":
            if options.ladder_action == "evaluate":
                from . import ladder_plot
                from .marci_archive import exclusive_operation

                root = options.root.resolve()
                with exclusive_operation(root):
                    result = ladder_plot.evaluate(root, options.output)
            else:
                result = reflected_ladder.execute(options)
            print(json.dumps(result, indent=2))
            return 0
        if options.stage == "reflected-sensitivity":
            from . import reflected_sensitivity

            print(json.dumps(reflected_sensitivity.execute(options), indent=2))
            return 0
        if options.stage == "resolved":
            resolved_modulation.execute(options)
            return 0
        if options.stage == "sector-forward":
            sector_forward.execute(options)
            return 0
        if options.stage == "sector-holdout":
            holdout_experiment.execute(options)
            return 0
        if options.stage == "mars-marci":
            from .marci_pilot import run

            print(json.dumps(run(options.inputs, options.output), indent=2))
            return 0
        if options.stage == "mars-marci-survey":
            print(json.dumps(marci_survey.execute(options), indent=2))
            return 0
        if options.stage == "mars-marci-equinox":
            print(json.dumps(marci_equinox.execute(options), indent=2))
            return 0
        if options.stage == "mars-marci-holdout":
            print(json.dumps(marci_holdout.execute(options), indent=2))
            return 0
        if options.stage == "mars-marci-replication":
            print(json.dumps(marci_replication.execute(options), indent=2))
            return 0
        if options.stage == "run":
            from .experiment import run_experiment

            print(json.dumps(run_experiment(work, options.output.resolve()), indent=2))
            return 0

        manifest_path = work / "manifest.json"
        if options.stage == "plan":
            start = datetime.strptime(options.start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            if manifest_path.exists():
                manifest = read_json(manifest_path)
                if manifest["start_utc"] != start.isoformat():
                    raise ValueError("use a separate working directory for a different candidate window")
            else:
                manifest = epic_data.catalog(start)
                write_json(manifest_path, manifest)
        else:
            manifest = read_json(manifest_path)
        estimate = epic_data.estimate(manifest, work, options.from_dir, options.raw_limit_bytes)
        print(json.dumps(estimate, indent=2), flush=True)
        if options.stage == "prepare":
            if estimate["network_bytes"] > options.max_transfer_bytes:
                raise ValueError("the planned data transfer exceeds the supplied authorization")
            epic_data.prepare(
                work, manifest, options.from_dir, options.raw_limit_bytes,
                options.max_transfer_bytes, os.environ.get("EARTHDATA_TOKEN"),
            )
    except (ValueError, KeyError, OSError, sqlite3.Error) as error:
        print(f"ExoDecoder: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
