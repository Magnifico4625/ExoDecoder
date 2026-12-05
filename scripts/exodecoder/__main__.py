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
    from . import marci_equinox, marci_holdout, marci_replication, marci_survey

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
    replication.add_arguments(stages.add_parser("replication"))
    demo.add_arguments(stages.add_parser("demo", help="Run the offline synthetic identifiability demo"))
    reflected_experiment.add_arguments(stages.add_parser("reflected"))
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
        if options.stage == "replication":
            replication.execute(options)
            return 0
        if options.stage == "demo":
            demo.execute(options)
            return 0
        if options.stage == "reflected":
            reflected_experiment.execute(options)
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
