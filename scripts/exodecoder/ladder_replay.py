"""Verify an opened resolution ladder by recomputing its frozen artifacts offline."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from . import ladder_plot, marci_holdout_docker as runtime, reflected_ladder as experiment
from .artifacts import digest, read_json
from .marci_archive import exclusive_operation
from .sector_forward import keep


def block_network(event, _args):
    if event.startswith("socket."):
        raise RuntimeError(f"offline ladder replay attempted {event}")


def replay(root):
    freeze, _, packages, _ = experiment.checked_freeze(root)
    identities = {name: digest(root / name) for name in ("freeze.json", "opening.json")}
    profiles = read_json(root / "isolation.json")
    artifacts = {}
    with TemporaryDirectory(prefix="replay-", dir=root) as pending:
        scratch = Path(pending).resolve()
        if scratch.parent != root:
            raise ValueError("ladder replay directory is outside the experiment")
        for item in packages["records"]:
            key = item["id"]
            original = root / "cases" / key
            case = scratch / key
            decoder_result = case / "decoder" / "decoded.json"
            for name, allowed, action, result, frozen_path in (
                ("decoder", original / experiment.DEC_INPUT, "forecast", decoder_result, experiment.DEC_RESULT),
                ("interpreter", decoder_result, "interpret", case / "interpreter" / "interpretation.json",
                 experiment.INT_RESULT),
            ):
                profile = runtime.isolated_call(freeze["image"], allowed, result.parent, action, result.name)
                relative = f"cases/{key}/{frozen_path}"
                fingerprint = digest(result)
                if profile != profiles[key][name]["profile"] or fingerprint != freeze["artifacts"][relative]:
                    raise ValueError(f"{relative}: offline replay differs from the frozen result")
                artifacts[relative] = fingerprint
        evaluation = scratch / "evaluation"
        result = ladder_plot.evaluate(root, evaluation)
        for name in ("metrics.json", "scores.csv", "report.md", "ladder.png"):
            relative = f"result/{name}"
            fingerprint = digest(evaluation / name)
            if fingerprint != digest(root / relative):
                raise ValueError(f"{relative}: offline evaluation differs")
            artifacts[relative] = fingerprint
    for name, fingerprint in identities.items():
        if digest(root / name) != fingerprint:
            raise ValueError(f"{name}: offline replay modified a sealed artifact")
    receipt = {"input_hashes": identities, "output_hashes": artifacts, "result": result,
               "roles": 12, "role_network": "none", "host_socket_audit": "blocked"}
    return keep(root / "result/replay.json", receipt)


def main():
    sys.addaudithook(block_network)
    root = experiment.ROOT.resolve()
    with exclusive_operation(root):
        print(f"Offline replay SHA-256 {replay(root)}")


if __name__ == "__main__":
    main()
