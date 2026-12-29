"""Staged, offline ladder with a single opening event for six blind results."""

import re
import secrets
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import ladder_optics as optics, ladder_role as role, ladder_study as study
from . import marci_holdout_docker as runtime
from .artifacts import digest, read_json
from .marci_archive import exclusive_operation
from .sector_forward import keep


ROOT = Path("data/reflected-resolution-ladder")
BASE_IMAGE_FILE = Path("data/mars-marci-sector-replication/image.json")
CODE = ("reflected_ladder.py", "ladder_optics.py", "ladder_role.py", "ladder_study.py",
        "ladder_report.py", "reflected_truth.py", "reflected_physics.py", "marci_holdout_docker.py")
ROLE_CODE = ("ladder_optics.py", "ladder_role.py")
DEC_INPUT = "roles/decoder/input.json"
DEC_RESULT = "roles/decoder/result/decoded.json"
INT_INPUT = "roles/interpreter/input.json"
INT_RESULT = "roles/interpreter/result/interpretation.json"
CASE_FILES = (DEC_INPUT, DEC_RESULT, INT_INPUT, INT_RESULT)


def code_stamp():
    return {name: digest(Path(__file__).with_name(name)) for name in CODE}


def protocol(root):
    registration = read_json(root / "protocol.json")
    if registration["code"] != code_stamp():
        raise ValueError("the implementation changed after ladder registration")
    for path in ("calibration.json", "calibration-plan.json"):
        if registration["calibration_files"][path] != digest(root / path):
            raise ValueError(f"{path}: ladder calibration changed")
    return registration


def write_counts(path, counts):
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            if not np.array_equal(archive["counts"], counts):
                raise ValueError("the committed master photons changed")
        return digest(path)
    with NamedTemporaryFile(dir=path.parent, delete=False) as pending:
        np.savez_compressed(pending, counts=counts)
        tmp = Path(pending.name)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return digest(path)


def prepare(root):
    calibration = read_json(root / "calibration.json")
    if calibration["plan_sha256"] != digest(root / "calibration-plan.json"):
        raise ValueError("the open calibration plan changed")
    turns = read_json(root / "calibration-plan.json")["turns"]
    registration = {
        "code": code_stamp(), "calibration_files": {path: digest(root / path) for path in
                    ("calibration.json", "calibration-plan.json")},
        "turns": turns, "levels": list(optics.LEVELS), "band": "synthetic reflected light",
        "shape": list(optics.SHAPE), "detector": optics.MASTER, "exposure": optics.EXPOSURE,
        "separation": optics.SEPARATION, "base_image_receipt": digest(BASE_IMAGE_FILE),
        "base_image": read_json(BASE_IMAGE_FILE)["image"], "mode": "blind",
        "criterion": "first tested level with the correct nonzero sign for both members of the pair",
    }
    keep(root / "protocol.json", registration)
    seeds = study.new_seed(root)
    maps, contrasts = study.secret_map(seeds["surface"])
    expected = optics.render(turns, maps)
    totals = expected.sum(axis=(-2, -1))
    if not np.allclose(totals[0], totals[1], rtol=0, atol=study.MIRROR_TOL):
        raise ValueError("the hidden full-disk curves differ under reflection")
    if not np.allclose(expected[0], expected[1, :, ::-1], rtol=0, atol=study.MIRROR_TOL):
        raise ValueError("the hidden expected images fail the reflection check")
    photons = np.random.default_rng(seeds["photons"]).poisson(optics.EXPOSURE * expected[0])
    masters = np.array([photons, photons[:, ::-1]])
    counts_sha = write_counts(root / "private/master.npz", masters)
    truth_path = root / "private/truth.json"
    if truth_path.exists():
        ids = read_json(truth_path)["ids"]
    else:
        ids = {str(n): [secrets.token_hex(16) for _ in maps] for n in optics.LEVELS}
    files = []
    expected_totals = {}
    for level in optics.LEVELS:
        sums = optics.coarsen(masters, level)
        if not np.array_equal(sums.sum(axis=(-1, -2)), masters.sum(axis=(-1, -2))):
            raise ValueError("integer detector binning changes the photon budget")
        means = optics.coarsen(expected, level)
        if not np.allclose(means.sum(axis=(-1, -2)), totals, rtol=study.BIN_TOL, atol=0):
            raise ValueError("detector binning changes expected flux")
        geometry = study.reference_operator(turns, level)
        numerical = calibration["optics"]["numerical_counts"][str(level)]
        reference = (geometry @ maps.reshape(2, -1).T).T.reshape(means.shape)
        if np.any(np.abs(reference - means) * optics.EXPOSURE > np.asarray(numerical)):
            raise ValueError("hidden forward integration exceeds the open numerical envelope")
        expected_totals[str(level)] = means.sum(axis=(-1, -2)).tolist()
        for index, key in enumerate(ids[str(level)]):
            case = root / "cases" / key
            packet = {"id": key, "level": level, "turns": turns, "separation": optics.SEPARATION,
                      "exposure": optics.EXPOSURE, "counts": sums[index].tolist(), "numerical_counts": numerical}
            files.append({"id": key, "level": level, "sha256": keep(case / DEC_INPUT, packet)})
    truth = {"maps": maps.tolist(), "contrasts": contrasts.tolist(), "ids": ids,
             "expected_totals": expected_totals, "photoelectrons": masters.sum(axis=(-1, -2)).tolist()}
    return keep(root / "packages.json", {
        "records": sorted(files, key=lambda row: row["id"]), "truth_sha256": keep(truth_path, truth),
        "master_sha256": counts_sha, "seed_sha256": digest(root / "private/seed.json"),
        "protocol_sha256": digest(root / "protocol.json"),
    })


def checked_packages(root):
    registration = protocol(root)
    packages = read_json(root / "packages.json")
    if packages["protocol_sha256"] != digest(root / "protocol.json"):
        raise ValueError("the ladder packages do not belong to the registered protocol")
    records = packages["records"]
    if len(records) != 6 or sorted(item["level"] for item in records) != [1, 1, 2, 2, 4, 4]:
        raise ValueError("the ladder must contain six packets and two per level")
    keys = [item["id"] for item in records]
    if len(set(keys)) != len(keys) or any(not re.fullmatch(r"[a-f0-9]{32}", key) for key in keys):
        raise ValueError("ladder packet identifiers are invalid")
    for item in records:
        path = root / "cases" / item["id"] / DEC_INPUT
        if item["sha256"] != digest(path):
            raise ValueError("a permitted ladder packet differs from the batch seal")
        packet = read_json(path)
        if packet["level"] != item["level"] or packet["id"] != item["id"]:
            raise ValueError("the packet does not match the ladder registry")
    return registration, packages


def image_for(root, registration):
    path = root / "image.json"
    files = {name: digest(Path(__file__).with_name(name)) for name in ROLE_CODE}
    if path.exists():
        saved = read_json(path)
        if (saved["files"] != files or saved["base"] != registration["base_image"]
                or runtime.docker("image", "inspect", saved["image"], "--format", "{{.Id}}") != saved["image"]):
            raise ValueError("the local ladder image differs from its receipt")
        return saved["image"]
    base = registration["base_image"]
    if (digest(BASE_IMAGE_FILE) != registration["base_image_receipt"]
            or runtime.docker("image", "inspect", base, "--format", "{{.Id}}") != base):
        raise ValueError("the verified offline base image is unavailable")
    cid = runtime.docker("create", "--pull=never", "--network", "none", base)
    try:
        for name in ROLE_CODE:
            runtime.docker("cp", Path(__file__).with_name(name), f"{cid}:/app/exodecoder/{name}")
        entry = 'ENTRYPOINT ["python","-m","exodecoder.ladder_role"]'
        image = runtime.docker("commit", "--change", entry, cid, "exodecoder-reflected-resolution-ladder:0b")
    finally:
        runtime.docker("rm", "-f", cid)
    keep(path, {"image": image, "base": base, "files": files})
    return image


def verified_case(root, case, image, proof):
    key = case["id"]
    decoded = read_json(root / DEC_RESULT)
    if (decoded["id"] != key or decoded["level"] != case["level"]
            or read_json(root / INT_INPUT) != decoded or read_json(root / INT_RESULT) != role.interpret(decoded)):
        raise ValueError("a ladder result does not match its own input, level, or interpretation")
    for name in ("decoder", "interpreter"):
        checks = proof[name]
        profile = checks["profile"]
        allowed = root / "roles" / name / "input.json"
        positive = root / "private/probes" / name / "positive.json"
        isolated = root / "roles" / name / "result/isolation-probe.json"
        if (not all(checks[field] for field in runtime.FLAGS) or profile["image"] != image
                or profile["network"] != "none" or not profile["readonly_root"]
                or profile["mounts"] != {"/allowed/input.json": False, "/out": True}
                or checks["input_sha256"] != digest(allowed) or checks["positive_sha256"] != digest(positive)
                or checks["isolated_sha256"] != digest(isolated) or read_json(isolated)["sibling_available"]):
            raise ValueError("the study lost isolation of a case or another detector level")
    return decoded


def run(root):
    if (root / "freeze.json").exists():
        return checked_freeze(root)[0]
    registration, packages = checked_packages(root)
    image = image_for(root, registration)
    all_proofs = {}
    with runtime.internal_probe_network(image) as (network, host):
        for item in packages["records"]:
            case = root / "cases" / item["id"]
            decoder = runtime.execute_role(case, image, "decoder", "forecast", "decoded.json", network, host)
            keep(case / INT_INPUT, read_json(case / DEC_RESULT))
            interpreter = runtime.execute_role(case, image, "interpreter", "interpret", "interpretation.json",
                                               network, host)
            proof = {"decoder": decoder, "interpreter": interpreter}
            verified_case(case, item, image, proof)
            all_proofs[item["id"]] = proof
    keep(root / "isolation.json", all_proofs)
    files = ["protocol.json", "packages.json", "image.json", "isolation.json"] + [
        f"cases/{item['id']}/{name}" for item in packages["records"] for name in CASE_FILES
    ]
    result = {"mode": "blind", "image": image, "cases": len(all_proofs),
              "artifacts": {name: digest(root / name) for name in files}}
    keep(root / "freeze.json", result)
    return result


def checked_freeze(root):
    path = root / "freeze.json"
    if not path.is_file():
        raise ValueError("all six ladder forecasts and interpretations must be frozen before opening")
    frozen = read_json(path)
    registration, packages = checked_packages(root)
    files = {"protocol.json", "packages.json", "image.json", "isolation.json"} | {
        f"cases/{item['id']}/{name}" for item in packages["records"] for name in CASE_FILES
    }
    if (frozen["mode"] != "blind" or frozen["cases"] != 6 or set(frozen["artifacts"]) != files
            or frozen["image"] != read_json(root / "image.json")["image"]):
        raise ValueError("the batch freeze is incomplete")
    for name, fingerprint in frozen["artifacts"].items():
        if digest(root / name) != fingerprint:
            raise ValueError(f"{name}: the frozen ladder result changed")
    proof = read_json(root / "isolation.json")
    if set(proof) != {item["id"] for item in packages["records"]}:
        raise ValueError("the ladder lacks isolation evidence for one or more levels")
    results = {item["id"]: verified_case(root / "cases" / item["id"], item, frozen["image"], proof[item["id"]])
               for item in packages["records"]}
    return frozen, registration, packages, results


def add_arguments(parser):
    parser.add_argument("--root", type=Path, default=ROOT)
    actions = parser.add_subparsers(dest="ladder_action", required=True)
    actions.add_parser("calibrate").add_argument("--cadence", type=Path, default=study.CADENCE_PATH)
    actions.add_parser("prepare")
    actions.add_parser("run")
    actions.add_parser("evaluate").add_argument("--output", type=Path)


def execute(options):
    from . import ladder_report

    root = options.root.resolve()
    with exclusive_operation(root):
        if options.ladder_action == "calibrate":
            if (root / "calibration.json").exists():
                result = read_json(root / "calibration.json")
                plan = read_json(root / "calibration-plan.json")
                if plan["turns"] != study.observing_turns(options.cadence.resolve()):
                    raise ValueError("the requested cadence differs from the open calibration")
            else:
                result = study.calibrate(root, options.cadence.resolve())
            return {"thresholds": result["thresholds"], "calibration_sha256": digest(root / "calibration.json")}
        if options.ladder_action == "prepare":
            return {"packages_sha256": prepare(root)}
        if options.ladder_action == "run":
            return run(root)
        return ladder_report.evaluate(root, options.output)
