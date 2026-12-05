"""Build code-only role images and verify the actual container profile."""

import re
import shutil
import subprocess
from pathlib import Path

from . import holdout_role
from .artifacts import digest, read_json
from .sector_forward import keep


TAG = "exodecoder-sector-holdout:0b"


def docker(*args):
    child = subprocess.run(["docker", *map(str, args)], capture_output=True, text=True, check=False,
                           encoding="utf-8", errors="replace")
    if child.returncode:
        raise ValueError(f"Docker {args[0]} failed: {child.stderr.strip()[-900:]}")
    return child.stdout.strip()


def build(root, base):
    if not base:
        raise ValueError("the Docker image build requires the already pulled base image or digest")
    resolved = docker("image", "inspect", base, "--format", "{{index .RepoDigests 0}}")
    if not re.fullmatch(r"[a-z0-9._/-]+@sha256:[0-9a-f]{64}", resolved):
        raise ValueError("Docker did not resolve a pinned base digest")
    context = root / "runtime-context"
    package = context / "exodecoder"
    package.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path("scripts") / "holdout.Dockerfile", context / "Dockerfile")
    import inspect_epic

    shutil.copyfile(Path(inspect_epic.__file__), context / "inspect_epic.py")
    for name in ("__init__.py", "physics.py", "artifacts.py", "holdout_role.py"):
        shutil.copyfile(Path(__file__).with_name(name), package / name)
    sources = {path.relative_to(context).as_posix(): digest(path) for path in sorted(context.rglob("*.py"))}
    print("Building the code-only Linux image for both roles.", flush=True)
    docker("build", "--pull=false", "--build-arg", f"BASE={resolved}", "--tag", TAG, context)
    image = docker("image", "inspect", TAG, "--format", "{{.Id}}")
    result = {"image": image, "base": resolved, "dockerfile_sha256": digest(context / "Dockerfile"),
              "inputs": sources}
    keep(root / "image.json", result)
    return result


def mount(source, target, read_only=False):
    return f"type=bind,source={source},target={target}" + (",readonly" if read_only else "")


def container(image, allowed, output, action, result, network="none", sentinel=None):
    args = ["run", "--rm", "--pull=never", "--network", network, "--read-only",
            "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user", "65532:65532",
            "--mount", mount(allowed, "/allowed/input.json", True),
            "--mount", mount(output, "/out")]
    if sentinel is not None:
        args += ["--mount", mount(sentinel, "/control/guard.txt", True)]
    docker(*args, image, action, "/allowed/input.json", f"/out/{result}")


def run_role(root, image, name, action, result):
    if not image or not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise ValueError("blind requires the full ID of the code-only Docker image")
    image_receipt = read_json(root / "image.json")
    if image_receipt["image"] != image or image_receipt["inputs"]["exodecoder/holdout_role.py"] != digest(
        Path(holdout_role.__file__)
    ):
        raise ValueError("the Docker image or role code differs from the verified build")
    allowed = root / "roles" / name / "input.json"
    output = root / "roles" / name / "result"
    output.mkdir(exist_ok=True)
    positive_files = root / "private" / "positive-probe" / name
    positive_files.mkdir(parents=True, exist_ok=True)
    sample = positive_files / "sample.json"
    keep(sample, {"fixture": "permitted file"})
    control = positive_files / "guard.txt"
    marker = "exodecoder: validation-only control probe"
    control.write_text(marker, encoding="utf-8")
    container(image, sample, positive_files, "probe", "network-positive.json", network="bridge", sentinel=control)
    baseline = read_json(positive_files / "network-positive.json")
    positive = (baseline["network_connected"] and baseline["control_read"]
                and baseline["control_content"] == marker and baseline["allowed_sha256"] == digest(sample))
    if not positive:
        raise ValueError(f"{name}: the external network or known private-file positive control failed")
    container(image, allowed, output, "probe", "isolation-probe.json")
    isolated = read_json(output / "isolation-probe.json")
    if (not isolated["allowed_json"] or isolated["allowed_sha256"] != digest(allowed)
            or isolated["network_connected"] or isolated["control_read"]):
        raise ValueError(f"{name}: the actual role profile did not pass isolation")
    container(image, allowed, output, action, result)
    return {name: {"network": "none", "image": image, "input_sha256": digest(allowed),
                   "allowed_read": True, "control_blocked": True, "network_blocked": True,
                   "network_positive": True, "control_positive": True,
                   "positive_probe_sha256": digest(positive_files / "network-positive.json"),
                   "isolated_probe_sha256": digest(output / "isolation-probe.json"),
                   "network_endpoint": isolated["network_endpoint"]}}
