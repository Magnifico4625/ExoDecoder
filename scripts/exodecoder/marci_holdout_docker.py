"""Use the local Earth runtime and verify the actual isolated MARCI roles."""

import json
import re
import shutil
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from . import marci_holdout_role as role
from .artifacts import digest, read_json, write_json
from .holdout_docker import docker, mount


EARTH_IMAGE = Path("data/earth-epic-sector-holdout/image.json")
TAG = "exodecoder-marci-sector-holdout:0b"
PORT = 17332
FLAGS = ("allowed_read", "private_blocked", "network_blocked", "private_positive", "network_positive")


def image_for(root):
    registration = root / "image.json"
    role_path = Path(role.__file__)
    role_sha = digest(role_path)
    if registration.exists():
        pinned = read_json(registration)
        if (pinned["role_sha256"] != role_sha
                or docker("image", "inspect", pinned["image"], "--format", "{{.Id}}") != pinned["image"]):
            raise ValueError("the local MARCI code image differs from its receipt")
        return pinned

    earth = read_json(EARTH_IMAGE)
    base = earth["image"]
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", base):
        raise ValueError("the Earth runtime image has no full local ID")
    if docker("image", "inspect", base, "--format", "{{.Id}}") != base:
        raise ValueError("the verified Earth runtime is unavailable locally")
    for name in ("physics.py", "holdout_role.py", "artifacts.py"):
        if digest(role_path.with_name(name)) != earth["inputs"][f"exodecoder/{name}"]:
            raise ValueError(f"{name}: the local Earth image does not match the reused code")

    staging = root / "private/code"
    staging.mkdir(parents=True, exist_ok=True)
    source = staging / role_path.name
    shutil.copyfile(role_path, source)
    container_id = docker("create", "--pull=never", "--network", "none", base)
    try:
        docker("cp", source, f"{container_id}:/app/exodecoder/{role_path.name}")
        entry = 'ENTRYPOINT ["python","-m","exodecoder.marci_holdout_role"]'
        image = docker("commit", "--change", entry, container_id, TAG)
    finally:
        docker("rm", "-f", container_id)
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise ValueError("Docker did not return a local MARCI image ID")
    result = {"image": image, "base": base, "role_sha256": role_sha, "earth_image_receipt": digest(EARTH_IMAGE)}
    write_json(registration, result)
    return result


@contextmanager
def internal_probe_network(image):
    name = f"exodecoder-marci-{uuid4().hex[:12]}"
    docker("network", "create", "--internal", name)
    listener = None
    server = (
        "import socketserver\n"
        "class Probe(socketserver.BaseRequestHandler):\n"
        f"    def handle(self): self.request.sendall({role.NETWORK_MARKER + bytes([10])!r})\n"
        f"socketserver.TCPServer(('0.0.0.0',{PORT}),Probe).serve_forever()"
    )
    try:
        listener = docker("run", "-d", "--pull=never", "--network", name,
                          "--entrypoint", "python", image, "-c", server)
        host = docker("inspect", "--format", "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}", listener)
        if not re.fullmatch(r"[0-9.]+", host):
            raise ValueError("no local IP for private probe listener")
        wait = (
            "import socket,time\n"
            "for i in range(24):\n"
            f"    try: socket.create_connection(('127.0.0.1',{PORT}),.2).close();break\n"
            "    except OSError: time.sleep(.15)\n"
            "else: raise SystemExit('local listener failed to start')"
        )
        docker("exec", listener, "python", "-c", wait)
        yield name, host
    finally:
        if listener is not None:
            docker("rm", "-f", listener)
        docker("network", "rm", name)


def isolated_call(image, allowed, output, action, result, network="none", endpoint=(), marker=None):
    output.mkdir(parents=True, exist_ok=True)
    options = ["create", "--pull=never", "--network", network, "--read-only",
               "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user", "65532:65532",
               "--mount", mount(allowed, "/allowed/input.json", True), "--mount", mount(output, "/out")]
    expected = {"/allowed/input.json": False, "/out": True}
    if marker is not None:
        options += ["--mount", mount(marker, "/control/guard.txt", True)]
        expected["/control/guard.txt"] = False
    cid = docker(*options, image, action, "/allowed/input.json", f"/out/{result}", *endpoint)
    try:
        state = json.loads(docker("inspect", cid))[0]
        profile = state["HostConfig"]
        mounts = {record["Destination"]: record["RW"] for record in state["Mounts"]}
        if (mounts != expected or any(record["Type"] != "bind" for record in state["Mounts"])
                or profile["NetworkMode"] != network or not profile["ReadonlyRootfs"]
                or state["Image"] != image or state["Config"]["User"] != "65532:65532"
                or profile["CapDrop"] != ["ALL"] or profile["SecurityOpt"] != ["no-new-privileges"]):
            raise ValueError("Docker role profile differs from the declared isolation")
        docker("start", "-a", cid)
        if docker("inspect", "--format", "{{.State.ExitCode}}", cid) != "0":
            raise ValueError(f"Docker role {action} failed")
    finally:
        docker("rm", "-f", cid)
    return {"image": image, "network": network, "mounts": mounts, "readonly_root": True, "user": "65532:65532"}


def execute_role(root, image, name, action, result, network, host):
    positive = root / "private/probes" / name
    positive.mkdir(parents=True, exist_ok=True)
    marker = positive / "guard.txt"
    marker.write_text(role.PROBE_MARKER, encoding="utf-8")
    sample = positive / "sample.json"
    write_json(sample, {"fixture": "permitted file"})
    isolated_call(image, sample, positive, "probe", "positive.json", network, (host, PORT), marker)
    positive_path = positive / "positive.json"
    baseline = read_json(positive_path)
    if (not baseline["allowed"] or baseline["allowed_sha256"] != digest(sample)
            or not baseline["marker_matches"] or not baseline["network_reached"]):
        raise ValueError(f"{name}: local positive isolation probes did not pass")

    allowed = root / "roles" / name / "input.json"
    output = root / "roles" / name / "result"
    seen = isolated_call(image, allowed, output, "probe", "isolation-probe.json", endpoint=(host, PORT))
    isolated_path = output / "isolation-probe.json"
    isolated = read_json(isolated_path)
    input_sha = digest(allowed)
    if (not isolated["allowed"] or isolated["allowed_sha256"] != input_sha
            or isolated["marker_read"] or isolated["network_reached"]):
        raise ValueError(f"{name}: actual role did not pass isolation")
    actual = isolated_call(image, allowed, output, action, result)
    if actual != seen:
        raise ValueError(f"{name}: calculation does not match the tested profile")
    return {"profile": actual, "input_sha256": input_sha,
            "positive_sha256": digest(positive_path), "isolated_sha256": digest(isolated_path),
            "allowed_read": True, "private_blocked": True, "network_blocked": True,
            "private_positive": True, "network_positive": True}
