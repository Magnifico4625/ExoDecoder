import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def hexdigest(payload):
    return hashlib.sha256(payload).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = encoded(value)
    with NamedTemporaryFile(dir=path.parent, delete=False) as pending:
        pending.write(payload)
        pending.flush()
        os.fsync(pending.fileno())
        temporary = Path(pending.name)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    if path.read_bytes() != payload:
        raise ValueError(f"{path}: committed artifact differs from its input")
    return hexdigest(payload)
