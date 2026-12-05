import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from urllib.request import Request, urlopen

from .artifacts import digest, read_json, write_json
from .marci_pilot import ARCHIVE


LIMIT_BYTES = 128 * 1024**2
OUTPUT_RESERVE = 1024**2


class BudgetExceeded(ValueError):
    pass


@contextmanager
def exclusive_operation(root):
    root.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(root / "operation.sqlite", timeout=1) as conn:
        conn.execute("BEGIN EXCLUSIVE")
        yield


def stored_bytes(root):
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


class Archive:
    def __init__(self, root, limit=LIMIT_BYTES, opener=urlopen):
        self.root = root
        self.limit = limit
        self.opener = opener
        self.journal = root / "transfer.json"
        self.state = read_json(self.journal) if self.journal.exists() else {"charged_bytes": 0, "files": {}}

    def request(self, relative, method="GET"):
        if not re.fullmatch(r"data/data_[A-Z]\d{2}/[\w/.-]+", relative) or ".." in Path(relative).parts:
            raise ValueError(f"unrecognized MARCI archive path: {relative}")
        url = f"{ARCHIVE}/{relative}"
        response = self.opener(Request(url, method=method, headers={"Accept-Encoding": "identity"}), timeout=30)
        if response.geturl() != url or response.headers.get("Content-Encoding", "identity") != "identity":
            response.close()
            raise ValueError(f"unexpected archive redirect or encoding: {url}")
        return response

    def size(self, relative):
        with self.request(relative, "HEAD") as response:
            length = response.headers.get("Content-Length")
            return (int(length) if length and length.isdecimal() and int(length) else None,
                    response.headers.get("ETag"))

    def get(self, relative, local, expected_size=None, etag=None):
        path = self.root / local
        partial = path.with_suffix(path.suffix + ".part")
        info = self.state["files"].get(local)
        if info:
            if info["url"] != f"{ARCHIVE}/{relative}" or expected_size not in (None, info["bytes"]):
                raise ValueError(f"saved origin differs from the plan: {local}")
            if not path.exists() and partial.is_file() and digest(partial) == info["sha256"]:
                partial.replace(path)
            if not path.exists() or path.stat().st_size != info["bytes"] or digest(path) != info["sha256"]:
                raise ValueError(f"saved input differs from its SHA-256: {local}")
            return info
        if path.exists():
            raise ValueError(f"untracked local input: {local}")
        partial.unlink(missing_ok=True)
        if expected_size is not None:
            self.check_budget(expected_size)
        with self.request(relative) as response:
            length = response.headers.get("Content-Length")
            if not length or not length.isdecimal() or not int(length):
                raise ValueError(f"missing content length: {relative}")
            size = int(length)
            if expected_size not in (None, size) or (etag and response.headers.get("ETag") != etag):
                raise ValueError(f"archive file changed after planning: {relative}")
            self.check_budget(size)
            # Keep the whole reservation charged if the process is killed mid-transfer.
            self.state["charged_bytes"] += size
            write_json(self.journal, self.state)
            received = 0
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with partial.open("xb") as stream:
                    while received < size:
                        chunk = response.read1(min(256 * 1024, size - received))
                        if not chunk:
                            break
                        received += len(chunk)
                        stream.write(chunk)
            except BaseException:
                # The last read may have received bytes that could not be counted.
                partial.unlink(missing_ok=True)
                raise
            if received != size:
                self.state["charged_bytes"] -= size - received
                write_json(self.journal, self.state)
                partial.unlink(missing_ok=True)
                raise OSError(f"truncated response for {relative}: {received} of {size} bytes")
        info = {"url": f"{ARCHIVE}/{relative}", "bytes": size, "sha256": digest(partial)}
        self.state["files"][local] = info
        write_json(self.journal, self.state)
        partial.replace(path)
        return info

    def check_budget(self, additional):
        if self.state["charged_bytes"] + additional > self.limit:
            raise BudgetExceeded("transfer budget exhausted")
        if stored_bytes(self.root) + additional + OUTPUT_RESERVE > self.limit:
            raise BudgetExceeded("disk budget exhausted")
