"""Transfer a single ASDC granule at a time, retaining verified resume offsets."""

import http.client
import shutil
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from . import epic_data
from .artifacts import read_json, write_json


HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"
OUTPUT_RESERVE = 96 * 1024**2


class InterruptedTransfer(ValueError):
    pass


def ledger_path(work):
    return work / "private" / "transfer.json"


def load_ledger(work):
    path = ledger_path(work)
    if path.exists():
        return read_json(path)
    return {"received_bytes": 0, "peak_raw_bytes": 0, "attempts": []}


def save_ledger(work, ledger):
    write_json(ledger_path(work), ledger)


def settle_attempt(work, ledger):
    if not ledger["attempts"] or "received_bytes" in ledger["attempts"][-1]:
        return
    attempt = ledger["attempts"][-1]
    source, _ = epic_data.temporary_source(work, attempt["source"])
    size = source.stat().st_size if source.exists() else 0
    if not attempt["offset"] <= size <= attempt["source"]["bytes"]:
        raise ValueError(f"{attempt['source']['id']}: missing or oversized partial download")
    attempt["received_bytes"] = size - attempt["offset"]
    ledger["received_bytes"] += attempt["received_bytes"]
    ledger["peak_raw_bytes"] = max(ledger["peak_raw_bytes"], epic_data.raw_usage(work))
    save_ledger(work, ledger)


def request_remaining(row, destination, offset, token):
    request = Request(row["url"], headers={"User-Agent": "ExoDecoder/0.1"})
    request.add_unredirected_header("Authorization", f"Bearer {token}")
    expected_size = row["bytes"]
    if offset:
        request.add_header("Range", f"bytes={offset}-{expected_size - 1}")
    try:
        with urlopen(request, timeout=60) as incoming:
            if offset:
                expected_range = f"bytes {offset}-{expected_size - 1}/{expected_size}"
                if incoming.status != 206 or incoming.headers.get("Content-Range") != expected_range:
                    raise ValueError(f"{row['id']}: ASDC did not confirm the requested byte range")
            elif incoming.status != 200:
                raise ValueError(f"{row['id']}: unexpected HTTP status {incoming.status}")
            length = incoming.headers.get("Content-Length")
            if length is not None and int(length) != expected_size - offset:
                raise ValueError(f"{row['id']}: NASA response length differs from the manifest")
            with destination.open("ab" if offset else "wb") as target:
                if not offset:
                    signature = incoming.read(len(HDF5_SIGNATURE))
                    if signature != HDF5_SIGNATURE:
                        raise ValueError(f"{row['id']}: NASA response has no HDF5 signature")
                    target.write(signature)
                remaining = expected_size - target.tell()
                while remaining:
                    chunk = incoming.read(min(1024**2, remaining))
                    if not chunk:
                        raise InterruptedTransfer(f"{row['id']}: truncated NASA response")
                    target.write(chunk)
                    remaining -= len(chunk)
    except HTTPError as error:
        if error.code == 408 or 500 <= error.code < 600:
            raise InterruptedTransfer(f"{row['id']}: transient NASA HTTP {error.code}") from None
        raise ValueError(f"{row['id']}: NASA returned HTTP {error.code}") from None
    except (URLError, TimeoutError, ConnectionError, http.client.IncompleteRead):
        raise InterruptedTransfer(f"{row['id']}: connection interrupted") from None


def download(row, destination, work, ledger, permitted_bytes, token):
    epic_data.validate_url(row["url"], row["id"])
    if not token:
        raise ValueError("EARTHDATA_TOKEN is required to fetch new granules")
    for attempt in range(3):
        offset = destination.stat().st_size if destination.exists() else 0
        remaining = row["bytes"] - offset
        if remaining <= 0:
            if remaining == 0:
                return
            raise ValueError(f"{row['id']}: temporary file exceeds its manifest size")
        if epic_data.raw_usage(work) + remaining > epic_data.RAW_LIMIT:
            raise ValueError("the global 2 GiB raw-cache budget would be exceeded")
        if shutil.disk_usage(work).free < remaining + OUTPUT_RESERVE:
            raise ValueError("insufficient free disk space for the granule and 128×128 frames")
        if ledger["received_bytes"] + remaining > permitted_bytes:
            raise ValueError("the approved cumulative NASA transfer budget would be exceeded")
        ledger["attempts"].append({"source": row, "offset": offset})
        save_ledger(work, ledger)
        try:
            request_remaining(row, destination, offset, token)
            return
        except InterruptedTransfer:
            if attempt == 2:
                raise
        finally:
            settle_attempt(work, ledger)
