import hashlib
import json
import re
import shutil
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4

import h5py

import inspect_epic
from . import physics
from .artifacts import digest, encoded, hexdigest, read_json, write_json


COLLECTION = "C4025357058-LARC_CLOUD"
NASA_HOST = "data.asdc.earthdata.nasa.gov"
GIB = 1024**3
RAW_LIMIT = 2 * GIB
RESERVE = 32 * 1024**2
DAY = 86400
BLOCKS = (0, 1, 2, 4)
NAME = re.compile(r"epic_1b_(\d{14})_04\.h5")


def version():
    files = (Path(__file__), Path(inspect_epic.__file__), Path(physics.__file__))
    return hexdigest(encoded({path.name: digest(path) for path in files}))


def epoch_of(granule_id):
    match = NAME.fullmatch(granule_id)
    if not match:
        raise ValueError(f"not an EPIC L1B V4 granule name: {granule_id}")
    return datetime.strptime(match[1], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)


def validate_url(url, granule_id):
    parsed = urlsplit(url)
    if (parsed.scheme, parsed.netloc) != ("https", NASA_HOST) or not parsed.path.endswith(
        f"/DSCOVR_EPIC_L1B_4/{epoch_of(granule_id):%Y.%m}/{granule_id}"
    ) or parsed.query or parsed.fragment:
        raise ValueError(f"{granule_id}: CMR did not identify an official ASDC download")


def build_manifest(items, start):
    rows = {}
    for item in items:
        granule = item["umm"]
        granule_id = granule["GranuleUR"]
        block = (epoch_of(granule_id) - start).days
        if block not in BLOCKS:
            continue
        archived, = [
            field for field in granule["DataGranule"]["ArchiveAndDistributionInformation"]
            if field.get("Name") == granule_id
        ]
        size = archived.get("SizeInBytes")
        if size is None and archived.get("SizeUnit") == "MB":
            size = round(archived["Size"] * 1024**2)
        if not isinstance(size, int) or size <= 0:
            raise ValueError(f"{granule_id}: no usable size in the NASA catalog")
        checksum = archived["Checksum"]
        if checksum["Algorithm"] != "MD5" or not re.fullmatch(r"[a-fA-F0-9]{32}", checksum["Value"]):
            raise ValueError(f"{granule_id}: expected a catalog MD5")
        url, = sorted({
            link["URL"] for link in granule["RelatedUrls"]
            if link["Type"] == "GET DATA" and link["URL"].endswith("/" + granule_id)
            and urlsplit(link["URL"]).netloc == NASA_HOST
        })
        validate_url(url, granule_id)
        row = {
            "id": granule_id, "block": block, "url": url, "bytes": size,
            "md5": checksum["Value"].lower(),
        }
        if rows.setdefault(granule_id, row) != row:
            raise ValueError(f"{granule_id}: conflicting NASA catalog entries")
    manifest = {"collection": COLLECTION, "start_utc": start.isoformat(), "rows": sorted(
        rows.values(), key=lambda row: row["id"],
    )}
    check_coverage(
        [((epoch_of(row["id"]) - start).total_seconds(), row["block"]) for row in rows.values()],
        BLOCKS, "NASA candidate window",
    )
    return manifest


def catalog(start):
    query = urlencode({
        "collection_concept_id": COLLECTION, "page_size": 150,
        "temporal": f"{start.isoformat()},{(start + timedelta(days=5)).isoformat()}",
    })
    try:
        with urlopen(f"https://cmr.earthdata.nasa.gov/search/granules.umm_json?{query}", timeout=30) as reply:
            result = json.load(reply)
    except (HTTPError, URLError) as error:
        raise ValueError("the public NASA CMR query failed") from error
    if result["hits"] != len(result["items"]):
        raise ValueError("the NASA CMR window did not fit in the requested catalog page")
    return build_manifest(result["items"], start)


def check_coverage(samples, blocks, label):
    for block in blocks:
        times = sorted(time for time, entry_block in samples if entry_block == block)
        edges = [block * DAY, *times, (block + 1) * DAY]
        if len(times) < 10 or max(b - a for a, b in zip(edges, edges[1:])) > 4 * 3600:
            raise ValueError(f"insufficient_data: {label}, UTC day {block + 1}, {len(times)} usable epochs")


def record_path(work, granule_id):
    epoch_of(granule_id)
    return work / "private" / "records" / f"{granule_id}.json"


def existing_record(work, row, processing):
    path = record_path(work, row["id"])
    if not path.is_file():
        return None
    saved = read_json(path)
    if (
        saved["source"] != row or saved["processing_sha256"] != processing
        or saved["collection"] != COLLECTION or len(saved["source_sha256"]) != 64
        or saved["result_sha256"] != hexdigest(encoded(saved["result"]))
    ):
        raise ValueError(f"{row['id']}: committed record conflicts with manifest or extractor")
    return saved


def local_source(directories, granule_id):
    return next((directory / granule_id for directory in directories if (directory / granule_id).is_file()), None)


def raw_usage(work):
    return sum(path.stat().st_size for path in (work / "raw").glob("*") if path.is_file())


def estimate(manifest, work, directories, limit):
    if not (0 < limit <= RAW_LIMIT):
        raise ValueError("the configured raw-cache limit must be positive and at most 2 GiB")
    network, completed, local = [], 0, 0
    processing = version()
    for row in manifest["rows"]:
        if existing_record(work, row, processing) is not None:
            completed += 1
        elif local_source(directories, row["id"]):
            local += 1
        else:
            network.append(row["bytes"])
    raw = raw_usage(work)
    peak = raw + max(network, default=0)
    ancestor = next(path for path in (work, *work.parents) if path.exists())
    return {
        "files": len(manifest["rows"]), "completed": completed, "local_to_import": local,
        "network_files": len(network), "network_bytes": sum(network), "existing_raw_bytes": raw,
        "raw_peak_bytes_upper_bound": peak, "raw_limit_bytes": limit,
        "output_reserve_bytes": RESERVE, "free_bytes": shutil.disk_usage(ancestor).free,
        "working_directory": str(work),
    }


@contextmanager
def writer_lock(work):
    work.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(work / "prepare-lock.sqlite3", timeout=0)
    try:
        connection.execute("BEGIN EXCLUSIVE")
        yield
    finally:
        connection.close()


def temporary_source(work, row):
    raw = work / "raw"
    raw.mkdir(exist_ok=True)
    owner = work / "private" / "owners" / f"{row['id']}.json"
    if not owner.exists():
        name = f"{uuid4().hex}.part"
        write_json(owner, {"name": name, "source": row})
    record = read_json(owner)
    if record["source"] != row or not re.fullmatch("[a-f0-9]{32}\\.part", record["name"]):
        raise ValueError(f"{row['id']}: invalid temporary-file ownership")
    candidate = raw / record["name"]
    if candidate.is_symlink() or candidate.resolve().parent != raw.resolve():
        raise ValueError("temporary path escapes the raw-cache directory")
    return candidate, owner


def digests(path, row):
    if path.stat().st_size != row["bytes"]:
        raise ValueError(f"{row['id']}: incorrect source file size")
    md5, sha = hashlib.md5(usedforsecurity=False), hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024**2):
            md5.update(chunk)
            sha.update(chunk)
    if md5.hexdigest() != row["md5"]:
        raise ValueError(f"{row['id']}: NASA MD5 mismatch")
    return sha.hexdigest()


def download(row, destination, work, limit, permitted_bytes, token):
    validate_url(row["url"], row["id"])
    if not token:
        raise ValueError("EARTHDATA_TOKEN is required to fetch new granules")
    if raw_usage(work) + row["bytes"] > limit:
        raise ValueError("the raw-cache limit would be exceeded")
    if shutil.disk_usage(work).free < row["bytes"] + RESERVE:
        raise ValueError("insufficient free disk space for the granule and compact artifacts")
    ledger_path = work / "private" / "transfer.json"
    ledger = read_json(ledger_path) if ledger_path.exists() else {"attempts": [], "peak_raw_bytes": 0}
    reservation = sum(attempt["bytes"] for attempt in ledger["attempts"]) + row["bytes"]
    if reservation > permitted_bytes:
        raise ValueError("the approved cumulative NASA transfer budget would be exceeded")
    ledger["attempts"].append({"id": row["id"], "bytes": row["bytes"]})
    write_json(ledger_path, ledger)
    request = Request(row["url"], headers={"User-Agent": "ExoDecoder/0.1"})
    # Signed ASDC redirects carry their own authorization. Do not forward the bearer token.
    request.add_unredirected_header("Authorization", f"Bearer {token}")
    remaining = row["bytes"]
    try:
        with urlopen(request, timeout=60) as incoming:
            length = incoming.headers.get("Content-Length")
            if length is not None and int(length) != remaining:
                raise ValueError(f"{row['id']}: NASA content length differs from the manifest")
            if incoming.read(8) != b"\x89HDF\r\n\x1a\n":
                raise ValueError(f"{row['id']}: NASA response has no HDF5 signature")
            with destination.open("xb") as output:
                output.write(b"\x89HDF\r\n\x1a\n")
                remaining -= 8
                while remaining:
                    chunk = incoming.read(min(1024**2, remaining))
                    if not chunk:
                        raise ValueError(f"{row['id']}: truncated NASA response")
                    output.write(chunk)
                    remaining -= len(chunk)
    except HTTPError as error:
        raise ValueError(f"{row['id']}: NASA download returned HTTP {error.code}") from None
    except (URLError, TimeoutError) as error:
        raise ValueError(f"{row['id']}: NASA transfer interrupted") from None
    finally:
        ledger["peak_raw_bytes"] = max(ledger["peak_raw_bytes"], raw_usage(work))
        ledger["attempts"][-1]["written_bytes"] = row["bytes"] - remaining
        write_json(ledger_path, ledger)


def extract(path, row, sha, processing, start):
    result = {"bands": []}
    try:
        with h5py.File(path, "r") as granule:
            attrs = inspect_epic.attributes(
                granule, "granule_version", "product_level", "calibration_file", "geolocation_algorithm",
            )
            result["product"] = attrs
            if attrs.get("granule_version") != "04" or attrs.get("product_level") != "1B":
                raise ValueError("input metadata does not identify L1B V4")
            if not all(attrs.get(key) for key in ("calibration_file", "geolocation_algorithm")):
                raise ValueError("input lacks calibration or geolocation provenance")
            for wavelength in inspect_epic.CHANNELS:
                band = inspect_epic.observe_band(granule, wavelength, False, physics.epic_moments)
                moment = datetime.fromisoformat(band["acquisition_time_utc"]).replace(tzinfo=timezone.utc)
                moment += timedelta(milliseconds=band["attributes"].get("time_start_milliseconds", 0))
                result["bands"].append({
                    "nm": wavelength, "t": (moment - start).total_seconds(),
                    "utc": moment.isoformat(), "q": band["moments"], "y": band["mean_reflectance_full_disk"],
                    "signal": band["sum_reflectance_times_pixel_area"],
                    "area": band["full_mean_denominator_pixels"], "valid_area": band["valid_pixels"],
                    "coverage": band["disk_coverage"], "quality": band["attributes"].get("percent_bad_pixels"),
                    "valid_mean": band["mean_reflectance_valid_disk"],
                })
    except (KeyError, OSError, TypeError, ValueError) as error:
        result["exclude"] = f"unsupported or incomplete granule: {error}"
    return {
        "collection": COLLECTION, "source": row, "source_sha256": sha,
        "processing_sha256": processing, "result_sha256": hexdigest(encoded(result)), "result": result,
    }


def prepare(work, manifest, directories, limit, permitted_bytes, token=None):
    processing = version()
    start = datetime.fromisoformat(manifest["start_utc"])
    with writer_lock(work):
        for stale in (work / "model-input.json",):
            stale.unlink(missing_ok=True)
        records = []
        for row in manifest["rows"]:
            destination, owner = temporary_source(work, row)
            saved = existing_record(work, row, processing)
            if saved is None:
                source = local_source(directories, row["id"])
                if source is None:
                    if destination.exists():
                        try:
                            digests(destination, row)
                        except ValueError:
                            destination.unlink()
                    if not destination.exists():
                        download(row, destination, work, limit, permitted_bytes, token)
                    source = destination
                sha = digests(source, row)
                write_json(record_path(work, row["id"]), extract(source, row, sha, processing, start))
                saved = existing_record(work, row, processing)
            destination.unlink(missing_ok=True)
            owner.unlink()
            records.append(saved)
            print(f"Committed {len(records)}/{len(manifest['rows'])} {row['id']}", flush=True)
        package_records(work, manifest, records)


def package_records(work, manifest, records):
    states = {
        (result["product"]["calibration_file"], result["product"]["geolocation_algorithm"])
        for record in records if "exclude" not in (result := record["result"])
    }
    if len(states) != 1:
        raise ValueError("insufficient_data: the prepared V4 calibration or geolocation is not homogeneous")
    training, geometry, controls, discarded = [], [], [], []
    for index, record in enumerate(records):
        row, result = record["source"], record["result"]
        block = row["block"]
        bands = result["bands"]
        geometry_ok = "exclude" not in result and len(bands) == 2 and all(
            band["q"] is not None and band["q"][0] > 0 and block * DAY <= band["t"] < (block + 1) * DAY
            for band in bands
        )
        usable = geometry_ok and all(band["y"] is not None for band in bands)
        if not usable:
            discarded.append({
                "epoch": index, "day": block, "id": row["id"],
                "reason": result.get("exclude", "incomplete aperture" if geometry_ok else "invalid geometry or timing"),
            })
        if not geometry_ok:
            continue
        for band in bands:
            public = {"epoch": index, "day": block, **{key: band[key] for key in ("nm", "t", "q")}}
            if block == 4:
                geometry.append(public)
                controls.append({**public, "y": band["y"] if usable else None})
            elif usable:
                training.append({**public, "y": band["y"]})
    for wavelength in inspect_epic.CHANNELS:
        check_coverage(
            [(row["t"], row["day"]) for row in training if row["nm"] == wavelength],
            (0, 1, 2), f"training at {wavelength} nm",
        )
    write_json(work / "private" / "diagnostics.json", discarded)
    closed = write_json(work / "private" / "control.json", controls)
    write_json(work / "model-input.json", {
        "training": training, "geometry": geometry, "control_sha256": closed,
        "manifest_sha256": hexdigest(encoded(manifest)),
    })
