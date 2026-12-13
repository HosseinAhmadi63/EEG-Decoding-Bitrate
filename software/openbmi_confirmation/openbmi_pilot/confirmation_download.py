"""Missing-only downloader for the frozen, untouched OpenBMI confirmation cohort.

Old development directories are searched read-only. New transfers, partials,
provenance and manifests belong to the new confirmation package. Source SHA256
values establish local provenance, not publisher-verified integrity.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
import math
from pathlib import Path
import re
import shutil
import time

from .data import records, _looks_like_mat, SYNTHETIC_MARKER
from .io_utils import read_json, write_json, file_sha256

USER_AGENT = "OpenBMI-Confirmation/1.0"


def _key(record):
    return f"{record['paradigm']}_s{record['subject']:02d}_day{record['session']}"


def _protected(config):
    values = [config.get(key) for key in ("train_data_dir", "prior_pilot_dir", "prior_stage2_dir", "prior_results_dir")]
    values.extend(config.get("prior_test_search_dirs", []))
    return [Path(value).resolve() for value in values if value]


def _validate(config):
    subjects = [int(value) for value in config["test_subjects"]]
    training = set(int(value) for value in config.get("training_subjects", range(1, 11)))
    if not subjects or len(set(subjects)) != len(subjects) or any(value < 11 or value > 54 for value in subjects):
        raise ValueError("Confirmation downloads require untouched subject IDs from 11 through 54.")
    if training.intersection(subjects):
        raise ValueError("Confirmation download subjects overlap the development training cohort.")
    if config.get("allow_synthetic"):
        raise ValueError("Real-data downloading is disabled for synthetic configurations.")
    target = Path(config["test_data_dir"]).resolve()
    output = Path(config["work_dir"]).resolve()
    for candidate in (target, output):
        if any(candidate.is_relative_to(old) or old.is_relative_to(candidate) for old in _protected(config)):
            raise ValueError("New confirmation data/results must be separate from the protected development directories.")
    if (target / SYNTHETIC_MARKER).exists():
        raise ValueError("Refusing real-data downloading into a synthetic root.")


def existing_records(config, subjects=None, paradigms=None, sessions=None):
    """Resolve deterministic MAT locations, preferring existing files without copying.

    Explicit development IDs resolve only inside train_data_dir. Other IDs
    search new test_data_dir first, then configured read-only prior locations.
    Merely resolving a record does not certify a local file as complete.
    """
    subjects = config["test_subjects"] if subjects is None else subjects
    paradigms = config["paradigms"] if paradigms is None else paradigms
    sessions = config["sessions"] if sessions is None else sessions
    new = Path(config["test_data_dir"]).resolve()
    train = Path(config["train_data_dir"]).resolve()
    training = set(int(value) for value in config.get("training_subjects", range(1, 11)))
    prior = [Path(value).resolve() for value in config.get("prior_test_search_dirs", [str(train)])]
    result = []
    for template in records(new, subjects, sessions, paradigms):
        relative = Path(template["path"]).relative_to(new)
        roots = [train] if template["subject"] in training else list(dict.fromkeys([new] + prior))
        candidates = [root / relative for root in roots]
        selected = next((path for path in candidates if path.is_file()), candidates[0])
        root = next(root for root in roots if selected.is_relative_to(root))
        item = dict(template, path=str(selected), data_dir=str(root), candidate_paths=[str(p) for p in candidates],
                    relative_path=relative.as_posix(), download_path=str(new / relative),
                    read_only_source=not selected.is_relative_to(new))
        item["synthetic"] = (root / SYNTHETIC_MARKER).is_file()
        item["data_kind"] = "synthetic" if item["synthetic"] else "real"
        result.append(item)
    return result


def _remote(record, timeout=30):
    import requests
    errors = []
    try:
        with requests.head(record["url"], timeout=(timeout, timeout), allow_redirects=True,
                           headers={"Accept-Encoding": "identity", "User-Agent": USER_AGENT}) as response:
            response.raise_for_status()
            length = response.headers.get("Content-Length", "")
            size = int(length) if length.isdigit() else None
            if size is not None and size < 128:
                raise ValueError("Remote response is too short to be a MATLAB file.")
            if size is not None:
                return {"size_bytes": size, "etag": response.headers.get("ETag"),
                        "last_modified": response.headers.get("Last-Modified"), "probe_status": "remote"}
            errors.append("HEAD response had no complete length")
    except (requests.RequestException, OSError, ValueError) as error:
        errors.append(str(error))
    # Some mirrors disable HEAD. A streamed one-byte range request can establish
    # the complete length without consuming the EEG response body. Even if the
    # server ignores Range and sends 200, closing the stream avoids a full fetch.
    try:
        with requests.get(record["url"], timeout=(timeout, timeout), allow_redirects=True, stream=True,
                          headers={"Accept-Encoding": "identity", "User-Agent": USER_AGENT,
                                   "Range": "bytes=0-0"}) as response:
            response.raise_for_status()
            if response.status_code == 206:
                match = re.fullmatch(r"bytes 0-0/(\d+)", response.headers.get("Content-Range", ""))
                size = int(match[1]) if match else None
            elif response.status_code == 200:
                length = response.headers.get("Content-Length", "")
                size = int(length) if length.isdigit() else None
            else:
                size = None
            if size is None or size < 128:
                raise ValueError("Metadata range request did not establish a complete MATLAB length.")
            return {"size_bytes": size, "etag": response.headers.get("ETag"),
                    "last_modified": response.headers.get("Last-Modified"), "probe_status": "range_get_metadata"}
    except (requests.RequestException, OSError, ValueError) as error:
        errors.append(str(error))
    return {"size_bytes": None, "etag": None, "last_modified": None,
            "probe_status": "failed", "probe_error": "; ".join(errors)}


def _sidecar(path, record):
    sidecar = Path(path).with_name(Path(path).name + ".download.json")
    try:
        value = read_json(sidecar)
        return value if isinstance(value, dict) and value.get("url") == record["url"] and int(value.get("bytes", 0)) >= 128 else {}
    except (OSError, ValueError, TypeError):
        return {}


def _known_records(config):
    try:
        return {_key(item): item for item in read_json(Path(config["work_dir"]) / "download_manifest.json")["records"]}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _known_at_path(known, record, path):
    return (known and known.get("url") == record["url"]
            and Path(known.get("path", "")).resolve() == Path(path).resolve()
            and len(str(known.get("sha256", ""))) == 64)


def _local_state(record, remote, known=None):
    failures = []
    for name in record["candidate_paths"]:
        path = Path(name)
        if not path.is_file():
            continue
        sidecar = _sidecar(path, record)
        cached = known if _known_at_path(known, record, path) else {}
        expected = remote.get("size_bytes") or sidecar.get("bytes") or cached.get("size_bytes")
        try:
            if path.stat().st_size < 128 or not _looks_like_mat(path):
                failures.append({"path": str(path), "reason": "not_a_matlab_file"}); continue
            if expected is None:
                failures.append({"path": str(path), "reason": "length_unverified"}); continue
            if path.stat().st_size != int(expected):
                failures.append({"path": str(path), "reason": "length_mismatch"}); continue
            if sidecar.get("etag") and remote.get("etag") and sidecar["etag"] != remote["etag"]:
                failures.append({"path": str(path), "reason": "remote_etag_changed"}); continue
            return {"status": "existing", "path": str(path), "bytes": path.stat().st_size,
                    "expected_bytes": int(expected), "local_validation": "MATLAB header plus independently recorded/remote length",
                    "sidecar_sha256": sidecar.get("sha256") or cached.get("sha256"), "invalid_candidates": failures}
        except OSError as error:
            failures.append({"path": str(path), "reason": str(error)})
    return {"status": "missing" if not failures else "invalid_or_unverified", "path": record["download_path"],
            "expected_bytes": remote.get("size_bytes") or remote.get("expected_bytes"), "invalid_candidates": failures}


def plan_download(config, probe=True):
    _validate(config)
    items = existing_records(config)
    if any(item.get("synthetic") for item in items):
        raise ValueError("A confirmation source search directory contains synthetic data.")
    known = _known_records(config)
    def metadata(record):
        previous = known.get(_key(record), {})
        for candidate in record["candidate_paths"]:
            path = Path(candidate)
            if path.is_file() and _known_at_path(previous, record, path):
                stat = path.stat()
                if previous.get("size_bytes") == stat.st_size and previous.get("mtime_ns") == stat.st_mtime_ns:
                    return {"size_bytes": stat.st_size, "etag": previous.get("etag"),
                            "last_modified": previous.get("last_modified"), "probe_status": "verified_local_manifest"}
        return _remote(record) if probe else {"size_bytes": None, "etag": None, "last_modified": None,
                                             "probe_status": "not_requested"}
    if probe:
        workers = min(4, max(1, int(config.get("download_probe_workers", 4))))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            remotes = list(pool.map(metadata, items))
    else:
        remotes = [metadata(record) for record in items]
    planned = []
    for record, remote in zip(items, remotes):
        local = _local_state(record, remote, known.get(_key(record)))
        item = {**record, **remote, **local}
        partial = Path(item["download_path"] + ".part")
        resume_bytes = 0
        if local["status"] != "existing" and partial.is_file() and item.get("expected_bytes") is not None:
            try:
                old_identity = read_json(str(partial) + ".json")
                if (_same_source(old_identity, _source_identity(item))
                        and 0 <= partial.stat().st_size <= int(item["expected_bytes"])):
                    resume_bytes = partial.stat().st_size
            except (OSError, ValueError, TypeError):
                pass
        item["resumable_partial_bytes"] = resume_bytes
        planned.append(item)
    missing = [item for item in planned if item["status"] != "existing"]
    expected = sum(item["size_bytes"] for item in planned if item.get("size_bytes") is not None)
    transfer = sum(item["expected_bytes"] - item["resumable_partial_bytes"]
                   for item in missing if item.get("expected_bytes") is not None)
    location = Path(config["test_data_dir"]).resolve()
    while not location.exists():
        location = location.parent
    free = shutil.disk_usage(location).free
    reserve = int(float(config.get("workspace_reserve_gib", 30)) * 1024**3)
    plan = {"schema": 1, "records": planned, "expected_files": len(planned),
            "existing_files": len(planned) - len(missing), "missing_files": len(missing),
            "remote_bytes_known": expected, "transfer_bytes_known": transfer,
            "unknown_size_files": sum(item.get("expected_bytes") is None for item in missing),
            "download_root": str(Path(config["test_data_dir"]).resolve()),
            "download_volume_free_bytes": free, "workspace_reserve_bytes": reserve,
            "recommended_free_bytes_known": transfer + reserve,
            "cache_note": "Test processing uses bounded per-run/participant working storage, not another full-cohort cache.",
            "checksum_note": "Source SHA256 values are local provenance hashes; no publisher checksum is asserted."}
    write_json(Path(config["work_dir"]) / "download_plan.json", plan)
    logging.info("Confirmation data: %d/%d validated local files; %d additional files; known missing bytes %.2f GiB",
                 plan["existing_files"], plan["expected_files"], plan["missing_files"], transfer / 1024**3)
    if plan["unknown_size_files"]:
        logging.warning("%d missing files lack a remote length; they must obtain an exact HTTP length before completion.", plan["unknown_size_files"])
    return plan


def _check_transfer_space(config, ordered, current_records, known):
    """Gate the whole missing cohort before transferring any new EEG payload."""
    remaining = 0
    unknown = []
    for planned in ordered:
        current = current_records[_key(planned)]
        state = _local_state(current, planned, known.get(_key(planned)))
        if state["status"] == "existing":
            continue
        expected = state.get("expected_bytes")
        if expected is None:
            unknown.append(_key(planned)); continue
        expected = int(expected)
        if expected < 128:
            raise ValueError("A missing recording has an invalid expected complete length. Re-run the data plan.")
        partial = Path(current["download_path"] + ".part")
        offset = 0
        if partial.is_file():
            try:
                old = read_json(str(partial) + ".json")
                identity = _source_identity({**current, **planned})
                if _same_source(old, identity) and 0 <= partial.stat().st_size <= expected:
                    offset = partial.stat().st_size
            except (OSError, ValueError, TypeError):
                pass
        remaining += expected - offset
    if unknown:
        raise ValueError(f"Complete lengths could not be verified for {len(unknown)} missing confirmation recordings "
                         f"(first: {unknown[0]}). Check network/TLS/source access and rerun the data plan. "
                         "No EEG-file transfer was started.")
    headroom = float(config.get("workspace_reserve_gib", 30))
    if not math.isfinite(headroom) or headroom < 0:
        raise ValueError("workspace_reserve_gib must be a finite, nonnegative number.")
    reserve = int(headroom * 1024**3)
    volume = Path(config["test_data_dir"]).resolve()
    while not volume.exists():
        volume = volume.parent
    free = shutil.disk_usage(volume).free
    if free < remaining + reserve:
        raise OSError(f"Insufficient space before confirmation downloading: {remaining / 1024**3:.2f} GiB of verified "
                      f"remaining transfers plus {reserve / 1024**3:.2f} GiB working reserve are required; "
                      f"{free / 1024**3:.2f} GiB is free. No EEG-file transfer was started.")
    return {"remaining_transfer_bytes": remaining, "workspace_reserve_bytes": reserve, "free_bytes": free}


def _source_identity(record):
    return {"url": record["url"], "etag": record.get("etag"), "last_modified": record.get("last_modified"),
            "size_bytes": record.get("expected_bytes") or record.get("size_bytes")}


def _same_source(old, current):
    if not isinstance(old, dict):
        return False
    if old.get("url") != current["url"]:
        return False
    for key in ("etag", "last_modified", "size_bytes"):
        if old.get(key) is not None and current.get(key) is not None and old[key] != current[key]:
            return False
    return True


def _download_one(record, config, timeout=60):
    import requests
    path = Path(record["download_path"]).resolve()
    root = Path(config["test_data_dir"]).resolve()
    if not path.is_relative_to(root) or any(path.is_relative_to(old) for old in _protected(config)):
        raise ValueError("Refusing a write outside the new confirmation data root.")
    if record.get("synthetic") or record["subject"] in set(config.get("training_subjects", range(1, 11))):
        raise ValueError("Refusing a download for synthetic/development data.")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        # Preserve an invalid final file, then obtain a new complete original.
        saved = path.with_name(path.name + f".invalid-{time.time_ns()}")
        path.replace(saved)
        logging.warning("Preserved an unverified/incomplete final file at %s", saved)
    partial = path.with_name(path.name + ".part")
    metadata = partial.with_name(partial.name + ".json")
    identity = _source_identity(record)
    if partial.exists():
        try:
            old_identity = read_json(metadata)
        except (OSError, ValueError):
            old_identity = {}
        if not _same_source(old_identity, identity):
            preserved = partial.with_name(partial.name + f".unmatched-{time.time_ns()}")
            partial.replace(preserved)
            metadata.unlink(missing_ok=True)
            logging.warning("Partial source identity was unavailable/changed; retained it at %s", preserved)
        else:
            # Preserve validators learned by an earlier attempt when a fresh
            # metadata probe could not provide them this time.
            for key in ("etag", "last_modified", "size_bytes"):
                if identity.get(key) is None and old_identity.get(key) is not None:
                    identity[key] = old_identity[key]
    write_json(metadata, identity)
    last_error = None
    for attempt in range(4):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"Accept-Encoding": "identity", "User-Agent": USER_AGENT}
        if offset:
            headers["Range"] = f"bytes={offset}-"
            if identity.get("etag"):
                headers["If-Range"] = identity["etag"]
            elif identity.get("last_modified"):
                headers["If-Range"] = identity["last_modified"]
        try:
            with requests.get(record["url"], timeout=(timeout, timeout), allow_redirects=True,
                              headers=headers, stream=True) as response:
                if identity.get("etag") and response.headers.get("ETag") not in (None, identity["etag"]):
                    raise ValueError("The response ETag changed after planning; re-run the download plan.")
                if response.status_code == 416:
                    match = re.fullmatch(r"bytes \*/(\d+)", response.headers.get("Content-Range", ""))
                    if not match or int(match[1]) != offset or offset < 128 or not _looks_like_mat(partial):
                        raise ValueError("Unsatisfied Range did not establish a complete MATLAB partial.")
                    if identity.get("size_bytes") is not None and int(identity["size_bytes"]) != offset:
                        raise ValueError("Unsatisfied Range length conflicts with the frozen transfer identity.")
                    total = offset
                else:
                    response.raise_for_status()
                    if response.status_code not in (200, 206):
                        raise ValueError(f"Unexpected HTTP status {response.status_code}.")
                    if response.status_code == 206:
                        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                        if not match or int(match[1]) != offset or int(match[2]) < offset or int(match[3]) <= int(match[2]):
                            raise ValueError("Inconsistent Content-Range; partial retained without appending.")
                        total = int(match[3])
                        if identity.get("etag") and response.headers.get("ETag") not in (None, identity["etag"]):
                            raise ValueError("The resumed response ETag changed; partial retained.")
                        mode = "ab"
                    else:
                        length = response.headers.get("Content-Length", "")
                        if not length.isdigit():
                            raise ValueError("A full transfer requires Content-Length; no unverified final file will be created.")
                        total = int(length)
                        offset = 0
                        mode = "wb"
                    if identity.get("size_bytes") is not None and total != int(identity["size_bytes"]):
                        raise ValueError("Remote length changed after planning; re-run the download plan before continuing.")
                    free = shutil.disk_usage(path.parent).free
                    if total - offset + 64 * 1024**2 > free:
                        raise OSError("Insufficient disk space for the remaining transfer plus a 64 MiB reserve.")
                    transferred, last_progress = offset, time.monotonic()
                    # Update identity before bytes so a later process can establish a safe resume.
                    identity.update(size_bytes=total)
                    if response.headers.get("ETag"):
                        identity["etag"] = response.headers["ETag"]
                    if response.headers.get("Last-Modified"):
                        identity["last_modified"] = response.headers["Last-Modified"]
                    write_json(metadata, identity)
                    with partial.open(mode) as stream:
                        for chunk in response.iter_content(chunk_size=4 * 1024**2):
                            if chunk:
                                if transferred + len(chunk) > total:
                                    raise ValueError("Response exceeded its declared complete length.")
                                stream.write(chunk); transferred += len(chunk)
                                if time.monotonic() - last_progress >= 5:
                                    logging.info("%s: %.2f / %.2f GiB", path.name, transferred / 1024**3, total / 1024**3)
                                    last_progress = time.monotonic()
                    if partial.stat().st_size != total:
                        raise OSError(f"Incomplete transfer: {partial.stat().st_size} of {total} bytes; partial retained.")
                if partial.stat().st_size < 128 or not _looks_like_mat(partial):
                    raise ValueError("Downloaded content is not a MATLAB file; no final file was created.")
                digest = file_sha256(partial)
                partial.replace(path)
                provenance = {"url": record["url"], "bytes": total, "sha256": digest,
                              "etag": identity.get("etag"), "last_modified": identity.get("last_modified"),
                              "checksum_source": "locally computed; not a publisher-verified checksum"}
                write_json(path.with_name(path.name + ".download.json"), provenance)
                metadata.unlink(missing_ok=True)
                return {**record, **provenance, "path": str(path), "status": "downloaded", "resumed": offset > 0}
        except (requests.RequestException, OSError, ValueError) as error:
            last_error = error
            if path.is_file() and not partial.exists():
                raise RuntimeError(f"The complete MATLAB file was saved at {path}, but its provenance write failed. "
                                   "Rerun to verify and reuse that existing file; no repeated transfer is needed.") from error
            if isinstance(error, ValueError) or "Insufficient disk" in str(error):
                break
            if attempt < 3:
                time.sleep(2**attempt)
    raise RuntimeError(f"Could not download {record['url']}: {last_error}. Valid partial data remain at {partial}; rerun to resume.") from last_error


def download_missing(config, plan=None):
    _validate(config)
    plan = plan_download(config, probe=True) if plan is None else plan
    expected = existing_records(config)
    if any(item.get("synthetic") for item in expected):
        raise ValueError("A confirmation source search directory contains synthetic data.")
    identities = {(_key(record), record["url"]) for record in expected}
    if (len(plan["records"]) != len(expected)
            or identities != {(_key(record), record["url"]) for record in plan["records"]}):
        raise ValueError("Download plan does not match the frozen confirmation cohort.")
    planned = {_key(record): record for record in plan["records"]}
    ordered = [planned[_key(record)] for record in expected]
    output = Path(config["work_dir"])
    previous = _known_records(config)
    current_records = {_key(record): record for record in existing_records(config)}
    _check_transfer_space(config, ordered, current_records, previous)
    manifest = {"schema": 1, "expected_files": len(expected), "records": [], "complete": False,
                "checksum_note": "SHA256 is local provenance; no publisher checksum is asserted."}
    for number, record in enumerate(ordered, 1):
        logging.info("Confirmation file %d/%d: %s", number, len(expected), _key(record))
        # Recheck paths at the moment of use, including an old read-only alternative.
        current = current_records[_key(record)]
        state = _local_state(current, record, previous.get(_key(record)))
        if state["status"] == "existing":
            path = Path(state["path"])
            old = previous.get(_key(record), {})
            stat = path.stat()
            prior_verified = (old.get("path") == str(path) and old.get("url") == record["url"]
                              and old.get("mtime_ns") == stat.st_mtime_ns and old.get("size_bytes") == stat.st_size
                              and len(str(old.get("sha256", ""))) == 64)
            digest = old["sha256"] if prior_verified else file_sha256(path)
            expected_digest = state.get("sidecar_sha256")
            if not expected_digest and old.get("path") == str(path) and old.get("url") == record["url"]:
                expected_digest = old.get("sha256")
            if expected_digest and digest != expected_digest:
                raise ValueError(f"An existing file's SHA256 differs from its local provenance: {path}. It was not modified.")
            item = {**current, **state, "sha256": digest, "status": "existing_verified",
                    "etag": record.get("etag") or old.get("etag"),
                    "last_modified": record.get("last_modified") or old.get("last_modified")}
        else:
            item = _download_one({**current, **record, "download_path": current["download_path"]}, config)
        final = Path(item["path"])
        stat = final.stat()
        item.update(size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, source_sha256=item["sha256"],
                    data_dir=str(final.parent.parent.parent),
                    read_only_source=not final.is_relative_to(Path(config["test_data_dir"]).resolve()))
        manifest["records"].append(item)
        write_json(output / "download_manifest.json", manifest)
    manifest["complete"] = True
    manifest["existing_files_reused"] = sum(item["status"] == "existing_verified" for item in manifest["records"])
    manifest["downloaded_files"] = len(expected) - manifest["existing_files_reused"]
    write_json(output / "download_manifest.json", manifest)
    logging.info("Confirmation download complete: %d reused, %d downloaded; existing development files untouched.",
                 manifest["existing_files_reused"], manifest["downloaded_files"])
    return manifest
