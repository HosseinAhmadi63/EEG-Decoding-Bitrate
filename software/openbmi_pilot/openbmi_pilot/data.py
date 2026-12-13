"""Offline-only reader and resumable downloader for original OpenBMI MAT files.

The original release stores ``x`` as time x EEG channels in microvolts.  This
module deliberately does not read online test labels or auxiliary EMG channels.
The data source and the assumed MATLAB event-index convention are recorded in
each run's audit record; no time-index heuristic silently changes that choice.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.io import loadmat

from .contracts import Run

SOURCE_ROOT = (
    "https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/"
    "10.5524/100001_101000/100542"
)
SYNTHETIC_MARKER = "SYNTHETIC_DATA.json"
CLASS_NAMES = {
    "MI": ["right_hand", "left_hand"],
    "SSVEP": ["12.0", "8.57", "6.67", "5.45"],
    "ERP": ["Target", "NonTarget"],
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def records(
    data_dir: str | Path,
    subjects: Iterable[int],
    sessions: Iterable[int],
    paradigms: Iterable[str],
) -> list[dict[str, Any]]:
    """Return deterministic original-release locations without downloading."""
    root = Path(data_dir).expanduser().resolve()
    subjects = sorted(set(int(value) for value in subjects))
    sessions = sorted(set(int(value) for value in sessions))
    paradigms = list(dict.fromkeys(str(value).upper() for value in paradigms))
    paradigms = ["ERP" if value == "P300" else value for value in paradigms]
    if not subjects or any(value < 1 or value > 54 for value in subjects):
        raise ValueError("OpenBMI subject IDs must be integers from 1 through 54.")
    if not sessions or any(value not in (1, 2) for value in sessions):
        raise ValueError("OpenBMI sessions must be 1 and/or 2.")
    if not paradigms or any(value not in CLASS_NAMES for value in paradigms):
        raise ValueError("Paradigms must be MI, SSVEP, and/or ERP (P300).")
    synthetic = (root / SYNTHETIC_MARKER).is_file()
    output = []
    for subject in subjects:
        for session in sessions:
            for paradigm in paradigms:
                relative = (
                    Path(f"session{session}")
                    / f"s{subject}"
                    / f"sess{session:02d}_subj{subject:02d}_EEG_{paradigm}.mat"
                )
                output.append(
                    {
                        "subject": subject,
                        "session": session,
                        "paradigm": paradigm,
                        "path": str(root / relative),
                        "url": f"{SOURCE_ROOT}/{relative.as_posix()}",
                        "data_dir": str(root),
                        "synthetic": synthetic,
                        "data_kind": "synthetic" if synthetic else "real",
                    }
                )
    return output


def _looks_like_mat(path: Path) -> bool:
    with path.open("rb") as handle:
        header = handle.read(128)
    return header.startswith(b"MATLAB ") or header.startswith(b"\x89HDF\r\n\x1a\n")


def probe_record(record: dict[str, Any], timeout: int = 20) -> dict[str, Any]:
    """Inspect file size without transferring an EEG file; errors are returned."""
    path = Path(record["path"])
    if path.exists():
        return {**record, "size_bytes": path.stat().st_size, "status": "local"}
    if record.get("synthetic"):
        return {**record, "size_bytes": None, "status": "missing_synthetic"}
    import requests
    try:
        with requests.head(
            record["url"], timeout=(timeout, timeout), allow_redirects=True,
            headers={"Accept-Encoding": "identity", "User-Agent": "OpenBMI-Pilot/1.0"},
        ) as response:
            response.raise_for_status()
            length = response.headers.get("Content-Length")
            return {
                **record, "size_bytes": int(length) if length and length.isdigit() else None,
                "etag": response.headers.get("ETag"), "status": "remote",
            }
    except requests.RequestException as error:
        return {**record, "size_bytes": None, "status": "probe_failed", "error": str(error)}


def download_record(record: dict[str, Any], timeout: int = 60) -> dict[str, Any]:
    """Download one original file, resuming partial transfers when supported.

    The downloader never fetches real data into a synthetic root.  Existing
    complete files are retained.  Interrupted transfers remain ``.part`` files.
    Local SHA-256 values establish provenance, not a publisher-verified checksum.
    """
    if record.get("synthetic") or record.get("data_kind") == "synthetic":
        raise ValueError("Refusing a real-data download into a synthetic demo root.")
    import requests

    path = Path(record["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        if path.stat().st_size < 128 or not _looks_like_mat(path):
            raise ValueError(f"Existing file is not a MATLAB file: {path}")
        return {**record, "status": "existing", "bytes": path.stat().st_size}

    partial = path.with_name(path.name + ".part")
    last_error: Exception | None = None
    for attempt in range(4):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"Accept-Encoding": "identity", "User-Agent": "OpenBMI-Pilot/1.0"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with requests.get(
                record["url"], headers=headers, stream=True,
                timeout=(timeout, timeout), allow_redirects=True,
            ) as response:
                if response.status_code == 416:
                    match = re.fullmatch(r"bytes \*/(\d+)", response.headers.get("Content-Range", ""))
                    if match and int(match.group(1)) == offset and _looks_like_mat(partial):
                        partial.replace(path)
                        return {**record, "status": "resumed_complete", "bytes": offset}
                    response.raise_for_status()
                response.raise_for_status()
                if response.status_code not in (200, 206):
                    raise ValueError(f"Unexpected download status {response.status_code}.")
                expected_total: int | None = None
                if response.status_code == 206:
                    match = re.fullmatch(
                        r"bytes (\d+)-(\d+)/(\d+|\*)",
                        response.headers.get("Content-Range", ""),
                    )
                    if not match or int(match.group(1)) != offset:
                        raise ValueError("Server returned an inconsistent Content-Range; partial file retained.")
                    if match.group(3) != "*":
                        expected_total = int(match.group(3))
                else:
                    offset = 0  # Server ignored Range: restart safely instead of appending.
                    length = response.headers.get("Content-Length")
                    expected_total = int(length) if length and length.isdigit() else None
                remaining = max(0, expected_total - offset) if expected_total else 0
                free = shutil.disk_usage(path.parent).free
                if remaining and remaining + 64 * 1024**2 > free:
                    raise OSError(
                        f"Insufficient disk space for {path.name}: need about "
                        f"{remaining / 1024**3:.2f} GiB plus 64 MiB; "
                        f"{free / 1024**3:.2f} GiB is free."
                    )
                mode = "ab" if offset else "wb"
                transferred = offset
                last_progress = time.monotonic()
                with partial.open(mode) as handle:
                    for chunk in response.iter_content(chunk_size=4 * 1024**2):
                        if chunk:
                            handle.write(chunk)
                            transferred += len(chunk)
                            if time.monotonic() - last_progress >= 5:
                                total = f" / {expected_total / 1024**3:.2f} GiB" if expected_total else " GiB"
                                logging.info("%s: %.2f%s downloaded", path.name, transferred / 1024**3, total)
                                last_progress = time.monotonic()
                size = partial.stat().st_size
                if expected_total is not None and size != expected_total:
                    raise OSError(f"Incomplete transfer: {size} of {expected_total} bytes; rerun to resume.")
                if size < 128 or not _looks_like_mat(partial):
                    raise ValueError("Downloaded response is not a MATLAB file; no final file was created.")
                partial.replace(path)
                provenance = {
                    "url": record["url"], "bytes": size,
                    "sha256": sha256_file(path),
                    "etag": response.headers.get("ETag"),
                    "last_modified": response.headers.get("Last-Modified"),
                    "checksum_source": "locally computed; no publisher checksum supplied",
                }
                path.with_name(path.name + ".download.json").write_text(
                    json.dumps(provenance, indent=2), encoding="utf-8"
                )
                return {**record, **provenance, "status": "downloaded"}
        except (requests.RequestException, OSError, ValueError) as error:
            last_error = error
            if isinstance(error, ValueError) or "Insufficient disk" in str(error):
                break
            if attempt < 3:
                time.sleep(2**attempt)
    raise RuntimeError(
        f"Could not download {record['url']}: {last_error}\n"
        f"Any valid partial transfer remains at {partial}. Rerun to resume, "
        "or place the original MAT file at the requested path."
    ) from last_error


def _scalar(value: Any) -> Any:
    while isinstance(value, np.ndarray) and value.size == 1:
        value = value.reshape(-1)[0]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _text(value: Any) -> str:
    value = _scalar(value)
    if isinstance(value, bytes):
        return value.decode("utf-8").strip()
    if isinstance(value, np.ndarray) and value.dtype.kind in "US":
        return "".join(str(item) for item in value.ravel()).strip()
    return str(value).strip()


def _channels(value: Any) -> list[str]:
    values = np.asarray(value)
    if values.ndim == 2 and values.dtype.kind in "US" and values.dtype.itemsize <= 4:
        names = ["".join(str(char) for char in row).strip() for row in values]
    else:
        names = [_text(item) for item in values.ravel()]
    if not names or any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("Channel names must be nonempty and unique.")
    return names


def _canonical_class(label: str, paradigm: str) -> str:
    token = re.sub(r"[\s_\-]", "", label).lower()
    if paradigm == "MI":
        return {"right": "right_hand", "righthand": "right_hand", "left": "left_hand", "lefthand": "left_hand"}.get(token, token)
    if paradigm == "ERP":
        return {"target": "Target", "nontarget": "NonTarget"}.get(token, token)
    directions = {"up": "12.0", "left": "8.57", "right": "6.67", "down": "5.45"}
    if token in directions:
        return directions[token]
    try:
        number = float(token.replace("hz", ""))
        for name in CLASS_NAMES[paradigm]:
            if np.isclose(number, float(name), atol=0.005):
                return name
    except ValueError:
        pass
    return token


def _class_mapping(value: Any, paradigm: str) -> dict[int, str]:
    rows = np.asarray(value, dtype=object)
    if rows.ndim != 2 or 2 not in rows.shape:
        raise ValueError("The release's 'class' field must contain code/name pairs.")
    if rows.shape[1] != 2:
        rows = rows.T
    mapping: dict[int, str] = {}
    for row in rows:
        try:
            code = int(_scalar(row[0]))
            name = _text(row[1])
        except (ValueError, TypeError):
            try:
                code = int(_scalar(row[1]))
                name = _text(row[0])
            except (ValueError, TypeError) as error:
                raise ValueError("Could not parse the class code/name mapping.") from error
        mapping[code] = _canonical_class(name, paradigm)
    expected = {index + 1: name for index, name in enumerate(CLASS_NAMES[paradigm])}
    if mapping != expected:
        raise ValueError(f"Unexpected {paradigm} class mapping {mapping}; expected {expected}. Refusing silent relabeling.")
    return mapping


def load_run(record: dict[str, Any], event_index_base: str = "matlab") -> Run:
    """Read the labelled offline variable from an original OpenBMI MAT file.

    ``matlab`` subtracts one from the released event sample indices. ``zero``
    leaves them unchanged for explicitly documented converted files. The choice
    is recorded; the loader never guesses based on a first event far from zero.
    """
    if event_index_base not in ("matlab", "zero"):
        raise ValueError("event_index_base must be 'matlab' or 'zero'.")
    path = Path(record["path"])
    if not path.is_file():
        raise FileNotFoundError(f"Missing OpenBMI file: {path}. Run the download command first.")
    paradigm = str(record["paradigm"]).upper()
    if paradigm not in CLASS_NAMES:
        raise ValueError(f"Unsupported paradigm {paradigm}.")
    key = f"EEG_{paradigm}_train"
    try:
        mat = loadmat(
            str(path), variable_names=[key], simplify_cells=True,
            verify_compressed_data_integrity=True,
        )
    except NotImplementedError as error:
        raise ValueError(
            f"{path} appears to be MATLAB v7.3/HDF5. Use the original GigaDB MAT "
            "release (v5 format), or convert the offline structure to MATLAB -v7 "
            "while preserving units, labels and event indices."
        ) from error
    except (ValueError, OSError) as error:
        raise ValueError(f"Could not read {path}; check for an incomplete or non-original download: {error}") from error
    if key not in mat:
        raise ValueError(f"{path} has no labelled offline variable {key}. Online-only data are not accepted.")
    data = mat[key]
    if not isinstance(data, dict):
        raise ValueError(f"{key} is not a scalar MATLAB structure.")
    required = {"x", "t", "fs", "y_dec", "chan", "class"}
    missing = required.difference(data)
    if missing:
        raise ValueError(f"{key} is missing required fields: {sorted(missing)}.")
    sfreq = float(_scalar(data["fs"]))
    if not np.isfinite(sfreq) or sfreq <= 0:
        raise ValueError(f"Invalid sampling frequency {sfreq}.")
    names = _channels(data["chan"])
    original = np.asarray(data["x"])
    if original.ndim == 1 and len(names) == 1:
        original = original[:, None]
    if original.ndim != 2 or original.shape[1] != len(names):
        raise ValueError(f"Expected x to be time×channels; got {original.shape} for {len(names)} channels.")
    if not np.issubdtype(original.dtype, np.number) or np.iscomplexobj(original):
        raise ValueError("EEG samples must be real numeric values.")
    if not np.isfinite(original).all():
        raise ValueError("EEG contains nonfinite samples; no silent imputation is performed.")
    mapping = _class_mapping(data["class"], paradigm)
    times = np.asarray(data["t"]).reshape(-1)
    labels = np.asarray(data["y_dec"]).reshape(-1)
    if not len(times) or len(times) != len(labels):
        raise ValueError("Event times and offline labels must have equal, nonzero lengths.")
    if not np.isfinite(times).all() or not np.isfinite(labels).all():
        raise ValueError("Nonfinite event indices or labels.")
    if not np.equal(times, np.round(times)).all() or not np.equal(labels, np.round(labels)).all():
        raise ValueError("Event indices and labels must be integers.")
    samples = times.astype(np.int64) - (1 if event_index_base == "matlab" else 0)
    source_labels = labels.astype(np.int64)
    if np.any(samples < 0) or np.any(samples >= original.shape[0]):
        raise ValueError("Event indices are outside the recording. Check event_index_base and the original files.")
    if len(np.unique(samples)) != len(samples):
        raise ValueError("Duplicate event samples are ambiguous; the loader will not deduplicate or merge labels.")
    if set(np.unique(source_labels)) != set(mapping):
        raise ValueError(f"Offline events do not contain exactly the expected classes: {np.unique(source_labels)}.")
    # Original ERP files can contain locally reversed event rows. The verified
    # subject-1/day-1 release has 33 such pairs, no duplicate times. Reorder each
    # sample and its true label together; preserve the source-row permutation.
    order = np.argsort(samples, kind="stable")
    n_reordered = int(np.count_nonzero(order != np.arange(len(samples))))
    events = np.column_stack([samples[order], source_labels[order] - 1])
    root = Path(record.get("data_dir", path.parent))
    marker = root / SYNTHETIC_MARKER
    synthetic = bool(record.get("synthetic")) or marker.exists()
    if bool(record.get("synthetic")) != marker.exists() and "data_dir" in record:
        raise ValueError("Data-kind mismatch: record metadata and synthetic marker disagree.")
    counts = {str(index): int(np.sum(events[:, 1] == index)) for index in range(len(mapping))}
    audit = {
        "subject": int(record["subject"]), "session": int(record["session"]),
        "paradigm": paradigm, "source_path": str(path.resolve()),
        "source_url": record.get("url"), "source_variable": key,
        "source_bytes": path.stat().st_size, "source_sha256": sha256_file(path),
        "source_shape": list(original.shape), "source_dtype": str(original.dtype),
        "reference_dtype": "float32",
        "reference_conversion": (
            "Original EEG values in microvolts are converted to float32 without unit scaling; "
            "the serialized reference is exact relative to this loader output, not necessarily "
            "bitwise exact relative to a higher-precision source array."
        ),
        "n_channels": len(names),
        "n_samples": original.shape[0], "sampling_hz": sfreq,
        "duration_seconds": original.shape[0] / sfreq,
        "units": "microvolt (original release convention)", "reference": "nasion",
        "ground": "AFz", "auxiliary_channels_used": False,
        "offline_only": True, "event_index_base": event_index_base,
        "source_event_min": int(times.min()), "source_event_max": int(times.max()),
        "source_events_out_of_order_pairs": int(np.count_nonzero(np.diff(samples) < 0)),
        "events_sorted_by_sample": bool(n_reordered),
        "n_event_rows_reordered": n_reordered,
        "source_row_for_chronological_event": order.tolist() if n_reordered else [],
        "duplicate_event_samples": 0,
        "n_events": len(events), "label_counts_zero_based": counts,
        "class_names_zero_based": CLASS_NAMES[paradigm],
        "class_mapping_source": {str(code): name for code, name in mapping.items()},
        "channel_names": names, "data_kind": "synthetic" if synthetic else "real",
        "synthetic": synthetic,
    }
    return Run(
        subject=int(record["subject"]), session=int(record["session"]),
        paradigm=paradigm, data_uv=np.asarray(original.T, dtype=np.float32, order="C"),
        sfreq=sfreq, ch_names=names, events=events,
        source_path=str(path.resolve()), audit=audit,
    )
