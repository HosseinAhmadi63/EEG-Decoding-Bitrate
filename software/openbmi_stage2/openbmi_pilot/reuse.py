"""Read-only reuse of the completed pilot's audited source and epoch caches."""
from __future__ import annotations

import ast
import hashlib
import logging
from pathlib import Path

import numpy as np

from .contracts import Run
from .io_utils import read_json, file_sha256


def record_key(record):
    return f"{record['paradigm']}_s{int(record['subject']):02d}_day{int(record['session'])}"


def loader_fingerprint():
    root = Path(__file__).parent
    return hashlib.sha256((root / "data.py").read_bytes() + (root / "contracts.py").read_bytes()).hexdigest()


def source_signature(record, event_index_base):
    path = Path(record["path"]).resolve()
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "source_path": str(path), "event_index_base": event_index_base,
            "loader_schema": 1, "synthetic": bool(record.get("synthetic", False)),
            "loader_sha256": loader_fingerprint()}


def read_cached_run(directory):
    directory = Path(directory)
    meta = read_json(directory / "run.json")
    signal = np.load(directory / "signal_uv.npy", mmap_mode="r", allow_pickle=False)
    events = np.load(directory / "events.npy", allow_pickle=False)
    run = Run(data_uv=signal, events=events, **meta)
    if signal.ndim != 2 or signal.shape != (62, int(run.audit["n_samples"])):
        raise ValueError("Cached source dimensions do not match the recorded audit.")
    if events.ndim != 2 or events.shape != (int(run.audit["n_events"]), 2):
        raise ValueError("Cached event dimensions do not match the recorded audit.")
    if signal.dtype != np.float32 or run.sfreq != 1000 or len(run.ch_names) != 62:
        raise ValueError("Cached source is not the native float32 OpenBMI reference.")
    if np.any(np.diff(events[:, 0]) <= 0) or events[:, 0].min() < 0 or events[:, 0].max() >= signal.shape[1]:
        raise ValueError("Cached event samples are invalid.")
    counts = {str(int(label)): int(np.sum(events[:, 1] == label)) for label in np.unique(events[:, 1])}
    if counts != run.audit.get("label_counts_zero_based", counts):
        raise ValueError("Cached labels disagree with the source audit.")
    if len(str(run.audit.get("source_sha256", ""))) != 64:
        raise ValueError("Cached source lacks a provenance hash.")
    return run


def matching_source_cache(directory, record, config):
    directory = Path(directory)
    marker = directory / "complete.json"
    if not marker.is_file():
        return False
    try:
        signature = source_signature(record, config["event_index_base"])
        recorded = read_json(marker)
        verify_content = False
        if recorded != signature:
            # Some file providers round nanosecond mtimes after the original
            # read. A timestamp tolerance would risk accepting modified EEG.
            # Permit only a sole mtime mismatch, then verify the actual bytes.
            if set(recorded) != set(signature):
                return False
            differing = {key for key in signature if recorded[key] != signature[key]}
            if differing != {"mtime_ns"}:
                return False
            verify_content = True
        run = read_cached_run(directory)
        ok = (run.subject == record["subject"] and run.session == record["session"]
              and run.paradigm == record["paradigm"]
              and bool(run.audit.get("synthetic", False)) == bool(config.get("allow_synthetic", False)))
        if ok and verify_content:
            ok = file_sha256(record["path"]) == run.audit["source_sha256"]
            if ok:
                logging.info("Reusing source cache after exact SHA-256 content verification "
                             "for a changed/rounded timestamp: %s", record["path"])
        del run
        return ok
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _extractor_ast(path):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    names = {"_bandpass", "extract_epochs"}
    found = {node.name: ast.dump(node, include_attributes=False)
             for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
             and node.name in names}
    if set(found) != names:
        raise ValueError("Cannot establish the old epoch-extraction method.")
    return found


def epoch_method_fingerprint():
    method = _extractor_ast(Path(__file__).with_name("models.py"))
    return hashlib.sha256(repr(sorted(method.items())).encode()).hexdigest()


def prior_epoch_cache(source_cache, run, config):
    """Accept v1 epochs only after proving unchanged extraction and provenance.

    This function only reads prior files. No completion marker is rewritten.
    """
    prior_root = config.get("prior_pilot_dir")
    if not prior_root or not config.get("reuse_prior_caches", True):
        return None
    directory = Path(source_cache) / "epochs_250hz"
    marker = directory / "complete.json"
    prior_models = Path(prior_root) / "openbmi_pilot" / "models.py"
    if not marker.is_file() or not prior_models.is_file():
        return None
    try:
        old = read_json(marker)
        if old.get("models_sha256") != hashlib.sha256(prior_models.read_bytes()).hexdigest():
            return None
        if old.get("source_sha256") != run.audit["source_sha256"]:
            return None
        if old.get("loader_sha256") != loader_fingerprint() or old.get("event_index_base") != config["event_index_base"]:
            return None
        if _extractor_ast(prior_models) != _extractor_ast(Path(__file__).with_name("models.py")):
            return None
        if not epoch_cache_matches_run(directory, run):
            return None
        return directory
    except (OSError, ValueError, KeyError, TypeError, SyntaxError):
        return None


def read_epoch_cache(directory):
    directory = Path(directory)
    arrays = {name: np.load(directory / f"{name}.npy", mmap_mode="r", allow_pickle=False)
              for name in ("X", "y", "groups", "session", "event_samples")}
    if len({len(array) for array in arrays.values()}) != 1 or arrays["X"].dtype != np.float32:
        raise ValueError("Cached epochs have inconsistent dimensions or dtype.")
    return {**arrays, "metadata": read_json(directory / "metadata.json")}


def epoch_cache_matches_run(directory, run):
    """Check cached identities, labels and extraction metadata against the run."""
    try:
        result = read_epoch_cache(directory)
        if np.any(result["groups"] != run.subject) or np.any(result["session"] != run.session):
            return False
        if result["X"].shape[1:] != (62, 250 if run.paradigm == "ERP" else 1000):
            return False
        metadata = result["metadata"]
        tmin, tmax = (-.2, .8) if run.paradigm == "ERP" else (0., 4.)
        bands = {"MI": [4., 40.], "SSVEP": [4., 90.], "ERP": [.5, 20.]}
        if (metadata.get("analysis_fs") != 250. or metadata.get("tmin") != tmin
                or metadata.get("tmax") != tmax or metadata.get("half_open") is not True
                or metadata.get("filter_band_hz") != bands[run.paradigm]):
            return False
        begins = np.rint(run.events[:, 0] * .25).astype(int) + int(round(tmin * 250))
        valid = (begins >= 0) & (begins + int(round((tmax - tmin) * 250)) <= (run.data_uv.shape[1] + 3) // 4)
        return (np.array_equal(result["y"], run.events[valid, 1])
                and np.array_equal(result["event_samples"], run.events[valid, 0]))
    except (OSError, ValueError, KeyError, TypeError):
        return False
