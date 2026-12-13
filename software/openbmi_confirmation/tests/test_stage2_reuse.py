"""Prior-cache reuse is read-only and requires method and record identity."""
from pathlib import Path
import hashlib
import os
import shutil

import numpy as np
import pytest

from openbmi_pilot.contracts import Run
from openbmi_pilot.io_utils import read_json, write_json
from openbmi_pilot import reuse


def _manifest(directory):
    return {str(p.relative_to(directory)): (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
            for p in directory.rglob("*") if p.is_file()}


@pytest.fixture
def prior_cache(tmp_path):
    prior = tmp_path / "old_pilot"
    (prior / "openbmi_pilot").mkdir(parents=True)
    models_file = Path(reuse.__file__).with_name("models.py")
    shutil.copyfile(models_file, prior / "openbmi_pilot" / "models.py")
    source = prior / "data" / "source.mat"
    source.parent.mkdir()
    source.write_bytes(b"MATLAB fixture provenance; original file is never parsed in this unit test")
    record = {"subject": 3, "session": 2, "paradigm": "MI", "path": str(source), "synthetic": False}
    config = {"event_index_base": "matlab", "allow_synthetic": False,
              "prior_pilot_dir": str(prior), "reuse_prior_caches": True, "analysis_fs": 250}
    cache = prior / "results" / "pilot" / "cache" / "source" / reuse.record_key(record)
    cache.mkdir(parents=True)
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    audit = {"source_sha256": sha, "n_samples": 8000, "n_events": 2, "synthetic": False,
             "subject": 3, "session": 2, "paradigm": "MI", "source_path": str(source)}
    run = Run(subject=3, session=2, paradigm="MI", data_uv=np.zeros((62, 8000), np.float32),
              sfreq=1000., ch_names=[f"ch{i}" for i in range(62)],
              events=np.array([[1000, 0], [2000, 1]], dtype=np.int64),
              source_path=str(source), audit=audit)
    np.save(cache / "signal_uv.npy", run.data_uv)
    np.save(cache / "events.npy", run.events)
    write_json(cache / "run.json", {"subject": run.subject, "session": run.session,
               "paradigm": run.paradigm, "sfreq": run.sfreq, "ch_names": run.ch_names,
               "source_path": run.source_path, "audit": audit})
    write_json(cache / "complete.json", reuse.source_signature(record, "matlab"))
    epochs = cache / "epochs_250hz"
    epochs.mkdir()
    arrays = {"X": np.zeros((2, 62, 1000), np.float32), "y": np.array([0, 1]),
              "groups": np.array([3, 3]), "session": np.array([2, 2]),
              "event_samples": np.array([1000, 2000])}
    for name, value in arrays.items():
        np.save(epochs / f"{name}.npy", value)
    write_json(epochs / "metadata.json", {"analysis_fs": 250., "tmin": 0., "tmax": 4.,
               "half_open": True, "n_source_events": 2, "n_epochs": 2,
               "n_dropped_boundary": 0, "kept_event_indices": [0, 1],
               "filter_band_hz": [4., 40.], "notch_hz": 60.,
               "filter_mode": "offline_zero_phase_continuous_before_epoching",
               "channel_batch_size": 8, "erp_baseline_seconds": None})
    write_json(epochs / "complete.json", {
        "models_sha256": hashlib.sha256((prior / "openbmi_pilot" / "models.py").read_bytes()).hexdigest(),
        "source_sha256": sha, "loader_sha256": reuse.loader_fingerprint(),
        "event_index_base": "matlab"})
    return prior, record, config, cache, epochs, run


def test_valid_prior_source_and_epochs_are_reused_without_any_write(prior_cache):
    prior, record, config, cache, epochs, run = prior_cache
    before = _manifest(prior)
    assert reuse.matching_source_cache(cache, record, config)
    assert reuse.prior_epoch_cache(cache, run, config) == epochs
    rebuilt = reuse.read_cached_run(cache)
    result = reuse.read_epoch_cache(epochs)
    assert isinstance(rebuilt.data_uv, np.memmap)
    assert isinstance(result["X"], np.memmap)
    assert _manifest(prior) == before


@pytest.mark.parametrize("changed", ["size", "mtime", "loader", "event_base"])
def test_source_cache_rejects_changed_signature(prior_cache, changed):
    _, record, config, cache, _, _ = prior_cache
    path = Path(record["path"])
    if changed == "size":
        path.write_bytes(path.read_bytes() + b"changed")
    elif changed == "mtime":
        # A changed timestamp accompanied by changed content must still fail.
        original = path.read_bytes()
        path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000))
    elif changed == "loader":
        marker = read_json(cache / "complete.json")
        marker["loader_sha256"] = "0" * 64
        write_json(cache / "complete.json", marker)
    else:
        config["event_index_base"] = "zero"
    assert not reuse.matching_source_cache(cache, record, config)


def test_timestamp_rounding_accepts_only_exact_content_without_rewriting_old_cache(prior_cache):
    prior, record, config, cache, _, _ = prior_cache
    marker = read_json(cache / "complete.json")
    marker["mtime_ns"] += 115  # realistic sub-microsecond provider rounding
    write_json(cache / "complete.json", marker)
    before = _manifest(prior)
    assert reuse.matching_source_cache(cache, record, config)
    assert _manifest(prior) == before


def test_timestamp_fallback_rejects_changed_content_even_at_same_size(prior_cache):
    _, record, config, cache, _, _ = prior_cache
    path = Path(record["path"])
    original = path.read_bytes()
    path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    marker = read_json(cache / "complete.json")
    marker["mtime_ns"] = path.stat().st_mtime_ns + 115
    write_json(cache / "complete.json", marker)
    assert path.stat().st_size == marker["size"]
    assert not reuse.matching_source_cache(cache, record, config)


def test_non_timestamp_signature_mismatch_never_uses_checksum_fallback(prior_cache, monkeypatch):
    _, record, config, cache, _, _ = prior_cache
    marker = read_json(cache / "complete.json")
    marker["loader_sha256"] = "0" * 64
    write_json(cache / "complete.json", marker)

    def forbidden(*args):
        raise AssertionError("Loader/path/size mismatches must not invoke the fallback")

    monkeypatch.setattr(reuse, "file_sha256", forbidden)
    assert not reuse.matching_source_cache(cache, record, config)


@pytest.mark.parametrize("changed", ["subject", "session", "paradigm", "shape"])
def test_source_cache_rejects_wrong_identity_or_shape(prior_cache, changed):
    _, record, config, cache, _, _ = prior_cache
    if changed == "shape":
        np.save(cache / "signal_uv.npy", np.zeros((61, 8000), np.float32))
    else:
        meta = read_json(cache / "run.json")
        meta[changed] = {"subject": 4, "session": 1, "paradigm": "ERP"}[changed]
        write_json(cache / "run.json", meta)
    assert not reuse.matching_source_cache(cache, record, config)


@pytest.mark.parametrize("changed", ["models_hash", "extractor", "source_hash", "loader_hash", "event_base"])
def test_prior_epochs_reject_unproven_method_or_provenance(prior_cache, changed):
    prior, _, config, cache, epochs, run = prior_cache
    marker = read_json(epochs / "complete.json")
    if changed == "extractor":
        path = prior / "openbmi_pilot" / "models.py"
        text = path.read_text(encoding="utf-8")
        text = text.replace('"MI": (0.0, 4.0)', '"MI": (0.5, 4.0)', 1)
        assert text != path.read_text(encoding="utf-8")
        path.write_text(text, encoding="utf-8")
        marker["models_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    else:
        key = {"models_hash": "models_sha256", "source_hash": "source_sha256",
               "loader_hash": "loader_sha256", "event_base": "event_index_base"}[changed]
        marker[key] = "zero" if changed == "event_base" else "0" * 64
    write_json(epochs / "complete.json", marker)
    assert reuse.prior_epoch_cache(cache, run, config) is None


@pytest.mark.parametrize("changed", ["subject", "session", "shape", "y", "event_samples", "metadata_fs"])
def test_prior_epochs_reject_identity_alignment_and_metadata_errors(prior_cache, changed):
    _, _, config, cache, epochs, run = prior_cache
    if changed == "subject":
        np.save(epochs / "groups.npy", np.array([4, 4]))
    elif changed == "session":
        np.save(epochs / "session.npy", np.array([1, 1]))
    elif changed == "shape":
        np.save(epochs / "X.npy", np.zeros((2, 61, 1000), np.float32))
    elif changed == "y":
        np.save(epochs / "y.npy", np.array([1, 0]))
    elif changed == "event_samples":
        np.save(epochs / "event_samples.npy", np.array([1001, 2001]))
    else:
        meta = read_json(epochs / "metadata.json")
        meta["analysis_fs"] = 125.
        write_json(epochs / "metadata.json", meta)
    assert reuse.prior_epoch_cache(cache, run, config) is None


def test_prior_epoch_reuse_can_be_explicitly_disabled(prior_cache):
    _, _, config, cache, _, run = prior_cache
    config["reuse_prior_caches"] = False
    assert reuse.prior_epoch_cache(cache, run, config) is None
