"""Memory, checkpoint, provenance and read-only integration for stage 2."""
from pathlib import Path
from dataclasses import fields
import hashlib

import numpy as np
import pytest

from openbmi_pilot.contracts import Run
from openbmi_pilot.io_utils import read_json, write_json
from openbmi_pilot import stage2_pipeline as pipeline
from openbmi_pilot import reuse


def _epochs(subject=1, session=1, n=2):
    return {"X": np.arange(n * 62 * 1000, dtype=np.float32).reshape(n, 62, 1000),
            "y": np.arange(n) % 2, "groups": np.full(n, subject), "session": np.full(n, session),
            "event_samples": np.arange(1, n + 1) * 1000,
            "metadata": {"analysis_fs": 250., "tmin": 0., "tmax": 4., "half_open": True,
                         "n_source_events": n, "n_epochs": n, "n_dropped_boundary": 0,
                         "kept_event_indices": list(range(n)), "filter_band_hz": [4., 40.],
                         "notch_hz": 60., "filter_mode": "offline_zero_phase_continuous_before_epoching",
                         "channel_batch_size": 8, "erp_baseline_seconds": None}}


@pytest.mark.parametrize("mode", ["memory", "memmap"])
def test_epoch_store_direct_fill_and_cleanup(tmp_path, mode):
    scratch = tmp_path / "scratch"
    keep = tmp_path / "keep.txt"
    keep.write_text("unrelated output")
    store = pipeline.EpochStore(scratch, 4, 1000, {"training_storage": mode, "n_jobs": 1})
    first, second = _epochs(1), _epochs(2)
    store.append(first)
    store.append(second)
    assert store.position == 4 and store.mode == mode
    np.testing.assert_array_equal(store.X[:2], first["X"])
    np.testing.assert_array_equal(store.X[2:], second["X"])
    np.testing.assert_array_equal(store.groups, [1, 1, 2, 2])
    backing = store.X
    if mode == "memmap":
        assert isinstance(backing, np.memmap)
        assert (scratch / "training_epochs.npy").exists()
    store.close()
    assert store.X is None and not scratch.exists()
    if mode == "memmap":
        assert backing._mmap.closed
    assert keep.read_text() == "unrelated output"
    store.close()  # normal cleanup is idempotent


def test_epoch_store_auto_uses_disk_when_ram_size_is_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "_memory_bytes", lambda: 0)
    store = pipeline.EpochStore(tmp_path / "scratch", 1, 1000, {"training_storage": "auto", "n_jobs": 1})
    assert store.mode == "memmap"
    store.close()


def test_same_condition_checkpoint_skips_source_and_decoder_reads(tmp_path, monkeypatch):
    condition = "reference"
    directory = tmp_path / "folds" / "MI" / "heldout_04" / condition
    write_json(directory / "complete.json", {"run_hash": "same",
        "condition_hash": pipeline._condition_hash("same", condition)})

    def forbidden(*args, **kwargs):
        raise AssertionError("Valid checkpoint must not read EEG or refit a decoder")

    monkeypatch.setattr(pipeline, "read_cached_run", forbidden)
    import openbmi_pilot.models as models
    monkeypatch.setattr(models, "fit_calibrated", forbidden)
    result = pipeline._run_condition({"work_dir": str(tmp_path)}, [], [], "MI", 4, condition, "same")
    assert result == "resumed"


def test_wrong_condition_hash_forces_recomputation(tmp_path, monkeypatch):
    directory = tmp_path / "folds" / "MI" / "heldout_04" / "reference"
    write_json(directory / "complete.json", {"run_hash": "same", "condition_hash": "wrong"})

    class RefitReached(RuntimeError):
        pass

    def sentinel(*args, **kwargs):
        raise RefitReached("source reads reached")

    monkeypatch.setattr(pipeline, "read_cached_run", sentinel)
    config = {"work_dir": str(tmp_path), "seed": 42}
    with pytest.raises(RefitReached, match="source reads"):
        pipeline._run_condition(config, [{"subject": 1, "cache_dir": "unused"}],
                                [{"subject": 4}], "MI", 4, "reference", "same")
    assert not (directory / "complete.json").exists()
    assert (directory / "failure.json").exists()


def test_analysis_hash_separates_science_from_execution_and_report_settings():
    config = {"subjects": [1, 2, 3, 4], "sessions": [1, 2], "paradigms": ["MI"],
              "seed": 42, "inner_splits": 3, "analysis_fs": 250, "event_index_base": "matlab",
              "calibration_arms": ["logistic_oof", "temperature_oof"], "primary_calibration": "logistic_oof",
              "n_jobs": 1, "threads_per_worker": 2, "training_storage": "memory",
              "bootstrap_resamples": 100, "progress_seconds": 30, "keep_streams": False,
              "configurations": ["reference"], "outer_test_subjects": [1], "name": "first",
              "work_dir": "/first/output", "data_dir": "/first/data", "shared_cache_dir": "/first/cache"}
    prepared = [{"source_sha256": "a" * 64}]
    baseline = pipeline.analysis_hash(config, prepared)
    alternatives = {"n_jobs": 3, "threads_per_worker": 4, "training_storage": "memmap",
                    "bootstrap_resamples": 999, "progress_seconds": 2, "keep_streams": True,
                    "configurations": ["reference", "q16_fs125_b08"], "outer_test_subjects": [1, 2],
                    "name": "different", "work_dir": "/other/output", "data_dir": "/other/data",
                    "shared_cache_dir": "/other/cache"}
    for key, value in alternatives.items():
        assert pipeline.analysis_hash({**config, key: value}, prepared) == baseline, key
    science = {"seed": 43, "inner_splits": 2, "subjects": [1, 2, 3, 5], "sessions": [1],
               "analysis_fs": 125, "event_index_base": "zero", "calibration_arms": ["logistic_oof"]}
    for key, value in science.items():
        assert pipeline.analysis_hash({**config, key: value}, prepared) != baseline, key
    assert pipeline.analysis_hash(config, [{"source_sha256": "b" * 64}]) != baseline
    assert pipeline._condition_hash(baseline, "reference") != pipeline._condition_hash(baseline, "q16_fs125_b08")


@pytest.mark.parametrize("key", ["y", "groups", "session", "event_samples"])
def test_representation_label_or_event_changes_are_rejected(key):
    ref = _epochs()
    candidate = {**ref, key: ref[key].copy()}
    candidate[key][0] += 1
    with pytest.raises(AssertionError, match=key):
        pipeline._assert_alignment(candidate, ref)


@pytest.fixture
def prior_predictions(tmp_path):
    old = tmp_path / "original-results"
    old.mkdir()
    config = {"prior_results_dir": str(old), "subjects": [1, 2, 3, 4], "sessions": [1, 2],
              "inner_splits": 3, "analysis_fs": 250, "seed": 42, "event_index_base": "matlab"}
    write_json(old / "config_resolved.json", config)
    prediction = {"y": np.array([0, 1]), "groups": np.array([4, 4]), "session": np.array([1, 2]),
                  "event_samples": np.array([1000, 2000]), "proba": np.array([[.8, .2], [.1, .9]])}
    directory = old / "folds" / "MI" / "heldout_04" / "spatial_16ch_125hz_8bit"
    directory.mkdir(parents=True)
    np.savez_compressed(directory / "predictions.npz", **prediction)
    return config, prediction


def test_original_probability_comparison_requires_matching_population(prior_predictions):
    config, prediction = prior_predictions
    match = pipeline._compare_prior(config, "MI", 4, "q16_fs125_b08", prediction)
    assert match["eligible"] and match["matches_within_1e_6"]
    assert match["max_absolute_probability_difference"] == 0
    for key, value in (("subjects", [1, 2, 3, 5]), ("sessions", [1]), ("inner_splits", 2),
                       ("seed", 43), ("event_index_base", "zero")):
        result = pipeline._compare_prior({**config, key: value}, "MI", 4, "q16_fs125_b08", prediction)
        assert not result["eligible"], key
    assert not pipeline._compare_prior(config, "MI", 4, "fp04_fs250", prediction)["eligible"]


def test_original_probability_comparison_reports_misalignment(prior_predictions):
    config, prediction = prior_predictions
    modified = {**prediction, "y": 1 - prediction["y"]}
    result = pipeline._compare_prior(config, "MI", 4, "q16_fs125_b08", modified)
    assert result["eligible"] and not result["alignment_matches"]
    assert not result["matches_within_1e_6"]


def test_progress_counts_only_current_scope_and_condition_signature(tmp_path):
    config = {"work_dir": str(tmp_path), "outer_test_subjects": [1, 2], "paradigms": ["MI"],
              "configurations": ["reference", "q16_fs125_b08"], "n_jobs": 1}

    def status(subject, paradigm, condition, run_hash="current", complete=True, condition_hash=None):
        directory = tmp_path / "folds" / paradigm / f"heldout_{subject:02d}" / condition
        write_json(directory / "status.json", {"run_hash": run_hash, "subject": subject,
                   "paradigm": paradigm, "configuration": condition, "stage": "complete" if complete else "training"})
        if complete:
            write_json(directory / "complete.json", {"run_hash": run_hash,
                       "condition_hash": condition_hash or pipeline._condition_hash(run_hash, condition)})

    status(1, "MI", "reference")
    status(2, "MI", "reference", condition_hash="wrong")
    status(1, "MI", "q16_fs125_b08", complete=False)
    status(9, "MI", "reference")  # outside requested participant subset
    status(1, "ERP", "reference")  # outside requested paradigm
    status(2, "MI", "q08_fs250_b08")  # outside requested representations
    status(2, "MI", "q16_fs125_b08", run_hash="stale")
    monitor = pipeline.ProgressMonitor(config, "current")
    monitor.snapshot()
    state = read_json(tmp_path / "live_progress.json")
    assert state["expected_conditions"] == 4
    assert state["completed_conditions"] == 1
    assert any("q16_fs125_b08" in message for message in state["active"])


def _file_manifest(directory):
    return {str(p.relative_to(directory)): (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
            for p in directory.rglob("*") if p.is_file()}


@pytest.fixture
def preparation_case(tmp_path, monkeypatch):
    prior = tmp_path / "prior"
    data = prior / "data"
    data.mkdir(parents=True)
    source = data / "source.mat"
    source.write_bytes(b"MATLAB unit-test source; parsed only by stub")
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    record = {"subject": 1, "session": 1, "paradigm": "MI", "path": str(source), "synthetic": False}
    old_results = prior / "results" / "pilot"
    cache = old_results / "cache" / "source" / reuse.record_key(record)
    cache.mkdir(parents=True)
    run = Run(1, 1, "MI", np.zeros((62, 8000), np.float32), 1000., [f"ch{i}" for i in range(62)],
              np.array([[1000, 0], [2000, 1]]), str(source),
              {"n_samples": 8000, "n_events": 2, "source_sha256": sha,
               "label_counts_zero_based": {"0": 1, "1": 1}, "synthetic": False})
    np.save(cache / "signal_uv.npy", run.data_uv)
    np.save(cache / "events.npy", run.events)
    write_json(cache / "run.json", {f.name: getattr(run, f.name) for f in fields(Run)
                                    if f.name not in {"data_uv", "events"}})
    write_json(cache / "complete.json", reuse.source_signature(record, "matlab"))
    root = tmp_path / "new-stage2"
    config = {"prior_pilot_dir": str(prior), "prior_results_dir": str(old_results),
              "data_dir": str(data), "work_dir": str(root / "results"), "shared_cache_dir": str(root / "cache"),
              "allow_synthetic": False, "subjects": [1, 2, 3, 4], "sessions": [1], "paradigms": ["MI"],
              "event_index_base": "matlab", "reuse_prior_caches": True}
    calls = {"load": 0, "extract": 0}
    monkeypatch.setattr(pipeline, "records", lambda *args: [record])
    monkeypatch.setattr(pipeline, "environment", lambda: {"test": True})

    def load(*args, **kwargs):
        calls["load"] += 1
        return run

    def extract(*args, **kwargs):
        calls["extract"] += 1
        return _epochs()

    monkeypatch.setattr(pipeline, "load_run", load)
    import openbmi_pilot.models as models
    monkeypatch.setattr(models, "extract_epochs", extract)
    return prior, record, config, cache, run, calls


def test_missing_own_epochs_are_built_without_mutating_valid_prior_source(preparation_case):
    prior, record, config, _, run, calls = preparation_case
    before = _file_manifest(prior)
    prepared = pipeline.prepare_inputs(config)
    assert calls == {"load": 0, "extract": 1}
    assert _file_manifest(prior) == before
    assert Path(prepared[0]["epoch_cache_dir"]).is_relative_to(Path(config["shared_cache_dir"]))
    second = pipeline.prepare_inputs(config)
    assert calls == {"load": 0, "extract": 1}
    assert second[0]["epoch_cache_dir"] == prepared[0]["epoch_cache_dir"]


@pytest.mark.parametrize("corrupt", ["groups", "y", "event_samples", "shape", "metadata"])
def test_own_epoch_cache_identity_and_shape_are_validated(preparation_case, corrupt):
    prior, record, config, _, run, calls = preparation_case
    epochs = Path(config["shared_cache_dir"]) / "reference_epochs" / reuse.record_key(record)
    epochs.mkdir(parents=True)
    ep = _epochs()
    if corrupt == "shape":
        ep["X"] = np.zeros((2, 61, 1000), np.float32)
    elif corrupt == "metadata":
        ep["metadata"]["analysis_fs"] = 125.
    else:
        ep[corrupt] = ep[corrupt].copy()
        ep[corrupt][0] += 1
    for key in ("X", "y", "groups", "session", "event_samples"):
        np.save(epochs / f"{key}.npy", ep[key])
    write_json(epochs / "metadata.json", ep["metadata"])
    write_json(epochs / "complete.json", {"source_sha256": run.audit["source_sha256"],
               "loader": reuse.loader_fingerprint(), "epoch_method": reuse.epoch_method_fingerprint(),
               "event_index_base": "matlab"})
    before = _file_manifest(prior)
    pipeline.prepare_inputs(config)
    assert calls["extract"] == 1, f"Corrupt own cache was accepted: {corrupt}"
    assert _file_manifest(prior) == before
    validated = reuse.read_epoch_cache(epochs)
    np.testing.assert_array_equal(validated["groups"], [1, 1])
    np.testing.assert_array_equal(validated["y"], [0, 1])
    assert validated["X"].shape == (2, 62, 1000)


def test_invalid_prior_source_is_rebuilt_only_in_new_cache(preparation_case):
    prior, record, config, cache, _, calls = preparation_case
    marker = read_json(cache / "complete.json")
    marker["loader_sha256"] = "0" * 64
    write_json(cache / "complete.json", marker)
    before = _file_manifest(prior)
    prepared = pipeline.prepare_inputs(config)
    assert calls == {"load": 1, "extract": 1}
    assert Path(prepared[0]["cache_dir"]).is_relative_to(Path(config["shared_cache_dir"]))
    assert _file_manifest(prior) == before
