import copy
import hashlib
from pathlib import Path

import numpy as np
import pytest

from openbmi_pilot import confirmation_pipeline as pipeline
from openbmi_pilot.confirmation_contract import condition_hash
from openbmi_pilot.contracts import Run
from openbmi_pilot.io_utils import file_sha256, read_json, write_json


def candidate(root, subject=11, session=1, paradigm="MI", payload=b"recording bytes"):
    path = root / f"session{session}" / f"s{subject}" / f"sess{session:02d}_subj{subject:02d}_EEG_{paradigm}.mat"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def record(path, alternatives=None):
    return {"subject": 11, "session": 1, "paradigm": "MI", "path": str(path),
            "candidate_paths": [str(p) for p in (alternatives or [path])], "url": "https://example.org/original.mat"}


def previous(path):
    return {**record(path), "sha256": file_sha256(path), "size_bytes": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns}


def test_catalog_prefers_verified_old_file_over_invalid_new_shadow(tmp_path, monkeypatch):
    old = candidate(tmp_path / "old", payload=b"valid old EEG original")
    new = candidate(tmp_path / "new", payload=b"invalid new")
    known = previous(old)
    before = old.read_bytes(), old.stat().st_mtime_ns
    cfg = {"work_dir": str(tmp_path / "results"), "test_data_dir": str(tmp_path / "new"), "allow_synthetic": False}
    monkeypatch.setattr(pipeline, "verify_models_manifest", lambda _: {})
    monkeypatch.setattr(pipeline, "existing_records", lambda _: [record(new, [new, old])])
    monkeypatch.setattr(pipeline, "write_test_catalog", lambda _, rows: {"records": rows})
    value = pipeline.catalog_existing(cfg, {"records": [known]})
    assert value["records"][0]["path"] == str(old)
    assert value["records"][0]["read_only_source"] is True
    assert (old.read_bytes(), old.stat().st_mtime_ns) == before


def test_catalog_relocation_accepts_exact_content_after_bad_shadow(tmp_path, monkeypatch):
    old = candidate(tmp_path / "gone", payload=b"known EEG content")
    known = previous(old)
    old.unlink()
    bad = candidate(tmp_path / "new", payload=b"wrong EEG content")
    moved = candidate(tmp_path / "moved", payload=b"known EEG content")
    cfg = {"work_dir": str(tmp_path / "results"), "test_data_dir": str(tmp_path / "new"), "allow_synthetic": False}
    monkeypatch.setattr(pipeline, "verify_models_manifest", lambda _: {})
    monkeypatch.setattr(pipeline, "existing_records", lambda _: [record(bad, [bad, moved])])
    monkeypatch.setattr(pipeline, "write_test_catalog", lambda _, rows: {"records": rows})
    value = pipeline.catalog_existing(cfg, {"records": [known]})
    assert value["records"][0]["sha256"] == known["sha256"]
    assert value["records"][0]["path"] == str(moved)


def test_catalog_rejects_content_drift_without_modifying_originals(tmp_path, monkeypatch):
    source = candidate(tmp_path / "new", payload=b"original EEG bytes")
    known = previous(source)
    source.write_bytes(b"modified EEG bytes")
    cfg = {"work_dir": str(tmp_path / "results"), "test_data_dir": str(tmp_path / "new"), "allow_synthetic": False}
    monkeypatch.setattr(pipeline, "verify_models_manifest", lambda _: {})
    monkeypatch.setattr(pipeline, "existing_records", lambda _: [record(source)])
    with pytest.raises(ValueError, match="No additional original matches"):
        pipeline.catalog_existing(cfg, {"records": [known]})
    assert source.read_bytes() == b"modified EEG bytes"


def test_real_catalog_needs_download_provenance_and_fitted_models(tmp_path, monkeypatch):
    source = candidate(tmp_path / "new")
    cfg = {"work_dir": str(tmp_path / "results"), "test_data_dir": str(tmp_path / "new"), "allow_synthetic": False}
    monkeypatch.setattr(pipeline, "verify_models_manifest", lambda _: {})
    monkeypatch.setattr(pipeline, "existing_records", lambda _: [record(source)])
    with pytest.raises(ValueError, match="verified missing-only download manifest"):
        pipeline.catalog_existing(cfg)
    monkeypatch.setattr(pipeline, "verify_models_manifest", lambda _: (_ for _ in ()).throw(ValueError("models not frozen")))
    monkeypatch.setattr(pipeline, "existing_records", lambda _: pytest.fail("Test files resolved before model freeze"))
    with pytest.raises(ValueError, match="models not frozen"):
        pipeline.catalog_existing(cfg)


def test_model_refitting_is_disabled_after_confirmation_catalog_freeze(tmp_path, monkeypatch):
    write_json(tmp_path / "test_data_manifest.json", {"complete": True})
    cfg = {"work_dir": str(tmp_path)}
    expected = {"models": ["frozen"]}
    monkeypatch.setattr(pipeline, "verify_models_manifest", lambda _: expected)
    monkeypatch.setattr(pipeline, "audit_training", lambda _: pytest.fail("Unexpected training/refitting after test catalogue"))
    assert pipeline.fit_models(cfg) is expected


def test_fit_rejects_confirmation_records_before_quantizer_or_model_fit(tmp_path, monkeypatch):
    cfg = {"work_dir": str(tmp_path), "training_subjects": list(range(1, 11)), "test_subjects": list(range(11, 55))}
    contract = {"protocol_hash": "a" * 64, "training_hash": "b" * 64}
    with pytest.raises(AssertionError, match="development cohort"):
        pipeline._fit_one(cfg, [{"paradigm": "MI", "subject": 11}], "MI", "reference", contract)


def complete_case(directory, run_hash="a" * 64, condition="reference"):
    names = ("predictions.npz", "session_scores.json", "calibration_diagnostics.json", "transmission_ledger.json", "epoch_audit.json")
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).write_bytes(b"complete output")
    write_json(directory / "complete.json", {"run_hash": run_hash, "condition_hash": condition_hash(run_hash, condition),
                                             "artifacts": {name: file_sha256(directory / name) for name in names}})


def test_completion_requires_all_artifact_bytes_and_current_hash(tmp_path):
    complete_case(tmp_path)
    assert pipeline._case_complete(tmp_path, "a" * 64, "reference")
    assert not pipeline._case_complete(tmp_path, "b" * 64, "reference")
    (tmp_path / "session_scores.json").write_text("changed")
    assert not pipeline._case_complete(tmp_path, "a" * 64, "reference")


def test_completed_test_case_resumes_without_loading_EEG_or_models(tmp_path, monkeypatch):
    fold = tmp_path / "folds/MI/heldout_11"
    complete_case(fold / "reference")
    write_json(fold / "failure.json", {"error": "old interruption"})
    cfg = {"work_dir": str(tmp_path), "configurations": ["reference"]}
    context = {"run_hash": "a" * 64}
    monkeypatch.setattr(pipeline, "_prepare_test_run", lambda *args: pytest.fail("Completed case reloaded test EEG"))
    assert pipeline._evaluate_one(cfg, context, "MI", 11) == "resumed"
    assert not (fold / "failure.json").exists()


class FixedModel:
    def decision_function(self, X):
        score = np.array([-2., 2., -1., 1.])[:len(X)]
        return np.column_stack((-score, score))

    def score_proba_variants(self, scores):
        probability = np.exp(scores - scores.max(axis=1, keepdims=True))
        probability /= probability.sum(axis=1, keepdims=True)
        return {arm: probability.copy() for arm in ["logistic_oof", "temperature_oof", "prior_mix10", "uncalibrated_softmax"]}


@pytest.fixture
def prediction_case(tmp_path, monkeypatch):
    from openbmi_pilot import codec, models
    cfg = {"work_dir": str(tmp_path / "results"), "test_cache_dir": str(tmp_path / "bounded_cache"),
           "training_subjects": list(range(1, 11)), "test_subjects": [11], "sessions": [1, 2],
           "configurations": ["reference"], "threads_per_worker": 1, "keep_streams": False,
           "keep_test_caches": False,
           "calibration_arms": ["logistic_oof", "temperature_oof", "prior_mix10", "uncalibrated_softmax"]}
    rel = Path("trained/MI/reference")
    model_dir = Path(cfg["work_dir"]) / rel
    model_dir.mkdir(parents=True)
    (model_dir / "decoder.joblib").write_bytes(b"frozen model placeholder")
    write_json(model_dir / "quantizer.json", {"configuration": "reference", "fit_subjects": []})
    write_json(model_dir / "fit_audit.json", {"training_subjects": cfg["training_subjects"]})
    entry = {"paradigm": "MI", "configuration": "reference", "directory": rel.as_posix(),
             "artifacts": {name: file_sha256(model_dir / name) for name in ["decoder.joblib", "quantizer.json", "fit_audit.json"]}}
    context = {"run_hash": "a" * 64, "contract": {"protocol_hash": "b" * 64}, "models": {"models": [entry]},
               "catalog": {"records": [{"subject": 11, "session": day, "paradigm": "MI", "sha256": str(day) * 64} for day in [1, 2]]}}
    def prepare(config, record, cache):
        day = record["session"]
        ep = {"X": np.zeros((4, 62, 1000), np.float32), "y": np.array([0, 1, 0, 1]),
              "groups": np.full(4, 11), "session": np.full(4, day), "event_samples": np.array([0, 1000, 2000, 3000]),
              "metadata": {"n_epochs": 4, "n_source_events": 4, "n_dropped_boundary": 0}}
        run = Run(11, day, "MI", np.zeros((62, 4000), np.float32), 1000., [f"c{i}" for i in range(62)],
                  np.column_stack((ep["event_samples"], ep["y"])), "test source", {"source_sha256": str(day) * 64})
        return run, ep
    monkeypatch.setattr(pipeline, "_prepare_test_run", prepare)
    monkeypatch.setattr(pipeline, "_band_diagnostics", lambda *args: {})
    monkeypatch.setattr(pipeline.joblib, "load", lambda _: FixedModel())
    monkeypatch.setattr(codec, "fit_quantizer", lambda *args, **kw: pytest.fail("Encoder fitted on test subject"))
    monkeypatch.setattr(models, "fit_calibrated", lambda *args, **kw: pytest.fail("Decoder/calibrator fitted on test subject"))
    monkeypatch.setattr(codec, "encode_decode", lambda run, *args, **kw: (run, {"measured_bps": 1984000, "fit_subjects": []}))
    return cfg, context


def test_confirmation_evaluates_all_days_arms_without_any_fitting(prediction_case):
    cfg, context = prediction_case
    model_dir = Path(cfg["work_dir"]) / "trained/MI/reference"
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in model_dir.iterdir()}
    assert pipeline._evaluate_one(cfg, context, "MI", 11) == "complete"
    directory = Path(cfg["work_dir"]) / "folds/MI/heldout_11/reference"
    assert pipeline._case_complete(directory, context["run_hash"], "reference")
    assert len(read_json(directory / "session_scores.json")) == 8
    assert len(read_json(directory / "transmission_ledger.json")) == 2
    with np.load(directory / "predictions.npz", allow_pickle=False) as value:
        assert set(value["groups"]) == {11}
        assert set(value["session"]) == {1, 2}
        for arm in cfg["calibration_arms"]:
            assert value[f"proba_{arm}"].shape == (8, 2)
    assert not (Path(cfg["test_cache_dir"]) / "MI/subject_11").exists()
    assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in model_dir.iterdir()} == before


def test_changed_frozen_model_is_rejected_before_prediction(prediction_case):
    cfg, context = prediction_case
    path = Path(cfg["work_dir"]) / "trained/MI/reference/decoder.joblib"
    path.write_bytes(b"changed model")
    with pytest.raises(ValueError, match="frozen model changed"):
        pipeline._evaluate_one(cfg, context, "MI", 11)
    directory = Path(cfg["work_dir"]) / "folds/MI/heldout_11/reference"
    assert not (directory / "complete.json").exists()
    assert (directory / "failure.json").exists()


def test_interrupted_prediction_keeps_failure_and_discards_only_owned_cache(prediction_case, monkeypatch):
    from openbmi_pilot import codec
    cfg, context = prediction_case
    sentinel = Path(cfg["work_dir"]) / "important_existing_result.txt"
    sentinel.write_text("preserve")
    monkeypatch.setattr(codec, "encode_decode", lambda *args, **kw: (_ for _ in ()).throw(RuntimeError("simulated interruption")))
    with pytest.raises(RuntimeError, match="simulated interruption"):
        pipeline._evaluate_one(cfg, context, "MI", 11)
    assert sentinel.read_text() == "preserve"
    directory = Path(cfg["work_dir"]) / "folds/MI/heldout_11/reference"
    assert (directory / "failure.json").exists() and not (directory / "complete.json").exists()
    assert not (Path(cfg["test_cache_dir"]) / "MI/subject_11").exists()


def test_progress_contains_counts_not_confirmation_outcomes(tmp_path):
    cfg = {"work_dir": str(tmp_path), "paradigms": ["MI", "SSVEP", "ERP"], "configurations": ["reference"],
           "test_subjects": [11, 12], "n_jobs": 2}
    complete_case(tmp_path / "folds/MI/heldout_11/reference")
    monitor = pipeline.Progress(cfg, "confirmation", "b" * 64, "a" * 64)
    monitor.snapshot()
    value = read_json(tmp_path / "live_progress.json")
    assert value["completed_conditions"] == 1 and value["expected_conditions"] == 6
    assert value["aggregate_confirmation_scores_withheld"] is True
    assert "j_bits" not in json_text(value) and "ce_bits" not in json_text(value)


def json_text(value):
    import json
    return json.dumps(value)
