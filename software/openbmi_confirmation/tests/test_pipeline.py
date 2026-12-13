"""Small report/resume integration checks; no dataset or network is needed."""
import io
import zipfile

import numpy as np
import pandas as pd

from openbmi_pilot.io_utils import read_json, write_json
from openbmi_pilot.pipeline import _fold_worker
from openbmi_pilot.report import make_bundle, make_report


COMPRESSED = "spatial_16ch_125hz_8bit"


def _experiment(root, synthetic=True):
    write_json(root / "experiment.json", {
        "run_hash": "current", "data_kind": "synthetic" if synthetic else "real",
        "expected_folds": 2, "subjects": [1, 2], "sessions": [1, 2], "paradigms": ["MI"],
    })
    write_json(root / "config_resolved.json", {
        "seed": 42, "bootstrap_resamples": 100, "paradigms": ["MI"],
        "configurations": ["reference", COMPRESSED], "allow_synthetic": synthetic,
    })
    write_json(root / "data_audit.json", [])


def _completed_fold(root, subject, run_hash="current", information_offset=0):
    directory = root / "folds" / "MI" / f"heldout_{subject:02d}"
    scores, rates, epochs = [], [], []
    for condition in ("reference", COMPRESSED):
        for day in (1, 2):
            j = .4 + subject * .01 + information_offset - (.05 if condition != "reference" else 0)
            scores.append({
                "fold": subject, "subject": subject, "session": day, "paradigm": "MI",
                "configuration": condition, "n_epochs": 10, "accuracy": .8,
                "balanced_accuracy": .8, "ce_bits": 1 - j, "j_bits": j,
                "h_bits": 1., "j_normalized": j, "auc": .85,
                "protocol_prior": [.5, .5], "observed_prior": [.5, .5],
                "class_ce_bits": [1 - j, 1 - j],
            })
            rates.append({
                "fold": subject, "subject": subject, "session": day, "paradigm": "MI",
                "configuration": condition, "duration_seconds": 10.,
                "stream_bytes": 2500000 if condition == "reference" else 28352,
                "nominal_payload_bps": 1984000 if condition == "reference" else 16000,
                "clipping_count": 0, "quantized_values": 20000,
                "nmse_full_montage": 0 if condition == "reference" else .1,
                "rmse_uv_full_montage": 0 if condition == "reference" else 1.,
                "log_spectral_distance_db": 0 if condition == "reference" else 1.,
                "covariance_relative_frobenius": 0 if condition == "reference" else .1,
            })
            epochs.append({"subject": subject, "session": day, "paradigm": "MI",
                           "configuration": condition, "n_epochs": 10, "kept_event_indices": [0, 1]})
        prediction_dir = directory / condition
        prediction_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(prediction_dir / "predictions.npz", y=np.array([0, 1]),
                            proba=np.array([[.8, .2], [.1, .9]]),
                            groups=np.array([subject, subject]), session=np.array([1, 2]),
                            event_samples=np.array([1000, 2000]))
    write_json(directory / "session_scores.json", scores)
    write_json(directory / "transmission_ledger.json", rates)
    write_json(directory / "epoch_audit.json", epochs)
    write_json(directory / "complete.json", {"run_hash": run_hash, "held_out": subject, "paradigm": "MI"})
    return directory


def test_report_only_uses_current_hash_and_identifies_synthetic_data(tmp_path):
    _experiment(tmp_path)
    _completed_fold(tmp_path, 1)
    _completed_fold(tmp_path, 2)
    _completed_fold(tmp_path, 3, run_hash="stale", information_offset=100)
    report_path = make_report(tmp_path)
    text = report_path.read_text(encoding="utf-8")
    assert "SYNTHETIC SOFTWARE CHECK" in text
    assert "NOT EEG RESULTS" in text
    subject_scores = pd.read_csv(tmp_path / "subject_scores.csv")
    assert set(subject_scores.subject) == {1, 2}
    assert subject_scores.j_bits.max() < 1
    paired = pd.read_csv(tmp_path / "paired_comparisons.csv")
    np.testing.assert_allclose(paired.delta_ce_bits, .05)
    assert read_json(tmp_path / "completion_status.json")["complete"] is True


def test_empty_report_removes_stale_subject_and_session_tables(tmp_path):
    _experiment(tmp_path)
    for name in ("subject_scores.csv", "session_scores.csv", "transmission_ledger.csv", "epoch_audit.csv"):
        (tmp_path / name).write_text("stale_results\n999\n", encoding="utf-8")
    make_report(tmp_path)
    for name in ("subject_scores.csv", "session_scores.csv", "transmission_ledger.csv", "epoch_audit.csv"):
        assert not (tmp_path / name).exists(), f"Stale table survived an empty report: {name}"
    assert read_json(tmp_path / "completion_status.json")["complete"] is False


def test_return_bundle_excludes_cache_streams_models_and_stale_folds(tmp_path):
    _experiment(tmp_path)
    good = _completed_fold(tmp_path, 1)
    _completed_fold(tmp_path, 2)
    stale = _completed_fold(tmp_path, 3, run_hash="stale")
    write_json(stale / "stale_only.json", {"do_not_return": True})
    (tmp_path / "cache").mkdir()
    np.savez(tmp_path / "cache" / "raw_epochs.npz", X=np.ones((2, 62, 1000)))
    (good / "reference" / "streams").mkdir()
    (good / "reference" / "streams" / "raw.obmi").write_bytes(b"raw stream fixture")
    (good / "reference" / "decoder.joblib").write_bytes(b"model fixture")
    make_report(tmp_path)
    destination = make_bundle(tmp_path)
    with zipfile.ZipFile(destination) as archive:
        names = archive.namelist()
        assert "diagnostic_report.html" in names
        assert all("cache/" not in name and "/streams/" not in name for name in names)
        assert all("heldout_03/" not in name for name in names)
        assert all(not name.endswith(".joblib") for name in names)
        predictions = np.load(io.BytesIO(archive.read("folds/MI/heldout_01/reference/predictions.npz")))
        assert set(predictions.files) == {"y", "proba", "groups", "session", "event_samples"}
        np.testing.assert_array_equal(predictions["y"], [0, 1])
        np.testing.assert_allclose(predictions["proba"].sum(axis=1), 1)
        assert "X" not in predictions.files


def test_same_hash_completed_fold_resumes_without_reading_source_data(tmp_path, monkeypatch):
    import openbmi_pilot.pipeline as pipeline
    directory = tmp_path / "folds" / "MI" / "heldout_01"
    write_json(directory / "complete.json", {"run_hash": "same"})

    def must_not_read(*args, **kwargs):
        raise AssertionError("A completed identical fold must not read source data")

    monkeypatch.setattr(pipeline, "_read_cached_run", must_not_read)
    result = _fold_worker({"work_dir": str(tmp_path)}, [], "MI", 1, "same")
    assert result["status"] == "resumed"
