"""Confirmation-report contracts using generated records, without EEG or network."""
import csv
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from openbmi_pilot import confirmation_report as report
from openbmi_pilot.io_utils import file_sha256, read_json, write_json

PLOTS = report._plots


def fixture(root, monkeypatch, subjects=(11, 12), incomplete=None):
    config = {"work_dir": str(root), "training_subjects": [1, 2, 3, 4],
              "test_subjects": list(subjects), "sessions": [1, 2], "paradigms": ["MI", "SSVEP", "ERP"],
              "configurations": list(report.FROZEN_CONDITIONS), "calibration_arms": list(report.CALIBRATIONS),
              "primary_calibration": "logistic_oof", "seed": 99, "bootstrap_resamples": 40,
              "signflip_resamples": 100000, "alpha": .05, "allow_synthetic": True}
    write_json(root / "config_resolved.json", config)
    write_json(root / "experiment.json", {"run_hash": "current", "data_kind": "synthetic"})
    manifest = {"models": []}
    for paradigm in config["paradigms"]:
        for condition in config["configurations"]:
            directory = root / "trained" / paradigm / condition
            write_json(directory / "fit_audit.json", {"training_subjects": [1, 2, 3, 4],
                       "inner_folds": [{"train_subjects": [1, 2], "validation_subjects": [3, 4]},
                                       {"train_subjects": [3, 4], "validation_subjects": [1, 2]}]})
            write_json(directory / "quantizer.json", {"fit_subjects": [1, 2, 3, 4]})
            (directory / "decoder.joblib").write_bytes(b"large excluded model")
            np.savez_compressed(directory / "oof_training_scores.npz", scores=np.ones((2, 2)))
            manifest["models"].append({"paradigm": paradigm, "configuration": condition})
            for subject in subjects:
                if incomplete != (paradigm, subject, condition):
                    write_case(root, paradigm, subject, condition)
    write_json(root / "trained_models_manifest.json", manifest)
    # The immutable-contract module has its own integration tests. This fixture
    # supplies the verified context, so report tests can isolate output policy.
    monkeypatch.setattr(report, "_verified_context", lambda config: ({"run_hash": "current", "models": manifest}, None))
    monkeypatch.setattr(report, "_plots", lambda *args: [])
    return config


def write_case(root, paradigm, subject, condition, run_hash="current"):
    directory = root / "folds" / paradigm / f"heldout_{subject:02d}" / condition
    scores, diagnostics, rates, epochs = [], [], [], []
    gain = 0.
    if paradigm == "SSVEP" and condition == "q04_fs125_b16":
        gain = .04
    if paradigm == "ERP" and condition == "q08_fs125_b08":
        gain = .04
    entropy = {"MI": 1., "SSVEP": 2., "ERP": .65}[paradigm]
    for day in (1, 2):
        identity = {"subject": subject, "session": day, "paradigm": paradigm, "configuration": condition}
        for number, arm in enumerate(report.CALIBRATIONS):
            j = .2 + gain + (subject - 11) * .001 + day * .01 + number * .002
            row = {**identity, "calibration": arm, "n_epochs": 10 if day == 1 else 1000,
                   "accuracy": .8, "balanced_accuracy": .75, "auc": None if paradigm == "SSVEP" else .85,
                   "ce_bits": entropy - j, "j_bits": j, "h_bits": entropy, "j_normalized": j / entropy}
            scores.append(row)
            diagnostics.append({**row, "brier_protocol": .2, "ece_toplabel_10bins": .1,
                                "confident_wrong_fraction_0_99": .01,
                                "reliability_toplabel_bins": [{"weight": 1., "mean_confidence": .8, "accuracy": .8}]})
        rates.append({**identity, "stream_bytes": 10000, "duration_seconds": 10.,
                      "nominal_payload_bps": 8000, "clipping_count": 1, "quantized_values": 100,
                      "qstep_uv_median": None if condition.startswith("fp") or condition == "reference" else .2})
        epochs.append({**identity, "n_epochs": 10, "n_dropped_boundary": 0})
    write_json(directory / "session_scores.json", scores)
    write_json(directory / "calibration_diagnostics.json", diagnostics)
    write_json(directory / "transmission_ledger.json", rates)
    write_json(directory / "epoch_audit.json", epochs)
    np.savez_compressed(directory / "predictions.npz", y=np.array([0, 1]), groups=np.array([subject, subject]),
                        session=np.array([1, 2]), event_samples=np.array([10, 20]), scores=np.zeros((2, 2)),
                        proba_logistic_oof=np.ones((2, 2)) / 2)
    write_json(directory / "complete.json", {"run_hash": run_hash, "condition_hash": report.condition_hash(run_hash, condition),
                                            "paradigm": paradigm, "subject": subject, "configuration": condition,
                                            "artifacts": {name: file_sha256(directory / name) for name in report.CASE_ARTIFACTS}})
    return directory


def read_csv(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_partial_panel_withholds_all_aggregate_outputs_and_removes_stale_tables(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch, incomplete=("ERP", 12, "q08_fs250_b08"))
    (tmp_path / "summary.csv").write_text("stale,scores\n1,2\n")
    write_json(tmp_path / "primary_results.json", {"stale": True})
    report.make_report(tmp_path)
    status = read_json(tmp_path / "completion_status.json")
    assert status["completed_conditions"] == 47 and status["expected_conditions"] == 48
    assert not status["aggregate_analysis_released"]
    assert not (tmp_path / "summary.csv").exists()
    assert not (tmp_path / "primary_results.json").exists()
    text = (tmp_path / "diagnostic_report.html").read_text()
    assert "Aggregate analysis remains locked" in text
    assert "SYNTHETIC SOFTWARE CHECK" in text


def test_complete_panel_releases_all44_style_tables_with_equal_people_and_days(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    report.make_report(tmp_path)
    status = read_json(tmp_path / "completion_status.json")
    assert status["complete"] and status["completed_conditions"] == 48
    assert status["verified_training_audits"] == 24
    assert len(read_csv(tmp_path / "session_scores.csv")) == 48 * 2 * 4
    assert len(read_csv(tmp_path / "transmission_ledger.csv")) == 48 * 2
    assert len(read_csv(tmp_path / "summary.csv")) == 3 * 8 * 4
    reference = next(row for row in read_csv(tmp_path / "summary.csv")
                     if row["paradigm"] == "MI" and row["configuration"] == "reference" and row["calibration"] == "logistic_oof")
    assert float(reference["j_bits"]) == pytest.approx(.2155)
    assert float(reference["measured_bps"]) == 8000
    assert int(reference["n_subjects"]) == 2
    assert len(read_csv(tmp_path / "primary_confirmatory_tests.csv")) == 2
    assert len(read_csv(tmp_path / "matched_float_controls.csv")) == 3 * 4 * 4
    assert read_json(tmp_path / "primary_results.json")["software_check_only"]


def test_case_requires_exact_two_day_four_arm_payload(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    directory = tmp_path / "folds/SSVEP/heldout_11/q04_fs125_b16"
    rows = read_json(directory / "session_scores.json")
    rows[-1] = dict(rows[0])
    write_json(directory / "session_scores.json", rows)
    marker = read_json(directory / "complete.json")
    marker["artifacts"]["session_scores.json"] = file_sha256(directory / "session_scores.json")
    write_json(directory / "complete.json", marker)
    report.make_report(tmp_path)
    status = read_json(tmp_path / "completion_status.json")
    assert not status["complete"]
    assert any("Incomplete/invalid completed payload" in warning for warning in status["warnings"])
    assert not (tmp_path / "summary.csv").exists()


def test_current_condition_fingerprint_required(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    marker = tmp_path / "folds/MI/heldout_11/reference/complete.json"
    value = read_json(marker); value["condition_hash"] = "wrong"; write_json(marker, value)
    report.make_report(tmp_path)
    assert read_json(tmp_path / "completion_status.json")["completed_conditions"] == 47


def test_completed_artifact_corruption_cannot_be_released(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    path = tmp_path / "folds/MI/heldout_11/reference/predictions.npz"
    path.write_bytes(path.read_bytes() + b"changed")
    report.make_report(tmp_path)
    status = read_json(tmp_path / "completion_status.json")
    assert status["completed_conditions"] == 47
    assert not status["complete"]
    assert any("checksum mismatch" in warning for warning in status["warnings"])


def test_fold_preparation_failure_is_in_partial_report_and_bundle(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch, incomplete=("MI", 11, "reference"))
    write_json(tmp_path / "folds/MI/heldout_11/failure.json",
               {"run_hash": "current", "paradigm": "MI", "subject": 11, "error": "cache preparation failed"})
    report.make_report(tmp_path)
    status = read_json(tmp_path / "completion_status.json")
    assert len(status["failures"]) == 1 and "cache preparation failed" in status["failures"][0]["error"]
    with zipfile.ZipFile(report.make_bundle(tmp_path)) as archive:
        assert "folds/MI/heldout_11/failure.json" in archive.namelist()


def test_tainted_or_missing_training_fit_prevents_release(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    path = tmp_path / "trained/MI/reference/fit_audit.json"
    fit = read_json(path); fit["training_subjects"].append(11); write_json(path, fit)
    report.make_report(tmp_path)
    status = read_json(tmp_path / "completion_status.json")
    assert status["verified_training_audits"] == 23
    assert not status["complete"] and not (tmp_path / "summary.csv").exists()


def test_changed_artifacts_or_catalog_context_prevents_release(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(report, "_verified_context", lambda config: (None, "Frozen decoder artifact changed"))
    report.make_report(tmp_path)
    status = read_json(tmp_path / "completion_status.json")
    assert not status["complete"]
    assert status["evaluation_provenance_error"] == "Frozen decoder artifact changed"
    assert "Frozen decoder artifact changed" in (tmp_path / "diagnostic_report.html").read_text()


def test_holm_adjustment_preserves_hypothesis_order_and_monotonicity():
    assert report.holm_adjust([.04, .001]) == pytest.approx([.04, .002])
    assert report.holm_adjust([.03, .02]) == pytest.approx([.04, .04])
    with pytest.raises(ValueError):
        report.holm_adjust([np.nan, .2])


def test_exact_small_sign_flip_ties_and_frozen_direction():
    result = report.sign_flip_test([1., 2.])
    assert result["p_one_sided"] == .25
    assert result["sign_flip_method"].startswith("exact")
    assert report.sign_flip_test([0., 0.])["p_one_sided"] == 1.
    assert report.sign_flip_test([-1., -2.])["p_one_sided"] == 1.
    with pytest.raises(ValueError):
        report.sign_flip_test([1., np.nan])


def test_real_sized_sign_flip_is_deterministic_plus_one_monte_carlo():
    first = report.sign_flip_test(np.ones(44), 100000, 11)
    second = report.sign_flip_test(np.ones(44), 100000, 11)
    assert first == second
    assert first["sign_flip_method"] == "monte_carlo_paired_sign_flip"
    assert first["p_one_sided"] == pytest.approx((first["sign_exceedances"] + 1) / 100001)
    assert first["p_one_sided"] > 0
    with pytest.raises(ValueError):
        report.sign_flip_test(np.ones(44), 99999)


def test_primary_pair_has_frozen_opposite_directions_and_two_test_family(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch, subjects=tuple(range(11, 17)))
    report.make_report(tmp_path)
    primary = read_json(tmp_path / "primary_results.json")
    assert primary["both_directions_supported"]
    h1, h2 = primary["tests"]
    assert h1["first_configuration"] == "q04_fs125_b16"
    assert h2["first_configuration"] == "q08_fs125_b08"
    assert h1["delta_j_bits"] == pytest.approx(.04)
    assert h2["delta_j_bits"] == pytest.approx(.04)
    assert h1["p_holm"] == pytest.approx(2 / 64)
    assert h2["p_holm"] == pytest.approx(2 / 64)
    assert "Software check complete" in (tmp_path / "diagnostic_report.html").read_text()


def test_full_report_plots_are_self_contained(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    import matplotlib.figure
    saved_labels = []
    notes = []
    original = matplotlib.figure.Figure.savefig
    def capture(figure, *args, **kwargs):
        for legend in figure.legends:
            saved_labels.extend(text.get_text() for text in legend.get_texts())
        notes.extend(text.get_text() for text in figure.texts)
        return original(figure, *args, **kwargs)
    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", capture)
    monkeypatch.setattr(report, "_plots", PLOTS)
    report.make_report(tmp_path)
    text = (tmp_path / "diagnostic_report.html").read_text()
    assert "data:image/png;base64," in text
    assert len(list((tmp_path / "figures").glob("confirmation_*.png"))) == 2
    assert set(saved_labels) == {"4 channels", "8 channels", "8 bit", "16 bit", "Float32 control", "Native reference J"}
    assert any("1,985 kbit/s" in note and "outside" in note for note in notes)


def test_bundle_keeps_test_evidence_but_no_training_models_or_oof(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    cache = tmp_path / "cache/secret.npy"; cache.parent.mkdir(); cache.write_bytes(b"excluded EEG")
    bundle = report.make_bundle(tmp_path)
    with zipfile.ZipFile(bundle) as archive:
        names = archive.namelist()
        assert sum(name.endswith("/predictions.npz") for name in names) == 48
        assert "primary_results.json" in names
        assert "package_methods/FROZEN_PROTOCOL.md" in names
        assert not any("oof" in name or name.endswith(".joblib") or name.startswith("cache/") for name in names)
        assert archive.testzip() is None


def test_partial_bundle_has_no_stale_aggregate_tables(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch, incomplete=("MI", 11, "reference"))
    (tmp_path / "summary.csv").write_text("stale\n")
    bundle = report.make_bundle(tmp_path)
    with zipfile.ZipFile(bundle) as archive:
        assert "summary.csv" not in archive.namelist()
        assert "primary_results.json" not in archive.namelist()
        assert "Aggregate analysis remains locked" in archive.read("diagnostic_report.html").decode()


def test_report_atomic_replace_retries_only_windows_sharing_errors(tmp_path, monkeypatch):
    destination = tmp_path / "diagnostic_report.html"
    destination.write_text("old")
    replace = report.os.replace
    calls = []
    def flaky(source, target):
        calls.append(source)
        if len(calls) == 1:
            error = PermissionError("temporary lock"); error.winerror = 5; raise error
        replace(source, target)
    sleeps = []
    monkeypatch.setattr(report.os, "replace", flaky)
    monkeypatch.setattr(report.time, "sleep", sleeps.append)
    report._atomic_text(destination, "new")
    assert destination.read_text() == "new"
    assert sleeps == [.05]
    assert not list(tmp_path.glob("*.tmp"))
