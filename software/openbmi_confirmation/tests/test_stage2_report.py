"""Stage-2 report contracts, using generated fixtures and no EEG/network."""
import io
import zipfile

import numpy as np
import pandas as pd

from openbmi_pilot.io_utils import read_json, write_json
from openbmi_pilot.stage2_report import CALIBRATIONS, CANONICAL_CONDITIONS, make_bundle, make_report


FP = "fp04_fs250"
Q8 = "q04_fs250_b08"
Q16 = "q04_fs250_b16"


def experiment(root, subjects=(1, 2), conditions=(FP, Q8), outer_test_subjects=None):
    config = {"subjects": list(subjects), "sessions": [1, 2], "paradigms": ["MI"],
              "configurations": list(conditions), "seed": 42, "bootstrap_resamples": 100,
              "allow_synthetic": True}
    if outer_test_subjects is not None:
        config["outer_test_subjects"] = list(outer_test_subjects)
    write_json(root / "config_resolved.json", config)
    write_json(root / "experiment.json", {"run_hash": "current", "data_kind": "synthetic",
                                         "subjects": list(subjects), "paradigms": ["MI"]})


def condition(root, subject, name, session_ce=((1, .3), (2, .5)), run_hash="current", diagnostics=True):
    directory = root / "folds" / "MI" / f"heldout_{subject:02d}" / name
    scores, rates, diag = [], [], []
    for day, ce in session_ce:
        identity = {"subject": subject, "session": day, "paradigm": "MI", "configuration": name}
        for arm_number, arm in enumerate(CALIBRATIONS):
            arm_ce = ce + arm_number * .01
            scores.append({**identity, "calibration": arm, "n_epochs": 10 if day == 1 else 1000,
                           "accuracy": .8, "balanced_accuracy": .8, "ce_bits": arm_ce,
                           "j_bits": 1 - arm_ce, "h_bits": 1., "j_normalized": 1 - arm_ce,
                           "auc": .9, "protocol_prior": [.5, .5]})
            diag.append({**identity, "calibration": arm, "brier_protocol": ce / 2,
                         "ece_toplabel_10bins": .1, "loss_bits_p99": 3.,
                         "balanced_accuracy_balanced_prior": .85,
                         "reliability_toplabel_bins": [{"bin_lower": 0., "bin_upper": 1.,
                             "n": 10, "weight": 1., "mean_confidence": .7, "accuracy": .8, "gap": .1}]})
        rates.append({**identity, "duration_seconds": 10., "stream_bytes": 10000,
                      "nominal_payload_bps": 8000, "clipping_count": 2, "quantized_values": 100,
                      "nmse_full_montage": .1, "qstep_uv_median": None if name.startswith("fp") else .2})
    write_json(directory / "session_scores.json", scores)
    write_json(directory / "transmission_ledger.json", rates)
    write_json(directory / "epoch_audit.json", [{"subject": subject, "session": 1, "n_epochs": 10}])
    write_json(directory / "fit_audit.json", {"held_out": subject, "decoder_fit_subjects": [99]})
    write_json(directory / "quantizer.json", {"fit_subjects": [99]})
    if diagnostics:
        write_json(directory / "calibration_diagnostics.json", diag)
    np.savez_compressed(directory / "predictions.npz", y=np.array([0, 1]),
                        proba=np.array([[.8, .2], [.2, .8]]), proba_logistic_oof=np.array([[.8, .2], [.2, .8]]),
                        groups=np.array([subject, subject]), session=np.array([1, 1]),
                        event_samples=np.array([10, 20]), scores=np.ones((2, 2)))
    write_json(directory / "complete.json", {"run_hash": run_hash, "held_out": subject,
                                            "paradigm": "MI", "configuration": name})
    return directory


def test_partial_condition_markers_are_used_without_fold_markers(tmp_path):
    experiment(tmp_path)
    condition(tmp_path, 1, FP)
    condition(tmp_path, 1, Q8)
    condition(tmp_path, 2, FP, run_hash="stale")
    condition(tmp_path, 2, Q8)
    # A coarse fold marker must never authorize the missing current condition.
    write_json(tmp_path / "folds" / "MI" / "heldout_02" / "complete.json", {"run_hash": "current"})
    path = make_report(tmp_path)
    status = read_json(tmp_path / "completion_status.json")
    assert status["completed_conditions"] == 3
    assert status["expected_conditions"] == 4
    assert status["completed_folds"] == 1
    assert status["partial_folds"] == 1
    assert not status["complete"]
    summary = pd.read_csv(tmp_path / "summary.csv")
    assert set(summary.configuration) == {FP, Q8}
    assert set(summary[summary.configuration == FP].n_subjects) == {1}
    assert "INCOMPLETE RUN" in path.read_text()
    assert "SYNTHETIC SOFTWARE CHECK" in path.read_text()
    assert "data:image/png;base64," in path.read_text()


def test_scores_weight_days_then_people_and_do_not_duplicate_rates(tmp_path):
    experiment(tmp_path, conditions=(FP,))
    condition(tmp_path, 1, FP, ((1, .2), (2, .8)))
    condition(tmp_path, 2, FP, ((1, .9),))
    make_report(tmp_path)
    summary = pd.read_csv(tmp_path / "summary.csv")
    primary = summary[summary.calibration == "logistic_oof"].iloc[0]
    assert abs(primary.ce_bits - .7) < 1e-12
    assert abs(primary.measured_bps - 8000) < 1e-12
    assert abs(primary.clipping_fraction - .02) < 1e-12
    assert len(pd.read_csv(tmp_path / "transmission_ledger.csv")) == 3
    assert len(pd.read_csv(tmp_path / "subject_scores.csv")) == 8
    calibration = pd.read_csv(tmp_path / "calibration_summary.csv")
    assert abs(calibration[calibration.calibration == "logistic_oof"].iloc[0].brier_protocol - .35) < 1e-12


def test_float_contrast_matches_days_before_averaging_people(tmp_path):
    experiment(tmp_path)
    condition(tmp_path, 1, FP, ((1, .2), (2, .8)))
    condition(tmp_path, 1, Q8, ((1, .3),))
    condition(tmp_path, 2, FP, ((1, .4), (2, .6)))
    condition(tmp_path, 2, Q8, ((1, .6), (2, .8)))
    make_report(tmp_path)
    pair = pd.read_csv(tmp_path / "paired_float_controls.csv").iloc[0]
    assert pair.calibration == "logistic_oof"
    assert pair.n_subjects == 2
    assert pair.n_matched_sessions == 3
    assert abs(pair.delta_ce_bits - .15) < 1e-12
    assert abs(pair.delta_j_bits + .15) < 1e-12


def test_factorial_precision_contrast_and_missing_optional_diagnostics(tmp_path):
    experiment(tmp_path, subjects=(1,), conditions=(FP, Q8, Q16))
    condition(tmp_path, 1, FP, ((1, .2),), diagnostics=False)
    condition(tmp_path, 1, Q8, ((1, .5),), diagnostics=False)
    condition(tmp_path, 1, Q16, ((1, .3),), diagnostics=False)
    make_report(tmp_path)
    factorial = pd.read_csv(tmp_path / "factorial_contrasts.csv")
    precision = factorial[factorial.factor == "precision"].iloc[0]
    assert precision.first_configuration == Q16
    assert precision.second_configuration == Q8
    assert abs(precision.delta_ce_bits + .2) < 1e-12
    calibration = pd.read_csv(tmp_path / "calibration_summary.csv")
    assert "j_bits" in calibration
    assert read_json(tmp_path / "report_summary.json")["reliability"] == []
    assert read_json(tmp_path / "completion_status.json")["complete"]


def test_reliability_bin_pooling_weights_days_then_people(tmp_path, monkeypatch):
    import openbmi_pilot.stage2_report as report_module
    titles = {}
    original_save_plot = report_module._save_plot

    def capture_title(fig, path):
        titles[path.name] = fig._suptitle.get_text()
        return original_save_plot(fig, path)

    monkeypatch.setattr(report_module, "_save_plot", capture_title)
    experiment(tmp_path, subjects=(1, 2), conditions=("reference",))
    one = condition(tmp_path, 1, "reference", ((1, .2),))
    two = condition(tmp_path, 2, "reference", ((1, .3), (2, .4)))
    for path, confidences, correctness in ((one, {1: .9}, 1.), (two, {1: .5, 2: .7}, 0.)):
        rows = read_json(path / "calibration_diagnostics.json")
        for row in rows:
            row["reliability_toplabel_bins"][0].update(mean_confidence=confidences[row["session"]], accuracy=correctness)
        write_json(path / "calibration_diagnostics.json", rows)
    make_report(tmp_path)
    points = read_json(tmp_path / "report_summary.json")["reliability"]
    primary = next(point for point in points if point["calibration"] == "logistic_oof")
    assert abs(primary["mean_confidence"] - .75) < 1e-12
    assert abs(primary["accuracy"] - .5) < 1e-12
    assert "SYNTHETIC SOFTWARE CHECK — NOT EEG RESULTS" in titles["stage2_reference_reliability.png"]


def test_outer_test_subset_and_unreadable_payload_are_respected(tmp_path):
    experiment(tmp_path, subjects=(1, 2), conditions=(FP,), outer_test_subjects=(2,))
    condition(tmp_path, 1, FP)
    target = condition(tmp_path, 2, FP)
    (target / "session_scores.json").write_text("not valid JSON")
    make_report(tmp_path)
    status = read_json(tmp_path / "completion_status.json")
    assert status["expected_conditions"] == 1
    assert status["completed_conditions"] == 0
    assert status["warnings"]
    assert pd.read_csv(tmp_path / "subject_scores.csv").empty


def test_bundle_keeps_current_test_arrays_and_excludes_models_oof_and_stale(tmp_path):
    experiment(tmp_path, subjects=(1, 2), conditions=(FP, Q8))
    good = condition(tmp_path, 1, FP)
    condition(tmp_path, 1, Q8)
    stale = condition(tmp_path, 2, FP, run_hash="stale")
    write_json(stale / "stale_only.json", {"must_not_return": True})
    for directory in (tmp_path / "cache", tmp_path / "scratch", good / "streams", good / "scratch"):
        directory.mkdir(parents=True)
        (directory / "exclude.json").write_text("{}")
    np.savez(good / "oof_training_scores.npz", scores=np.ones((2, 2)))
    np.savez(good / "raw_epochs.npz", X=np.ones((2, 2)))
    (good / "decoder.joblib").write_bytes(b"model")
    failure = tmp_path / "folds" / "MI" / "heldout_02" / Q8 / "failure.json"
    write_json(failure, {"run_hash": "current", "error": "fixture failure"})
    make_report(tmp_path)
    with zipfile.ZipFile(make_bundle(tmp_path)) as bundle:
        names = bundle.namelist()
        assert "diagnostic_report.html" in names
        assert "folds/MI/heldout_02/q04_fs250_b08/failure.json" in names
        assert not any("stale_only" in name or "/scratch/" in name or "/streams/" in name for name in names)
        assert not any(name.startswith(("cache/", "scratch/")) for name in names)
        assert not any(name.endswith(".joblib") or "oof_training_scores" in name or "raw_epochs" in name for name in names)
        values = np.load(io.BytesIO(bundle.read("folds/MI/heldout_01/fp04_fs250/predictions.npz")))
        assert "y" in values and "proba_logistic_oof" in values
        assert "X" not in values
        assert "package_methods/openbmi_pilot/stage2_report.py" in names
        assert "package_methods/STAGE2_PROTOCOL.md" in names
        assert "package_methods/START_HERE.txt" in names
        assert "package_methods/bootstrap_windows.py" in names
        assert "package_methods/configs/full.yaml" in names


def test_new_empty_hash_does_not_reuse_old_numerical_outputs(tmp_path):
    experiment(tmp_path, subjects=(1,), conditions=(FP,))
    condition(tmp_path, 1, FP)
    make_report(tmp_path)
    write_json(tmp_path / "experiment.json", {"run_hash": "new", "data_kind": "synthetic"})
    make_report(tmp_path)
    assert pd.read_csv(tmp_path / "subject_scores.csv").empty
    assert pd.read_csv(tmp_path / "summary.csv").empty
    assert read_json(tmp_path / "completion_status.json")["completed_conditions"] == 0
    assert not list((tmp_path / "figures").glob("stage2_*.png"))


def test_direct_bundle_refreshes_a_stale_hash_report(tmp_path):
    experiment(tmp_path, subjects=(1,), conditions=(FP,))
    condition(tmp_path, 1, FP)
    make_report(tmp_path)
    write_json(tmp_path / "experiment.json", {"run_hash": "new", "data_kind": "synthetic"})
    with zipfile.ZipFile(make_bundle(tmp_path)) as bundle:
        frame = pd.read_csv(io.BytesIO(bundle.read("subject_scores.csv")))
        assert frame.empty
        assert not any(name.startswith("folds/") for name in bundle.namelist())
    assert read_json(tmp_path / "report_summary.json")["run_hash"] == "new"


def test_supplied_taskband_quantizer_and_prior_audits_are_visible(tmp_path):
    experiment(tmp_path, subjects=(1,), conditions=(Q8,))
    directory = condition(tmp_path, 1, Q8, ((1, .3),))
    rates = read_json(directory / "transmission_ledger.json")
    rates[0].update(taskband_nmse_full_montage=.08, taskband_nmse_retained=.01,
                    taskband_rmse_uv=.4, taskband_source_rms_uv={"C3": 2., "C4": 4.},
                    qstep_to_taskband_rms={"C3": .1, "C4": .3})
    write_json(directory / "transmission_ledger.json", rates)
    write_json(directory / "prior_pilot_comparison.json", {"eligible": False, "reason": "Different training population."})
    write_json(tmp_path / "cache_reuse_audit.json", {"prior_sources": 2, "new_sources": 0})
    path = make_report(tmp_path)
    row = pd.read_csv(tmp_path / "summary.csv").iloc[0]
    assert abs(row.taskband_nmse_retained - .01) < 1e-12
    assert abs(row.qstep_to_taskband_rms_median - .2) < 1e-12
    assert abs(row.taskband_source_rms_uv_median - 3.) < 1e-12
    assert len(pd.read_csv(tmp_path / "prior_pilot_comparison.csv")) == 1
    assert "prior_sources" in path.read_text()


def test_confirmation_selects_frozen_panel_from_legacy_nineteen_designs():
    from pathlib import Path
    import yaml
    from openbmi_pilot.confirmation_contract import FROZEN_CONFIGURATIONS
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "full.yaml").read_text())
    assert len(set(CANONICAL_CONDITIONS)) == 19
    assert config["configurations"] == FROZEN_CONFIGURATIONS
    assert set(config["configurations"]).issubset(CANONICAL_CONDITIONS)
    assert len(config["test_subjects"]) * len(config["paradigms"]) * len(config["configurations"]) == 1056


def test_wrong_present_condition_signature_is_not_counted_or_read(tmp_path):
    from openbmi_pilot.stage2_pipeline import _condition_hash
    experiment(tmp_path, subjects=(1,), conditions=(FP, Q8))
    valid = condition(tmp_path, 1, FP)
    invalid = condition(tmp_path, 1, Q8)
    for path, signature in ((valid, _condition_hash("current", FP)), (invalid, "wrong-condition-signature")):
        marker = read_json(path / "complete.json")
        marker["condition_hash"] = signature
        write_json(path / "complete.json", marker)
    make_report(tmp_path)
    status = read_json(tmp_path / "completion_status.json")
    assert status["completed_conditions"] == 1
    assert status["expected_conditions"] == 2
    assert not status["complete"]
    assert any("Condition-signature mismatch" in warning for warning in status["warnings"])
    assert set(pd.read_csv(tmp_path / "session_scores.csv").configuration) == {FP}
    with zipfile.ZipFile(make_bundle(tmp_path)) as archive:
        assert not any(f"/{Q8}/" in name for name in archive.namelist())
