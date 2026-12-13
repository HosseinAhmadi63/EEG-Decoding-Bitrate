"""Stage-2 calibration boundaries, fixed comparators and baseline preservation."""
from pathlib import Path
import ast
import hashlib

import numpy as np
import pytest

import openbmi_pilot.models as models
from openbmi_pilot.metrics import calibration_diagnostics, class_priors, score_predictions


# Frozen ASTs from the delivered stage-1 baseline; this test is self-contained.
BASELINE_AST = {
    "_bandpass": "9e714ad8476ab2b94bf68410c046f05120658b62d2bbc46194de9c5a48a41856",
    "extract_epochs": "1c04dd88e4317add4c357fa12fbaef4d3956c6db97076b306edb3ca90f5f7913",
    "_shrink_cov": "c307a7454cfd53c64297630c78d976b0987ef1572addcb9f1409d7e4f6933711",
    "_mean_normalized_cov": "c5705b7afac473de8f8c015959ed4e8c4fdf09dc2deb038f2e945a63210febdf",
    "_scores_from_lda": "7ccdde32d72c7ceef9cbbed498c3d78c5e4923881e23181b251ab6e5b7fcd815",
    "_sample_indices": "1559e08f61d9a84ffdcf08b8d588f064ced198589c111569af143e62eb35a0b7",
    "_batches": "f856e61a00b45f361dc4582acbe332564d1fa821cdf67b957adb305fbeff9355",
    "FBCSPDecoder": "e834813e9787024bc3f3c9a40d34b477875208de542a3424fee84805bc111541",
    "XdawnDecoder": "f73303cc448834b7a41358d454f7f48a1ff3e18e6396c7b13050585a70bcc7c3",
    "FBCCADecoder": "f35fb3141d25a76850132e164ca077cdc168d8355b5f98510fa22dce0aafcafe",
    "build_decoder": "278ddb33b7b2cb963d779241fdc9d29bd6911ea9001dc53db98187d0eaa24998",
}


def test_all_stage1_signal_and_baseline_definitions_are_unchanged():
    tree = ast.parse(Path(models.__file__).read_text(encoding="utf-8"))
    # Python 3.12 adds empty type_params fields to functions/classes. Removing
    # only that new empty field makes this fingerprint portable to 3.10/3.11.
    for node in ast.walk(tree):
        if hasattr(node, "type_params") and not node.type_params:
            node._fields = tuple(field for field in node._fields if field != "type_params")
    actual = {node.name: hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
              for node in tree.body if getattr(node, "name", None) in BASELINE_AST}
    assert actual == BASELINE_AST


@pytest.fixture
def spy_fitted(monkeypatch):
    fitted_groups, score_calls, progress = [], [], []

    class SpyDecision:
        def fit(self, X, y, sample_indices=None):
            selected = np.arange(len(X)) if sample_indices is None else sample_indices
            fitted_groups.append(set(X[selected, 0, 0].astype(int)))
            self.classes_ = np.array([0, 1])
            return self

        def decision_function(self, X, sample_indices=None):
            selected = np.arange(len(X)) if sample_indices is None else sample_indices
            score_calls.append(len(selected))
            value = X[selected, 1, 0]
            return np.column_stack((-value, value))

    monkeypatch.setattr(models, "build_decoder", lambda *args, **kwargs: SpyDecision())
    groups = np.repeat([1, 2, 3, 4], 12)
    y = np.tile([0, 1], len(groups) // 2)
    X = np.zeros((len(groups), 3, 16), dtype=np.float32)
    X[:, 0, 0] = groups
    X[:, 1, 0] = (2 * y - 1) * np.tile([.4, .9, 2., .2, .6, 1.5], 8)
    # Add a few wrong scores so fitted scalar temperature has a finite optimum.
    X[::11, 1, 0] *= -1
    fitted, metadata = models.fit_calibrated("MI", X, y, groups, progress_callback=progress.append)
    return fitted, metadata, X, y, groups, fitted_groups, score_calls, progress


def test_group_oof_boundary_and_small_retained_training_state(spy_fitted):
    fitted, metadata, X, y, groups, fitted_groups, _, progress = spy_fitted
    for actual, fold in zip(fitted_groups[:-1], metadata["inner_folds"]):
        assert actual == set(fold["train_subjects"])
        assert actual.isdisjoint(fold["validation_subjects"])
    assert fitted_groups[-1] == set(np.unique(groups))
    assert set(fitted.oof_) == {"raw_scores", "y", "groups"}
    assert fitted.oof_["raw_scores"].shape == (len(y), 2)
    np.testing.assert_array_equal(fitted.oof_["y"], y)
    np.testing.assert_array_equal(fitted.oof_["groups"], groups)
    assert not hasattr(fitted, "X") and not hasattr(fitted, "X_")
    assert all(array.ndim <= 2 for array in fitted.oof_.values())
    assert "IN-SAMPLE" in metadata["oof_diagnostic_scope"]
    events = [event["event"] for event in progress]
    assert events.count("inner_fold_start") == events.count("inner_fold_end") == 3
    assert events[-2:] == ["final_training_start", "final_training_end"]


def test_variants_are_valid_and_default_logistic_is_unchanged(spy_fitted):
    fitted, metadata, X, y, groups, fitted_groups, score_calls, _ = spy_fitted
    scores = fitted.decision_function(X)
    variants = fitted.score_proba_variants(scores)
    expected = fitted.calibrator.predict_proba(fitted.scaler.transform(scores))
    expected = np.clip(expected, 1e-12, 1.)
    expected /= expected.sum(axis=1, keepdims=True)
    np.testing.assert_array_equal(fitted.predict_proba(X), expected)
    np.testing.assert_array_equal(variants["logistic_oof"], expected)
    assert tuple(variants) == models.CALIBRATION_VARIANTS
    for name, p in variants.items():
        assert p.shape == (len(y), 2)
        assert np.isfinite(p).all() and np.all(p > 0)
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-14)
    before = len(score_calls)
    fitted.predict_proba_variants(X)
    assert len(score_calls) == before + 1  # expensive decision features computed once


def test_prior_mixture_is_fixed_and_has_the_declared_floor(spy_fitted):
    fitted, _, X, *_ = spy_fitted
    variants = fitted.predict_proba_variants(X)
    pi = class_priors("MI")
    expected = .9 * variants["logistic_oof"] + .1 * pi
    np.testing.assert_array_equal(variants["prior_mix10"], expected)
    assert np.all(variants["prior_mix10"] >= .1 * pi)


def test_test_predictions_never_refit_temperature_or_calibrators(spy_fitted):
    fitted, _, X, _, _, fitted_groups, _, _ = spy_fitted
    temperature = dict(fitted.temperature_fit_)
    number_fits = len(fitted_groups)
    new_person = X[:5].copy()
    new_person[:, 0, 0] = 99
    new_person[:, 1, 0] = [-1000, -2, 0, 2, 1000]
    variants = fitted.predict_proba_variants(new_person)
    assert len(fitted_groups) == number_fits
    assert fitted.temperature_fit_ == temperature
    assert 99 not in set(fitted.oof_["groups"])
    for p in variants.values():
        assert np.isfinite(p).all()


def test_temperature_does_not_add_protocol_prior_twice():
    prior = class_priors("ERP")
    p = models._softmax_scores(np.log(prior)[None, :], temperature=1)
    np.testing.assert_allclose(p[0], prior, atol=1e-14)


def test_temperature_uses_class_stratified_objective_and_declared_bounds():
    scores = np.array([[2., -2.], [0., .6], [0., .3], [-2., 2.]])
    y = np.array([0, 0, 1, 1])
    prior = class_priors("ERP")
    fitted = models._fit_temperature(scores, y, prior)
    assert -9 <= fitted["log_temperature"] <= 9
    assert fitted["additional_log_prior"] is False
    p = models._softmax_scores(scores, fitted["temperature"])
    assert score_predictions(y, p, "ERP")["ce_bits"] <= score_predictions(y, models._softmax_scores(scores), "ERP")["ce_bits"] + 1e-9
    # Repeating identical non-target observations must not change the estimand.
    augmented_scores = np.vstack([scores, np.tile(scores[2:], (8, 1))])
    augmented_y = np.r_[y, np.tile(y[2:], 8)]
    repeated = models._fit_temperature(augmented_scores, augmented_y, prior)
    assert repeated["temperature"] == pytest.approx(fitted["temperature"], rel=1e-5)


@pytest.mark.parametrize("paradigm", ["MI", "ERP", "SSVEP"])
def test_prior_predictor_has_zero_ece_and_known_brier(paradigm):
    prior = class_priors(paradigm)
    y = np.concatenate([np.full(k + 2, k) for k in range(len(prior))])
    p = np.tile(prior, (len(y), 1))
    d = calibration_diagnostics(y, p, paradigm)
    assert d["ece_toplabel_10bins"] == pytest.approx(0, abs=1e-14)
    assert d["brier_protocol"] == pytest.approx(1 - np.sum(prior ** 2))
    assert sum(row["weight"] for row in d["reliability_toplabel_bins"]) == pytest.approx(1)
    for bins in d["classwise_reliability_bins"].values():
        assert len(bins) == 10
        assert sum(row["weight"] for row in bins) == pytest.approx(1)


def test_erp_fixed_balanced_prior_rule_improves_target_sensitivity_without_tuning():
    y = np.r_[0, np.ones(5, dtype=int)]
    p = np.array([[.3, .7]] + [[.1, .9]] * 5)
    d = calibration_diagnostics(y, p, "ERP")
    assert d["binary_positive_class"] == 0
    assert d["sensitivity_argmax"] == 0
    assert d["specificity_argmax"] == 1
    assert d["balanced_accuracy_argmax"] == .5
    assert d["sensitivity_balanced_prior"] == 1
    assert d["specificity_balanced_prior"] == 1
    assert d["balanced_accuracy_balanced_prior"] == 1
    assert d["positive_prediction_rate_balanced_prior"] == pytest.approx(1/6)


def test_false_confident_tail_and_quantiles_are_reported():
    y = np.array([0, 1])
    p = np.array([[1e-8, 1 - 1e-8], [1 - 1e-8, 1e-8]])
    d = calibration_diagnostics(y, p, "MI")
    assert d["confident_wrong_fraction_0_90"] == pytest.approx(1)
    assert d["confident_wrong_fraction_0_99"] == pytest.approx(1)
    assert d["true_probability_p01"] == pytest.approx(1e-8)
    assert d["largest_loss_bits"] == pytest.approx(-np.log2(1e-8))
    assert d["loss_bits_p99"] == pytest.approx(d["largest_loss_bits"])
    assert d["mean_confidence_errors"] > .99
