"""Protocol-prior-standardized metrics, in bits, for the OpenBMI pilot.

These are held-out predictive scores, not estimates of all information in EEG.
The target ERP class is column 0 throughout this package.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score


def class_priors(paradigm: str) -> np.ndarray:
    paradigm = paradigm.upper()
    if paradigm == "MI":
        return np.array([0.5, 0.5], dtype=float)
    if paradigm == "SSVEP":
        return np.full(4, 0.25, dtype=float)
    if paradigm == "ERP":
        return np.array([1.0 / 6.0, 5.0 / 6.0], dtype=float)
    raise ValueError(f"Unknown paradigm {paradigm!r}; expected MI, SSVEP, or ERP")


def score_predictions(y, proba, paradigm: str, bootstrap=None) -> dict:
    """Score a single subject/session under its declared protocol class prior.

    Class-stratified averaging prevents small amounts of boundary epoch loss
    from changing the scoring prior. All classes must be present. `bootstrap`
    is accepted for API compatibility; uncertainty belongs at subject level in
    the report, not at the dependent trial/flash level.
    """
    del bootstrap
    y = np.asarray(y, dtype=int)
    p = np.asarray(proba, dtype=float)
    prior = class_priors(paradigm)
    if y.ndim != 1 or p.shape != (len(y), len(prior)):
        raise ValueError(f"Expected y[N], proba[N,{len(prior)}]; got {y.shape}, {p.shape}")
    if len(y) == 0 or not np.isfinite(p).all():
        raise ValueError("Predictions must be nonempty and finite")
    if np.any(p < 0) or np.any(p.sum(axis=1) <= 0):
        raise ValueError("Probabilities must be nonnegative with positive row sums")
    if not np.array_equal(np.unique(y), np.arange(len(prior))):
        raise ValueError("Every protocol class must be represented when computing information")
    p = np.clip(p, 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    per_trial_loss = -np.log2(p[np.arange(len(y)), y])
    class_losses = np.array([per_trial_loss[y == k].mean() for k in range(len(prior))])
    ce = float(prior @ class_losses)
    entropy = float(-np.sum(prior * np.log2(prior)))
    pred = np.argmax(p, axis=1)
    result = {
        "n_epochs": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "ce_bits": ce,
        "j_bits": float(entropy - ce),
        "h_bits": entropy,
        "j_normalized": float((entropy - ce) / entropy),
        "auc": None,
        "protocol_prior": prior.tolist(),
        "observed_prior": [float(np.mean(y == k)) for k in range(len(prior))],
        "class_ce_bits": class_losses.tolist(),
    }
    if paradigm.upper() == "ERP":
        result["auc"] = float(roc_auc_score((y == 0).astype(int), p[:, 0]))
    elif len(prior) == 2:
        result["auc"] = float(roc_auc_score(y, p[:, 1]))
    return result


def _weighted_quantiles(values, weights, quantiles):
    order = np.argsort(values, kind="stable")
    values = np.asarray(values)[order]
    cumulative = np.cumsum(np.asarray(weights, dtype=float)[order])
    cumulative /= cumulative[-1]
    indices = np.searchsorted(cumulative, np.asarray(quantiles), side="left")
    return values[np.minimum(indices, len(values) - 1)]


def _reliability_bins(values, outcomes, weights, n_bins=10, toplabel=False):
    bins = []
    index = np.minimum((np.asarray(values) * n_bins).astype(int), n_bins - 1)
    index = np.maximum(index, 0)
    for b in range(n_bins):
        keep = index == b
        mass = float(weights[keep].sum())
        mean_probability = float(np.sum(weights[keep] * values[keep]) / mass) if mass > 0 else None
        frequency = float(np.sum(weights[keep] * outcomes[keep]) / mass) if mass > 0 else None
        row = {"bin_lower": b / n_bins, "bin_upper": (b + 1) / n_bins,
               "n": int(keep.sum()), "weight": mass,
               "gap": float(frequency - mean_probability) if mass > 0 else None}
        if toplabel:
            row.update({"mean_confidence": mean_probability, "accuracy": frequency})
        else:
            row.update({"mean_probability": mean_probability, "empirical_frequency": frequency})
        bins.append(row)
    return bins


def calibration_diagnostics(y, proba, paradigm: str) -> dict:
    """Fixed, protocol-weighted calibration and decision-rule diagnostics.

    ECE is descriptive and uses ten fixed equal-width probability bins. Binary
    positive means target column 0 for ERP and class 1 for MI. The balanced-prior
    decision rule is argmax(p_k/pi_k), with no threshold fitted on test labels.
    The Brier score is the unscaled sum over all class columns (range 0 to 2).
    """
    y = np.asarray(y, dtype=int)
    p = np.asarray(proba, dtype=float)
    prior = class_priors(paradigm)
    if y.ndim != 1 or p.shape != (len(y), len(prior)) or not len(y):
        raise ValueError("Calibration diagnostics require y[N] and class-ordered proba[N,K]")
    if not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1) or np.any(p.sum(axis=1) <= 0):
        raise ValueError("Calibration probabilities must be finite, nonnegative and at most one")
    if not np.array_equal(np.unique(y), np.arange(len(prior))):
        raise ValueError("Every protocol class must be represented for calibration diagnostics")
    p = np.clip(p, 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    counts = np.bincount(y, minlength=len(prior))
    weights = prior[y] / counts[y]
    weights /= weights.sum()
    onehot = np.eye(len(prior))[y]
    ordinary = np.argmax(p, axis=1)
    balanced = np.argmax(p / prior[None, :], axis=1)
    confidence = p.max(axis=1)
    correct = ordinary == y
    true_probability = p[np.arange(len(y)), y]
    losses = -np.log2(true_probability)
    top_bins = _reliability_bins(confidence, correct.astype(float), weights, toplabel=True)
    class_bins = {str(k): _reliability_bins(p[:, k], (y == k).astype(float), weights)
                  for k in range(len(prior))}
    true_q = _weighted_quantiles(true_probability, weights, [.01, .05, .5])
    loss_q = _weighted_quantiles(losses, weights, [.95, .99])
    error_mass = float(weights[~correct].sum())
    result = {
        "brier_protocol": float(np.sum(weights * np.sum((p - onehot) ** 2, axis=1))),
        "ece_toplabel_10bins": float(sum(row["weight"] * abs(row["gap"]) for row in top_bins if row["gap"] is not None)),
        "mean_confidence": float(weights @ confidence),
        "mean_true_probability": float(weights @ true_probability),
        "true_probability_p01": float(true_q[0]),
        "true_probability_p05": float(true_q[1]),
        "true_probability_p50": float(true_q[2]),
        "loss_bits_p95": float(loss_q[0]),
        "loss_bits_p99": float(loss_q[1]),
        "largest_loss_bits": float(losses.max()),
        "confident_wrong_fraction_0_90": float(weights[(~correct) & (confidence >= .90)].sum()),
        "confident_wrong_fraction_0_99": float(weights[(~correct) & (confidence >= .99)].sum()),
        "mean_confidence_errors": float(weights[~correct] @ confidence[~correct] / error_mass) if error_mass > 0 else None,
        "binary_positive_class": None,
        "sensitivity_argmax": None,
        "specificity_argmax": None,
        "balanced_accuracy_argmax": float(np.mean([np.mean(ordinary[y == k] == k) for k in range(len(prior))])),
        "positive_prediction_rate_argmax": None,
        "sensitivity_balanced_prior": None,
        "specificity_balanced_prior": None,
        "balanced_accuracy_balanced_prior": float(np.mean([np.mean(balanced[y == k] == k) for k in range(len(prior))])),
        "positive_prediction_rate_balanced_prior": None,
        "reliability_toplabel_bins": top_bins,
        "classwise_reliability_bins": class_bins,
        "protocol_prior": prior.tolist(),
        "diagnostic_weighting": "protocol_prior_class_stratified",
        "brier_definition": "E_pi sum_k (p_k - onehot_k)^2; unscaled range 0..2",
        "reliability_bin_definition": "10 fixed equal-width bins; [lower,upper), final bin includes 1",
        "balanced_prior_rule": "argmax_k p_k/pi_k; fixed rule, no test-label threshold fitting",
    }
    if len(prior) == 2:
        positive = 0 if paradigm.upper() == "ERP" else 1
        negative = 1 - positive
        result["binary_positive_class"] = positive
        for name, prediction in (("argmax", ordinary), ("balanced_prior", balanced)):
            result[f"sensitivity_{name}"] = float(np.mean(prediction[y == positive] == positive))
            result[f"specificity_{name}"] = float(np.mean(prediction[y == negative] == negative))
            result[f"positive_prediction_rate_{name}"] = float(weights @ (prediction == positive))
    return result
