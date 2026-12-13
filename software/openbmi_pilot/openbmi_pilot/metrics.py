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
