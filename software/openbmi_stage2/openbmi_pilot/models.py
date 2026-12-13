"""Fixed classical EEG baselines with strictly training-subject calibration.

All filtering here is receiver-side, offline and zero-phase. It is applied to
the reconstructed continuous stream before half-open epoch extraction. These
baselines are FBCSP + shrinkage LDA, xDAWN-style ERP filtering + shrinkage LDA,
and template-only filter-bank CCA. No held-out subject templates are learned.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy import linalg, signal, optimize, special
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .metrics import class_priors, score_predictions


def _bandpass(x, low: float, high: float, sfreq: float, order: int = 4):
    high = min(float(high), float(sfreq) * 0.45)
    if not 0 < low < high < sfreq / 2:
        raise ValueError(f"Invalid band {low}-{high} Hz for sampling {sfreq} Hz")
    sos = signal.butter(order, [low, high], btype="bandpass", fs=sfreq, output="sos")
    return signal.sosfiltfilt(sos, np.asarray(x), axis=-1)


def extract_epochs(run, paradigm: str | None = None, analysis_fs: float = 250.0,
                   channel_batch_size: int = 8) -> dict:
    """Filter a reconstructed run, then extract fixed, half-open task epochs.

    Returns X[N,C,T], y[N], groups[N], session[N], event_samples[N], and
    metadata. Signal values remain microvolts. No baseline or scale statistic
    is fitted across people. ERP prestimulus correction is local to each epoch.
    """
    paradigm = (paradigm or run.paradigm).upper()
    bands = {"MI": (4.0, 40.0), "SSVEP": (4.0, 90.0), "ERP": (0.5, 20.0)}
    windows = {"MI": (0.0, 4.0), "SSVEP": (0.0, 4.0), "ERP": (-0.2, 0.8)}
    if paradigm not in bands:
        raise ValueError(f"Unknown paradigm: {paradigm}")
    x = np.asarray(run.data_uv)
    if x.ndim != 2:
        raise ValueError("Run data must be a finite channels-by-samples array")
    # Notebook-style per-epoch filtering can leak boundary conventions into
    # codec comparisons. Filtering continuous runs keeps the same convention.
    ratio = Fraction(float(analysis_fs) / float(run.sfreq)).limit_denominator(10000)
    n_analysis = (x.shape[-1] * ratio.numerator + ratio.denominator - 1) // ratio.denominator
    filtered = np.empty((x.shape[0], n_analysis), dtype=np.float32)
    if channel_batch_size < 1:
        raise ValueError("channel_batch_size must be positive")
    for channel_start in range(0, x.shape[0], channel_batch_size):
        channel_stop = min(channel_start + channel_batch_size, x.shape[0])
        chunk = x[channel_start:channel_stop]
        if not np.isfinite(chunk).all():
            raise ValueError("Run data must be a finite channels-by-samples array")
        if run.sfreq > 125:
            b, a = signal.iirnotch(60.0, Q=30.0, fs=run.sfreq)
            chunk = signal.filtfilt(b, a, chunk, axis=-1)
        chunk = _bandpass(chunk, *bands[paradigm], sfreq=run.sfreq)
        if ratio != 1:
            chunk = signal.resample_poly(chunk, ratio.numerator, ratio.denominator, axis=-1)
        filtered[channel_start:channel_stop] = chunk
        del chunk
    tmin, tmax = windows[paradigm]
    offset = int(round(tmin * analysis_fs))
    nt = int(round((tmax - tmin) * analysis_fs))
    events = np.asarray(run.events, dtype=np.int64)
    begins = np.rint(events[:, 0] * float(analysis_fs) / float(run.sfreq)).astype(int) + offset
    valid = (begins >= 0) & (begins + nt <= filtered.shape[-1])
    keep = np.flatnonzero(valid)
    if not len(keep):
        raise ValueError(f"No complete {paradigm} epochs in subject {run.subject}, session {run.session}")
    X = np.empty((len(keep), filtered.shape[0], nt), dtype=np.float32)
    for j, i in enumerate(keep):
        X[j] = filtered[:, begins[i]:begins[i] + nt]
    if paradigm == "ERP":
        X -= X[:, :, :int(round(0.2 * analysis_fs))].mean(axis=-1, keepdims=True)
    return {
        "X": X,
        "y": events[keep, 1].astype(int),
        "groups": np.full(len(keep), run.subject, dtype=int),
        "session": np.full(len(keep), run.session, dtype=int),
        "event_samples": events[keep, 0].copy(),
        "metadata": {
            "analysis_fs": float(analysis_fs),
            "tmin": tmin,
            "tmax": tmax,
            "half_open": True,
            "n_source_events": int(len(events)),
            "n_epochs": int(len(keep)),
            "n_dropped_boundary": int(np.sum(~valid)),
            "kept_event_indices": keep.tolist(),
            "filter_band_hz": list(bands[paradigm]),
            "notch_hz": 60.0 if run.sfreq > 125 else None,
            "filter_mode": "offline_zero_phase_continuous_before_epoching",
            "channel_batch_size": int(channel_batch_size),
            "erp_baseline_seconds": [-0.2, 0.0] if paradigm == "ERP" else None,
        },
    }


def _shrink_cov(cov: np.ndarray, amount: float = 0.1) -> np.ndarray:
    cov = (cov + cov.T) * 0.5
    scale = max(float(np.trace(cov) / len(cov)), np.finfo(float).tiny)
    return (1 - amount) * cov + amount * scale * np.eye(len(cov))


def _mean_normalized_cov(X: np.ndarray) -> np.ndarray:
    # Accumulate trial-normalized covariances without a giant N*C*C temporary.
    out = np.zeros((X.shape[1], X.shape[1]), dtype=float)
    for trial in X:
        a = np.asarray(trial, dtype=float)
        a = a - a.mean(axis=1, keepdims=True)
        cov = a @ a.T
        out += cov / max(float(np.trace(cov)), np.finfo(float).tiny)
    return out / len(X)


def _scores_from_lda(lda, features):
    scores = np.asarray(lda.decision_function(features), dtype=float)
    if scores.ndim == 1:
        scores = np.column_stack((-0.5 * scores, 0.5 * scores))
    return scores


def _sample_indices(X, sample_indices=None):
    """Keep indexing small: never materialize a complete inner-fold epoch copy."""
    if sample_indices is None:
        return np.arange(len(X), dtype=int)
    indices = np.asarray(sample_indices, dtype=int)
    if indices.ndim != 1 or not len(indices):
        raise ValueError("sample_indices must be a nonempty one-dimensional index array")
    if indices.min() < 0 or indices.max() >= len(X):
        raise ValueError("sample_indices outside epoch array")
    return indices


def _batches(X, indices, batch_size):
    for start in range(0, len(indices), batch_size):
        selected = indices[start:start + batch_size]
        yield start, selected, X[selected]


class FBCSPDecoder(ClassifierMixin, BaseEstimator):
    """Nine 4-Hz bands, training-only CSP, log variance, shrinkage LDA."""
    def __init__(self, sfreq=250.0, n_components=4, covariance_shrinkage=0.1, batch_size=32):
        self.sfreq = sfreq
        self.n_components = n_components
        self.covariance_shrinkage = covariance_shrinkage
        self.batch_size = batch_size

    def fit(self, X, y, sample_indices=None):
        X = np.asarray(X)
        y = np.asarray(y)
        selected = _sample_indices(X, sample_indices)
        selected_y = y[selected]
        self.classes_ = np.unique(selected_y)
        if not np.array_equal(self.classes_, [0, 1]):
            raise ValueError("MI fitting requires both labels 0 and 1")
        self.filters_ = []
        for low in range(4, 40, 4):
            covariances = [np.zeros((X.shape[1], X.shape[1]), dtype=float) for _ in range(2)]
            counts = np.zeros(2, dtype=int)
            for _, chunk_indices, chunk in _batches(X, selected, self.batch_size):
                band = _bandpass(chunk, low, low + 4, self.sfreq)
                for label in (0, 1):
                    mask = y[chunk_indices] == label
                    count = int(mask.sum())
                    if count:
                        covariances[label] += _mean_normalized_cov(band[mask]) * count
                        counts[label] += count
            c0 = _shrink_cov(covariances[0] / counts[0], self.covariance_shrinkage)
            c1 = _shrink_cov(covariances[1] / counts[1], self.covariance_shrinkage)
            _, vectors = linalg.eigh(c0, c0 + c1, check_finite=False)
            n = min(int(self.n_components), X.shape[1])
            n_low = n // 2
            n_high = n - n_low
            indices = list(range(n_low)) + list(range(X.shape[1] - n_high, X.shape[1]))
            filters = vectors[:, indices].T
            self.filters_.append(filters)
        features = self._features(X, selected)
        self.lda_ = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        self.lda_.fit(features, selected_y)
        return self

    @staticmethod
    def _variance_features(X, filters):
        projected = np.einsum("kc,nct->nkt", filters, X, optimize=True)
        var = np.var(projected, axis=-1)
        var = np.maximum(var, np.finfo(float).tiny)
        return np.log(var / var.sum(axis=1, keepdims=True))

    def _features(self, X, sample_indices=None):
        selected = _sample_indices(X, sample_indices)
        width = sum(len(filters) for filters in self.filters_)
        features = np.empty((len(selected), width), dtype=float)
        for start, chunk_indices, chunk in _batches(X, selected, self.batch_size):
            parts = []
            for low, filters in zip(range(4, 40, 4), self.filters_):
                band = _bandpass(chunk, low, low + 4, self.sfreq)
                parts.append(self._variance_features(band, filters))
            features[start:start + len(chunk_indices)] = np.concatenate(parts, axis=1)
        return features

    def decision_function(self, X, sample_indices=None):
        return _scores_from_lda(self.lda_, self._features(X, sample_indices))

    def predict(self, X):
        return np.argmax(self.decision_function(X), axis=1)


class XdawnDecoder(ClassifierMixin, BaseEstimator):
    """Target-ERP generalized eigenfilters and 50-ms mean features.

    The signal covariance is that of the training target average ERP. The
    denominator is the pooled training-epoch second moment with shrinkage.
    This explicit xDAWN-style implementation uses no MNE private APIs.
    """
    def __init__(self, sfreq=250.0, n_components=4, bin_seconds=0.05, covariance_shrinkage=0.1,
                 batch_size=128):
        self.sfreq = sfreq
        self.n_components = n_components
        self.bin_seconds = bin_seconds
        self.covariance_shrinkage = covariance_shrinkage
        self.batch_size = batch_size

    def fit(self, X, y, sample_indices=None):
        X = np.asarray(X)
        y = np.asarray(y)
        selected = _sample_indices(X, sample_indices)
        self.classes_ = np.unique(y[selected])
        if not np.array_equal(self.classes_, [0, 1]):
            raise ValueError("ERP fitting requires target=0 and nontarget=1")
        evoked = np.zeros(X.shape[1:], dtype=float)
        n_target = 0
        noise_cov = np.zeros((X.shape[1], X.shape[1]), dtype=float)
        for _, chunk_indices, chunk in _batches(X, selected, self.batch_size):
            targets = y[chunk_indices] == 0
            evoked += np.sum(chunk[targets], axis=0, dtype=float)
            n_target += int(targets.sum())
            for trial in chunk:
                a = np.asarray(trial, dtype=float)
                noise_cov += a @ a.T / a.shape[-1]
        evoked /= n_target
        signal_cov = evoked @ evoked.T / X.shape[-1]
        noise_cov /= len(selected)
        noise_cov = _shrink_cov(noise_cov, self.covariance_shrinkage)
        _, vectors = linalg.eigh(signal_cov, noise_cov, check_finite=False)
        n = min(int(self.n_components), X.shape[1])
        self.filters_ = vectors[:, -n:].T
        self.lda_ = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        self.lda_.fit(self._features(X, selected), y[selected])
        return self

    def _features(self, X, sample_indices=None):
        selected = _sample_indices(X, sample_indices)
        # array_split covers the last sample instead of silently truncating it.
        n_bins = max(1, int(round(X.shape[-1] / (self.bin_seconds * self.sfreq))))
        features = np.empty((len(selected), len(self.filters_) * n_bins), dtype=float)
        for start, chunk_indices, chunk in _batches(X, selected, self.batch_size):
            a = np.einsum("kc,nct->nkt", self.filters_, chunk, optimize=True)
            features[start:start + len(chunk_indices)] = np.concatenate(
                [part.mean(axis=-1) for part in np.array_split(a, n_bins, axis=-1)], axis=1
            )
        return features

    def decision_function(self, X, sample_indices=None):
        return _scores_from_lda(self.lda_, self._features(X, sample_indices))

    def predict(self, X):
        return np.argmax(self.decision_function(X), axis=1)


class FBCCADecoder(ClassifierMixin, BaseEstimator):
    """Template-only FBCCA; score calibration is learned on training people."""
    def __init__(self, sfreq=250.0, frequencies=(12.0, 8.57, 6.67, 5.45), n_harmonics=3,
                 batch_size=32):
        self.sfreq = sfreq
        self.frequencies = frequencies
        self.n_harmonics = n_harmonics
        self.batch_size = batch_size

    def fit(self, X, y, sample_indices=None):
        selected = _sample_indices(X, sample_indices)
        self.classes_ = np.unique(np.asarray(y)[selected])
        if not np.array_equal(self.classes_, np.arange(len(self.frequencies))):
            raise ValueError("SSVEP fitting requires all four classes in fixed frequency order")
        self.n_times_ = X.shape[-1]
        t = np.arange(self.n_times_) / self.sfreq
        self.reference_bases_ = []
        for freq in self.frequencies:
            refs = np.column_stack([
                trig(2 * np.pi * harmonic * freq * t)
                for harmonic in range(1, self.n_harmonics + 1)
                for trig in (np.sin, np.cos)
            ])
            refs -= refs.mean(axis=0)
            q, _ = linalg.qr(refs, mode="economic", check_finite=False)
            self.reference_bases_.append(q)
        return self

    def decision_function(self, X, sample_indices=None):
        X = np.asarray(X)
        if X.shape[-1] != self.n_times_:
            raise ValueError("SSVEP observation duration changed between fit and prediction")
        selected = _sample_indices(X, sample_indices)
        scores = np.zeros((len(selected), len(self.frequencies)), dtype=float)
        for start, _, chunk in _batches(X, selected, self.batch_size):
            for bank, low in enumerate((4.0, 8.0, 12.0), start=1):
                filtered = _bandpass(chunk, low, 90.0, self.sfreq)
                weight = bank ** -1.25 + 0.25
                for i, trial in enumerate(filtered):
                    centered = trial.T - trial.mean(axis=1)
                    q, r, _ = linalg.qr(centered, mode="economic", pivoting=True, check_finite=False)
                    diag = np.abs(np.diag(r))
                    rank = int(np.sum(diag > (diag.max(initial=0) * 1e-7)))
                    if rank == 0:
                        continue
                    q = q[:, :rank]
                    for k, refs in enumerate(self.reference_bases_):
                        # Singular values of the orthonormal-basis overlap are
                        # canonical correlations, even for rank-poor montages.
                        rho = linalg.svdvals(q.T @ refs, check_finite=False)[0]
                        scores[start + i, k] += weight * min(float(rho), 1.0) ** 2
        return scores

    def predict(self, X):
        return np.argmax(self.decision_function(X), axis=1)


def build_decoder(paradigm: str, analysis_fs: float = 250.0):
    paradigm = paradigm.upper()
    if paradigm == "MI":
        return FBCSPDecoder(sfreq=analysis_fs)
    if paradigm == "ERP":
        return XdawnDecoder(sfreq=analysis_fs)
    if paradigm == "SSVEP":
        return FBCCADecoder(sfreq=analysis_fs)
    raise ValueError(f"Unknown paradigm {paradigm!r}")


CALIBRATION_VARIANTS = (
    "logistic_oof", "temperature_oof", "prior_mix10", "uncalibrated_softmax"
)


def _softmax_scores(raw_scores, temperature=1.0):
    raw_scores = np.asarray(raw_scores, dtype=float)
    if raw_scores.ndim != 2 or not np.isfinite(raw_scores).all():
        raise ValueError("Decision scores must be a finite N-by-class array")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")
    scaled = raw_scores / float(temperature)
    logp = scaled - special.logsumexp(scaled, axis=1, keepdims=True)
    p = np.exp(logp)
    return np.clip(p, 1e-12, 1.0) / np.clip(p, 1e-12, 1.0).sum(axis=1, keepdims=True)


def _fit_temperature(raw_scores, y, prior):
    """Fit one scalar on training-subject OOF scores, without adding a prior.

    In particular, LDA decision scores already include the fitted LDA priors.
    Adding log(prior) here would count that component twice. Class weights in
    the objective standardize the *evaluation distribution* only.
    """
    scores = np.asarray(raw_scores, dtype=float)
    y = np.asarray(y, dtype=int)
    prior = np.asarray(prior, dtype=float)
    if scores.shape != (len(y), len(prior)) or not np.isfinite(scores).all():
        raise ValueError("Temperature fitting requires finite class-ordered scores")
    counts = np.bincount(y, minlength=len(prior))
    if len(counts) != len(prior) or np.any(counts == 0):
        raise ValueError("Temperature fitting requires every protocol class")
    weights = prior[y] / counts[y]

    def objective(log_temperature):
        scaled = scores / np.exp(log_temperature)
        logp = scaled - special.logsumexp(scaled, axis=1, keepdims=True)
        return float(-np.sum(weights * logp[np.arange(len(y)), y]) / np.log(2))

    bounds = (-9.0, 9.0)
    fitted = optimize.minimize_scalar(objective, bounds=bounds, method="bounded",
                                     options={"xatol": 1e-7, "maxiter": 500})
    # Include T=1 and the declared limits explicitly. Flat-score ties prefer 1.
    candidates = [0.0, float(fitted.x), *bounds]
    losses = [objective(value) for value in candidates]
    lowest = min(losses)
    eligible = [(abs(value), value, loss) for value, loss in zip(candidates, losses)
                if loss <= lowest + 1e-12]
    _, best_log_t, best_loss = min(eligible)
    return {
        "temperature": float(np.exp(best_log_t)),
        "log_temperature": float(best_log_t),
        "bounds_log_temperature": list(bounds),
        "weighted_oof_ce_bits": float(best_loss),
        "optimizer_success": bool(fitted.success),
        "objective": "protocol_prior_class_stratified_cross_entropy_bits",
        "additional_log_prior": False,
        "fit_scope": "outer_training_subjects_group_OOF_decision_scores_only",
    }


class CalibratedDecoder:
    """Unchanged default logistic calibration plus three fixed diagnostic arms."""
    def __init__(self, decision_model, scaler, calibrator, metadata,
                 temperature_fit=None, protocol_prior=None):
        self.decision_model = decision_model
        self.scaler = scaler
        self.calibrator = calibrator
        self.metadata = metadata
        self.classes_ = calibrator.classes_
        self.temperature_fit_ = temperature_fit or {"temperature": 1.0}
        self.protocol_prior_ = np.asarray(protocol_prior if protocol_prior is not None
                                          else metadata["protocol_prior"], dtype=float)

    def decision_function(self, X):
        return self.decision_model.decision_function(X)

    def predict_proba(self, X):
        # Preserve the original default behavior and numerical operations.
        scores = self.scaler.transform(self.decision_function(X))
        p = self.calibrator.predict_proba(scores)
        return np.clip(p, 1e-12, 1.0) / np.clip(p, 1e-12, 1.0).sum(axis=1, keepdims=True)

    def score_proba_variants(self, raw_scores):
        """Apply all fixed arms to already computed scores, with no refitting."""
        # Preserve input dtype for the original logistic/StandardScaler path.
        # StandardScaler intentionally preserves float32 input dtype.
        raw_scores = np.asarray(raw_scores)
        if raw_scores.ndim != 2 or raw_scores.shape[1] != len(self.protocol_prior_):
            raise ValueError("Score columns do not match protocol class order")
        if not np.isfinite(raw_scores).all():
            raise ValueError("Decision scores must be finite")
        logistic = self.calibrator.predict_proba(self.scaler.transform(raw_scores))
        logistic = np.clip(logistic, 1e-12, 1.0)
        logistic = logistic / logistic.sum(axis=1, keepdims=True)
        return {
            "logistic_oof": logistic,
            "temperature_oof": _softmax_scores(raw_scores, self.temperature_fit_["temperature"]),
            "prior_mix10": 0.9 * logistic + 0.1 * self.protocol_prior_[None, :],
            "uncalibrated_softmax": _softmax_scores(raw_scores, 1.0),
        }

    def predict_proba_variants(self, X):
        return self.score_proba_variants(self.decision_function(X))

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


def fit_calibrated(paradigm: str, X, y, groups, inner_splits: int = 3, seed: int = 20261103,
                   analysis_fs: float = 250.0, progress_callback=None):
    """Fit fixed baselines using only grouped OOF predictions for calibration.

    No hyperparameters are selected. Quantizer ranges must separately be fitted
    only to the caller's outer training people. This function can therefore not
    introduce outer-test subject information into spatial filters or calibration.
    """
    X, y, groups = np.asarray(X), np.asarray(y, dtype=int), np.asarray(groups, dtype=int)
    if not (len(X) == len(y) == len(groups)):
        raise ValueError("X, y, groups lengths differ")
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2:
        raise ValueError("Grouped probability calibration requires at least two training subjects")
    n_splits = min(max(2, int(inner_splits)), len(unique_groups))
    order = np.random.default_rng(seed).permutation(unique_groups)
    folds = np.array_split(order, n_splits)
    prior = class_priors(paradigm)
    oof = np.full((len(y), len(prior)), np.nan, dtype=float)
    audit = []
    for fold_number, val_groups in enumerate(folds, start=1):
        val_mask = np.isin(groups, val_groups)
        train_mask = ~val_mask
        train_groups = np.unique(groups[train_mask])
        assert not set(train_groups).intersection(val_groups)
        if progress_callback is not None:
            progress_callback({"event": "inner_fold_start", "inner_fold": fold_number,
                               "n_inner_folds": n_splits,
                               "train_subjects": train_groups.astype(int).tolist(),
                               "validation_subjects": val_groups.astype(int).tolist()})
        decoder = build_decoder(paradigm, analysis_fs=analysis_fs)
        decoder.fit(X, y, sample_indices=np.flatnonzero(train_mask))
        oof[val_mask] = decoder.decision_function(X, sample_indices=np.flatnonzero(val_mask))
        audit.append({
            "train_subjects": train_groups.astype(int).tolist(),
            "validation_subjects": val_groups.astype(int).tolist(),
            "n_train_epochs": int(train_mask.sum()),
            "n_validation_epochs": int(val_mask.sum()),
        })
        if progress_callback is not None:
            progress_callback({"event": "inner_fold_end", "inner_fold": fold_number,
                               "n_inner_folds": n_splits})
    if not np.isfinite(oof).all():
        raise RuntimeError("Missing/nonfinite out-of-fold calibration scores")
    counts = np.bincount(y, minlength=len(prior))
    if np.any(counts == 0):
        raise ValueError("Calibration requires all protocol classes")
    weights = np.array([prior[k] * len(y) / counts[k] for k in y])
    if progress_callback is not None:
        progress_callback({"event": "calibration_fit_start", "n_epochs": int(len(y))})
    scaler = StandardScaler().fit(oof, sample_weight=weights)
    calibrator = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=seed)
    calibrator.fit(scaler.transform(oof), y, sample_weight=weights)
    temperature_fit = _fit_temperature(oof, y, prior)
    if progress_callback is not None:
        progress_callback({"event": "calibration_fit_end", "n_epochs": int(len(y)),
                           "temperature": temperature_fit["temperature"]})
        progress_callback({"event": "final_training_start", "n_epochs": int(len(y)),
                           "n_subjects": int(len(unique_groups))})
    decoder = build_decoder(paradigm, analysis_fs=analysis_fs).fit(X, y)
    if progress_callback is not None:
        progress_callback({"event": "final_training_end", "n_epochs": int(len(y)),
                           "n_subjects": int(len(unique_groups))})
    metadata = {
        "decoder": type(decoder).__name__,
        "calibration": "training_subject_OOF_multinomial_logistic_scores",
        "hyperparameter_search": False,
        "training_subjects": unique_groups.astype(int).tolist(),
        "inner_folds": audit,
        "protocol_prior": prior.tolist(),
        "analysis_fs": float(analysis_fs),
        "random_seed": int(seed),
        "target_class_column": 0 if paradigm.upper() == "ERP" else None,
        "memory_strategy": "index_based_inner_folds_and_batched_epoch_features",
        "erp_spatial_filter": "target_ERP_xDAWN_style_no_continuous_overlap_correction" if paradigm.upper() == "ERP" else None,
        "calibration_variants": list(CALIBRATION_VARIANTS),
        "variant_selection": "all fixed arms reported; no outer-test winner selected",
        "temperature_fit": temperature_fit,
        "prior_mix10": {"logistic_weight": 0.9, "protocol_prior_weight": 0.1,
                         "fit_scope": "fixed mixture coefficient; no tuning"},
        "uncalibrated_softmax_note": "diagnostic arbitrary score-to-probability mapping; FBCCA scores are not logits",
        "oof_score_moments": {
            "mean_by_column": np.mean(oof, axis=0).tolist(),
            "std_by_column": np.std(oof, axis=0).tolist(),
            "min_by_column": np.min(oof, axis=0).tolist(),
            "max_by_column": np.max(oof, axis=0).tolist(),
        },
        "oof_diagnostic_scope": "Decision scores are group OOF, but calibration metrics on those scores are IN-SAMPLE calibration fit diagnostics, not unbiased calibration validation.",
    }
    model = CalibratedDecoder(decoder, scaler, calibrator, metadata,
                              temperature_fit=temperature_fit, protocol_prior=prior)
    # Retain only small training scores/labels/identities; never retain EEG X.
    model.oof_ = {"raw_scores": oof.copy(), "y": y.copy(), "groups": groups.copy()}
    metadata["oof_calibration_fit_metrics"] = {}
    metadata["oof_predicted_class_balance"] = {}
    for variant, probabilities in model.score_proba_variants(oof).items():
        metadata["oof_calibration_fit_metrics"][variant] = score_predictions(y, probabilities, paradigm)
        prediction = np.argmax(probabilities, axis=1)
        metadata["oof_predicted_class_balance"][variant] = [float(np.mean(prediction == k)) for k in range(len(prior))]
    return model, metadata
