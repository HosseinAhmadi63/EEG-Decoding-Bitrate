"""Fixed descriptive scalp features of the confirmation receiver epochs.

Values summarize task-associated signals in the supplied 62-channel montage
order, using the same windows and spectral definitions for every recording
and representation.
"""

from functools import lru_cache

import numpy as np
from scipy.signal import periodogram

ANALYSIS_FS = 250
SSVEP_FREQUENCIES = (12.0, 8.57, 6.67, 5.45)
_SIDEBAND_OFFSETS = (-1.0, -0.5, 0.5, 1.0)
_POWER_FLOOR_UV2 = 1e-12

FEATURE_SPECS = {
    "ERP": {
        "label": "Target minus nontarget mean voltage",
        "unit": "µV",
        "epoch_window_s": [-0.2, 0.8],
        "feature_window_s": [0.3, 0.5],
        "class_order": ["target", "nontarget"],
        "method": (
            "Average the baseline-corrected voltage in the half-open 300–500 ms window "
            "within each trial, then subtract the nontarget class mean from the target class mean."
        ),
    },
    "SSVEP": {
        "label": "Class-aligned stimulus SNR",
        "unit": "dB",
        "epoch_window_s": [0.0, 4.0],
        "feature_window_s": [0.0, 4.0],
        "class_order": ["12.0 Hz", "8.57 Hz", "6.67 Hz", "5.45 Hz"],
        "frequencies_hz": list(SSVEP_FREQUENCIES),
        "sideband_offsets_hz": list(_SIDEBAND_OFFSETS),
        "power_floor_uv2": _POWER_FLOOR_UV2,
        "method": (
            "In each trial, jointly fit an intercept and sine/cosine pairs at the class's "
            "exact stimulus frequency and the four frequencies offset by ±0.5 or ±1.0 Hz. "
            "Convert each sine/cosine pair to power as half the squared amplitude. Within a "
            "class, average target power over trials and sideband power over trials and "
            "sidebands. Floor each mean at 1e-12 µV², take 10 log10 of the target-to-sideband "
            "ratio, then average the four class SNRs equally."
        ),
    },
    "MI": {
        "label": "Left-hand minus right-hand imagery log power",
        "unit": "dB",
        "epoch_window_s": [0.0, 4.0],
        "feature_window_s": [1.0, 3.5],
        "band_hz": [8.0, 30.0],
        "class_order": ["right hand", "left hand"],
        "power_floor_uv2": _POWER_FLOOR_UV2,
        "method": (
            "For each trial, compute the one-sided, demeaned Hann periodogram from the "
            "half-open 1.0–3.5 s interval. Sum its density over 8–30 Hz inclusive and "
            "multiply by the frequency-bin width. Floor power at 1e-12 µV², transform "
            "with 10 log10, and subtract the right-hand mean from the left-hand mean."
        ),
    },
}


def _erp_feature(x, y, window):
    # Reduce each trial first so class indexing never copies full ERP epochs.
    trial_voltage = x[:, :, window].mean(axis=-1, dtype=np.float64)
    return trial_voltage[y == 0].mean(axis=0) - trial_voltage[y == 1].mean(axis=0)


@lru_cache(maxsize=len(SSVEP_FREQUENCIES))
def _ssvep_design_inverse(frequency, n_samples):
    frequencies = (frequency, *(frequency + offset for offset in _SIDEBAND_OFFSETS))
    times = np.arange(n_samples, dtype=np.float64) / ANALYSIS_FS
    phase = 2 * np.pi * times[:, None] * frequencies
    design = np.empty((n_samples, 1 + 2 * len(frequencies)), dtype=np.float64)
    design[:, 0] = 1.0
    design[:, 1::2] = np.cos(phase)
    design[:, 2::2] = np.sin(phase)
    return np.linalg.pinv(design)


def _power_db(power):
    return 10.0 * np.log10(np.maximum(power, _POWER_FLOOR_UV2))


def _ssvep_feature(x, y, window):
    x = x[:, :, window]
    class_snr = []
    for label, frequency in enumerate(SSVEP_FREQUENCIES):
        design_inverse = _ssvep_design_inverse(frequency, x.shape[-1])
        indices = np.flatnonzero(y == label)
        # Keep one class' accumulation small, including when a run has many trials.
        powers = np.zeros((x.shape[1], 1 + len(_SIDEBAND_OFFSETS)), dtype=np.float64)
        for start in range(0, len(indices), 16):
            chunk = x[indices[start:start + 16]]
            coefficients = chunk @ design_inverse[1:].T
            fitted_power = 0.5 * (coefficients[..., 0::2] ** 2 + coefficients[..., 1::2] ** 2)
            powers += fitted_power.sum(axis=0)
        class_power = powers / len(indices)
        class_snr.append(_power_db(class_power[:, 0]) - _power_db(class_power[:, 1:].mean(axis=-1)))
    return np.mean(class_snr, axis=0)


def _mi_feature(x, y, window):
    log_power = np.empty(x.shape[:2], dtype=np.float64)
    for start in range(0, len(x), 16):
        stop = min(start + 16, len(x))
        frequencies, density = periodogram(
            x[start:stop, :, window].astype(np.float64, copy=False),
            fs=ANALYSIS_FS,
            window="hann",
            detrend="constant",
            scaling="density",
            axis=-1,
        )
        band = (frequencies >= 8.0) & (frequencies <= 30.0)
        band_power = density[..., band].sum(axis=-1) * (frequencies[1] - frequencies[0])
        log_power[start:stop] = _power_db(band_power)
    return log_power[y == 1].mean(axis=0) - log_power[y == 0].mean(axis=0)


def compute_features(epochs: dict, paradigm: str) -> np.ndarray:
    """Return one finite float64 feature per electrode for a participant/session.

    Accepts the dict returned by the frozen confirmation extract_epochs function.
    All expected classes must be present. Fixed epoch metadata are checked before
    indexing time windows to guard against silent time-base or label mistakes.
    """
    task = paradigm.strip().upper()
    task = "ERP" if task == "P300" else task
    if task not in FEATURE_SPECS:
        raise ValueError(f"Unknown paradigm {paradigm!r}. Use ERP, SSVEP, or MI.")
    spec = FEATURE_SPECS[task]
    tmin, tmax = spec["epoch_window_s"]
    metadata = epochs.get("metadata", {})
    if (
        metadata.get("analysis_fs") != ANALYSIS_FS
        or metadata.get("tmin") != tmin
        or metadata.get("tmax") != tmax
        or metadata.get("half_open") is not True
    ):
        raise ValueError(f"{task} requires frozen 250 Hz half-open epochs [{tmin}, {tmax}) s.")
    x = np.asarray(epochs["X"])
    y = np.asarray(epochs["y"])
    n_samples = round((tmax - tmin) * ANALYSIS_FS)
    if x.ndim != 3 or x.shape[1:] != (62, n_samples) or x.dtype.kind not in "fiu":
        raise ValueError(f"{task} epochs must be real-valued with shape (trials, 62, {n_samples}).")
    if (
        y.shape != (x.shape[0],)
        or y.dtype.kind not in "iu"
        or not np.array_equal(np.unique(y), np.arange(len(spec["class_order"])))
    ):
        raise ValueError(f"{task} epochs must contain every class in the frozen zero-based label order.")
    start, stop = (round((t - tmin) * ANALYSIS_FS) for t in spec["feature_window_s"])
    function = {"ERP": _erp_feature, "SSVEP": _ssvep_feature, "MI": _mi_feature}[task]
    values = function(x, y, slice(start, stop))
    if values.shape != (62,) or not np.isfinite(values).all():
        raise ValueError(f"{task} scalp features contain nonfinite values.")
    return values
