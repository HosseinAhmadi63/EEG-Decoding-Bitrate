import numpy as np
import pytest

from topography_features import FEATURE_SPECS, SSVEP_FREQUENCIES, compute_features


def _epochs(task, x, y):
    start, stop = FEATURE_SPECS[task]["epoch_window_s"]
    return {
        "X": x,
        "y": np.asarray(y),
        "metadata": {
            "analysis_fs": 250.0,
            "tmin": start,
            "tmax": stop,
            "half_open": True,
        },
    }


def test_erp_target_minus_nontarget_and_half_open_window():
    x = np.zeros((3, 62, 250), dtype=np.float32)
    x[:, :, 124] = 100.0
    x[:, :, 175] = -100.0
    x[0, :, 125:175] = 4.0
    x[1, :, 125:175] = 2.0
    x[2, :, 125:175] = 1.0
    result = compute_features(_epochs("ERP", x, [0, 0, 1]), "P300")
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, np.full(62, 2.0))


def test_ssvep_exact_frequency_sidebands_and_equal_class_weight():
    t = np.arange(1000) / 250.0
    trials, labels, expected_class_snr = [], [], []
    for label, frequency in enumerate(SSVEP_FREQUENCIES):
        target_amplitude = 2.0 + label
        sidebands = sum(np.sin(2 * np.pi * (frequency + offset) * t)
                        for offset in (-1.0, -0.5, 0.5, 1.0))
        trace = 11.0 + target_amplitude * np.cos(2 * np.pi * frequency * t) + sidebands
        for _ in range(label + 1):
            trials.append(trace)
            labels.append(label)
        expected_class_snr.append(20.0 * np.log10(target_amplitude))
    x = np.broadcast_to(np.asarray(trials)[:, None, :], (len(trials), 62, 1000))
    result = compute_features(_epochs("SSVEP", x, labels), "SSVEP")
    np.testing.assert_allclose(result, np.mean(expected_class_snr), atol=1e-12)


def test_mi_left_minus_right_log_power_only_inside_fixed_window():
    trace = np.sin(2 * np.pi * 12.0 * np.arange(625) / 250.0)
    x = np.zeros((3, 62, 1000), dtype=np.float32)
    x[0, :, 250:875] = trace
    x[1, :, 250:875] = 2 * trace
    x[2, :, 250:875] = 4 * trace
    x[:, :, 875:] = 100.0
    result = compute_features(_epochs("MI", x, [0, 1, 1]), "MI")
    np.testing.assert_allclose(result, 20.0 * np.log10(np.sqrt(8)), atol=1e-6)


@pytest.mark.parametrize("task,n_samples,n_classes", [("ERP", 250, 2), ("MI", 1000, 2), ("SSVEP", 1000, 4)])
def test_zero_signals_yield_finite_zero_contrast(task, n_samples, n_classes):
    x = np.zeros((n_classes, 62, n_samples), dtype=np.float32)
    result = compute_features(_epochs(task, x, list(range(n_classes))), task)
    np.testing.assert_array_equal(result, np.zeros(62))


def test_invalid_epoch_window_label_and_nonfinite_values_are_rejected():
    x = np.zeros((2, 62, 250), dtype=np.float32)
    erp = _epochs("ERP", x, [0, 1])
    erp["metadata"]["tmin"] = 0.0
    with pytest.raises(ValueError, match="half-open"):
        compute_features(erp, "ERP")
    with pytest.raises(ValueError, match="every class"):
        compute_features(_epochs("ERP", x, [0, 0]), "ERP")
    x[0, 0, 125] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        compute_features(_epochs("ERP", x, [0, 1]), "ERP")
