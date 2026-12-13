from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.base import clone

from openbmi_pilot.models import build_decoder, extract_epochs, fit_calibrated


@pytest.mark.parametrize("paradigm", ["MI", "SSVEP", "ERP"])
def test_decoders_are_sklearn_cloneable(paradigm):
    decoder = build_decoder(paradigm)
    assert type(clone(decoder)) is type(decoder)


def test_epoch_half_open_alignment_and_erp_baseline():
    rng = np.random.default_rng(3)
    run = SimpleNamespace(subject=7, session=2, paradigm="ERP", sfreq=1000.,
                          data_uv=rng.normal(size=(4, 8000)).astype(np.float32),
                          events=np.array([[0, 0], [1000, 1], [6900, 0], [7500, 1]]))
    epochs = extract_epochs(run, "ERP")
    assert epochs["X"].shape == (2, 4, 250)
    np.testing.assert_array_equal(epochs["event_samples"], [1000, 6900])
    assert epochs["metadata"]["n_dropped_boundary"] == 2
    np.testing.assert_allclose(epochs["X"][:, :, :50].mean(axis=-1), 0, atol=2e-7)
    assert np.all(epochs["groups"] == 7)
    assert np.all(epochs["session"] == 2)


def test_fbcsp_finite_with_rank_deficient_reconstructions():
    rng = np.random.default_rng(11)
    n, nt = 24, 1000
    y = np.tile([0, 1], n // 2)
    t = np.arange(nt) / 250.
    low = rng.normal(0, .15, (n, 4, nt))
    for i, label in enumerate(y):
        low[i, label, :] += 2 * np.sin(2 * np.pi * 10 * t)
    # Simulate a reconstruction to a common montage from four sensors.
    mix = rng.normal(size=(12, 4))
    X = np.einsum("kc,nct->nkt", mix, low).astype(np.float32)
    model = build_decoder("MI").fit(X, y)
    scores = model.decision_function(X)
    assert scores.shape == (n, 2)
    assert np.isfinite(scores).all()
    assert np.mean(model.predict(X) == y) > .8


def test_xdawn_target_erp_is_learned_from_training_epochs():
    rng = np.random.default_rng(19)
    y = np.array([0] * 8 + [1] * 24)
    X = rng.normal(size=(32, 4, 250))
    t = np.arange(250) / 250 - .2
    X[y == 0, 0] += 3 * np.exp(-((t - .3) / .08) ** 2)
    model = build_decoder("ERP").fit(X, y)
    scores = model.decision_function(X)
    assert scores.shape == (32, 2)
    assert np.isfinite(scores).all()
    assert np.mean(model.predict(X) == y) > .8


def test_fbcca_uses_fixed_template_frequency_order():
    rng = np.random.default_rng(22)
    t = np.arange(1000) / 250
    y = np.tile(np.arange(4), 2)
    X = rng.normal(0, .2, size=(8, 4, 1000))
    frequencies = (12., 8.57, 6.67, 5.45)
    for i, label in enumerate(y):
        X[i] += np.sin(2 * np.pi * frequencies[label] * t)[None, :]
    model = build_decoder("SSVEP").fit(X, y)
    assert np.array_equal(model.predict(X), y)


def test_calibration_is_subject_disjoint_and_covers_every_training_trial(monkeypatch):
    import openbmi_pilot.models as module
    fitted_subject_sets = []

    class Spy:
        def fit(self, X, y, sample_indices=None):
            self.classes_ = np.array([0, 1])
            selected = np.arange(len(X)) if sample_indices is None else sample_indices
            fitted_subject_sets.append(set(X[selected, 0, 0].astype(int)))
            return self

        def decision_function(self, X, sample_indices=None):
            selected = np.arange(len(X)) if sample_indices is None else sample_indices
            score = X[selected, 1, 0]
            return np.column_stack((-score, score))

    monkeypatch.setattr(module, "build_decoder", lambda *a, **kw: Spy())
    groups = np.repeat([10, 20, 30, 40], 8)
    y = np.tile([0, 1], 16)
    X = np.zeros((32, 2, 20), dtype=np.float32)
    X[:, 0, 0] = groups
    X[:, 1, 0] = 2 * y - 1
    model, metadata = fit_calibrated("MI", X, y, groups)
    validation_seen = []
    for fitted, fold in zip(fitted_subject_sets[:-1], metadata["inner_folds"]):
        assert fitted == set(fold["train_subjects"])
        assert fitted.isdisjoint(fold["validation_subjects"])
        validation_seen.extend(fold["validation_subjects"])
    assert sorted(validation_seen) == [10, 20, 30, 40]
    assert fitted_subject_sets[-1] == {10, 20, 30, 40}
    p = model.predict_proba(X)
    assert p.shape == (32, 2)
    np.testing.assert_allclose(p.sum(axis=1), 1)
    assert np.mean(model.predict(X) == y) == 1


def test_calibration_refuses_one_training_subject():
    with pytest.raises(ValueError, match="at least two training subjects"):
        fit_calibrated("MI", np.zeros((4, 2, 1000)), [0, 1, 0, 1], [1, 1, 1, 1])


@pytest.mark.parametrize("paradigm", ["MI", "ERP", "SSVEP"])
def test_indexed_fit_and_scoring_match_materialized_subset(paradigm):
    rng = np.random.default_rng(123)
    k = 4 if paradigm == "SSVEP" else 2
    nt = 1000 if paradigm != "ERP" else 250
    n = 32
    X = rng.normal(size=(n, 4, nt)).astype(np.float32)
    y = np.arange(n) % k
    selected = np.arange(0, n, 1)[3:27]
    indexed = build_decoder(paradigm)
    indexed.batch_size = 5
    copied = build_decoder(paradigm)
    copied.batch_size = 32
    indexed.fit(X, y, sample_indices=selected)
    copied.fit(X[selected], y[selected])
    np.testing.assert_allclose(indexed.decision_function(X, sample_indices=selected),
                               copied.decision_function(X[selected]), atol=2e-6, rtol=2e-6)


def test_continuous_channel_batching_has_identical_epoch_output():
    rng = np.random.default_rng(4)
    run = SimpleNamespace(subject=1, session=1, paradigm="ERP", sfreq=1000.,
                          data_uv=rng.normal(size=(9, 6000)).astype(np.float32),
                          events=np.array([[1000, 0], [2000, 1], [4000, 1]]))
    small = extract_epochs(run, channel_batch_size=2)["X"]
    full = extract_epochs(run, channel_batch_size=20)["X"]
    np.testing.assert_array_equal(small, full)
