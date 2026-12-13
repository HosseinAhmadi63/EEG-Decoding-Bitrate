import numpy as np
import pytest

from openbmi_pilot.metrics import class_priors, score_predictions


@pytest.mark.parametrize("paradigm", ["MI", "SSVEP", "ERP"])
def test_prior_predictor_has_zero_information(paradigm):
    prior = class_priors(paradigm)
    # Deliberately unbalanced observations: scoring still uses protocol prior.
    y = np.concatenate([np.full(2 + k, k) for k in range(len(prior))])
    p = np.tile(prior, (len(y), 1))
    result = score_predictions(y, p, paradigm)
    assert result["j_bits"] == pytest.approx(0.0, abs=1e-12)
    assert result["ce_bits"] == pytest.approx(result["h_bits"])


def test_negative_information_is_not_clipped():
    y = np.array([0, 1, 0, 1])
    result = score_predictions(y, np.array([[.01, .99], [.99, .01]] * 2), "MI")
    assert result["j_bits"] < 0


def test_erp_auc_uses_target_column_zero():
    y = np.array([0, 0, 1, 1, 1])
    p = np.array([[.9, .1], [.8, .2], [.2, .8], [.1, .9], [.3, .7]])
    assert score_predictions(y, p, "ERP")["auc"] == pytest.approx(1)


def test_missing_class_and_bad_probability_fail():
    with pytest.raises(ValueError, match="Every protocol class"):
        score_predictions([0, 0], [[.5, .5], [.5, .5]], "MI")
    with pytest.raises(ValueError, match="finite"):
        score_predictions([0, 1], [[np.nan, .5], [.5, .5]], "MI")


def test_information_uses_log_base_two():
    result = score_predictions([0, 1], [[.75, .25], [.25, .75]], "MI")
    assert result["ce_bits"] == pytest.approx(-np.log2(.75))


def test_class_stratification_does_not_reward_more_nontargets():
    y = np.array([0, 1])
    p = np.array([[.8, .2], [.1, .9]])
    first = score_predictions(y, p, "ERP")
    repeated = score_predictions(np.r_[0, np.ones(50, dtype=int)], np.vstack((p[0], np.tile(p[1], (50, 1)))), "ERP")
    assert first["j_bits"] == pytest.approx(repeated["j_bits"])
