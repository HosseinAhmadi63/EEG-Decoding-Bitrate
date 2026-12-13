"""Verify the archived primary tests, rates, and scalp summaries offline."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


DATA = Path(__file__).resolve().parent
SCORE_METRICS = ("accuracy", "balanced_accuracy", "ce_bits", "j_bits", "h_bits", "j_normalized", "auc")
RECORD_KEY = ["paradigm", "configuration", "subject", "session"]


def read_csv(name):
    return pd.read_csv(DATA / name, float_precision="round_trip")


def verify_primary(config, sessions):
    primary = json.loads((DATA / "confirmation/primary_results.json").read_bytes())
    archived_pairs = read_csv("confirmation/primary_subject_differences.csv")
    expected = pd.MultiIndex.from_product(
        [config["test_subjects"], config["sessions"]], names=["subject", "session"]
    )
    bootstrap = np.random.default_rng(config["seed"])
    p_values = []
    for number, (spec, result) in enumerate(zip(config["primary_tests"], primary["tests"], strict=True)):
        task = spec["paradigm"]
        arm = config["primary_calibration"]
        assert (result["hypothesis"], result["paradigm"], result["calibration"]) == (spec["name"], task, arm)
        assert (result["first_configuration"], result["second_configuration"]) == (spec["first"], spec["second"])
        task_scores = sessions[(sessions.paradigm == task) & (sessions.calibration == arm)]
        first = task_scores[task_scores.configuration == spec["first"]].set_index(expected.names).sort_index()
        second = task_scores[task_scores.configuration == spec["second"]].set_index(expected.names).sort_index()
        pd.testing.assert_index_equal(first.index, expected)
        pd.testing.assert_index_equal(second.index, expected)

        differences = (first[list(SCORE_METRICS)] - second[list(SCORE_METRICS)]).groupby(level="subject").mean()
        # The frozen reporting code consumes bootstrap draws in metric order.
        n = len(differences)
        for metric in SCORE_METRICS:
            if metric == "auc" and task == "SSVEP":
                continue
            values = differences[metric].to_numpy()
            assert np.isfinite(values).all()
            indices = bootstrap.integers(0, n, size=(config["bootstrap_resamples"], n))
            bounds = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
            key = f"delta_{metric}"
            np.testing.assert_allclose([values.mean(), *bounds],
                                       [result[key], result[f"{key}_ci_low"], result[f"{key}_ci_high"]],
                                       rtol=0, atol=2e-14)

        saved = archived_pairs[archived_pairs.hypothesis == spec["name"]].set_index("subject").sort_index()
        pd.testing.assert_index_equal(differences.index, saved.index)
        values = differences.j_bits.to_numpy()
        np.testing.assert_allclose(values, saved.delta_j_bits, rtol=0, atol=2e-14)
        observed = values.mean()
        tolerance = 16 * np.finfo(float).eps * max(1.0, abs(observed))
        draws = config["signflip_resamples"]
        seed = config["seed"] + 101 + number
        signs_rng = np.random.default_rng(seed)
        exceedances = 0
        for start in range(0, draws, 4096):
            signs = 2 * signs_rng.integers(0, 2, size=(min(4096, draws - start), n), dtype=np.int8) - 1
            exceedances += int(np.count_nonzero(signs @ values / n >= observed - tolerance))
        p = (exceedances + 1) / (draws + 1)
        p_values.append(p)
        assert (draws, seed, exceedances, p) == (
            result["sign_draws"], result["sign_flip_seed"], result["sign_exceedances"], result["p_one_sided"]
        )
        print(f"{task} primary contrast {observed:.8f}, {exceedances:,}/{draws:,} exceedances")

    order = np.argsort(p_values)
    adjusted = np.maximum.accumulate(np.sort(p_values) * np.arange(len(p_values), 0, -1)).clip(0, 1)
    np.testing.assert_allclose(adjusted, [primary["tests"][i]["p_holm"] for i in order], rtol=0, atol=0)
    joint = all(row["delta_j_bits"] > 0 and row["p_holm"] <= config["alpha"] for row in primary["tests"])
    assert joint == primary["both_directions_supported"]


def verify_rates(config):
    ledger = read_csv("confirmation/transmission_ledger.csv").set_index(RECORD_KEY).sort_index()
    expected = pd.MultiIndex.from_product(
        [config["paradigms"], config["configurations"], config["test_subjects"], config["sessions"]], names=RECORD_KEY
    ).sort_values()
    pd.testing.assert_index_equal(ledger.index, expected)
    for first, second in [("q04_fs125_b16", "q08_fs125_b08"), ("q08_fs125_b16", "q08_fs250_b08")]:
        pd.testing.assert_series_equal(ledger.stream_bytes.xs(first, level="configuration"),
                                       ledger.stream_bytes.xs(second, level="configuration"))
    totals = ledger.groupby(level=RECORD_KEY[:2])[["stream_bytes", "duration_seconds"]].sum()
    rates = 8 * totals.stream_bytes / totals.duration_seconds
    summary = read_csv("confirmation/summary.csv").set_index(RECORD_KEY[:2])
    np.testing.assert_allclose(rates.reindex(summary.index), summary.measured_bps, rtol=2e-14, atol=0)
    print(f"Verified measured rates and paired byte counts from {len(ledger):,} stream ledgers")


def verify_topography(config):
    session = read_csv("topography/session_features.csv")
    participant = read_csv("topography/participant_features.csv")
    group = read_csv("topography/group_features.csv")
    epochs = read_csv("confirmation/epoch_audit.csv")
    labels = ["paradigm", "configuration", "electrode", "transmitted", "unit"]
    person = labels + ["subject"]
    n_people, n_days = len(config["test_subjects"]), len(config["sessions"])
    n_maps = len(config["paradigms"]) * len(config["configurations"])
    assert len(session) == n_maps * n_people * n_days * 62
    assert len(participant) == n_maps * n_people * 62 and len(group) == n_maps * 62
    assert not session.duplicated(person + ["session"]).any()
    assert set(session.subject) == set(config["test_subjects"]) and set(session.session) == set(config["sessions"])
    assert session.groupby(RECORD_KEY).electrode.nunique().eq(62).all()
    paired = session.merge(epochs[RECORD_KEY + ["n_epochs"]], on=RECORD_KEY, validate="many_to_one", how="left")
    assert (paired.n_epochs_x == paired.n_epochs_y).all()

    metrics = ["feature", "feature_minus_native", "taskband_rmse_uv"]
    by_person = session.groupby(person)[metrics].mean()
    pd.testing.assert_frame_equal(by_person, participant.set_index(person).sort_index()[metrics],
                                  check_exact=False, rtol=0, atol=5e-13)
    by_group = by_person.groupby(level=labels).agg(
        n_subjects=("feature", "size"), mean_feature=("feature", "mean"),
        sd_feature_between_subjects=("feature", "std"), mean_feature_minus_native=("feature_minus_native", "mean"),
        sd_feature_minus_native_between_subjects=("feature_minus_native", "std"),
        mean_taskband_rmse_uv=("taskband_rmse_uv", "mean"),
    )
    pd.testing.assert_frame_equal(by_group, group.set_index(labels).sort_index()[by_group.columns],
                                  check_exact=False, rtol=0, atol=5e-13)
    print(f"Verified {len(participant):,} participant and {len(group):,} group electrode rows from {len(session):,} session rows")


if __name__ == "__main__":
    contract = DATA.parent / "provenance/confirmation/FROZEN_CONTRACT.json"
    config = json.loads(contract.read_bytes())["scientific_config"]
    scores = read_csv("confirmation/session_scores.csv")
    verify_primary(config, scores)
    verify_rates(config)
    verify_topography(config)
