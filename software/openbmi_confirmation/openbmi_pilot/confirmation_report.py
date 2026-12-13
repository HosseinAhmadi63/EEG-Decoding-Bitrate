"""Frozen-cohort confirmation reporting, with no aggregate interim analysis.

All models and encoders are fitted on development participants only. Aggregate
scores and the two frozen directional tests are generated only when the full
current-hash confirmation panel is complete. The primary p-values use a Monte
Carlo sign-flip distribution (exact enumeration only for tiny software checks),
not an exhaustive enumeration of all 2**44 assignments.
"""
from __future__ import annotations

import hashlib
import html
import json
import logging
import math
import os
from pathlib import Path
import tempfile
import time
import zipfile

import numpy as np
import pandas as pd

from .codec import configuration_spec
from .confirmation_contract import verify_evaluation_context
from .io_utils import file_sha256, read_json, write_json
from .stage2_report import (_clean, _day_subject_means, _ledger_scalars,
                            _rate_summaries, _reliability_points, _summary,
                            _table, _write_csv)

CALIBRATIONS = ("logistic_oof", "temperature_oof", "prior_mix10", "uncalibrated_softmax")
PRIMARY = "logistic_oof"
FROZEN_CONDITIONS = ("reference", "fp04_fs125", "fp08_fs125", "fp08_fs250",
                     "q04_fs125_b16", "q08_fs125_b08", "q08_fs125_b16", "q08_fs250_b08")
PRIMARY_SPECS = (
    {"hypothesis": "SSVEP_precision_at_8k", "paradigm": "SSVEP",
     "first": "q04_fs125_b16", "second": "q08_fs125_b08",
     "direction": "4 ch / 125 Hz / 16 bit has larger J than 8 ch / 125 Hz / 8 bit"},
    {"hypothesis": "P300_channels_at_8k", "paradigm": "ERP",
     "first": "q08_fs125_b08", "second": "q04_fs125_b16",
     "direction": "8 ch / 125 Hz / 8 bit has larger J than 4 ch / 125 Hz / 16 bit"},
)
SCORE_METRICS = ("accuracy", "balanced_accuracy", "ce_bits", "j_bits", "h_bits", "j_normalized", "auc")
TABLES = ("session_scores.csv", "subject_scores.csv", "summary.csv", "primary_confirmatory_tests.csv",
          "primary_subject_differences.csv", "secondary_paired_contrasts.csv", "matched_float_controls.csv",
          "calibration_summary.csv", "calibration_diagnostics.csv", "transmission_ledger.csv",
          "epoch_audit.csv", "fit_audit.csv")
CASE_ARTIFACTS = ("predictions.npz", "session_scores.json", "calibration_diagnostics.json",
                  "transmission_ledger.json", "epoch_audit.json")


def condition_hash(run_hash, condition):
    """Same condition binding as the validated development pipeline."""
    value = run_hash + condition + json.dumps(configuration_spec(condition), sort_keys=True)
    return hashlib.sha256(value.encode()).hexdigest()


def _safe(path, default=None):
    try:
        return read_json(path)
    except (OSError, ValueError, TypeError):
        return default


def _rows(value):
    return value if isinstance(value, list) else [value] if isinstance(value, dict) else []


def _replace_retry(source, destination):
    delays = (.05, .1, .2, .4, .8, 1.6, 2., 2., 2.)
    for attempt in range(len(delays) + 1):
        try:
            os.replace(source, destination)
            return
        except OSError as error:
            if getattr(error, "winerror", None) not in {5, 32, 33} or attempt == len(delays):
                raise
            time.sleep(delays[attempt])


def _atomic_text(path, text):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix="." + path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
        _replace_retry(temporary, path)
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def _scope(root):
    config = _safe(root / "config_resolved.json", {}) or {}
    experiment = _safe(root / "experiment.json", {}) or {}
    subjects = config.get("test_subjects") or experiment.get("test_subjects") or []
    training = config.get("training_subjects") or experiment.get("training_subjects") or []
    paradigms = config.get("paradigms") or experiment.get("paradigms") or ["MI", "SSVEP", "ERP"]
    conditions = config.get("configurations") or experiment.get("configurations") or list(FROZEN_CONDITIONS)
    sessions = config.get("sessions") or experiment.get("sessions") or [1, 2]
    arms = config.get("calibration_arms") or experiment.get("calibration_arms") or list(CALIBRATIONS)
    return experiment, config, list(map(int, subjects)), list(map(int, training)), list(paradigms), list(conditions), list(sessions), list(arms)


def _validate_fit(fit, training, testing):
    if not isinstance(fit, dict) or set(fit.get("training_subjects", [])) != set(training):
        return False
    if set(training).intersection(testing):
        return False
    folds = fit.get("inner_folds", [])
    if not folds:
        return False
    seen_validation = []
    for fold in folds:
        train = set(fold.get("train_subjects", []))
        validation = set(fold.get("validation_subjects", []))
        if (not train or not validation or train.intersection(validation)
                or train.union(validation) != set(training)
                or train.union(validation).intersection(testing)):
            return False
        seen_validation.extend(validation)
    return sorted(seen_validation) == sorted(training)


def _training_audits(root, training, testing, paradigms, conditions):
    fits, invalid = [], []
    for paradigm in paradigms:
        for condition in conditions:
            directory = root / "trained" / paradigm / condition
            fit = _safe(directory / "fit_audit.json")
            if _validate_fit(fit, training, testing):
                fits.append({"paradigm": paradigm, "configuration": condition, **fit})
            else:
                invalid.append(f"{paradigm}/{condition}")
    return fits, invalid


def _verified_context(config):
    """Read/verify frozen metadata and model bytes, never confirmation labels."""
    try:
        return verify_evaluation_context(config), None
    except (OSError, ValueError, KeyError, TypeError) as error:
        return None, str(error)


def _load_current(root):
    experiment, config, subjects, training, paradigms, conditions, sessions, arms = _scope(root)
    current = experiment.get("run_hash")
    result = {"scores": [], "rates": [], "diagnostics": [], "epochs": [], "directories": [],
              "warnings": [], "failures": [], "completed": set()}
    if not subjects or not training or set(subjects).intersection(training):
        result["warnings"].append("Training and confirmation populations are missing or overlap.")
    expected_sessions = set(sessions)
    expected_score_keys = {(day, arm) for day in sessions for arm in arms}
    if current:
        for paradigm in paradigms:
            for subject in subjects:
                for condition in conditions:
                    directory = root / "folds" / paradigm / f"heldout_{subject:02d}" / condition
                    marker = _safe(directory / "complete.json")
                    identity = {"subject": subject, "paradigm": paradigm, "configuration": condition}
                    if not isinstance(marker, dict) or marker.get("run_hash") != current:
                        continue
                    if marker.get("condition_hash") != condition_hash(current, condition):
                        result["warnings"].append(f"Invalid condition fingerprint ignored: {paradigm}/{subject}/{condition}")
                        continue
                    artifacts = marker.get("artifacts")
                    if (not isinstance(artifacts, dict) or set(artifacts) != set(CASE_ARTIFACTS)
                            or any(not (directory / name).is_file()
                                   or file_sha256(directory / name) != artifacts[name] for name in CASE_ARTIFACTS)):
                        result["warnings"].append(f"Completed artifact checksum mismatch ignored: {paradigm}/{subject}/{condition}")
                        continue
                    scores = _safe(directory / "session_scores.json")
                    rates = _safe(directory / "transmission_ledger.json")
                    diagnostics = _safe(directory / "calibration_diagnostics.json")
                    epochs = _safe(directory / "epoch_audit.json")
                    valid = all(isinstance(value, list) for value in (scores, rates, diagnostics, epochs))
                    if valid:
                        valid = (len(scores) == len(expected_score_keys) and len(diagnostics) == len(expected_score_keys)
                                 and {(row.get("session"), row.get("calibration")) for row in scores} == expected_score_keys
                                 and {(row.get("session"), row.get("calibration")) for row in diagnostics} == expected_score_keys
                                 and len(rates) == len(sessions) and {row.get("session") for row in rates} == expected_sessions
                                 and len(epochs) == len(sessions) and {row.get("session") for row in epochs} == expected_sessions
                                 and (directory / "predictions.npz").is_file())
                    if valid:
                        valid = all(all(str(row.get(key)) == str(value) for key, value in identity.items())
                                    for row in scores + rates + diagnostics + epochs)
                    if valid:
                        valid = all(all(isinstance(row.get(metric), (int, float)) and math.isfinite(row[metric])
                                        for metric in ("ce_bits", "j_bits", "accuracy", "balanced_accuracy")) for row in scores)
                    if not valid:
                        result["warnings"].append(f"Incomplete/invalid completed payload ignored: {paradigm}/{subject}/{condition}")
                        continue
                    result["scores"].extend(scores)
                    result["rates"].extend(rates)
                    result["diagnostics"].extend(diagnostics)
                    result["epochs"].extend(epochs)
                    result["directories"].append(directory)
                    result["completed"].add((paradigm, subject, condition))
        for failure_path in (root / "folds").glob("*/*/*/failure.json"):
            info = _safe(failure_path)
            if not isinstance(info, dict) or info.get("run_hash") != current:
                continue
            try:
                key = (failure_path.parent.parent.parent.name,
                       int(failure_path.parent.parent.name.removeprefix("heldout_")), failure_path.parent.name)
            except ValueError:
                continue
            if key in result["completed"]:
                continue
            if key[0] in paradigms and key[1] in subjects and key[2] in conditions:
                result["failures"].append({**info, "path": str(failure_path.relative_to(root))})
        for failure_path in (root / "folds").glob("*/*/failure.json"):
            info = _safe(failure_path)
            if not isinstance(info, dict) or info.get("run_hash") != current:
                continue
            try:
                paradigm = failure_path.parent.parent.name
                subject = int(failure_path.parent.name.removeprefix("heldout_"))
            except ValueError:
                continue
            if paradigm not in paradigms or subject not in subjects:
                continue
            if all((paradigm, subject, condition) in result["completed"] for condition in conditions):
                continue
            result["failures"].append({**info, "path": str(failure_path.relative_to(root))})
    fits, invalid_fits = _training_audits(root, training, subjects, paradigms, conditions)
    expected_models = len(paradigms) * len(conditions)
    expected_folds = len(paradigms) * len(subjects)
    expected_conditions = expected_folds * len(conditions)
    counts = [sum((paradigm, subject, condition) in result["completed"] for condition in conditions)
              for paradigm in paradigms for subject in subjects]
    model_manifest = _safe(root / "trained_models_manifest.json")
    manifest_present = isinstance(model_manifest, (dict, list))
    context, provenance_error = _verified_context(config)
    frozen_models_verified = bool(context and len(context["models"]["models"]) == expected_models)
    evaluation_verified = bool(context and context.get("run_hash") == current)
    complete = bool(current and expected_conditions and len(result["completed"]) == expected_conditions
                    and len(fits) == expected_models and frozen_models_verified and evaluation_verified
                    and not result["failures"]
                    and not result["warnings"])
    status = {"run_hash": current, "completed_conditions": len(result["completed"]),
              "expected_conditions": expected_conditions,
              "completed_folds": sum(value == len(conditions) for value in counts) if conditions else 0,
              "expected_folds": expected_folds, "conditions_per_fold": len(conditions),
              "partial_folds": sum(0 < value < len(conditions) for value in counts),
              "verified_training_audits": len(fits), "expected_frozen_models": expected_models,
              "training_manifest_present": manifest_present, "invalid_training_audits": invalid_fits,
              "frozen_models_verified": frozen_models_verified,
              "evaluation_context_verified": evaluation_verified,
              "evaluation_provenance_error": provenance_error if not evaluation_verified else None,
              "complete": complete, "aggregate_analysis_released": complete,
              "test_subjects": subjects, "training_subjects": training,
              "failures": result["failures"], "warnings": result["warnings"]}
    result.update(fits=fits, status=status)
    return experiment, config, subjects, training, paradigms, conditions, sessions, arms, result


def _stats(values, rng, n_boot):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("A paired contrast must contain all finite confirmation-participant values.")
    bootstrap = values[rng.integers(0, len(values), size=(int(n_boot), len(values)))].mean(axis=1)
    return {"mean": float(values.mean()), "ci_low": float(np.quantile(bootstrap, .025)),
            "ci_high": float(np.quantile(bootstrap, .975))}


def sign_flip_test(values, resamples=200000, seed=20261106):
    """One-sided positive-mean sign-flip test; symmetry assumption is explicit.

    Small software fixtures enumerate every sign assignment. The real n=44
    experiment uses fixed-seed Monte Carlo sampling and the plus-one p-value.
    No outcome-dependent stopping or selection of the alternative is allowed.
    """
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Sign-flip inputs must be a finite, nonempty paired vector.")
    observed = float(values.mean())
    n = len(values)
    tolerance = 16 * np.finfo(float).eps * max(1., abs(observed))
    exceed = 0
    if n <= 16:
        total = 1 << n
        for start in range(0, total, 4096):
            number = np.arange(start, min(start + 4096, total), dtype=np.uint64)
            signs = 2 * ((number[:, None] >> np.arange(n, dtype=np.uint64)) & 1).astype(np.int8) - 1
            exceed += int(np.sum((signs @ values) / n >= observed - tolerance))
        probability = exceed / total
        method = "exact_sign_flip_enumeration_for_small_cohort"
        correction = "none: all sign assignments enumerated"
    else:
        total = int(resamples)
        if total < 100000:
            raise ValueError("The frozen confirmation Monte Carlo test requires at least 100000 sign draws.")
        rng = np.random.default_rng(seed)
        for start in range(0, total, 4096):
            signs = rng.integers(0, 2, size=(min(4096, total - start), n), dtype=np.int8) * 2 - 1
            exceed += int(np.sum((signs @ values) / n >= observed - tolerance))
        probability = (exceed + 1) / (total + 1)
        method = "monte_carlo_paired_sign_flip"
        correction = "(exceedances + 1) / (draws + 1)"
    return {"p_one_sided": float(probability), "sign_draws": total, "sign_exceedances": exceed,
            "sign_flip_method": method, "plus_one_correction": correction,
            "null_assumption": "Participant paired differences are sign-exchangeable (symmetric) under the null.",
            "alternative": "mean paired J difference > 0", "observed_mean": observed,
            "sign_flip_seed": int(seed)}


def holm_adjust(probabilities):
    values = np.asarray(probabilities, dtype=float)
    if not len(values) or np.any(~np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        raise ValueError("Holm input must be finite probabilities in [0, 1].")
    order = np.argsort(values, kind="stable")
    result = np.empty(len(values), dtype=float)
    previous = 0.
    for rank, original in enumerate(order):
        previous = max(previous, min(1., float((len(values) - rank) * values[original])))
        result[original] = previous
    return result.tolist()


def _paired(sessions, paradigm, first, second, arm, subjects, expected_sessions, rng, n_boot):
    frame = sessions[(sessions.paradigm == paradigm) & (sessions.calibration == arm)]
    rows = {condition: frame[frame.configuration == condition].set_index(["subject", "session"])
            for condition in (first, second)}
    expected = [(subject, day) for subject in subjects for day in expected_sessions]
    for value in rows.values():
        if not value.index.is_unique or set(value.index) != set(expected):
            raise ValueError("A frozen paired comparison lacks its complete matched participant/day panel.")
    result = {"paradigm": paradigm, "first_configuration": first, "second_configuration": second,
              "calibration": arm, "direction": "first minus second", "n_subjects": len(subjects),
              "n_matched_sessions": len(expected)}
    vectors = {}
    for metric in SCORE_METRICS:
        if metric not in frame or rows[first][metric].isna().all():
            continue
        differences = []
        for subject in subjects:
            day_differences = [rows[first].loc[(subject, day), metric] - rows[second].loc[(subject, day), metric]
                               for day in expected_sessions]
            differences.append(float(np.mean(day_differences)))
        if not np.isfinite(differences).all():
            continue
        stats = _stats(differences, rng, n_boot)
        result.update({f"delta_{metric}": stats["mean"], f"delta_{metric}_ci_low": stats["ci_low"],
                       f"delta_{metric}_ci_high": stats["ci_high"]})
        vectors[metric] = differences
    return result, vectors


def _analyses(sessions, subjects, paradigms, conditions, expected_sessions, arms, config):
    seed = int(config.get("seed", 20261106))
    rng = np.random.default_rng(seed)
    n_boot = int(config.get("bootstrap_resamples", 20000))
    n_sign = int(config.get("signflip_resamples", 200000))
    alpha = float(config.get("alpha", .05))
    primary, differences, secondary, matched = [], [], [], []
    for number, spec in enumerate(PRIMARY_SPECS):
        if spec["paradigm"] not in paradigms or spec["first"] not in conditions or spec["second"] not in conditions:
            continue
        row, vectors = _paired(sessions, spec["paradigm"], spec["first"], spec["second"], PRIMARY,
                               subjects, expected_sessions, rng, n_boot)
        row.update(hypothesis=spec["hypothesis"], frozen_alternative=spec["direction"],
                   family="two_primary_directional_8k_allocation_tests", alpha_familywise=alpha,
                   adjustment="Holm across the two frozen primary hypotheses")
        row.update(sign_flip_test(vectors["j_bits"], n_sign, seed + 101 + number))
        primary.append(row)
        differences.extend({"hypothesis": spec["hypothesis"], "paradigm": spec["paradigm"],
                            "subject": subject, "delta_j_bits": delta}
                           for subject, delta in zip(subjects, vectors["j_bits"]))
    if len(primary) == 2:
        adjusted = holm_adjust([row["p_one_sided"] for row in primary])
        for row, probability in zip(primary, adjusted):
            row["p_holm"] = probability
            row["direction_supported_at_familywise_alpha"] = bool(probability <= alpha and row["delta_j_bits"] > 0)
    else:
        for row in primary:
            row.update(p_holm=None, direction_supported_at_familywise_alpha=False,
                       analysis_warning="Both primary hypotheses are required; family decision withheld.")
    for paradigm in paradigms:
        for arm in arms:
            for first, second, name in (
                ("q04_fs125_b16", "q08_fs125_b08", "8k_allocation_precision_minus_channels"),
                ("q08_fs125_b16", "q08_fs250_b08", "16k_allocation_precision_minus_sampling"),
            ):
                if first in conditions and second in conditions:
                    row, _ = _paired(sessions, paradigm, first, second, arm, subjects, expected_sessions, rng, n_boot)
                    row.update(contrast=name, inference="Secondary/sensitivity paired interval; no additional primary p-value")
                    secondary.append(row)
            if "reference" in conditions:
                for first in conditions:
                    if first == "reference":
                        continue
                    row, _ = _paired(sessions, paradigm, first, "reference", arm, subjects, expected_sessions, rng, n_boot)
                    row.update(contrast="representation_minus_native_reference",
                               inference="Secondary/sensitivity paired interval; no noninferiority or retention decision")
                    secondary.append(row)
            for first in conditions:
                if not first.startswith("q"):
                    continue
                control = configuration_spec(first).get("control_name")
                if control in conditions:
                    row, _ = _paired(sessions, paradigm, first, control, arm, subjects, expected_sessions, rng, n_boot)
                    row.update(configuration=first, float_control=control,
                               interpretation="Integer minus matched float; added rounding AND clipping. Positive delta_ce_bits is worse.")
                    matched.append(row)
    return primary, differences, secondary, matched


def _plots(root, primary, summary, synthetic):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import base64
    import io
    result = []
    directory = root / "figures"
    directory.mkdir(exist_ok=True)
    if primary:
        fig, ax = plt.subplots(figsize=(8, 3.6))
        y = np.arange(len(primary))
        means = np.array([row["delta_j_bits"] for row in primary])
        lows = np.array([row["delta_j_bits_ci_low"] for row in primary])
        highs = np.array([row["delta_j_bits_ci_high"] for row in primary])
        ax.errorbar(means, y, xerr=np.vstack([means - lows, highs - means]), fmt="o", capsize=4, color="#176978")
        ax.set_yticks(y, ["SSVEP: precision allocation", "P300: channel allocation"][:len(primary)])
        ax.axvline(0, color="0.5", linestyle="--")
        ax.set_xlabel("Frozen-direction paired J gain (bits per decision)")
        ax.set_title("Primary confirmation contrasts" if not synthetic else "SYNTHETIC SOFTWARE CHECK - NOT EEG RESULTS")
        ax.invert_yaxis()
        fig.tight_layout()
        name = directory / "confirmation_primary_contrasts.png"
        fig.savefig(name, dpi=160, bbox_inches="tight")
        buffer = io.BytesIO(); fig.savefig(buffer, format="png", dpi=125, bbox_inches="tight"); plt.close(fig)
        result.append('<img alt="Frozen primary paired contrasts" src="data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode() + '">')
    if not summary.empty:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5.3))
        for ax, paradigm in zip(axes, ("MI", "SSVEP", "ERP")):
            frame = summary[(summary.paradigm == paradigm) & (summary.calibration == PRIMARY)]
            if frame.empty:
                ax.axis("off"); continue
            native = frame[frame.configuration == "reference"]
            if len(native):
                ax.axhline(float(native.j_bits.iloc[0]), color="0.4", linestyle="--", label="Native reference J")
            for _, row in frame.iterrows():
                if row.configuration == "reference":
                    continue
                spec = configuration_spec(row.configuration)
                ax.scatter(row.measured_bps / 1000, row.j_bits,
                           color="#176978" if spec["channels"] == 8 else "#4269A5",
                           marker="s" if row.configuration.startswith("fp") else "^" if spec["bits"] == 16 else "o",
                           facecolors="none" if row.configuration.startswith("fp") else None)
            ax.set_xscale("log", base=2)
            ax.set_title("P300 / ERP" if paradigm == "ERP" else paradigm)
            ax.set_xlabel("Measured codec total kbit/s")
            ax.set_ylabel("Primary J (bits per decision)")
        fig.suptitle("Frozen confirmation panel" if not synthetic else "SYNTHETIC SOFTWARE CHECK - NOT EEG RESULTS")
        legend = [
            Line2D([], [], color="#4269A5", linewidth=3, label="4 channels"),
            Line2D([], [], color="#176978", linewidth=3, label="8 channels"),
            Line2D([], [], color="0.35", marker="o", linestyle="none", label="8 bit"),
            Line2D([], [], color="0.35", marker="^", linestyle="none", label="16 bit"),
            Line2D([], [], color="0.35", marker="s", markerfacecolor="none", linestyle="none", label="Float32 control"),
            Line2D([], [], color="0.4", linestyle="--", label="Native reference J"),
        ]
        fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, .012),
                   ncol=6, frameon=False, fontsize=9, columnspacing=1.7, handlelength=2.3)
        fig.text(.5, .09, "Native reference rate is about 1,985 kbit/s, outside the plotted low-rate axis.",
                 ha="center", va="center", fontsize=9, color="0.35")
        fig.tight_layout(rect=(0, .18, 1, .92))
        name = directory / "confirmation_rate_utility.png"
        fig.savefig(name, dpi=160, bbox_inches="tight")
        buffer = io.BytesIO(); fig.savefig(buffer, format="png", dpi=125, bbox_inches="tight"); plt.close(fig)
        result.append('<img alt="Frozen resource panel primary utility" src="data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode() + '">')
    return result


def make_report(work_dir):
    root = Path(work_dir); root.mkdir(parents=True, exist_ok=True)
    experiment, config, subjects, training, paradigms, conditions, sessions, arms, loaded = _load_current(root)
    status = loaded["status"]
    synthetic = bool(config.get("allow_synthetic") or experiment.get("data_kind") == "synthetic")
    for name in TABLES:
        (root / name).unlink(missing_ok=True)
    (root / "primary_results.json").unlink(missing_ok=True)
    for path in (root / "figures").glob("confirmation_*.png"):
        path.unlink()
    write_json(root / "completion_status.json", status)
    esc = html.escape
    title = "OpenBMI untouched-participant confirmation"
    header = "<h1>" + title + "</h1>"
    if synthetic:
        header += '<p class="warning"><b>SYNTHETIC SOFTWARE CHECK - NOT EEG RESULTS</b></p>'
    header += f"<p>Fixed training participants: {esc(str(training))}. Confirmation participants: {esc(str(subjects))}.</p>"
    progress = f"<p><b>{status['completed_conditions']}/{status['expected_conditions']} condition evaluations; {status['completed_folds']}/{status['expected_folds']} participant/paradigm folds.</b> Frozen development-only fit audits: {status['verified_training_audits']}/{status['expected_frozen_models']}.</p>"
    notices = [
        "Primary calibration is frozen logistic_oof; all other probability maps are fixed sensitivity arms, not held-out winner selections.",
        "Each confirmation participant is absent from every encoder, decoder, and probability-calibration fit. The same development-trained models are reused for all confirmation people.",
        "J = protocol-prior entropy minus cross-entropy. It is decoder/prior dependent, not a direct EEG mutual-information estimate or Shannon minimum.",
        "A supported relative allocation direction does not itself establish positive absolute task utility; inspect J, AUC and balanced decisions for both representations.",
        "People are the analysis units. Days are averaged equally within a person; trials, calibration arms and paradigms are not extra participants.",
        "Bootstrap intervals are conditional on the fixed development-trained models, with no full training-set uncertainty. Secondary contrasts are unadjusted sensitivity/descriptive results.",
        "The primary Monte Carlo sign-flip test assumes sign-exchangeable/symmetric participant differences under its null. Plus-one corrected p-values use a fixed seed; Holm controls the two-hypothesis family.",
        "Integer-minus-float contrasts add both rounding and clipping. Encoder ranges use all development participants, including inner-validation people; inner folds cross-fit the decision model, not the entire encoder.",
        "Codec stream bytes include the specified framing/padding, not wireless transport overhead or hardware energy. Processing remains offline and zero-phase.",
        "P300 majority non-target accuracy is 83.33%. Interpret J, AUC and balanced decisions alongside accuracy; no character-level P300 decoder is evaluated.",
        "This confirmation panel tests two allocation directions. It does not establish a universal optimum, minimum bitrate or 95%-retention threshold.",
    ]
    result = {"data_kind": "synthetic" if synthetic else "real", **status, "method_qualifications": notices,
              "primary_family": list(PRIMARY_SPECS), "primary_calibration": PRIMARY}
    if not status["complete"]:
        body = header + progress + '<h2>Aggregate analysis remains locked</h2><p>The full frozen confirmation cohort is not complete or a provenance audit is missing. Aggregate scores, participant plots and primary tests are intentionally withheld. Keep the existing results and resume the same run.</p>'
        if loaded["failures"]:
            body += "<h2>Recorded failures</h2><pre>" + esc(json.dumps(loaded["failures"], indent=2)) + "</pre>"
        if loaded["warnings"] or status["invalid_training_audits"] or status["evaluation_provenance_error"]:
            body += "<h2>Incomplete provenance</h2><pre>" + esc(json.dumps({"warnings": loaded["warnings"], "invalid_training_audits": status["invalid_training_audits"], "evaluation_context": status["evaluation_provenance_error"]}, indent=2)) + "</pre>"
    else:
        scores = pd.DataFrame(loaded["scores"])
        diagnostic = pd.DataFrame(loaded["diagnostics"])
        rates = _ledger_scalars(pd.DataFrame(loaded["rates"]))
        keys = ["paradigm", "configuration", "calibration", "subject"]
        subject_scores = _day_subject_means(scores, keys)
        diagnostic_subjects = _day_subject_means(diagnostic, keys)
        rng = np.random.default_rng(int(config.get("seed", 20261106)))
        n_boot = int(config.get("bootstrap_resamples", 20000))
        summary = _summary(subject_scores, ["paradigm", "configuration", "calibration"], rng, n_boot)
        rate_summary = _rate_summaries(rates)
        summary = summary.merge(rate_summary, on=["paradigm", "configuration"], how="left")
        calibration_summary = _summary(diagnostic_subjects, ["paradigm", "configuration", "calibration"], rng, n_boot)
        primary, deltas, secondary, matched = _analyses(scores, subjects, paradigms, conditions, sessions, arms, config)
        family_supported = bool(len(primary) == 2 and all(row["direction_supported_at_familywise_alpha"] for row in primary))
        primary_result = {"familywise_alpha": float(config.get("alpha", .05)), "primary_calibration": PRIMARY,
                          "tests": primary, "both_directions_supported": family_supported,
                          "decision_scope": "Two frozen allocation directions on untouched participants, conditional on the fixed development-trained models.",
                          "software_check_only": synthetic}
        write_json(root / "primary_results.json", _clean(primary_result))
        tables = {
            "session_scores.csv": scores, "subject_scores.csv": subject_scores, "summary.csv": summary,
            "primary_confirmatory_tests.csv": pd.DataFrame(primary), "primary_subject_differences.csv": pd.DataFrame(deltas),
            "secondary_paired_contrasts.csv": pd.DataFrame(secondary), "matched_float_controls.csv": pd.DataFrame(matched),
            "calibration_summary.csv": calibration_summary, "calibration_diagnostics.csv": diagnostic,
            "transmission_ledger.csv": rates, "epoch_audit.csv": pd.DataFrame(loaded["epochs"]),
            "fit_audit.csv": pd.DataFrame(loaded["fits"]),
        }
        for name, frame in tables.items():
            _write_csv(frame, root / name, [])
        if synthetic:
            decision = "Software check complete; numerical tests are not scientific confirmation."
        elif family_supported:
            decision = "Both frozen directional hypotheses are supported at the prespecified familywise alpha."
        else:
            decision = "The two-hypothesis confirmation criterion was not met; retain both reported outcomes."
        body = header + progress + "<h2>Frozen primary family</h2><p><b>" + decision + "</b></p>"
        body += _table(pd.DataFrame(primary), ["hypothesis", "delta_j_bits", "delta_j_bits_ci_low", "delta_j_bits_ci_high", "p_one_sided", "p_holm", "direction_supported_at_familywise_alpha"])
        body += "<p>Positive effects follow each hypothesis's frozen direction. Primary intervals are paired 95% participant bootstrap intervals; the decision uses one-sided sign-flip p-values adjusted by Holm across exactly two tests. Both adjusted results must pass. Secondary intervals do not add primary decisions.</p>"
        body += "".join(_plots(root, primary, summary, synthetic))
        body += "<h2>Primary-calibration resource panel</h2>" + _table(summary[summary.calibration == PRIMARY], ["paradigm", "configuration", "n_subjects", "j_bits", "j_bits_ci_low", "j_bits_ci_high", "accuracy", "balanced_accuracy", "auc", "measured_bps", "clipping_fraction"])
        body += "<h2>Matched float controls</h2>" + _table(pd.DataFrame(matched)[lambda x: x.calibration == PRIMARY], ["paradigm", "configuration", "float_control", "delta_ce_bits", "delta_ce_bits_ci_low", "delta_ce_bits_ci_high"])
        body += "<h2>Calibration sensitivity</h2>" + _table(calibration_summary[calibration_summary.configuration == "reference"], ["paradigm", "calibration", "j_bits", "auc", "brier_protocol", "ece_toplabel_10bins", "confident_wrong_fraction_0_99"])
        result.update(primary_results=primary_result, summary=summary.to_dict("records"),
                      matched_float_controls=matched, secondary_paired_contrasts=secondary,
                      reliability=_reliability_points(loaded["diagnostics"]))
    body += "<h2>Frozen interpretation rules</h2><ul>" + "".join("<li>" + esc(value) + "</li>" for value in notices) + "</ul>"
    style = "body{font-family:Segoe UI,Arial,sans-serif;color:#173444;margin:30px auto;max-width:1350px;padding:0 22px;line-height:1.5}h1,h2{color:#143b52}table{border-collapse:collapse;font-size:13px;display:block;overflow-x:auto;margin:18px 0}th,td{padding:7px 10px;border-bottom:1px solid #d2dce2;text-align:left;white-space:nowrap}th{background:#e8f0f4}img{width:100%;height:auto;margin:15px 0}.warning{background:#fff1dd;padding:12px}pre{white-space:pre-wrap;background:#f1f5f7;padding:12px}li{margin:6px 0}"
    document = '<!doctype html><html><head><meta charset="utf-8"><title>' + title + "</title><style>" + style + "</style></head><body>" + body + "</body></html>"
    destination = root / "diagnostic_report.html"
    _atomic_text(destination, document)
    write_json(root / "report_summary.json", _clean(result))
    logging.info("Confirmation report: %s (aggregate released=%s)", destination, status["complete"])
    return destination


def make_bundle(work_dir):
    """Return current evidence without raw EEG, caches, models or training OOF arrays."""
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    _, _, _, _, paradigms, conditions, _, _, loaded = _load_current(root)
    report_state = _safe(root / "report_summary.json", {}) or {}
    if (not (root / "diagnostic_report.html").is_file()
            or report_state.get("run_hash") != loaded["status"]["run_hash"]
            or report_state.get("completed_conditions") != loaded["status"]["completed_conditions"]
            or report_state.get("aggregate_analysis_released") != loaded["status"]["complete"]
            or report_state.get("failures") != loaded["status"]["failures"]):
        make_report(root)
    files = []
    allowed = {".json", ".csv", ".html", ".log", ".txt", ".yaml", ".yml"}
    for path in root.iterdir():
        if path.is_file() and path.suffix in allowed and "oof" not in path.name.lower():
            files.append(path)
    for directory in loaded["directories"]:
        for path in directory.iterdir():
            if path.is_file() and (path.suffix in allowed or path.name == "predictions.npz") and "oof" not in path.name.lower():
                files.append(path)
    for failure in loaded["failures"]:
        files.append(root / failure["path"])
    # Source/loader audits live outside condition folders so they are not
    # repeated eight times. They contain provenance and epoch diagnostics,
    # not raw EEG. Keep them in both complete and interrupted return bundles.
    files.extend((root / "test_audits").glob("**/*.json"))
    for directory in (root / "folds").glob("*/*"):
        if (directory / "data_audit.json").is_file():
            files.append(directory / "data_audit.json")
    for paradigm in paradigms:
        for condition in conditions:
            directory = root / "trained" / paradigm / condition
            for name in ("fit_audit.json", "quantizer.json", "complete.json", "failure.json"):
                if (directory / name).is_file():
                    files.append(directory / name)
    files.extend((root / "figures").glob("confirmation_*.png"))
    destination = root / "bring_back_confirmation_results.zip"
    with tempfile.NamedTemporaryFile(dir=root, prefix=".confirmation_bundle.", suffix=".zip.tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for path in sorted(set(files)):
                archive.write(path, path.relative_to(root).as_posix())
            package = Path(__file__).resolve().parents[1]
            for name in ("README.md", "START_HERE.txt", "FROZEN_PROTOCOL.md", "requirements.txt", "requirements-lock-py312.txt", "pyproject.toml"):
                if (package / name).is_file():
                    archive.write(package / name, "package_methods/" + name)
            for path in sorted((package / "openbmi_pilot").glob("*.py")):
                archive.write(path, "package_methods/openbmi_pilot/" + path.name)
            for path in sorted((package / "configs").glob("*.yaml")):
                archive.write(path, "package_methods/configs/" + path.name)
        _replace_retry(temporary, destination)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
    return destination
