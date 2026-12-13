"""Partial-safe reports for the stage-2 resource and calibration experiment.

Only current-hash condition completion markers authorize reading numerical
outputs. Participant means weight days equally; group means weight people
equally. Paired contrasts first match participant/day, then average within
participant. Bootstrap intervals are exploratory and conditional on fitted
pipelines; no minimum-rate or formal preservation claim is made here.
"""
from __future__ import annotations

import base64
import html
import io
import json
import logging
import math
import os
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd

from .io_utils import read_json, write_json


CALIBRATIONS = ("logistic_oof", "temperature_oof", "prior_mix10", "uncalibrated_softmax")
PRIMARY_CALIBRATION = "logistic_oof"
CANONICAL_CONDITIONS = (
    ["reference"]
    + [f"fp{channels:02d}_fs{frequency}" for channels in (4, 8, 16) for frequency in (125, 250)]
    + [f"q{channels:02d}_fs{frequency}_b{bits:02d}"
       for channels in (4, 8, 16) for frequency in (125, 250) for bits in (8, 16)]
)
FOCUS_CONDITIONS = ("reference", "q16_fs125_b08", "q08_fs250_b08", "q04_fs250_b16")
SCORE_METRICS = ("accuracy", "balanced_accuracy", "ce_bits", "j_bits", "h_bits", "j_normalized", "auc")
IDENTITY_COLUMNS = ("subject", "session", "fold", "held_out", "paradigm", "configuration", "calibration")
GENERATED_TABLES = (
    "session_scores.csv", "subject_scores.csv", "summary.csv", "paired_float_controls.csv",
    "factorial_contrasts.csv", "calibration_summary.csv", "calibration_diagnostics.csv",
    "transmission_ledger.csv", "epoch_audit.csv", "fit_audit.csv", "prior_pilot_comparison.csv",
)


def _safe_json(path, default=None):
    try:
        return read_json(path)
    except (OSError, ValueError, TypeError):
        return default


def _clean(value):
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_clean(item) for item in value]
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _rows(value):
    if isinstance(value, list):
        return [row for row in value if isinstance(row, dict)]
    if isinstance(value, dict):
        for key in ("rows", "sessions", "diagnostics"):
            if isinstance(value.get(key), list):
                return _rows(value[key])
        return [value]
    return []


def _spec(name):
    # Read metadata without depending on legacy aliases remaining in codec.py.
    try:
        from .codec import CONFIGURATIONS
        if name in CONFIGURATIONS:
            return dict(CONFIGURATIONS[name])
    except ImportError:
        pass
    if name == "reference":
        return {"channels": None, "sfreq": None, "bits": 32, "precision": "float32"}
    match = re.fullmatch(r"(fp|q)(04|08|16)_fs(125|250)(?:_b(08|16))?", name)
    if not match:
        raise ValueError(f"Unknown stage-2 condition {name!r}")
    kind, channels, frequency, bits = match.groups()
    result = {"channels": int(channels), "sfreq": int(frequency),
              "bits": int(bits) if bits else 32, "precision": "int" if kind == "q" else "float32"}
    if kind == "q":
        result["control_name"] = f"fp{int(channels):02d}_fs{int(frequency)}"
    return result


def _label(name):
    if name == "reference":
        return "Full reference"
    spec = _spec(name)
    precision = "float32" if name.startswith("fp") else f"{spec['bits']} bit"
    return f"{spec['channels']} ch / {spec['sfreq']} Hz / {precision}"


def _scope(root):
    experiment = _safe_json(root / "experiment.json", {}) or {}
    config = _safe_json(root / "config_resolved.json", {}) or {}
    subjects = (config.get("outer_test_subjects") or experiment.get("outer_test_subjects")
                or config.get("subjects") or experiment.get("subjects") or [])
    paradigms = config.get("paradigms") or experiment.get("paradigms") or []
    requested = config.get("configurations") or experiment.get("configurations") or CANONICAL_CONDITIONS
    conditions = list(dict.fromkeys(name for name in requested if name in CANONICAL_CONDITIONS))
    return experiment, config, sorted({int(subject) for subject in subjects}), list(paradigms), conditions


def _load_current(root):
    experiment, config, subjects, paradigms, conditions = _scope(root)
    current_hash = experiment.get("run_hash")
    output = {"scores": [], "rates": [], "epochs": [], "diagnostics": [], "fits": [], "prior_comparisons": [],
              "directories": [], "warnings": [], "failures": []}
    completed_keys = set()
    if current_hash:
        for marker in sorted((root / "folds").glob("*/*/*/complete.json")):
            condition, heldout, paradigm = marker.parent.name, marker.parent.parent.name, marker.parent.parent.parent.name
            try:
                subject = int(heldout.removeprefix("heldout_"))
            except ValueError:
                continue
            if subject not in subjects or paradigm not in paradigms or condition not in conditions:
                continue
            info = _safe_json(marker)
            if not isinstance(info, dict) or info.get("run_hash") != current_hash:
                continue
            if "condition_hash" in info:
                # Production checkpoints bind the condition's codec metadata
                # as well as the scientific run. This helper is pure hashing;
                # importing it does not launch fitting or other run actions.
                from .stage2_pipeline import _condition_hash
                if info.get("condition_hash") != _condition_hash(current_hash, condition):
                    output["warnings"].append(f"Condition-signature mismatch ignored: {paradigm}/{heldout}/{condition}")
                    continue
            scores = _safe_json(marker.parent / "session_scores.json")
            rates = _safe_json(marker.parent / "transmission_ledger.json")
            if not isinstance(scores, (list, dict)) or not isinstance(rates, (list, dict)):
                output["warnings"].append(f"Incomplete/unreadable condition payload ignored: {paradigm}/{heldout}/{condition}")
                continue
            score_rows = _rows(scores)
            if not score_rows:
                output["warnings"].append(f"Empty score payload ignored: {paradigm}/{heldout}/{condition}")
                continue
            identity = {"subject": subject, "paradigm": paradigm, "configuration": condition}
            malformed = any(
                any(key in row and str(row[key]) != str(value) for key, value in identity.items())
                for row in score_rows + _rows(rates)
            )
            if malformed:
                output["warnings"].append(f"Identity mismatch ignored: {paradigm}/{heldout}/{condition}")
                continue
            for key, filename, initial in (
                ("scores", "session_scores.json", scores),
                ("rates", "transmission_ledger.json", rates),
                ("epochs", "epoch_audit.json", None),
                ("diagnostics", "calibration_diagnostics.json", None),
                ("fits", "fit_audit.json", None),
                ("prior_comparisons", "prior_pilot_comparison.json", None),
            ):
                for row in _rows(initial if initial is not None else _safe_json(marker.parent / filename, [])):
                    row = {**row, **identity}
                    if key in ("scores", "diagnostics"):
                        row.setdefault("calibration", PRIMARY_CALIBRATION)
                    output[key].append(row)
            completed_keys.add((paradigm, subject, condition))
            output["directories"].append(marker.parent)
        for marker in sorted((root / "folds").glob("**/failure.json")):
            info = _safe_json(marker)
            if not isinstance(info, dict) or info.get("run_hash") != current_hash:
                continue
            relative = marker.relative_to(root / "folds").parts
            if len(relative) not in (3, 4):
                continue
            try:
                paradigm, subject = relative[0], int(relative[1].removeprefix("heldout_"))
            except ValueError:
                continue
            condition = relative[2] if len(relative) == 4 else None
            if subject not in subjects or paradigm not in paradigms or (condition and condition not in conditions):
                continue
            if condition and (paradigm, subject, condition) in completed_keys:
                continue
            if not condition and all((paradigm, subject, name) in completed_keys for name in conditions):
                continue
            output["failures"].append({**info, "path": str(marker.relative_to(root))})
    fold_counts = [sum((paradigm, subject, condition) in completed_keys for condition in conditions)
                   for paradigm in paradigms for subject in subjects]
    expected_folds = len(subjects) * len(paradigms)
    expected_conditions = expected_folds * len(conditions)
    completed_folds = sum(count == len(conditions) for count in fold_counts) if conditions else 0
    output["status"] = {
        "run_hash": current_hash, "completed_folds": completed_folds, "expected_folds": expected_folds,
        "completed_conditions": len(completed_keys), "expected_conditions": expected_conditions,
        "conditions_per_fold": len(conditions), "partial_folds": sum(0 < count < len(conditions) for count in fold_counts),
        "complete": bool(current_hash and expected_conditions and len(completed_keys) == expected_conditions and not output["failures"]),
        "failures": output["failures"], "warnings": output["warnings"],
    }
    return experiment, config, subjects, paradigms, conditions, output


def _numeric_metrics(frame):
    metrics = []
    for column in frame.columns:
        if column in IDENTITY_COLUMNS or column.startswith("n_") or column in ("binary_positive_class",):
            continue
        values = frame[column].dropna()
        if len(values) and all(isinstance(value, (int, float, np.number, bool)) for value in values):
            metrics.append(column)
    return metrics


def _day_subject_means(frame, keys):
    if frame.empty or any(key not in frame for key in keys):
        return pd.DataFrame(columns=list(keys))
    metrics = _numeric_metrics(frame)
    if not metrics:
        return frame[list(keys)].drop_duplicates()
    # A duplicate diagnostic record cannot silently give one day extra weight.
    day_keys = list(keys) + (["session"] if "session" in frame and "session" not in keys else [])
    days = frame.groupby(day_keys, as_index=False, dropna=False)[metrics].mean()
    return days.groupby(list(keys), as_index=False, dropna=False)[metrics].mean()


def _mean_ci(values, rng, n_boot):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return None, None, None
    means = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    return float(values.mean()), float(np.quantile(means, .025)), float(np.quantile(means, .975))


def _summary(subjects, group_keys, rng, n_boot):
    rows = []
    if subjects.empty:
        return pd.DataFrame(columns=list(group_keys) + ["n_subjects"])
    metrics = _numeric_metrics(subjects)
    for group, frame in subjects.groupby(list(group_keys), sort=True, dropna=False):
        group = group if isinstance(group, tuple) else (group,)
        row = dict(zip(group_keys, group))
        row["n_subjects"] = int(frame.subject.nunique())
        for metric in metrics:
            mean, low, high = _mean_ci(frame[metric], rng, n_boot)
            row.update({metric: mean, f"{metric}_ci_low": low, f"{metric}_ci_high": high})
        rows.append(row)
    return pd.DataFrame(rows)


def _rate_summaries(rates):
    rows = []
    if rates.empty or any(key not in rates for key in ("paradigm", "configuration")):
        return pd.DataFrame(columns=["paradigm", "configuration", "measured_bps"])
    for (paradigm, condition), group in rates.groupby(["paradigm", "configuration"]):
        row = {"paradigm": paradigm, "configuration": condition}
        duration_key = "duration_seconds" if "duration_seconds" in group else "duration_s"
        if "stream_bytes" in group and duration_key in group and group[duration_key].sum() > 0:
            row["measured_bps"] = float(8 * group.stream_bytes.sum() / group[duration_key].sum())
        elif "measured_bps" in group:
            row["measured_bps"] = float(group.measured_bps.mean())
        if "clipping_count" in group and "quantized_values" in group:
            denominator = group.quantized_values.sum()
            row["clipping_fraction"] = float(group.clipping_count.sum() / denominator) if denominator else None
        for metric in ("nominal_payload_bps", "nmse_full_montage", "rmse_uv_full_montage",
                       "log_spectral_distance_db", "covariance_relative_frobenius",
                       "qstep_uv_min", "qstep_uv_median", "qstep_uv_max",
                       "taskband_nmse_full_montage", "taskband_nmse_retained", "taskband_rmse_uv",
                       "taskband_source_rms_uv_median", "qstep_to_taskband_rms_min",
                       "qstep_to_taskband_rms_median", "qstep_to_taskband_rms_max"):
            if metric in group:
                if "subject" in group:
                    row[metric] = float(group.groupby("subject")[metric].mean().mean())
                else:
                    row[metric] = float(group[metric].mean())
        spec = _spec(condition)
        row.update({"channels": spec.get("channels"), "encoded_sfreq": spec.get("sfreq"),
                    "bits_per_sample": spec.get("bits"), "precision": spec.get("precision", "float32" if condition.startswith("fp") or condition == "reference" else "int")})
        rows.append(row)
    return pd.DataFrame(rows)


def _ledger_scalars(frame):
    """Keep supplied channel dictionaries and add clearly named diagnostics."""
    frame = frame.copy()
    for source, target, reducers in (
        ("taskband_source_rms_uv", "taskband_source_rms_uv", ("median",)),
        ("qstep_to_taskband_rms", "qstep_to_taskband_rms", ("min", "median", "max")),
    ):
        if source not in frame:
            continue
        for reducer in reducers:
            def reduce_channels(value, operation=reducer):
                if not isinstance(value, dict):
                    return None
                values = [float(item) for item in value.values()
                          if isinstance(item, (int, float)) and math.isfinite(float(item))]
                if not values:
                    return None
                return float({"min": np.min, "median": np.median, "max": np.max}[operation](values))
            frame[f"{target}_{reducer}"] = frame[source].map(reduce_channels)
    return frame


def _paired_row(sessions, paradigm, first, second, rng, n_boot):
    row = {"paradigm": paradigm, "first_configuration": first, "second_configuration": second,
           "calibration": PRIMARY_CALIBRATION, "direction": "first minus second", "n_subjects": 0, "n_matched_sessions": 0}
    if sessions.empty or any(key not in sessions for key in ("subject", "session", "paradigm", "configuration", "calibration")):
        return row
    frame = sessions[(sessions.paradigm == paradigm) & (sessions.calibration == PRIMARY_CALIBRATION)]
    metrics = [metric for metric in ("ce_bits", "j_bits", "j_normalized", "accuracy", "balanced_accuracy", "auc") if metric in frame]
    if not metrics:
        return row
    days = frame.groupby(["subject", "session", "configuration"], as_index=False)[metrics].mean()
    first_days = days[days.configuration == first].drop(columns="configuration")
    second_days = days[days.configuration == second].drop(columns="configuration")
    paired = first_days.merge(second_days, on=["subject", "session"], suffixes=("_first", "_second"))
    if paired.empty:
        return row
    row["n_subjects"] = int(paired.subject.nunique())
    row["n_matched_sessions"] = len(paired)
    for metric in metrics:
        deltas = paired[f"{metric}_first"] - paired[f"{metric}_second"]
        subject_values = pd.DataFrame({"subject": paired.subject, "delta": deltas}).groupby("subject").delta.mean()
        mean, low, high = _mean_ci(subject_values, rng, n_boot)
        row.update({f"delta_{metric}": mean, f"delta_{metric}_ci_low": low,
                    f"delta_{metric}_ci_high": high, f"{metric}_n_subjects": int(subject_values.notna().sum())})
    return row


def _contrast_tables(sessions, paradigms, conditions, rng, n_boot):
    matched, factorial = [], []
    available = set(conditions)
    for paradigm in paradigms:
        for condition in conditions:
            if condition.startswith("q"):
                control = _spec(condition).get("control_name")
                if control in available:
                    row = _paired_row(sessions, paradigm, condition, control, rng, n_boot)
                    row.update({"configuration": condition, "float_control": control,
                                "interpretation": "Incremental quantization effect at fixed montage and sampling rate; positive delta_ce_bits is worse"})
                    matched.append(row)
        planned = []
        for channels in (4, 8, 16):
            for frequency in (125, 250):
                planned.append(("precision", f"q{channels:02d}_fs{frequency}_b16", f"q{channels:02d}_fs{frequency}_b08"))
            planned.append(("sampling_float", f"fp{channels:02d}_fs250", f"fp{channels:02d}_fs125"))
            for bits in (8, 16):
                planned.append(("sampling_quantized", f"q{channels:02d}_fs250_b{bits:02d}", f"q{channels:02d}_fs125_b{bits:02d}"))
        for lower, higher in ((4, 8), (8, 16)):
            for frequency in (125, 250):
                planned.append(("channels_float", f"fp{higher:02d}_fs{frequency}", f"fp{lower:02d}_fs{frequency}"))
                for bits in (8, 16):
                    planned.append(("channels_quantized", f"q{higher:02d}_fs{frequency}_b{bits:02d}", f"q{lower:02d}_fs{frequency}_b{bits:02d}"))
        for factor, first, second in planned:
            if first in available and second in available:
                row = _paired_row(sessions, paradigm, first, second, rng, n_boot)
                row.update({"factor": factor, "interpretation": "Exploratory paired conditional difference; payload rates may differ"})
                factorial.append(row)
    return pd.DataFrame(matched), pd.DataFrame(factorial)


def _reliability_points(diagnostic_rows):
    """Pool bin mass with equal-day, then equal-participant weights."""
    rows = []
    for record in diagnostic_rows:
        bins = record.get("reliability_toplabel_bins", record.get("reliability_bins", []))
        if isinstance(bins, dict):
            bins = bins.get("toplabel", bins.get("bins", []))
        if not isinstance(bins, list):
            continue
        for number, entry in enumerate(bins):
            if not isinstance(entry, dict):
                continue
            confidence = entry.get("mean_confidence", entry.get("mean_probability"))
            accuracy = entry.get("accuracy", entry.get("empirical_frequency"))
            weight = entry.get("weight", entry.get("n", 0))
            if confidence is None or accuracy is None or not weight:
                continue
            rows.append({key: record.get(key) for key in ("subject", "session", "paradigm", "configuration", "calibration")} | {
                "bin": number, "weight": float(weight), "confidence_mass": float(weight) * float(confidence),
                "accuracy_mass": float(weight) * float(accuracy)})
    if not rows:
        return []
    frame = pd.DataFrame(rows)
    identities = ["subject", "session", "paradigm", "configuration", "calibration"]
    # Count all represented days for an arm, including a day with an empty bin.
    days = pd.DataFrame(diagnostic_rows)
    if any(key not in days for key in identities):
        return []
    days = days[identities].drop_duplicates()
    day_counts = days.groupby(["subject", "paradigm", "configuration", "calibration"]).size().rename("days")
    frame = frame.merge(day_counts.reset_index(), on=["subject", "paradigm", "configuration", "calibration"])
    people = days.groupby(["paradigm", "configuration", "calibration"]).subject.nunique().rename("people")
    frame = frame.merge(people.reset_index(), on=["paradigm", "configuration", "calibration"])
    for key in ("weight", "confidence_mass", "accuracy_mass"):
        frame[key] = frame[key] / frame.days / frame.people
    result = []
    for group, values in frame.groupby(["paradigm", "configuration", "calibration", "bin"]):
        weight = float(values.weight.sum())
        result.append(dict(zip(["paradigm", "configuration", "calibration", "bin"], group)) | {
            "weight": weight, "mean_confidence": float(values.confidence_mass.sum() / weight),
            "accuracy": float(values.accuracy_mass.sum() / weight)})
    return result


def _write_csv(frame, path, default_columns):
    if frame.empty and not len(frame.columns):
        frame = pd.DataFrame(columns=default_columns)
    scalar = frame.copy()
    for column in scalar:
        if scalar[column].map(lambda value: isinstance(value, (dict, list, tuple))).any():
            scalar[column] = scalar[column].map(lambda value: json.dumps(_clean(value), separators=(",", ":")) if isinstance(value, (dict, list, tuple)) else value)
    scalar.to_csv(path, index=False)


def _table(frame, columns=None):
    if frame.empty:
        return "<p>No completed results available for this table.</p>"
    shown = frame if columns is None else frame[[column for column in columns if column in frame]]
    return shown.to_html(index=False, escape=True, border=0, float_format=lambda value: f"{value:.5g}")


def _save_plot(fig, path):
    import matplotlib.pyplot as plt
    fig.tight_layout()
    fig.savefig(path, dpi=145, bbox_inches="tight")
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=115, bbox_inches="tight")
    plt.close(fig)
    return '<img alt="Stage-2 diagnostic plot" src="data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode("ascii") + '">'


def _plots(root, summary, calibration_summary, reliability, paradigms, synthetic):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    panels = []
    note = "SYNTHETIC SOFTWARE CHECK — NOT EEG RESULTS" if synthetic else "Development experiment — conditional participant-bootstrap intervals"
    if not summary.empty and "calibration" in summary:
        primary = summary[summary.calibration == PRIMARY_CALIBRATION]
        present = [paradigm for paradigm in paradigms if paradigm in set(primary.paradigm)]
        if present and "measured_bps" in primary and "j_bits" in primary:
            fig, axes = plt.subplots(1, len(present), figsize=(5 * len(present), 4.3), squeeze=False)
            fig.suptitle(note, fontsize=10)
            for ax, paradigm in zip(axes[0], present):
                for _, row in primary[primary.paradigm == paradigm].iterrows():
                    if pd.isna(row.get("measured_bps")) or row.measured_bps <= 0 or pd.isna(row.get("j_bits")):
                        continue
                    condition = row.configuration
                    spec = _spec(condition)
                    color = {4: "#2563a5", 8: "#14856c", 16: "#8c59a1"}.get(spec.get("channels"), "#222222")
                    marker = "*" if condition == "reference" else ("s" if condition.startswith("fp") else ("o" if spec["bits"] == 8 else "^"))
                    ax.scatter(row.measured_bps / 1000, row.j_bits, marker=marker, s=75 if condition == "reference" else 43,
                               facecolors="none" if condition.startswith("fp") else color, edgecolors=color)
                    low, high = row.get("j_bits_ci_low"), row.get("j_bits_ci_high")
                    if low is not None and high is not None and np.isfinite([low, high]).all():
                        ax.errorbar(row.measured_bps / 1000, row.j_bits,
                                    yerr=[[max(0, row.j_bits - low)], [max(0, high - row.j_bits)]], color=color, alpha=.35)
                ax.set_xscale("log")
                ax.set_title(paradigm)
                ax.set_xlabel("Measured total kbit/s (log scale)")
                ax.set_ylabel("Predictive information (bits/decision)")
                ax.axhline(0, color="#777777", lw=.7)
            fig.text(.5, -.01, "Color: 4 / 8 / 16 channels. Open square: matched float32 control; circle: 8 bit; triangle: 16 bit; star: full reference.", ha="center", fontsize=8)
            panels.append(_save_plot(fig, figures / "stage2_rate_utility.png"))
    if not calibration_summary.empty and "j_normalized" in calibration_summary:
        focused = calibration_summary[calibration_summary.configuration.isin(FOCUS_CONDITIONS)]
        present = [paradigm for paradigm in paradigms if paradigm in set(focused.paradigm)]
        if present:
            fig, axes = plt.subplots(1, len(present), figsize=(5 * len(present), 4.3), squeeze=False)
            fig.suptitle(note, fontsize=10)
            for ax, paradigm in zip(axes[0], present):
                for condition in FOCUS_CONDITIONS:
                    subset = calibration_summary[(calibration_summary.paradigm == paradigm) & (calibration_summary.configuration == condition)]
                    if subset.empty:
                        continue
                    subset = subset.set_index("calibration").reindex(CALIBRATIONS)
                    ax.plot(range(4), subset.j_normalized, "o-", label=_label(condition), markersize=4)
                ax.set_title(paradigm)
                ax.set_xticks(range(4), ["OOF logistic", "OOF temperature", "10% prior mix", "Uncalibrated"], rotation=20, fontsize=8)
                ax.set_ylabel("Predictive information / label entropy")
                ax.axhline(0, color="#777777", lw=.7)
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(fontsize=7)
            panels.append(_save_plot(fig, figures / "stage2_calibration_sensitivity.png"))
    reliability_frame = pd.DataFrame(reliability)
    if not reliability_frame.empty:
        reference = reliability_frame[reliability_frame.configuration == "reference"]
        present = [paradigm for paradigm in paradigms if paradigm in set(reference.paradigm)]
        if present:
            fig, axes = plt.subplots(1, len(present), figsize=(5 * len(present), 4.3), squeeze=False)
            reliability_title = ("SYNTHETIC SOFTWARE CHECK — NOT EEG RESULTS\n" if synthetic else "Development experiment — ")
            fig.suptitle(reliability_title + "Reference reliability: equal-day, equal-person bin weights", fontsize=10)
            for ax, paradigm in zip(axes[0], present):
                ax.plot([0, 1], [0, 1], "--", color="#888888", lw=.8)
                for arm in CALIBRATIONS:
                    values = reference[(reference.paradigm == paradigm) & (reference.calibration == arm)].sort_values("bin")
                    if not values.empty:
                        ax.plot(values.mean_confidence, values.accuracy, "o-", label=arm, markersize=4)
                ax.set(xlim=(0, 1), ylim=(0, 1), title=paradigm, xlabel="Mean confidence", ylabel="Observed correctness")
                ax.legend(fontsize=7)
            panels.append(_save_plot(fig, figures / "stage2_reference_reliability.png"))
    return panels


def make_report(work_dir):
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    for name in (*GENERATED_TABLES, "paired_comparisons.csv"):
        (root / name).unlink(missing_ok=True)
    figures = root / "figures"
    if figures.exists():
        for path in figures.glob("stage2_*.png"):
            path.unlink()
    experiment, config, subjects, paradigms, conditions, loaded = _load_current(root)
    write_json(root / "completion_status.json", _clean(loaded["status"]))
    sessions = pd.DataFrame(loaded["scores"])
    rates = _ledger_scalars(pd.DataFrame(loaded["rates"]))
    diagnostics = pd.DataFrame(loaded["diagnostics"])
    subject_keys = ["subject", "paradigm", "configuration", "calibration"]
    subject_scores = _day_subject_means(sessions, subject_keys)
    rng = np.random.default_rng(int(config.get("seed", 20261103)))
    n_boot = max(100, int(config.get("bootstrap_resamples", 2000)))
    summary = _summary(subject_scores, ["paradigm", "configuration", "calibration"], rng, n_boot)
    rate_summary = _rate_summaries(rates)
    if not summary.empty and not rate_summary.empty:
        summary = summary.merge(rate_summary, on=["paradigm", "configuration"], how="left")
    # Scores remain available even when an optional diagnostics file is absent.
    diagnostic_subjects = _day_subject_means(diagnostics, subject_keys)
    combined = subject_scores.copy()
    if not diagnostic_subjects.empty:
        extra = [column for column in diagnostic_subjects if column not in combined or column in subject_keys]
        combined = combined.merge(diagnostic_subjects[extra], on=subject_keys, how="outer") if not combined.empty else diagnostic_subjects
    calibration_summary = _summary(combined, ["paradigm", "configuration", "calibration"], rng, n_boot)
    paired, factorial = _contrast_tables(sessions, paradigms, conditions, rng, n_boot)
    reliability = _reliability_points(loaded["diagnostics"])
    frames = {
        "session_scores.csv": sessions, "subject_scores.csv": subject_scores, "summary.csv": summary,
        "paired_float_controls.csv": paired, "factorial_contrasts.csv": factorial,
        "calibration_summary.csv": calibration_summary, "calibration_diagnostics.csv": diagnostics,
        "transmission_ledger.csv": rates, "epoch_audit.csv": pd.DataFrame(loaded["epochs"]).drop(columns=["kept_event_indices"], errors="ignore"),
        "fit_audit.csv": pd.DataFrame(loaded["fits"]),
        "prior_pilot_comparison.csv": pd.DataFrame(loaded["prior_comparisons"]),
    }
    for name, frame in frames.items():
        _write_csv(frame, root / name, ["subject", "session", "paradigm", "configuration", "calibration"])
    synthetic = experiment.get("data_kind") == "synthetic" or bool(config.get("allow_synthetic"))
    plots = _plots(root, summary, calibration_summary, reliability, paradigms, synthetic)
    status = loaded["status"]
    title = "SYNTHETIC SOFTWARE CHECK — NOT EEG RESULTS" if synthetic else "OpenBMI stage-2 development report"
    notices = [
        "This grid is an exploratory development experiment. Intervals resample participants conditional on fitted pipelines, are unadjusted, and do not include full training-set uncertainty.",
        "Primary results use logistic_oof. Temperature, fixed 10% prior mixing, and uncalibrated softmax are calibration sensitivity arms; they do not create additional participants or transmission streams.",
        "Days receive equal weight within a person, then people receive equal weight. Paired contrasts match person and day before averaging. Missing conditions are not filled from a previous run.",
        "Quantization contrasts compare each integer condition with its float32 control at the same montage and sampling rate. Float controls preserve those acquisition reductions and have their own measured rates.",
        "The reference is an exported float32 physical-unit representation, not the ADC word length. Actual stream bytes, framing, and padding determine reported rates; conditions span several payload budgets.",
        "Offline filters and one-second storage framing do not establish causal streaming latency. Interpolated electrodes were not observed by the encoder.",
        "J = protocol-prior entropy minus cross-entropy measures decoder-accessible predictive utility. MI uses prior 1/2, SSVEP 1/4, and ERP target 1/6. Negative values remain visible.",
        "ERP non-target majority accuracy is 83.33%. Use cross-entropy, AUC, and balanced accuracy alongside thresholded accuracy; this experiment has no character-level decoder.",
        "No formal noninferiority, population-wide individual preservation, universal optimum, or R95/minimum-rate claim is made by this report.",
    ]
    if not status["complete"]:
        notices.insert(0, "INCOMPLETE RUN: current completed conditions are shown immediately; comparisons use only matching completed participant/day pairs. Resume the same run to finish.")
    if synthetic:
        notices.insert(0, "Generated fixtures test software mechanics and cannot support EEG conclusions.")
    primary = summary[summary.calibration == PRIMARY_CALIBRATION] if not summary.empty else summary
    failure_text = "".join("<pre>" + html.escape(str(item.get("error", item))) + "</pre>" for item in loaded["failures"])
    baseline = _safe_json(root / "baseline_comparison.json")
    baseline_html = "<h2>Baseline comparison supplied by the run</h2><pre>" + html.escape(json.dumps(_clean(baseline), indent=2)) + "</pre>" if baseline is not None else ""
    reuse_audit = _safe_json(root / "cache_reuse_audit.json", {}) or {}
    reuse_table = pd.DataFrame([reuse_audit]) if isinstance(reuse_audit, dict) and reuse_audit else pd.DataFrame()
    prior_comparisons = pd.DataFrame(loaded["prior_comparisons"])
    if not prior_comparisons.empty:
        prior_comparisons = prior_comparisons[prior_comparisons.configuration.isin(FOCUS_CONDITIONS)]
    reuse_html = ("<details><summary>Cache reuse and original-pilot reproduction audit</summary>"
                  "<p>Cache reuse concerns source arrays and reference epochs. Stage-2 decoders and calibration are fitted for this experiment. "
                  "Original-pilot probability comparisons are eligible only when population, days, fixed settings and event alignment match.</p>"
                  + _table(reuse_table) + _table(prior_comparisons, ["paradigm", "subject", "configuration", "eligible", "alignment_matches", "max_absolute_probability_difference", "matches_within_1e_6", "reason"])
                  + "</details>")
    report = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(title)}</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;margin:0;padding:25px;color:#213449;background:#f1f4f7}}main{{max-width:1350px;margin:auto;background:white;padding:28px;border-radius:10px}}h1{{font-size:27px}}h2{{margin-top:30px}}table{{border-collapse:collapse;display:block;overflow:auto;font-size:12px;max-width:100%}}th,td{{padding:7px 9px;border-bottom:1px solid #dce3e9;text-align:left}}th{{background:#eaf0f5}}img{{width:100%;height:auto}}.notice{{border-left:5px solid #c68b27;background:#fff8e8;padding:12px 18px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f2f4f7;padding:12px}}details{{margin:16px 0}}</style></head><body><main>
<h1>{html.escape(title)}</h1><p>Completed conditions: {status['completed_conditions']}/{status['expected_conditions']} · Completed folds: {status['completed_folds']}/{status['expected_folds']} · Partial folds: {status['partial_folds']} · Configured conditions per fold: {len(conditions)}.</p>
<div class="notice"><ul>{''.join('<li>'+html.escape(note)+'</li>' for note in notices)}</ul></div>
<h2>Primary decoding and measured rates</h2>{_table(primary, ['paradigm','configuration','n_subjects','j_bits','j_bits_ci_low','j_bits_ci_high','ce_bits','balanced_accuracy','auc','measured_bps','nominal_payload_bps'])}
{''.join(plots)}
<h2>Incremental quantization against matched floating controls</h2><p>First condition minus matched float32 control. Positive excess cross-entropy is worse. Zero matched participants means the comparison is not yet available.</p>{_table(paired, ['paradigm','configuration','float_control','n_subjects','n_matched_sessions','delta_ce_bits','delta_ce_bits_ci_low','delta_ce_bits_ci_high','delta_j_normalized'])}
<details><summary>Factorial contrasts: precision, sampling, and channels</summary><p>Each contrast changes the stated factor. Its payload rate may also change; these are exploratory conditional comparisons.</p>{_table(factorial, ['paradigm','factor','first_configuration','second_configuration','n_subjects','delta_ce_bits','delta_ce_bits_ci_low','delta_ce_bits_ci_high','delta_j_normalized'])}</details>
<details><summary>Calibration diagnostics and decision thresholds</summary>{_table(calibration_summary, ['paradigm','configuration','calibration','n_subjects','j_bits','ce_bits','brier_protocol','ece_toplabel_10bins','confident_wrong_fraction_0_90','loss_bits_p99','balanced_accuracy_argmax','balanced_accuracy_balanced_prior'])}</details>
<details><summary>Signal, rate, and clipping diagnostics</summary><p>Task-band diagnostics use the run's fixed receiver filters and up to 32 uniformly sampled epochs. Quantization-step/RMS values summarize the retained-channel ratios; floating controls have no quantization step.</p>{_table(rate_summary)}</details>
{reuse_html}{baseline_html}<h2>Failures and incomplete payloads</h2>{failure_text or '<p>No current-hash failures recorded.</p>'}{''.join('<p>'+html.escape(warning)+'</p>' for warning in loaded['warnings'])}
<h2>Return bundle</h2><p>The results archive is <strong>bring_back_results.zip</strong>. It contains the current report, tables, test predictions, audits, configuration and source. Raw EEG/cache, streams, scratch files, fitted models, and OOF training scores are excluded.</p>
<p>Methods: <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC6501944/">OpenBMI study</a> · <a href="https://arxiv.org/abs/2002.10689">Usable information</a>.</p></main></body></html>"""
    path = root / "diagnostic_report.html"
    temp = path.with_suffix(".html.tmp")
    temp.write_text(report, encoding="utf-8")
    temp.replace(path)
    write_json(root / "report_summary.json", _clean({
        "data_kind": "synthetic" if synthetic else "real", **status,
        "conditions": conditions, "primary_calibration": PRIMARY_CALIBRATION,
        "summary": summary.to_dict("records"), "paired_float_controls": paired.to_dict("records"),
        "reliability": reliability, "cache_reuse_audit": reuse_audit,
        "prior_pilot_comparisons": loaded["prior_comparisons"], "method_qualifications": notices,
    }))
    logging.info("Stage-2 report written: %s", path)
    return path


def make_bundle(work_dir):
    """Bundle current condition outputs only, with test arrays but no models/OOF."""
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    _, _, _, _, _, loaded = _load_current(root)
    report_state = _safe_json(root / "report_summary.json", {}) or {}
    # A direct `bundle` invocation must not return numerical tables generated
    # before a new hash or additional condition completions became available.
    if (not (root / "diagnostic_report.html").exists()
            or report_state.get("run_hash") != loaded["status"]["run_hash"]
            or report_state.get("completed_conditions") != loaded["status"]["completed_conditions"]
            or report_state.get("failures") != loaded["status"]["failures"]):
        make_report(root)
    destination = root / "bring_back_results.zip"
    temp = root / "bring_back_results.zip.tmp"
    excluded_dirs = {"cache", "scratch", "streams", ".plot_cache", "__pycache__", ".pytest_cache"}
    ordinary_suffixes = {".json", ".csv", ".html", ".png", ".log", ".yaml", ".yml", ".txt"}
    files = []
    for path in root.iterdir():
        if path.is_file() and path.suffix.lower() in ordinary_suffixes and "oof" not in path.name.lower():
            if path.name == "failure.json" and (_safe_json(path, {}) or {}).get("run_hash") != loaded["status"]["run_hash"]:
                continue
            files.append(path)
    for directory in loaded["directories"]:
        for current, directories, names in os.walk(directory):
            directories[:] = [name for name in directories if name not in excluded_dirs]
            for name in names:
                path = Path(current) / name
                if "oof" in name.lower() or path.suffix.lower() == ".joblib":
                    continue
                if path.suffix.lower() in ordinary_suffixes or name == "predictions.npz":
                    files.append(path)
    for failure in loaded["failures"]:
        files.append(root / failure["path"])
    if (root / "figures").exists():
        files.extend((root / "figures").glob("stage2_*.png"))
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(set(files)):
            archive.write(path, arcname=path.relative_to(root).as_posix())
        package_dir = Path(__file__).resolve().parents[1]
        for name in ("README.md", "STAGE2_PROTOCOL.md", "START_HERE.txt", "bootstrap_windows.py",
                     "requirements.txt", "requirements-lock-py312.txt", "pyproject.toml"):
            path = package_dir / name
            if path.exists():
                archive.write(path, arcname="package_methods/" + name)
        for path in sorted((package_dir / "openbmi_pilot").glob("*.py")):
            archive.write(path, arcname="package_methods/openbmi_pilot/" + path.name)
        for path in sorted((package_dir / "configs").glob("*.yaml")):
            archive.write(path, arcname="package_methods/configs/" + path.name)
    temp.replace(destination)
    return destination
