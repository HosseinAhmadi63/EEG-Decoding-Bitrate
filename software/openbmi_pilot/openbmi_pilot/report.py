"""Self-contained HTML diagnostics and a compact, raw-data-free return bundle."""
from __future__ import annotations

import base64
import html
import io
import json
import logging
import platform
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .io_utils import read_json, write_json

LABELS = {"reference": "Reference", "spatial_16ch_125hz_8bit": "16 ch / 125 Hz / 8 bit",
          "temporal_8ch_250hz_8bit": "8 ch / 250 Hz / 8 bit",
          "precision_4ch_250hz_16bit": "4 ch / 250 Hz / 16 bit"}


def _mean_ci(values, rng, n_boot):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return None, None, None
    means = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    return float(values.mean()), float(np.quantile(means, .025)), float(np.quantile(means, .975))


def _table(frame, columns=None):
    if frame.empty:
        return "<p>No completed results yet.</p>"
    table = frame if columns is None else frame[[c for c in columns if c in frame]]
    return table.to_html(index=False, border=0, float_format=lambda x: f"{x:.5g}", escape=True)


def _plot(fig, path):
    import matplotlib.pyplot as plt
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return '<img alt="Diagnostic plot" src="data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode() + '">'


def make_report(work_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    # A failed/new run must never inherit numerical outputs from an older run.
    for filename in ["session_scores.csv", "subject_scores.csv", "transmission_ledger.csv", "epoch_audit.csv",
                     "summary.csv", "paired_comparisons.csv"]:
        (root / filename).unlink(missing_ok=True)
    for filename in ["predictive_information.png", "paired_logloss_change.png", "rate_and_clipping.png"]:
        (root / "figures" / filename).unlink(missing_ok=True)
    experiment = read_json(root / "experiment.json") if (root / "experiment.json").exists() else {}
    config = read_json(root / "config_resolved.json") if (root / "config_resolved.json").exists() else {}
    synthetic = experiment.get("data_kind") == "synthetic" or config.get("allow_synthetic", False)
    figure_note = "SYNTHETIC SOFTWARE CHECK — NOT EEG RESULTS" if synthetic else "OpenBMI pilot — participant bootstrap intervals"
    expected_hash = experiment.get("run_hash")
    session_rows, rates, epoch_rows, completed = [], [], [], []
    failures = []
    for marker in sorted((root / "folds").glob("*/*/complete.json")):
        info = read_json(marker)
        if info.get("run_hash") != expected_hash:
            continue
        completed.append(info)
        session_rows.extend(read_json(marker.parent / "session_scores.json"))
        rates.extend(read_json(marker.parent / "transmission_ledger.json"))
        epoch_rows.extend(read_json(marker.parent / "epoch_audit.json"))
    for marker in sorted((root / "folds").glob("*/*/failure.json")):
        info = read_json(marker)
        if info.get("run_hash") == expected_hash:
            failures.append(info)
    write_json(root / "completion_status.json", {"completed_folds": len(completed),
        "expected_folds": experiment.get("expected_folds"), "failures": failures,
        "complete": len(completed) == experiment.get("expected_folds") and not failures})
    frame = pd.DataFrame(session_rows)
    rate_frame = pd.DataFrame(rates)
    epoch_frame = pd.DataFrame(epoch_rows)
    if not frame.empty:
        scalar_frame = frame.drop(columns=["protocol_prior", "observed_prior", "class_ce_bits"], errors="ignore")
        scalar_frame.to_csv(root / "session_scores.csv", index=False)
    if not rate_frame.empty:
        rate_frame.drop(columns=["fit_subjects"], errors="ignore").to_csv(root / "transmission_ledger.csv", index=False)
    if not epoch_frame.empty:
        epoch_frame.drop(columns=["kept_event_indices"], errors="ignore").to_csv(root / "epoch_audit.csv", index=False)
    metrics = ["accuracy", "balanced_accuracy", "ce_bits", "j_bits", "h_bits", "j_normalized", "auc"]
    rng = np.random.default_rng(int(config.get("seed", 20261103)))
    n_boot = max(100, int(config.get("bootstrap_resamples", 2000)))
    summary_rows, paired_rows = [], []
    subject_frame = pd.DataFrame()
    if not frame.empty:
        subject_frame = frame.groupby(["subject", "paradigm", "configuration"], as_index=False)[metrics].mean()
        subject_frame.to_csv(root / "subject_scores.csv", index=False)
        for (paradigm, condition), group in subject_frame.groupby(["paradigm", "configuration"]):
            row = {"paradigm": paradigm, "configuration": condition, "n_subjects": len(group)}
            for metric in metrics:
                mean, lower, upper = _mean_ci(group[metric], rng, n_boot)
                row[metric], row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = mean, lower, upper
            if not rate_frame.empty:
                subset = rate_frame[(rate_frame.paradigm == paradigm) & (rate_frame.configuration == condition)]
                if len(subset):
                    row["measured_bps"] = float(subset.stream_bytes.sum() * 8 / subset.duration_seconds.sum())
                    row["nominal_payload_bps"] = float(subset.nominal_payload_bps.mean())
                    row["clipping_fraction"] = float(subset.clipping_count.sum() / max(1, subset.quantized_values.sum()))
                    for key in ["nmse_full_montage", "rmse_uv_full_montage", "log_spectral_distance_db", "covariance_relative_frobenius"]:
                        if key in subset:
                            row[key] = float(subset[key].mean())
            summary_rows.append(row)
        for paradigm, group in subject_frame.groupby("paradigm"):
            reference = group[group.configuration == "reference"].set_index("subject")
            for condition in [c for c in config.get("configurations", LABELS) if c != "reference"]:
                candidate = group[group.configuration == condition].set_index("subject")
                common = reference.index.intersection(candidate.index)
                if len(common) == 0:
                    continue
                ref, compressed = reference.loc[common], candidate.loc[common]
                delta = compressed.ce_bits.to_numpy() - ref.ce_bits.to_numpy()
                mean, lower, upper = _mean_ci(delta, rng, n_boot)
                margin = compressed.j_bits.to_numpy() - .95 * ref.j_bits.to_numpy()
                m_mean, m_lower, m_upper = _mean_ci(margin, rng, n_boot)
                ref_mean, ref_lower, _ = _mean_ci(ref.j_bits, rng, n_boot)
                reliable = bool(ref_lower is not None and ref_lower > 0)
                paired_rows.append({"paradigm": paradigm, "configuration": condition, "n_subjects": len(common),
                    "delta_ce_bits": mean, "delta_ce_ci_low": lower, "delta_ce_ci_high": upper,
                    "margin95_bits": m_mean, "margin95_ci_low": m_lower, "margin95_ci_high": m_upper,
                    "reference_j_bits": ref_mean, "baseline_information_clearly_positive": reliable,
                    "retention_ratio_of_means": float(compressed.j_bits.mean() / ref_mean) if reliable else None,
                    "interpretation": "pilot diagnostic only; no formal noninferiority or minimum-rate claim"})
    summary = pd.DataFrame(summary_rows)
    paired = pd.DataFrame(paired_rows)
    summary.to_csv(root / "summary.csv", index=False)
    paired.to_csv(root / "paired_comparisons.csv", index=False)
    plot_html = []
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    paradigms = [p for p in config.get("paradigms", []) if not summary.empty and p in set(summary.paradigm)]
    conditions = list(config.get("configurations", LABELS))
    if paradigms:
        fig, axes = plt.subplots(1, len(paradigms), figsize=(5 * len(paradigms), 4.4), squeeze=False)
        fig.suptitle(figure_note, fontsize=11)
        for ax, paradigm in zip(axes[0], paradigms):
            sub = summary[summary.paradigm == paradigm].set_index("configuration").reindex(conditions)
            ys = sub.j_bits.to_numpy(dtype=float)
            err = np.vstack([np.maximum(0, ys - sub.j_bits_ci_low), np.maximum(0, sub.j_bits_ci_high - ys)])
            ax.bar(np.arange(len(conditions)), ys, yerr=err, capsize=3, color=["#304b66", "#239182", "#cc9245", "#9670ab"][:len(conditions)])
            ax.axhline(0, color="black", linewidth=.8)
            ax.set_xticks(np.arange(len(conditions)), [LABELS.get(c, c).replace(" / ", "\n") for c in conditions], fontsize=8)
            ax.set_title(paradigm)
            ax.set_ylabel("Predictive information (bits/decision)")
        plot_html.append(_plot(fig, figures / "predictive_information.png"))
        if not paired.empty:
            fig, axes = plt.subplots(1, len(paradigms), figsize=(5 * len(paradigms), 4.4), squeeze=False)
            fig.suptitle(figure_note, fontsize=11)
            for ax, paradigm in zip(axes[0], paradigms):
                sub = paired[paired.paradigm == paradigm]
                ys = sub.delta_ce_bits.to_numpy()
                err = np.vstack([np.maximum(0, ys - sub.delta_ce_ci_low), np.maximum(0, sub.delta_ce_ci_high - ys)])
                ax.errorbar(np.arange(len(sub)), ys, yerr=err, fmt="o", capsize=4, color="#304b66")
                ax.axhline(0, color="black", linestyle="--", linewidth=.8)
                ax.set_xticks(np.arange(len(sub)), [LABELS[c].replace(" / ", "\n") for c in sub.configuration], fontsize=8)
                ax.set_title(paradigm)
                ax.set_ylabel("Excess cross-entropy (bits; lower is better)")
            plot_html.append(_plot(fig, figures / "paired_logloss_change.png"))
        compressed = summary[summary.configuration != "reference"]
        if len(compressed):
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
            fig.suptitle("SYNTHETIC SOFTWARE CHECK — NOT EEG RESULTS" if synthetic else "OpenBMI pilot — measured rates and clipping", fontsize=11)
            for paradigm in paradigms:
                sub = compressed[compressed.paradigm == paradigm]
                axes[0].plot([LABELS[c] for c in sub.configuration], sub.measured_bps / 1000, "o-", label=paradigm)
                axes[1].plot([LABELS[c] for c in sub.configuration], sub.clipping_fraction * 100, "o-", label=paradigm)
            axes[0].axhline(16, color="black", linestyle="--", linewidth=.8, label="16 kbit/s sample payload")
            axes[0].set_ylabel("Measured total kbit/s")
            axes[1].set_ylabel("Clipped quantizer inputs (%)")
            for ax in axes:
                ax.tick_params(axis="x", labelrotation=15, labelsize=8)
                ax.legend(fontsize=8)
            plot_html.append(_plot(fig, figures / "rate_and_clipping.png"))
    audit = read_json(root / "data_audit.json") if (root / "data_audit.json").exists() else []
    audit_frame = pd.DataFrame(audit)
    synthetic = experiment.get("data_kind") == "synthetic" or config.get("allow_synthetic", False)
    title = "SYNTHETIC SOFTWARE CHECK — NOT EEG RESULTS" if synthetic else "OpenBMI pilot diagnostic report"
    expected_folds = experiment.get("expected_folds", "unknown")
    notices = [
        "This is a fixed-setting feasibility pilot, not a preregistered confirmatory analysis.",
        "Each outer test participant is excluded from quantizer and decoder fitting. Inner subject folds generate decision scores for probability calibration; quantizer ranges use the outer training set. No full nested rate/hyperparameter search is performed.",
        "The reference is the loader's float32 physical-unit representation; exported numeric precision is not ADC precision.",
        "All anti-alias and receiver filters are offline/zero-phase. One-second storage blocks do not establish causal streaming latency.",
        "All three compressed conditions have 16,000 bit/s complete-block sample payload. Measured totals include file metadata, framing and final-block padding.",
        "Spatial reconstruction uses fixed template coordinates and inverse-distance interpolation. Missing channels are reconstructed; they were not observed by the encoder.",
        "ERP uses xDAWN-style target-average spatial filters and shrinkage LDA without continuous-overlap correction. There is no character-level decoder in this pilot.",
        "Information scores use the protocol prior (MI1/2, SSVEP1/4, ERP target1/6) and class-stratified scoring. People and days receive equal weight.",
        "Intervals resample paired participants conditional on fitted pipelines; they do not capture full training-set uncertainty. Only one compressed payload budget is tested, so R95 cannot be estimated.",
    ]
    if synthetic:
        notices.insert(0, "All signals in this report are generated fixtures. They verify software mechanics and cannot support neuroscience conclusions.")
    if len(completed) != expected_folds:
        notices.insert(0, "INCOMPLETE RUN: interpret only completed folds. Rerun the same command to resume; inspect any failure messages.")
    failures_html = "".join("<pre>" + html.escape(f["error"]) + "</pre>" for f in failures)
    previews = []
    for info in completed:
        directory = root / "folds" / info["paradigm"] / f"heldout_{info['held_out']:02d}"
        for condition in conditions:
            path = directory / condition / "waveform_preview.png"
            if path.exists():
                encoded = base64.b64encode(path.read_bytes()).decode()
                caption = html.escape(f"{info['paradigm']} — {LABELS.get(condition, condition)}")
                previews.append(f'<details><summary>{caption}</summary><img alt="Representative waveform reconstruction" src="data:image/png;base64,{encoded}"></details>')
    document = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title><style>
body{{font:16px/1.55 system-ui,sans-serif;color:#213449;background:#f2f5f8;margin:0;padding:30px}}
main{{max-width:1250px;margin:auto;background:white;padding:32px;border-radius:12px}}h1{{font-size:28px}}h2{{margin-top:34px}}
table{{border-collapse:collapse;display:block;overflow:auto;font-size:13px;max-width:100%}}th,td{{padding:8px 12px;border-bottom:1px solid #dce3e9;text-align:left}}th{{background:#eaf0f5}}
img{{width:100%;height:auto}}.notice{{border-left:5px solid #ca8c2d;background:#fff8e8;padding:15px 20px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f1f3f5;padding:12px}}code{{font-size:13px}}
</style><main><h1>{html.escape(title)}</h1><p>Generated {datetime.now(timezone.utc).isoformat()} · Completed folds: {len(completed)}/{expected_folds}</p>
<div class="notice"><ul>{''.join('<li>'+html.escape(n)+'</li>' for n in notices)}</ul></div>
<h2>Predictive information and decoding</h2>{_table(summary, ['paradigm','configuration','n_subjects','j_bits','j_bits_ci_low','j_bits_ci_high','ce_bits','balanced_accuracy','auc','measured_bps'])}
{''.join(plot_html)}
<h2>Paired changes from the reference</h2><p>Positive excess cross-entropy means worse predictions. Retention ratios are withheld when baseline information is not clearly positive. The 95% margin is descriptive only.</p>
{_table(paired, ['paradigm','configuration','n_subjects','delta_ce_bits','delta_ce_ci_low','delta_ce_ci_high','reference_j_bits','retention_ratio_of_means','margin95_bits','margin95_ci_low','margin95_ci_high'])}
<h2>Signal and rate diagnostics</h2>{_table(summary, ['paradigm','configuration','nominal_payload_bps','measured_bps','clipping_fraction','nmse_full_montage','rmse_uv_full_montage','log_spectral_distance_db','covariance_relative_frobenius'])}
<p>Waveform metrics use the full common montage. Spectral and covariance diagnostics use bounded samples of each run, as recorded in the detailed ledger.</p>
<h2>Representative reconstructions</h2><p>Expand a panel to compare a retained electrode and an omitted electrode in the first held-out participant. These native-signal snippets are visual checks, not averaged task responses.</p>{''.join(previews) or '<p>No waveform previews available in completed folds.</p>'}
<h2>Source-data audit</h2>{_table(audit_frame, ['subject','session','paradigm','n_channels','sampling_hz','duration_seconds','n_events','data_kind','event_index_base'])}
<h2>Failures</h2>{failures_html or '<p>No recorded fold failures.</p>'}
<h2>Results archive</h2><p>The results archive is <strong>bring_back_results.zip</strong>. It contains this report, numerical tables, held-out prediction arrays, fit/quantizer audits, configuration, environment and logs. Raw EEG, raw caches and streams are excluded.</p>
<h2>Sources and method details</h2><p><a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC6501944/">OpenBMI study</a> · <a href="https://gigadb.org/dataset/100542">Original release</a> · <a href="https://moabb.neurotechx.com/docs/generated/moabb.datasets.Lee2019_MI.html">Offline-label caveat</a> · <a href="https://arxiv.org/abs/2002.10689">Usable information</a></p>
<p>Full fixed method settings are in the package README, source and per-fold fit audits. No task labels are transmitted to the decoder as compression side information.</p></main></html>"""
    (root / "diagnostic_report.html").write_text(document, encoding="utf-8")
    write_json(root / "report_summary.json", {"data_kind": "synthetic" if synthetic else "real",
        "completed_folds": len(completed), "expected_folds": expected_folds,
        "summary": [{k: (None if pd.isna(v) else v) for k, v in row.items()} for row in summary.to_dict("records")],
        "method_qualifications": notices})
    logging.info("Report written: %s", root / "diagnostic_report.html")
    return root / "diagnostic_report.html"


def make_bundle(work_dir):
    root = Path(work_dir)
    destination = root / "bring_back_results.zip"
    temp = root / "bring_back_results.zip.tmp"
    allowed_suffixes = {".json", ".csv", ".html", ".png", ".npz", ".log", ".yaml", ".txt"}
    experiment = read_json(root / "experiment.json") if (root / "experiment.json").exists() else {}
    current_hash = experiment.get("run_hash")
    current_folds = {p.parent for p in (root / "folds").glob("*/*/complete.json")
                     if read_json(p).get("run_hash") == current_hash}
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(root.rglob("*")):
            relative = path.relative_to(root)
            if not path.is_file() or any(part in {"cache", "streams", ".plot_cache"} for part in relative.parts):
                continue
            if path.suffix not in allowed_suffixes:
                continue
            if relative.parts and relative.parts[0] == "folds":
                fold_dir = root.joinpath(*relative.parts[:3])
                if fold_dir not in current_folds:
                    if path.name != "failure.json" or read_json(path).get("run_hash") != current_hash:
                        continue
            archive.write(path, arcname=str(relative))
        package_dir = Path(__file__).resolve().parents[1]
        for filename in ["README.md", "requirements.txt", "requirements-lock-py312.txt", "pyproject.toml"]:
            path = package_dir / filename
            if path.exists():
                archive.write(path, arcname="package_methods/" + filename)
        for path in sorted((package_dir / "openbmi_pilot").glob("*.py")):
            archive.write(path, arcname="package_methods/openbmi_pilot/" + path.name)
    temp.replace(destination)
    return destination
