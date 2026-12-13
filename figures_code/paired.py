"""Render paired utility at 8 kbit/s with a post hoc Holm adjustment across tasks."""

import csv
import json

from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np


panels = [
    ("A", "SSVEP", "SSVEP", "decision", 1, (-0.17, 1.25),
     [0, 0.3, 0.6, 0.9, 1.2], 1),
    ("B", "P300", "ERP", "flash", -1, (-0.094, 0.064),
     [-0.08, -0.04, 0, 0.04], 2),
    ("C", "MI", "MI", "decision", 1, None, None, 2),
]

positive = "#1C638C"
negative = "#A64C30"
ink = "#19283A"
subtle = "#506174"
line = "#7C8B99"
pale = "#DEE5EA"

style = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "mathtext.fontset": "dejavusans",
    "text.color": ink,
    "axes.labelcolor": ink,
    "axes.edgecolor": line,
    "xtick.color": subtle,
    "ytick.color": subtle,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
    "axes.unicode_minus": True,
}


def axis_number(x, digits):
    return "0" if x == 0 else f"{x:.{digits}f}".replace("-", "−")


def estimate_number(x, digits):
    return f"{x:+.{digits}f}".replace("-", "−")


def holm_two_sided(values_by_task):
    """Apply Holm to the three two-sided participant-level sign-flip tests."""
    differences = np.column_stack(list(values_by_task.values()))
    observed = np.abs(differences.mean(axis=0))
    tolerance = 16 * np.finfo(float).eps * np.maximum(1, observed)
    rng = np.random.default_rng(20261206)
    draws = 200_000
    exceedances = np.zeros(len(observed), dtype=int)
    for start in range(0, draws, 4096):
        count = min(4096, draws - start)
        signs = 2 * rng.integers(0, 2, size=(count, len(differences)), dtype=np.int8) - 1
        simulated = np.abs(signs @ differences / len(differences))
        exceedances += np.count_nonzero(simulated >= observed - tolerance, axis=0)
    p = (exceedances + 1) / (draws + 1)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return dict(zip(values_by_task, adjusted, strict=True))


def render(data_dir, output_dir):
    with (data_dir / "primary_subject_differences.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    inference = json.loads((data_dir / "primary_results.json").read_text(encoding="utf-8"))["tests"]

    with (data_dir / "subject_scores.csv").open(encoding="utf-8", newline="") as source:
        mi = {config: {} for config in ("q04_fs125_b16", "q08_fs125_b08")}
        for row in csv.DictReader(source):
            if row["paradigm"] == "MI" and row["calibration"] == "logistic_oof" and row["configuration"] in mi:
                mi[row["configuration"]][int(row["subject"])] = float(row["j_bits"])
    first, second = mi.values()
    assert set(first) == set(second) == set(range(11, 55))
    mi_values = np.array([first[participant] - second[participant] for participant in sorted(first)])
    with (data_dir / "secondary_paired_contrasts.csv").open(encoding="utf-8", newline="") as source:
        mi_contrast, = (row for row in csv.DictReader(source)
                        if (row["paradigm"], row["calibration"], row["first_configuration"], row["second_configuration"])
                        == ("MI", "logistic_oof", "q04_fs125_b16", "q08_fs125_b08"))

    values_by_task = {"MI": mi_values}
    for _, _, task, _, orientation, *_ in panels[:2]:
        matches = sorted((row for row in rows if row["paradigm"] == task),
                         key=lambda row: int(row["subject"]))
        assert [int(row["subject"]) for row in matches] == list(range(11, 55))
        values_by_task[task] = orientation * np.asarray([float(row["delta_j_bits"]) for row in matches])
    adjusted_p = holm_two_sided(values_by_task)

    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 3, figsize=(7.1, 3.65), sharey=True)
        fig.subplots_adjust(left=0.105, bottom=0.14, right=0.985, top=0.69, wspace=0.30)

        for ax, (letter, title, task, unit, orientation, limits, ticks, digits) in zip(axes, panels):
            if task == "MI":
                test = mi_contrast
            else:
                test = next(item for item in inference if item["paradigm"] == task)
            participant_values = values_by_task[task]
            assert len(participant_values) == int(test["n_subjects"]) == 44
            assert np.isclose(participant_values.mean(), orientation * float(test["delta_j_bits"]), atol=1e-14, rtol=0)
            a, b = "q04_fs125_b16", "q08_fs125_b08"
            assert (test["first_configuration"], test["second_configuration"]) == ((a, b) if orientation == 1 else (b, a))
            values = np.sort(participant_values)
            mean = orientation * float(test["delta_j_bits"])
            low, high = sorted(orientation * float(test[k]) for k in ("delta_j_bits_ci_low", "delta_j_bits_ci_high"))
            if limits is None:
                span = max(abs(values.min()), abs(values.max())) * 1.12
                limits = (-span, span)
            color = positive if mean > 0 else negative
            ranks = np.arange(1, len(values) + 1)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=pale, linewidth=0.45)
            ax.axvline(0, color=line, ls=(0, (2.3, 2.1)), lw=0.9)
            ax.scatter(values, ranks, c=np.where(values > 0, positive, negative), s=8.8, lw=0, zorder=3)
            ax.axhline(46, color=pale, lw=0.65)
            ax.errorbar(mean, 50, xerr=[[mean - low], [high - mean]], fmt="D", color=color,
                        markersize=5.4, elinewidth=1.55, capsize=3, capthick=1.2, zorder=4)

            ax.text(0, 1.205, letter, transform=ax.transAxes, ha="left", va="bottom",
                    fontweight="bold", fontsize=11.5)
            ax.text(0.125, 1.205, title, transform=ax.transAxes, ha="left", va="bottom",
                    fontweight="bold", fontsize=11.5)
            shown_digits = 3 if task == "SSVEP" else 4
            estimate = estimate_number(mean, shown_digits)
            interval = f"[{axis_number(low, shown_digits)}, {axis_number(high, shown_digits)}]"
            summary = f"Holm p = {adjusted_p[task]:.6f}"
            ax.text(0, 1.101, f"{estimate} {interval}", color=color, fontweight="bold",
                    transform=ax.transAxes, ha="left", va="bottom", fontsize=7.1)
            ax.text(0, 1.019, summary, color=subtle, transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=8.2)

            ax.set(xlim=limits, ylim=(-0.5, 53), yticks=[1, 11, 22, 33, 44],
                   xlabel=rf"$\Delta J$ (bits per {unit})")
            if ticks is None:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            else:
                ax.set_xticks(ticks)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _, d=digits: axis_number(x, d)))
            ax.tick_params(axis="x", length=3, width=0.6, pad=4)
            ax.tick_params(axis="y", length=0, pad=5)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_linewidth(0.65)

        axes[0].set_ylabel("Participant rank within task", labelpad=8)
        fig.text(0.545, 0.944, "4 channels × 16 bits minus 8 channels × 8 bits",
                 ha="center", va="center", fontsize=11, fontweight="semibold")
        fig.text(0.545, 0.893,
                 "Post hoc two-sided Holm tests across tasks  •  Positive favors A  •  Negative favors B",
                 ha="center", va="center", fontsize=8.1, color=subtle)
        fig.savefig(output_dir / "01_paired_8k.pdf", metadata={
            "Title": "Paired predictive utility at 8 kbit/s in OpenBMI",
            "Subject": "44 held-out participants with task-specific paired bootstrap intervals",
            "Creator": "Matplotlib",
            "CreationDate": None,
        })
        plt.close(fig)
