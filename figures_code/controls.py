"""Render Figures 4 and 5 from the matched and calibration contrast tables."""

import csv

from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter


A = "q04_fs125_b16"
B = "q08_fs125_b08"
CONFIGS = (
    (A, "4 ch · 125 Hz · 16 bit", "fp04_fs125"),
    (B, "8 ch · 125 Hz · 8 bit", "fp08_fs125"),
    ("q08_fs125_b16", "8 ch · 125 Hz · 16 bit", "fp08_fs125"),
    ("q08_fs250_b08", "8 ch · 250 Hz · 8 bit", "fp08_fs250"),
)
CALIBRATIONS = (
    ("logistic_oof", "Logistic OOF"),
    ("temperature_oof", "Temperature OOF"),
    ("prior_mix10", "Prior mix 10%"),
    ("uncalibrated_softmax", "Raw softmax"),
)
TASKS = (("SSVEP", "SSVEP"), ("ERP", "P300"), ("MI", "MI"))
BLUE, RUST = "#1C638C", "#A64C30"
INK, SUBTLE, LINE, PALE = "#19283A", "#506174", "#7C8B99", "#DEE5EA"
style = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": LINE,
    "xtick.color": SUBTLE,
    "ytick.color": SUBTLE,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
}

def read_table(data_dir, name):
    with (data_dir / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))

def extract(row, key, orientation=1):
    assert int(row["n_subjects"]) == 44
    estimate = orientation * float(row[key])
    lo, hi = sorted(orientation * float(row[key + suffix]) for suffix in ("_ci_low", "_ci_high"))
    assert lo <= estimate <= hi
    return estimate, lo, hi

def numeric(x, _):
    return "0" if x == 0 else f"{x:g}".replace("-", "−")

def panel(ax, limits, ticks, ylabel_values, show_labels=False):
    ax.set(xlim=limits, ylim=(3.5, -0.5), xticks=ticks)
    ax.set_yticks(range(4), labels=ylabel_values if show_labels else [""] * 4)
    ax.xaxis.set_major_formatter(FuncFormatter(numeric))
    ax.tick_params(axis="x", length=2.5, width=0.6, pad=3)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=PALE, linewidth=0.55)
    if limits[0] < 0 < limits[1]:
        ax.axvline(0, color=LINE, ls=(0, (2.2, 2.2)), lw=0.85)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.6)

def interval(ax, index, values, color, marker, hollow=False):
    mean, lo, hi = values
    ax.errorbar(
        mean, index, xerr=[[mean - lo], [hi - mean]], fmt=marker,
        color=color, markerfacecolor="white" if hollow else color,
        markeredgewidth=0.85, markersize=4.3, elinewidth=1.1,
        capsize=2.0, capthick=0.85, zorder=3,
    )

def label_panel(ax, letter, name=""):
    ax.set_title(f"{letter}  {name}".rstrip(), loc="left", fontsize=9.5, fontweight="bold", pad=6)

def save(fig, output_dir, filename, title):
    fig.savefig(output_dir / filename, metadata={
        "Title": title,
        "Subject": "OpenBMI confirmation cohort, 44 participants",
        "Creator": "Matplotlib",
        "CreationDate": None,
    })
    plt.close(fig)


def matched_controls(matched, output_dir):
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.52))
    fig.subplots_adjust(left=0.205, right=0.97, top=0.75, bottom=0.25, wspace=0.26)
    limits = [
        ((-0.34, 0.035), [-0.3, -0.2, -0.1, 0]),
        ((-0.0145, 0.0025), [-0.012, -0.006, 0]),
        ((-0.0205, 0.0157), [-0.02, -0.01, 0, 0.01]),
    ]
    for col, (ax, (task, title), (xlim, xticks)) in enumerate(zip(axes, TASKS, limits)):
        panel(ax, xlim, xticks, [row[1] for row in CONFIGS], show_labels=col == 0)
        ax.axhline(1.5, color=PALE, lw=0.6)
        label_panel(ax, chr(ord("A") + col), title)
        for y, (configuration, _, control) in enumerate(CONFIGS):
            row = matched[task, configuration]
            assert row["second_configuration"] == control
            low_precision = configuration.endswith("_b08")
            interval(
                ax, y, extract(row, "delta_j_bits"),
                RUST if low_precision else BLUE,
                "o" if low_precision else "s",
            )
    fig.text(0.205, 0.936, "Matched integer and floating-point representations",
             fontweight="semibold", fontsize=10.2, ha="left")
    fig.text(0.588, 0.095, r"Integer minus matched float $\Delta J$ (bits per decision or flash)",
             ha="center", fontsize=8.4)
    save(fig, output_dir, "04_matched_controls.pdf", "Utility difference relative to matched floating-point controls")


def calibration_sensitivity(paired, primary, reference, output_dir):
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.42))
    fig.subplots_adjust(left=0.20, right=0.97, top=0.831, bottom=0.12, wspace=0.27, hspace=0.72)
    paired_limits = [
        ((-0.033, 0.41), [0, 0.1, 0.2, 0.3, 0.4]),
        ((-0.027, 0.006), [-0.024, -0.012, 0]),
        ((-0.03, 0.035), [-0.03, 0, 0.03]),
    ]
    reference_limits = [
        ((0.54, 1.95), [0.6, 1.0, 1.4, 1.8]),
        ((0, 0.152), [0, 0.05, 0.1, 0.15]),
        ((-0.155, 0.145), [-0.15, 0, 0.15]),
    ]
    for row_index, parameters in enumerate((paired_limits, reference_limits)):
        for col, ((task, title), (xlim, xticks)) in enumerate(zip(TASKS, parameters)):
            ax = axes[row_index, col]
            panel(ax, xlim, xticks, [c[1] for c in CALIBRATIONS], show_labels=col == 0)
            ax.axhspan(-0.5, 0.5, color="#EEF3F7", lw=0, zorder=0)
            label_panel(ax, chr(ord("A") + 3 * row_index + col), title)
            for y, (calibration, _) in enumerate(CALIBRATIONS):
                if row_index == 0:
                    standard_row = paired[task, calibration]
                    assert (standard_row["first_configuration"], standard_row["second_configuration"]) == (A, B)
                    values = extract(standard_row, "delta_j_bits")
                    if y == 0 and task in primary:
                        exact_row = primary[task]
                        assert exact_row["calibration"] == calibration
                        orientation = -1 if task == "ERP" else 1
                        expected = (B, A) if orientation == -1 else (A, B)
                        assert (exact_row["first_configuration"], exact_row["second_configuration"]) == expected
                        exact = extract(exact_row, "delta_j_bits", orientation)
                        assert abs(values[0] - exact[0]) < 1e-14
                        values = exact
                else:
                    values = extract(reference[task, calibration], "j_bits")
                interval(ax, y, values, BLUE if y == 0 else SUBTLE, "D" if y == 0 else "o", y != 0)
    fig.text(0.20, 0.953, "8 kbit/s allocation contrast", fontsize=10.2, fontweight="semibold")
    fig.text(0.585, 0.490, r"4 ch × 16 bit minus 8 ch × 8 bit $\Delta J$ (bits per decision or flash)",
             ha="center", fontsize=8.4)
    fig.text(0.20, 0.438, "Native-reference utility", fontsize=10.2, fontweight="semibold")
    fig.text(0.585, 0.052, r"Native-reference $J$ (bits per decision or flash)", ha="center", fontsize=8.4)
    save(fig, output_dir, "05_calibration_sensitivity.pdf", "Sensitivity of predictive utility to four fixed probability mappings")


def render(data_dir, output_dir):
    matched = {
        (r["paradigm"], r["first_configuration"]): r
        for r in read_table(data_dir, "matched_float_controls.csv")
        if r["calibration"] == "logistic_oof"
    }
    paired = {
        (r["paradigm"], r["calibration"]): r
        for r in read_table(data_dir, "secondary_paired_contrasts.csv")
        if r["contrast"] == "8k_allocation_precision_minus_channels"
    }
    primary = {
        r["paradigm"]: r for r in read_table(data_dir, "primary_confirmatory_tests.csv")
    }
    reference = {
        (r["paradigm"], r["calibration"]): r
        for r in read_table(data_dir, "summary.csv")
        if r["configuration"] == "reference"
    }
    with plt.rc_context(style):
        matched_controls(matched, output_dir)
        calibration_sensitivity(paired, primary, reference, output_dir)
