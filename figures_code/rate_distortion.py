"""Render Figures 2 and 3 from the summary and participant confirmation tables."""

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator
import numpy as np
import pandas as pd


ink, muted, spine, grid = "#19283A", "#506174", "#7C8B99", "#DEE5EA"
blue, rust, purple, green = "#1C638C", "#A64C30", "#795685", "#2D7A6E"
style = {
    "font.family": "DejaVu Sans", "font.size": 8.2, "mathtext.fontset": "dejavusans",
    "text.color": ink, "axes.labelcolor": ink, "axes.edgecolor": spine,
    "xtick.color": muted, "ytick.color": muted, "axes.axisbelow": True,
    "pdf.fonttype": 42, "savefig.facecolor": "white", "axes.unicode_minus": True,
}

def polish(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(0.6)
    ax.tick_params(length=2.7, width=0.6, pad=3)

def save(fig, output_dir, stem, title):
    fig.savefig(output_dir / f"{stem}.pdf", metadata={
        "Title": title, "Creator": "Matplotlib", "CreationDate": None,
    })
    plt.close(fig)

# Display offsets separate exact-rate ties. Dashed guides mark the measured rate.
conditions = {
    "q04_fs125_b16": ("4 ch / 125 Hz / 16 bit", "D", blue, blue, -0.07),
    "q08_fs125_b08": ("8 ch / 125 Hz / 8 bit", "o", rust, rust, 0.07),
    "q08_fs125_b16": ("8 ch / 125 Hz / 16 bit", "s", purple, purple, -0.10),
    "q08_fs250_b08": ("8 ch / 250 Hz / 8 bit", "P", green, green, 0.10),
    "fp04_fs125": ("4 ch / 125 Hz / float32", "v", muted, "white", 0),
    "fp08_fs125": ("8 ch / 125 Hz / float32", "s", muted, "white", 0),
    "fp08_fs250": ("8 ch / 250 Hz / float32", "^", muted, "white", 0),
    "reference": ("62 ch / 1 kHz / float32", "X", ink, ink, 0),
}
tasks = [("SSVEP", "SSVEP", "bits per decision"),
         ("ERP", "P300", "bits per flash"),
         ("MI", "MI", "bits per decision")]

def rate_utility(summary, output_dir):
    fig, axes = plt.subplots(3, 1, figsize=(7.1, 5.65), sharex=True)
    fig.subplots_adjust(left=0.113, bottom=0.088, right=0.975, top=0.775, hspace=0.43)
    handles = [
        Line2D([], [], marker=m, markersize=5.8, markeredgecolor=c, markerfacecolor=f,
               linestyle="none", label=label)
        for label, m, c, f, _ in conditions.values()
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.961), ncol=2,
               frameon=False, handletextpad=0.5, columnspacing=1.8, borderaxespad=0)
    fig.text(0.544, 0.827, "Dashed guides mark measured rates for offset symbols",
             ha="center", va="center", color=muted, fontsize=7.8)
    rates = [8, 16, 32, 64, 128, 256, 512, 1024, 2048]
    for idx, (ax, (task, title, unit)) in enumerate(zip(axes, tasks)):
        rows = summary[summary.paradigm == task].set_index("configuration")
        assert set(rows.index) == set(conditions)
        assert rows.n_subjects.eq(44).all()
        tied_rates = (("q04_fs125_b16", "q08_fs125_b08"),
                      ("q08_fs125_b16", "q08_fs250_b08", "fp04_fs125"))
        for family in tied_rates:
            assert rows.loc[list(family), "measured_bps"].nunique() == 1
        ax.set_xscale("log", base=2)
        ax.set_xlim(6.5, 2520)
        ax.xaxis.set_major_locator(FixedLocator(rates))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(axis="both", color=grid, linewidth=0.5)
        for family in tied_rates:
            rate = rows.loc[family[0], "measured_bps"] / 1000
            ax.axvline(rate, color=spine, lw=0.8, ls=(0, (2.0, 2.0)), zorder=2)
        ax.set_ylabel(f"$J$ ({unit})", labelpad=7)
        ax.set_title(f"{chr(65 + idx)}  {title}", loc="left", fontweight="bold", fontsize=9.5, pad=4)
        for condition, (_, marker, color, face, offset) in conditions.items():
            item = rows.loc[condition]
            x = item.measured_bps / 1000
            y = item.j_bits
            ax.errorbar(x * 2**offset, y, yerr=[[y-item.j_bits_ci_low], [item.j_bits_ci_high-y]],
                        fmt=marker, color=color, markerfacecolor=face, markeredgewidth=0.9,
                        markersize=5.2, capsize=2.1, capthick=0.75, elinewidth=0.8,
                        zorder=4 if condition.startswith("q") else 3)
        ax.margins(y=0.15)
        polish(ax)
    axes[-1].set_xlabel("Measured codec rate (kbit/s, logarithmic scale)", labelpad=5)
    save(fig, output_dir, "02_rate_utility", "Measured codec rate and predictive utility across the OpenBMI confirmation panel")

a, b = "q04_fs125_b16", "q08_fs125_b08"
metrics = [
    ("nmse_full_montage", "Native-grid NMSE"),
    ("taskband_nmse_full_montage", "Task-band NMSE"),
    ("covariance_relative_frobenius", "Covariance error"),
]

def distortion_utility(summary, ledger, scores, output_dir):
    fig, axes = plt.subplots(3, 3, figsize=(7.1, 5.6), sharey="row")
    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.103, top=0.80, hspace=0.53, wspace=0.23)
    fig.text(0.55, 0.957, "4 channels × 16 bits minus 8 channels × 8 bits",
             ha="center", va="center", fontsize=10.4, fontweight="semibold")
    fig.text(0.55, 0.913, "Positive distortion difference = greater error for A (4 ch × 16 bit)",
             ha="center", va="center", color=muted)
    fig.text(0.55, 0.875, "All errors use the same 62 channels · Axis scales differ by metric and task",
             ha="center", va="center", color=muted)
    fig.text(0.55, 0.036, "Δ reconstruction distortion", ha="center", va="center", fontsize=8.7)
    for row, (task, title, unit) in enumerate(tasks):
        ss = scores[scores.paradigm.eq(task) & scores.configuration.isin([a, b])]
        wide = ss.pivot(index="subject", columns="configuration", values="j_bits")
        assert set(wide.index) == set(range(11, 55))
        delta_j = (wide[a] - wide[b]).to_numpy()
        ll = ledger[ledger.paradigm.eq(task) & ledger.configuration.isin([a, b])]
        assert ll.groupby(["subject", "configuration"]).size().eq(2).all()
        for col, (key, label) in enumerate(metrics):
            ax = axes[row, col]
            dd = ll.groupby(["subject", "configuration"])[key].mean().unstack("configuration")
            assert dd.index.equals(wide.index)
            delta_d = (dd[a] - dd[b]).to_numpy()
            assert np.isfinite(delta_d).all()
            estimate = summary[summary.paradigm.eq(task)].set_index("configuration")[key]
            assert np.isclose(delta_d.mean(), estimate[a] - estimate[b])
            ax.axhline(0, color=spine, lw=0.7, ls=(0, (2.4, 2.4)))
            ax.axvline(0, color=spine, lw=0.7, ls=(0, (2.4, 2.4)))
            ax.scatter(delta_d, delta_j, c=np.where(delta_j > 0, blue, rust), s=13,
                       linewidths=0, alpha=0.72, zorder=3)
            ax.scatter(delta_d.mean(), delta_j.mean(), c=ink, edgecolors="white", s=49,
                       marker="D", linewidth=0.75, zorder=4)
            ax.margins(0.10)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.set_title(f"{chr(65 + row * 3 + col)}  {label}", loc="left",
                         fontweight="bold", fontsize=8.3, pad=4)
            if col == 0:
                ax.set_ylabel(f"{title} Δ$J$ ({unit})", labelpad=6)
            else:
                ax.tick_params(axis="y", length=0)
            polish(ax)
    save(fig, output_dir, "03_distortion_utility", "Paired reconstruction distortion and utility at an 8 kbit/s payload")

def render(data_dir, output_dir):
    summary = pd.read_csv(data_dir / "summary.csv").query("calibration == 'logistic_oof'")
    ledger = pd.read_csv(data_dir / "transmission_ledger.csv")
    scores = pd.read_csv(data_dir / "subject_scores.csv").query("calibration == 'logistic_oof'")
    with plt.rc_context(style):
        rate_utility(summary, output_dir)
        distortion_utility(summary, ledger, scores, output_dir)
