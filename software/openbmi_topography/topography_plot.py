"""Render the two descriptive scalp-figure grids from aggregate feature rows."""

from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
import mne
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator


# Keep the float control beside its comparable coded settings in the supplement.
CONFIGURATIONS = {
    "reference": ("Native", "62 ch · 1,000 Hz\n32-bit float", 62),
    "fp04_fs125": ("4 ch · 125 Hz", "32-bit float", 4),
    "q04_fs125_b16": ("A · 4 ch · 125 Hz", "16-bit integer", 4),
    "fp08_fs125": ("8 ch · 125 Hz", "32-bit float", 8),
    "q08_fs125_b08": ("B · 8 ch · 125 Hz", "8-bit integer", 8),
    "q08_fs125_b16": ("8 ch · 125 Hz", "16-bit integer", 8),
    "fp08_fs250": ("8 ch · 250 Hz", "32-bit float", 8),
    "q08_fs250_b08": ("8 ch · 250 Hz", "8-bit integer", 8),
}
MAIN_CONFIGURATIONS = ("reference", "q04_fs125_b16", "q08_fs125_b08")
TASKS = {
    "ERP": ("P300", "Target minus\nnontarget\n300–500 ms", "µV", "RdBu_r"),
    "SSVEP": ("SSVEP", "Stimulus-frequency\nSNR, 0–4 s", "dB", "cividis"),
    "MI": ("Motor imagery", "Left minus right\n8–30 Hz, 1–3.5 s", "dB", "RdBu_r"),
}
INK = "#18283e"
MUTED = "#4d6075"
RECONSTRUCTED_FILL = "#f5f7fb"
RECONSTRUCTED_EDGE = "#64758a"
SPHERE = (0.0, 0.0, 0.0, 0.112)


def _read_grid(rows):
    """Require exactly one value at each electrode for every displayed map."""
    entries = {(task, config): {} for task in TASKS for config in CONFIGURATIONS}
    subject_counts = set()
    for row in rows:
        key = row["paradigm"], row["configuration"]
        if key not in entries:
            raise ValueError(f"Unexpected task and configuration in topography rows: {key}")
        electrode = row["electrode"]
        value = float(row["mean_feature"])
        transmitted = row["transmitted"]
        if not np.isfinite(value):
            raise ValueError(f"Nonfinite topography value for {key} at {electrode}")
        if not isinstance(transmitted, (bool, np.bool_)):
            raise ValueError(f"Expected a boolean transmitted flag for {key} at {electrode}")
        if electrode in entries[key]:
            raise ValueError(f"Repeated electrode {electrode} for {key}")
        entries[key][electrode] = value, transmitted
        subject_counts.add(row["n_subjects"])

    if len(subject_counts) != 1:
        raise ValueError("The topography grid must have one consistent participant count.")
    n_subjects = subject_counts.pop()
    if not isinstance(n_subjects, (int, np.integer)) or n_subjects < 1:
        raise ValueError("The topography participant count must be a positive integer.")

    electrodes = list(entries["ERP", "reference"])
    if len({name.casefold() for name in electrodes}) != 62:
        raise ValueError("The native map must contain 62 distinct electrodes.")
    electrode_set = set(electrodes)
    grid = {}
    for key, signals in entries.items():
        if set(signals) != electrode_set:
            raise ValueError(f"Expected the same 62 electrodes in topography {key}.")
        ordered = [signals[name] for name in electrodes]
        values = np.array([value for value, _ in ordered])
        mask = np.array([transmitted for _, transmitted in ordered], dtype=bool)
        if np.count_nonzero(mask) != CONFIGURATIONS[key[1]][2]:
            raise ValueError(f"Incorrect number of transmitted electrodes for {key}.")
        grid[key] = values, mask
    return electrodes, grid, n_subjects


def _scale(task, grid):
    values = np.concatenate([grid[task, config][0] for config in CONFIGURATIONS])
    if task == "SSVEP":
        lo, hi = min(0.0, values.min()), max(0.0, values.max())
        if lo == hi:
            hi = 1.0
        ticks = MaxNLocator(nbins=4).tick_values(lo, hi)
        return mpl.colors.Normalize(ticks[0], ticks[-1]), ticks

    peak = np.max(np.abs(values)) or 1.0
    ticks = MaxNLocator(nbins=4, symmetric=True).tick_values(-peak, peak)
    limit = ticks[-1]
    return mpl.colors.TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), [-limit, 0, limit]


def _figure(configurations, info, grid, scales, n_subjects, *, main):
    width, height = (8.7, 8.0) if main else (15.7, 7.65)
    figure = Figure(figsize=(width, height), facecolor="white")
    FigureCanvasAgg(figure)
    title = "Task-feature maps for the equal-rate comparison" if main else "EEG task features across eight frozen configurations"
    subtitle = (
        f"Native reference and two 8 kbit/s payload allocations at 125 Hz · {n_subjects} held-out participants"
        if main else
        f"Common 62-electrode receiver montage · {n_subjects} held-out participants"
    )
    figure.text(.043, .952, title, color=INK, fontsize=21, weight="bold")
    figure.text(.043, .918, subtitle, color=MUTED, fontsize=10.8)
    layout = figure.add_gridspec(
        len(TASKS), len(configurations) + 1,
        left=.207 if main else .136, right=.922, top=.804, bottom=.145,
        wspace=.11 if main else .055, hspace=.145,
        width_ratios=[1.0] * len(configurations) + [.075],
    )
    for column, configuration in enumerate(configurations):
        name, detail, _ = CONFIGURATIONS[configuration]
        position = layout[0, column].get_position(figure)
        x = (position.x0 + position.x1) / 2
        figure.text(x, .866, name, color=INK, fontsize=11.2, weight="bold", ha="center", va="top")
        figure.text(x, .842, detail, color=MUTED, fontsize=9.2, ha="center", va="top", linespacing=1.1)

    for row, (task, (label, feature, unit, cmap_name)) in enumerate(TASKS.items()):
        norm, ticks = scales[task]
        cmap = mpl.colormaps[cmap_name]
        position = layout[row, 0].get_position(figure)
        y = (position.y0 + position.y1) / 2
        figure.text(.043, y + .022, label, color=INK, fontsize=12, weight="bold", va="center")
        figure.text(.043, y - .002, feature, color=MUTED, fontsize=9.6, va="top", linespacing=1.2)
        for column, configuration in enumerate(configurations):
            values, mask = grid[task, configuration]
            ax = figure.add_subplot(layout[row, column])
            mne.viz.plot_topomap(
                values, info, axes=ax, show=False, contours=0, sphere=SPHERE,
                mask=mask, mask_params={
                    "marker": "o", "markerfacecolor": INK, "markeredgecolor": "white",
                    "linewidth": 0, "markeredgewidth": .55, "markersize": 4.4 if main else 3.8,
                },
                cmap=cmap, cnorm=norm, image_interp="linear", extrapolate="head", res=128,
            )
            # With contours disabled, MNE's scatter collection marks the unmasked sites.
            for markers in ax.collections:
                markers.set_sizes([3.8 if main else 2.8])
                markers.set_facecolor(RECONSTRUCTED_FILL)
                markers.set_edgecolor(RECONSTRUCTED_EDGE)
                markers.set_linewidth(.35)

        bar = layout[row, -1].get_position(figure)
        cax = figure.add_axes([bar.x0, bar.y0 + .14 * bar.height, bar.width, .72 * bar.height])
        colorbar = figure.colorbar(
            mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=ticks,
            format=FormatStrFormatter("%.3g"),
        )
        colorbar.ax.tick_params(length=3, width=.65, color=MUTED, labelcolor=INK, labelsize=8.4, pad=3)
        colorbar.ax.set_title(unit, color=INK, fontsize=9.0, pad=5)
        colorbar.outline.set_edgecolor(MUTED)
        colorbar.outline.set_linewidth(.65)

    markers = (
        Line2D([], [], marker="o", color=INK, markerfacecolor=INK, linestyle="None", markersize=5),
        Line2D([], [], marker="o", color=RECONSTRUCTED_EDGE, markerfacecolor=RECONSTRUCTED_FILL,
               linestyle="None", markersize=3.2),
    )
    figure.legend(
        markers, ("Transmitted electrode", "Reconstructed location"),
        loc="lower center", bbox_to_anchor=(.5, .075), ncols=2, frameon=False,
        fontsize=9.4, labelcolor=INK, columnspacing=2, handletextpad=.45,
    )
    figure.text(
        .5, .051,
        "Scalp shading interpolates values on the 62-electrode montage. Each task shares one scale across both figures.",
        ha="center", color=MUTED, fontsize=8.6,
    )
    figure.text(
        .5, .027,
        "Group means average sessions within participants and weight participants equally. Post hoc descriptive analysis.",
        ha="center", color=MUTED, fontsize=8.6,
    )
    return figure


def render_topographies(rows, output_dir):
    """Render and return both PNG/PDF figure pairs.

    Each aggregate row supplies paradigm, configuration, electrode, mean_feature,
    transmitted (bool), and n_subjects. The full grid is used to set shared color
    scales even when only the three primary columns are displayed.
    """
    electrodes, grid, n_subjects = _read_grid(rows)
    info = mne.create_info(electrodes, sfreq=250, ch_types="eeg")
    info.set_montage("standard_1005", match_case=False)
    scales = {task: _scale(task, grid) for task in TASKS}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    with TemporaryDirectory(dir=output_dir) as scratch, mpl.rc_context({
        "font.family": "DejaVu Sans", "pdf.fonttype": 42, "savefig.facecolor": "white",
    }):
        for configurations, name, main in (
            (MAIN_CONFIGURATIONS, "topography_main_3x3", True),
            (tuple(CONFIGURATIONS), "topography_supplement_3x8", False),
        ):
            figure = _figure(configurations, info, grid, scales, n_subjects, main=main)
            for extension in ("png", "pdf"):
                filename = f"{name}.{extension}"
                figure.savefig(Path(scratch) / filename, dpi=260)
                outputs.append(output_dir / filename)
            figure.clear()
        for target in outputs:
            (Path(scratch) / target.name).replace(target)
    return tuple(outputs)
