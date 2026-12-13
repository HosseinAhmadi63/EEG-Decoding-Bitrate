"""Representative physical-channel traces for visual codec diagnostics."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .contracts import Run


PREVIEW_CHANNELS = {
    "MI": ("C3", "Fz"),
    "SSVEP": ("Oz", "Cz"),
    "ERP": ("Pz", "Fp1"),
}


def save_waveform_preview(reference: Run, reconstructed: Run, path: Path) -> None:
    """Save a two-second native-signal preview without exporting sample arrays.

    Each task shows an electrode retained by every pilot allocation and one
    omitted by every allocation. ERP uses the first target flash; the other
    paradigms use the first event. No receiver-side filter is applied here.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paradigm = reference.paradigm.upper()
    if paradigm not in PREVIEW_CHANNELS:
        raise ValueError(f"No waveform preview channels defined for {paradigm}")
    if reference.paradigm != reconstructed.paradigm:
        raise ValueError("Preview requires the same paradigm in both runs")
    if not np.isclose(reference.sfreq, reconstructed.sfreq) or reference.data_uv.shape[1] != reconstructed.data_uv.shape[1]:
        raise ValueError("Preview signals must share the same native sample/time grid")
    events = np.asarray(reference.events)
    if events.ndim != 2 or events.shape[1] != 2 or not len(events):
        raise ValueError("Preview requires event sample indices and labels")
    event = events[0]
    if paradigm == "ERP":
        targets = events[events[:, 1] == 0]
        if len(targets):
            event = targets[0]
    onset = int(event[0])
    width = min(int(round(2.0 * reference.sfreq)), reference.data_uv.shape[1])
    start = max(0, min(onset - int(round(0.5 * reference.sfreq)),
                       reference.data_uv.shape[1] - width))
    end = start + width
    relative_seconds = (np.arange(start, end) - onset) / float(reference.sfreq)
    original_lookup = {name.casefold(): i for i, name in enumerate(reference.ch_names)}
    reconstructed_lookup = {name.casefold(): i for i, name in enumerate(reconstructed.ch_names)}
    channels = PREVIEW_CHANNELS[paradigm]
    for name in channels:
        if name.casefold() not in original_lookup or name.casefold() not in reconstructed_lookup:
            raise ValueError(f"Waveform preview electrode {name} is missing")
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.1), sharex=True)
    try:
        for row, (ax, name) in enumerate(zip(axes, channels)):
            original = reference.data_uv[original_lookup[name.casefold()], start:end]
            received = reconstructed.data_uv[reconstructed_lookup[name.casefold()], start:end]
            ax.plot(relative_seconds, original, color="#8c959f", linewidth=0.8,
                    alpha=0.8, label="Uncompressed reference")
            ax.plot(relative_seconds, received, color="#167d9a", linewidth=0.95,
                    alpha=0.95, label="Decoded reconstruction")
            ax.axvline(0, color="#273849", linestyle="--", linewidth=0.8)
            ax.set_ylabel(f"{name} (µV)")
            role = "retained electrode" if row == 0 else "omitted electrode, spatially reconstructed"
            ax.set_title(f"{name}: {role}", loc="left", fontsize=10)
            ax.grid(alpha=0.15)
        axes[0].legend(loc="upper right", fontsize=9, framealpha=0.9)
        axes[-1].set_xlabel("Time relative to event onset (seconds)")
        condition = reconstructed.audit.get("configuration", "compressed representation")
        prefix = "SYNTHETIC SOFTWARE CHECK · " if reference.audit.get("synthetic") else ""
        fig.suptitle(prefix + f"{paradigm} · participant {reference.subject:02d} · day {reference.session} · "
                     f"{str(condition).replace('_', ' ')}", fontsize=11)
        event_note = "First target flash" if paradigm == "ERP" else "First task event"
        fig.text(0.02, 0.02,
                 f"{event_note}. Native continuous microvolt signals; no receiver filtering. "
                 "Dashed line: event onset.\n"
                 "Representative visual check only; distortion summaries use the declared diagnostic domains.",
                 fontsize=8, color="#52616e")
        fig.tight_layout(rect=(0, 0.085, 1, 0.95))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        try:
            fig.savefig(temporary, format="png", dpi=150, bbox_inches="tight")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    finally:
        plt.close(fig)
