"""Small deterministic synthetic MAT releases for software checks only.

These signals are not observations, are never a fallback for failed downloads,
and must never be included in scientific summaries of the real OpenBMI data.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.io import loadmat, savemat
from scipy.signal import lfilter

from .data import CLASS_NAMES, SYNTHETIC_MARKER, records

OPENBMI_CHANNELS = [
    "AF3", "AF4", "AF7", "AF8", "C1", "C2", "C3", "C4", "C5", "C6",
    "CP1", "CP2", "CP3", "CP4", "CP5", "CP6", "CPz", "Cz", "F10", "F3",
    "F4", "F7", "F8", "F9", "FC1", "FC2", "FC3", "FC4", "FC5", "FC6",
    "FT10", "FT9", "FTT10h", "FTT9h", "Fp1", "Fp2", "Fz", "O1", "O2",
    "Oz", "P1", "P2", "P3", "P4", "P7", "P8", "PO10", "PO3", "PO4",
    "PO9", "POz", "Pz", "T7", "T8", "TP10", "TP7", "TP8", "TP9",
    "TPP10h", "TPP8h", "TPP9h", "TTP7h",
]


def _complete_fixture(path: Path, paradigm: str) -> bool:
    """Validate existing small fixtures before reuse, without rewriting them."""
    if not path.is_file():
        return False
    key = f"EEG_{paradigm}_train"
    try:
        contents = loadmat(
            path, variable_names=[key], simplify_cells=True,
            verify_compressed_data_integrity=True,
        )
        data = contents[key]
        expected_samples = 46000 if paradigm == "ERP" else 50000
        expected_events = 60 if paradigm == "ERP" else 8
        x = np.asarray(data["x"])
        return (
            x.shape == (expected_samples, len(OPENBMI_CHANNELS))
            and x.dtype == np.dtype("float32")
            and np.isfinite(x).all()
            and float(data["fs"]) == 1000
            and np.asarray(data["t"]).size == expected_events
            and np.asarray(data["y_dec"]).size == expected_events
            and np.asarray(data["chan"]).size == len(OPENBMI_CHANNELS)
        )
    except (OSError, ValueError, KeyError, TypeError, NotImplementedError):
        return False


def create_demo(
    data_dir: str | Path,
    subjects: Iterable[int] = (1, 2, 3, 4, 5, 6),
    sessions: Iterable[int] = (1, 2),
    seed: int = 20261103,
) -> list[dict]:
    """Create or resume tiny offline-only MAT fixtures and return records.

    Data are 1,000 Hz with all 62 EEG channels. MI/SSVEP have eight 4-second
    trials; ERP has 60 flashes at 0.7-second intervals, with a 1:5 class ratio.
    Each file is about 45–50 seconds and contains subject/day variation.
    Complete files with matching generator parameters are reused byte-for-byte
    so repeated software checks preserve source hashes and completed folds.
    """
    root = Path(data_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    marker = root / SYNTHETIC_MARKER
    if not marker.exists() and any(root.rglob("*.mat")):
        raise ValueError("Refusing to mix generated fixtures with an existing real-data root.")
    subjects = sorted(set(int(subject) for subject in subjects))
    sessions = sorted(set(int(session) for session in sessions))
    # Validate IDs before writing a provenance marker into an empty directory.
    records(root, subjects, sessions, ["MI", "SSVEP", "ERP"])
    provenance = {
        "data_kind": "synthetic", "scientific_data": False,
        "purpose": "Software verification only; not EEG recordings or research results.",
        "seed": int(seed), "subjects": subjects, "sessions": sessions,
        "sampling_hz": 1000, "generator_version": 1,
    }
    if marker.exists():
        try:
            previous = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError(
                "Existing synthetic provenance is unreadable. Choose a fresh "
                "demo data_dir and work_dir; existing fixtures were not overwritten."
            ) from error
        parameter_keys = (
            "data_kind", "scientific_data", "seed", "subjects", "sessions",
            "sampling_hz", "generator_version",
        )
        if not isinstance(previous, dict) or any(
            previous.get(key) != provenance[key] for key in parameter_keys
        ):
            raise ValueError(
                "Existing synthetic fixtures use different parameters or generator version. "
                "Choose a fresh demo data_dir and work_dir rather than overwriting "
                "inputs belonging to a previous run."
            )
    else:
        marker.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    output = records(root, subjects, sessions, ["MI", "SSVEP", "ERP"])
    sfreq = 1000
    channels = OPENBMI_CHANNELS
    for record in output:
        subject, session, paradigm = record["subject"], record["session"], record["paradigm"]
        if _complete_fixture(Path(record["path"]), paradigm):
            continue
        offset = {"MI": 1, "SSVEP": 2, "ERP": 3}[paradigm]
        rng = np.random.default_rng(np.random.SeedSequence([seed, subject, session, offset]))
        if paradigm == "ERP":
            n_samples = 46 * sfreq
            event_samples = np.round((2 + np.arange(60) * 0.7) * sfreq).astype(int)
            labels = np.tile(np.array([0, 1, 1, 1, 1, 1]), 10)
            class_strings = ["target", "nontarget"]
        else:
            n_samples = 50 * sfreq
            event_samples = np.round((2 + np.arange(8) * 6) * sfreq).astype(int)
            labels = np.tile(np.arange(len(CLASS_NAMES[paradigm])), 8 // len(CLASS_NAMES[paradigm]))
            rng.shuffle(labels)
            class_strings = ["right", "left"] if paradigm == "MI" else ["up", "left", "right", "down"]
        noise = rng.normal(0, 4.0, (n_samples, len(channels)))
        data = noise + lfilter([0.2], [1, -0.95], noise, axis=0)
        time = np.arange(n_samples) / sfreq
        data += 0.4 * np.sin(2 * np.pi * 60 * time)[:, None]
        data *= 0.85 + 0.03 * subject + 0.04 * session
        for sample, label in zip(event_samples, labels):
            if paradigm == "MI":
                length = 4 * sfreq
                segment_time = np.arange(length) / sfreq
                for name, side in [("C3", 0), ("C4", 1), ("CP3", 0), ("CP4", 1), ("FC3", 0), ("FC4", 1)]:
                    amplitude = (3 if int(label) == side else 10) * (1 + 0.02 * subject)
                    data[sample:sample + length, channels.index(name)] += amplitude * np.sin(
                        2 * np.pi * 11 * segment_time + rng.uniform(0, 2 * np.pi)
                    )
            elif paradigm == "SSVEP":
                length = 4 * sfreq
                segment_time = np.arange(length) / sfreq
                frequency = float(CLASS_NAMES[paradigm][int(label)])
                for name in ["O1", "Oz", "O2", "PO3", "POz", "PO4", "Pz"]:
                    phase = 0.1 * subject + 0.03 * session
                    data[sample:sample + length, channels.index(name)] += (
                        5 * np.sin(2 * np.pi * frequency * segment_time + phase)
                        + 2 * np.sin(2 * np.pi * 2 * frequency * segment_time + phase)
                    )
            elif int(label) == 0:
                length = 800
                segment_time = np.arange(length) / sfreq
                pulse = 9 * np.exp(-0.5 * ((segment_time - 0.31 - 0.002 * subject) / 0.055) ** 2)
                for name in ["Cz", "CPz", "Pz", "CP1", "CP2", "P1", "P2"]:
                    data[sample:sample + length, channels.index(name)] += pulse
        class_pairs = np.empty((len(class_strings), 2), dtype=object)
        for index, label in enumerate(class_strings):
            class_pairs[index] = [index + 1, label]
        structure = {
            "x": data.astype(np.float32), "t": (event_samples + 1)[None, :],
            "fs": sfreq, "y_dec": (labels + 1)[None, :],
            "y_logic": np.eye(len(class_strings), dtype=np.uint8)[labels].T,
            "chan": np.asarray(channels, dtype=object)[None, :], "class": class_pairs,
        }
        destination = Path(record["path"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        savemat(destination, {f"EEG_{paradigm}_train": structure}, do_compression=False)
    return output
