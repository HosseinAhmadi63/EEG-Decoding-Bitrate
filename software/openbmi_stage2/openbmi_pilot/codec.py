"""Auditable block serialization for the OpenBMI stage-2 factorial experiment.

The scientific menu contains one reference, six matched float32 controls, and
twelve integer conditions crossing 4/8/16 channels, 125/250 Hz, and 8/16 bits.
Payload rates span 4--64 kbit/s for integer conditions. File metadata, framing,
and final-block padding are always counted separately. Resampling uses an
offline zero-phase polyphase filter on the continuous run; one-second storage
blocks therefore do not imply one-second causal acquisition latency.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import math
import os
import struct
import tempfile
import zlib

import numpy as np
from scipy.signal import resample_poly, welch

from .contracts import Run


GRID_CONFIGURATIONS = [f"q{count:02d}_fs{sfreq}_b{bits:02d}"
                       for count in (4, 8, 16) for sfreq in (125, 250)
                       for bits in (8, 16)]
FLOAT_CONFIGURATIONS = [f"fp{count:02d}_fs{sfreq}"
                       for count in (4, 8, 16) for sfreq in (125, 250)]
DEFAULT_CONFIGURATIONS = ["reference", *FLOAT_CONFIGURATIONS, *GRID_CONFIGURATIONS]
LEGACY_ALIASES = {
    "spatial_16ch_125hz_8bit": "q16_fs125_b08",
    "temporal_8ch_250hz_8bit": "q08_fs250_b08",
    "precision_4ch_250hz_16bit": "q04_fs250_b16",
}

CONFIGURATIONS = {
    "reference": {"channels": None, "sfreq": None, "bits": 32,
                  "precision": "float32", "control_name": None,
                  "canonical_name": "reference",
                  "description": "Exact serialization of the loader's float32 reference"},
}
for _count in (4, 8, 16):
    for _sfreq in (125, 250):
        _control = f"fp{_count:02d}_fs{_sfreq}"
        CONFIGURATIONS[_control] = {
            "channels": _count, "sfreq": _sfreq, "bits": 32,
            "precision": "float32", "control_name": None,
            "canonical_name": _control,
            "description": f"Float32 control: {_count} electrodes at {_sfreq} Hz; no integer quantization",
        }
        for _bits in (8, 16):
            _name = f"q{_count:02d}_fs{_sfreq}_b{_bits:02d}"
            CONFIGURATIONS[_name] = {
                "channels": _count, "sfreq": _sfreq, "bits": _bits,
                "precision": "int", "control_name": _control,
                "canonical_name": _name,
                "description": f"{_count} electrodes at {_sfreq} Hz with {_bits}-bit scalar quantization",
            }
for _alias, _canonical in LEGACY_ALIASES.items():
    CONFIGURATIONS[_alias] = {**CONFIGURATIONS[_canonical], "alias_for": _canonical}
del _count, _sfreq, _control, _bits, _name, _alias, _canonical


def configuration_spec(name: str) -> dict:
    """Return a copy of the named design, including its canonical identifier."""
    if name not in CONFIGURATIONS:
        raise ValueError(f"Unknown configuration: {name}")
    return dict(CONFIGURATIONS[name])

# These sets are anatomical design choices, not selected using task outcomes.
# Each row is nested: the first 4, 8, and 16 channels define the three sizes.
CHANNEL_SETS = {
    "MI": ["C3", "Cz", "C4", "CPz", "FC3", "FC4", "CP3", "CP4",
           "C1", "C2", "C5", "C6", "FC1", "FC2", "CP1", "CP2"],
    "SSVEP": ["O1", "Oz", "O2", "POz", "PO3", "PO4", "P3", "P4",
              "P7", "P8", "P1", "P2", "Pz", "PO9", "PO10", "CPz"],
    "ERP": ["Cz", "Pz", "POz", "Oz", "Fz", "CPz", "P3", "P4",
            "FC1", "FC2", "C3", "C4", "CP3", "CP4", "O1", "O2"],
}

MAGIC = b"OBMIPLT1"
FILE_HEADER_BYTES = 8192
FILE_PREFIX = struct.Struct("<8sII")  # magic, JSON length, JSON CRC32
BLOCK_HEADER = struct.Struct("<IIII")  # index, valid samples, payload bytes, CRC32
INTERPOLATION = "standard_1005_unit_sphere_4nn_inverse_chord_squared_v1"


def _paradigm(value: str) -> str:
    value = str(value).upper()
    if value == "P300":
        value = "ERP"
    if value not in CHANNEL_SETS:
        raise ValueError(f"Unknown paradigm {value!r}; use MI, SSVEP, or ERP")
    return value


def channel_indices(ch_names: list[str], paradigm: str, n: int) -> list[int]:
    """Return a prespecified, nested anatomical set; never silently substitute."""
    if n not in (4, 8, 16):
        raise ValueError("The pilot defines channel sets of 4, 8, or 16 channels")
    lookup = {str(name).casefold(): i for i, name in enumerate(ch_names)}
    if len(lookup) != len(ch_names):
        raise ValueError("Duplicate channel names prevent unambiguous channel selection")
    requested = CHANNEL_SETS[_paradigm(paradigm)][:n]
    missing = [name for name in requested if name.casefold() not in lookup]
    if missing:
        raise ValueError(f"Required {_paradigm(paradigm)} electrodes missing: {missing}. "
                         "Check that the original 62 EEG channels were loaded.")
    return [lookup[name.casefold()] for name in requested]


def fit_quantizer(runs: list[Run], config_name: str, paradigm: str,
                  seed: int = 20261103) -> dict:
    """Fit symmetric scalar ranges using only the explicitly supplied runs.

    Uniform deterministic sampling gives each training run approximately equal
    influence. The default 99.9th absolute-amplitude percentile trades clipping
    against dynamic range. Neither target-subject samples nor labels are used.
    """
    cfg = configuration_spec(config_name)
    if cfg["precision"] == "float32":
        return {"configuration": config_name, "precision": "float32",
                "fit_subjects": [], "fit_runs": [], "method": "no_integer_quantization"}
    if not runs:
        raise ValueError("Quantizer fitting requires at least one training run")
    paradigm = _paradigm(paradigm)
    count = int(cfg["channels"])
    limit = min(20000, max(512, 200000 // len(runs)))
    rng = np.random.default_rng(seed)
    samples = []
    expected_names = None
    fit_runs = []
    for run in runs:
        if _paradigm(run.paradigm) != paradigm:
            raise ValueError("Quantizer runs must all belong to the requested paradigm")
        picks = channel_indices(run.ch_names, paradigm, count)
        names = [run.ch_names[i] for i in picks]
        if expected_names is None:
            expected_names = names
        elif [n.casefold() for n in names] != [n.casefold() for n in expected_names]:
            raise ValueError("Training channel naming/order is inconsistent")
        n = run.data_uv.shape[1]
        if n == 0:
            raise ValueError("Cannot fit a quantizer on an empty run")
        if n > limit:
            # Shared sample times preserve the per-run joint channel structure.
            times = np.sort(rng.choice(n, size=limit, replace=False))
        else:
            times = np.arange(n)
        sample = np.asarray(run.data_uv[np.ix_(picks, times)], dtype=np.float32)
        if not np.all(np.isfinite(sample)):
            raise ValueError("Nonfinite values in quantizer training samples")
        samples.append(sample)
        fit_runs.append({"subject": int(run.subject), "session": int(run.session)})
    pooled = np.concatenate(samples, axis=1)
    ranges = np.maximum(np.quantile(np.abs(pooled), 0.999, axis=1), 0.001)
    return {
        "schema": 1, "configuration": config_name, "paradigm": paradigm,
        "channels": expected_names, "ranges_uv": ranges.tolist(),
        "quantile": 0.999, "minimum_range_uv": 0.001,
        "seed": int(seed), "sample_count_per_channel": int(pooled.shape[1]),
        "fit_subjects": sorted({int(run.subject) for run in runs}),
        "fit_runs": fit_runs,
        "method": "symmetric_midtread_round_to_nearest",
    }


@lru_cache(maxsize=1)
def _positions() -> dict:
    # Verified template coordinates supplied by the pinned MNE dependency.
    from mne.channels import make_standard_montage
    pos = make_standard_montage("standard_1005").get_positions()["ch_pos"]
    return {name.casefold(): np.asarray(xyz, dtype=float) for name, xyz in pos.items()}


@lru_cache(maxsize=64)
def _interpolation_weights(full_names: tuple, selected_names: tuple) -> np.ndarray:
    if tuple(full_names) == tuple(selected_names):
        return np.eye(len(full_names), dtype=np.float32)
    positions = _positions()
    missing = [name for name in full_names if name.casefold() not in positions]
    if missing:
        raise ValueError(f"No standard_1005 coordinates for electrodes {missing}. "
                         "Check source channel names; interpolation will not invent coordinates.")
    full = np.array([positions[name.casefold()] for name in full_names])
    selected = np.array([positions[name.casefold()] for name in selected_names])
    full /= np.linalg.norm(full, axis=1, keepdims=True)
    selected /= np.linalg.norm(selected, axis=1, keepdims=True)
    distance = np.linalg.norm(full[:, None, :] - selected[None, :, :], axis=-1)
    weights = np.zeros(distance.shape, dtype=float)
    selected_lookup = {name.casefold(): i for i, name in enumerate(selected_names)}
    for row, name in enumerate(full_names):
        if name.casefold() in selected_lookup:
            weights[row, selected_lookup[name.casefold()]] = 1.0
        else:
            nearest = np.argsort(distance[row])[:min(4, len(selected_names))]
            w = 1.0 / np.maximum(distance[row, nearest], 1e-12) ** 2
            weights[row, nearest] = w / w.sum()
    return weights.astype(np.float32)


def _integer_frequency(value: float) -> int:
    result = int(round(float(value)))
    if result <= 0 or abs(result - float(value)) > 1e-6:
        raise ValueError("Pilot one-second framing requires an integer sampling rate")
    return result


def _resample(data: np.ndarray, source_hz: int, target_hz: int) -> np.ndarray:
    if source_hz == target_hz:
        return np.asarray(data, dtype=np.float32)
    divisor = math.gcd(source_hz, target_hz)
    return resample_poly(data, target_hz // divisor, source_hz // divisor,
                         axis=-1, padtype="line").astype(np.float32, copy=False)


def _write_stream(run: Run, config_name: str, quantizer: dict | None, path: Path) -> dict:
    cfg = configuration_spec(config_name)
    source_hz = _integer_frequency(run.sfreq)
    original = np.asarray(run.data_uv, dtype=np.float32)
    if original.ndim != 2 or original.shape[0] != len(run.ch_names) or original.shape[1] < 2:
        raise ValueError("Run data must be channels x samples with at least two samples")
    if not np.all(np.isfinite(original)):
        raise ValueError("Nonfinite EEG values cannot be serialized")
    if len({name.casefold() for name in run.ch_names}) != len(run.ch_names):
        raise ValueError("Duplicate EEG channel names")
    if config_name == "reference":
        selected_names = list(run.ch_names)
        encoded = original
        target_hz = source_hz
        dtype = np.dtype("<f4")
        ranges = None
        clipping_count = 0
    else:
        picks = channel_indices(run.ch_names, run.paradigm, int(cfg["channels"]))
        selected_names = [run.ch_names[i] for i in picks]
        target_hz = int(cfg["sfreq"])
        if target_hz > source_hz:
            raise ValueError("A pilot configuration cannot upsample at the encoder")
        sampled = _resample(original[picks], source_hz, target_hz)
        if cfg["precision"] == "float32":
            # Same channel reduction, anti-alias filter, and reconstruction as
            # its integer partners, with no range fitting or scalar rounding.
            encoded = sampled
            dtype = np.dtype("<f4")
            ranges = None
            clipping_count = 0
        else:
            if not quantizer:
                raise ValueError("Integer encoding requires its fitted training quantizer")
            fitted_name = quantizer.get("configuration")
            if fitted_name not in CONFIGURATIONS or configuration_spec(fitted_name)["canonical_name"] != cfg["canonical_name"]:
                raise ValueError("Integer encoding requires a quantizer for the same configuration")
            if quantizer.get("paradigm") != _paradigm(run.paradigm):
                raise ValueError("Quantizer paradigm does not match run")
            if [x.casefold() for x in quantizer.get("channels", [])] != [x.casefold() for x in selected_names]:
                raise ValueError("Quantizer channel order does not match the anatomical set")
            ranges = np.asarray(quantizer["ranges_uv"], dtype=float)
            if ranges.shape != (len(picks),) or not np.all(np.isfinite(ranges)) or np.any(ranges <= 0):
                raise ValueError("Invalid fitted quantizer ranges")
            clipping_count = int(np.count_nonzero(np.abs(sampled) > ranges[:, None]))
            qmax = 2 ** (int(cfg["bits"]) - 1) - 1
            dtype = np.dtype("i1" if cfg["bits"] == 8 else "<i2")
            encoded = np.rint(np.clip(sampled / ranges[:, None], -1.0, 1.0) * qmax).astype(dtype)
    n_encoded = int(encoded.shape[1])
    n_blocks = math.ceil(n_encoded / target_hz)
    metadata = {
        "schema": 1, "configuration": config_name, "paradigm": _paradigm(run.paradigm),
        "native_sfreq": source_hz, "native_samples": int(original.shape[1]),
        "encoded_sfreq": target_hz, "encoded_samples": n_encoded,
        "full_channels": list(run.ch_names), "selected_channels": selected_names,
        "bits_per_sample": int(cfg["bits"]), "dtype": dtype.str,
        "sample_type": "float32" if cfg["precision"] == "float32" else f"int{cfg['bits']}",
        "precision": cfg["precision"], "canonical_name": cfg["canonical_name"],
        "control_name": cfg["control_name"],
        "ranges_uv": None if ranges is None else ranges.tolist(),
        "n_blocks": n_blocks, "block_seconds": 1,
        "interpolation": INTERPOLATION,
        "resampling": "scipy_resample_poly_offline_zero_phase_pad_line",
        "units": "microvolts", "reference": run.audit.get("reference", "native source reference"),
        "fit_subjects": [] if ranges is None else quantizer.get("fit_subjects", []),
        "fit_runs": [] if ranges is None else quantizer.get("fit_runs", []),
        "file_header_bytes": FILE_HEADER_BYTES, "block_header_bytes": BLOCK_HEADER.size,
        "sample_order": "channel_major_C_order_little_endian",
    }
    blob = json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(blob) > FILE_HEADER_BYTES - FILE_PREFIX.size:
        raise ValueError("Stream metadata exceeds the fixed file-header capacity")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing")
    try:
        with temporary.open("wb") as handle:
            handle.write(FILE_PREFIX.pack(MAGIC, len(blob), zlib.crc32(blob)))
            handle.write(blob)
            handle.write(bytes(FILE_HEADER_BYTES - FILE_PREFIX.size - len(blob)))
            for block in range(n_blocks):
                start = block * target_hz
                valid = min(target_hz, n_encoded - start)
                padded = np.zeros((len(selected_names), target_hz), dtype=dtype)
                padded[:, :valid] = encoded[:, start:start + valid]
                payload = padded.tobytes(order="C")
                handle.write(BLOCK_HEADER.pack(block, valid, len(payload), zlib.crc32(payload)))
                handle.write(payload)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {"metadata": metadata, "clipping_count": clipping_count,
            "quantized_values": len(selected_names) * n_encoded}


def decode_stream(path: str | Path) -> tuple[np.ndarray, dict]:
    """Decode a self-describing stream to its original channel/time grid.

    No training data or labels are required. Standard_1005 coordinates and the
    interpolation rule are part of the versioned decoder implementation.
    """
    path = Path(path)
    with path.open("rb") as handle:
        prefix = handle.read(FILE_PREFIX.size)
        if len(prefix) != FILE_PREFIX.size:
            raise ValueError("Truncated pilot stream file header")
        magic, length, crc = FILE_PREFIX.unpack(prefix)
        if magic != MAGIC or length > FILE_HEADER_BYTES - FILE_PREFIX.size:
            raise ValueError("Not a supported OpenBMI pilot stream")
        raw_json = handle.read(length)
        if len(raw_json) != length or zlib.crc32(raw_json) != crc:
            raise ValueError("Stream metadata checksum failed")
        metadata = json.loads(raw_json.decode("utf-8"))
        if metadata.get("schema") != 1 or metadata.get("interpolation") != INTERPOLATION:
            raise ValueError("Unsupported stream schema or reconstruction operator")
        handle.seek(FILE_HEADER_BYTES)
        channels = metadata["selected_channels"]
        count = len(channels)
        sfreq = int(metadata["encoded_sfreq"])
        dtype = np.dtype(metadata["dtype"])
        bits = int(metadata["bits_per_sample"])
        # Schema-1 pilot streams preceded explicit sample_type metadata. Those
        # had one float32 reference and signed 8/16-bit integer conditions.
        sample_type = metadata.get("sample_type")
        if sample_type is None:
            sample_type = "float32" if metadata["configuration"] == "reference" else f"int{bits}"
        encodings = {"float32": (32, "<f4"), "int8": (8, "|i1"), "int16": (16, "<i2")}
        if sample_type not in encodings:
            raise ValueError("Unsupported serialized sample type")
        expected_bits, expected_dtype = encodings[sample_type]
        if bits != expected_bits or dtype != np.dtype(expected_dtype) or count <= 0 or sfreq <= 0:
            raise ValueError("Invalid encoded data type or dimensions")
        if sample_type == "float32" and metadata.get("ranges_uv") is not None:
            raise ValueError("Float controls must not contain integer quantizer ranges")
        metadata.setdefault("sample_type", sample_type)
        metadata.setdefault("precision", "float32" if sample_type == "float32" else "int")
        total_samples = int(metadata["encoded_samples"])
        n_blocks = int(metadata["n_blocks"])
        if total_samples <= 0 or n_blocks != math.ceil(total_samples / sfreq):
            raise ValueError("Invalid stream sample/block counts")
        payload_bytes = count * sfreq * dtype.itemsize
        expected_size = FILE_HEADER_BYTES + n_blocks * (BLOCK_HEADER.size + payload_bytes)
        if path.stat().st_size != expected_size:
            raise ValueError("Stream size does not match its declared payload")
        encoded = np.empty((count, total_samples), dtype=np.float32)
        for block in range(n_blocks):
            raw_header = handle.read(BLOCK_HEADER.size)
            if len(raw_header) != BLOCK_HEADER.size:
                raise ValueError("Truncated block header")
            index, valid, size, crc = BLOCK_HEADER.unpack(raw_header)
            expected_valid = min(sfreq, total_samples - block * sfreq)
            if index != block or valid != expected_valid or size != payload_bytes:
                raise ValueError("Invalid block index, valid sample count, or payload size")
            payload = handle.read(size)
            if len(payload) != size or zlib.crc32(payload) != crc:
                raise ValueError(f"Payload checksum failed in block {block}")
            values = np.frombuffer(payload, dtype=dtype).reshape(count, sfreq)
            encoded[:, block * sfreq:block * sfreq + valid] = values[:, :valid]
    if metadata["sample_type"] != "float32":
        ranges = np.asarray(metadata["ranges_uv"], dtype=float)
        if ranges.shape != (count,) or not np.all(np.isfinite(ranges)) or np.any(ranges <= 0):
            raise ValueError("Invalid decoded quantizer ranges")
        qmax = 2 ** (int(metadata["bits_per_sample"]) - 1) - 1
        encoded *= (ranges / qmax).astype(np.float32)[:, None]
    full = metadata["full_channels"]
    if len(set(x.casefold() for x in full)) != len(full):
        raise ValueError("Duplicate output channel names")
    if any(x not in full for x in channels):
        raise ValueError("Selected channels are not present in the full montage")
    native_hz = int(metadata["native_sfreq"])
    n_native = int(metadata["native_samples"])
    expanded = _resample(encoded, sfreq, native_hz)[:, :n_native]
    if expanded.shape[1] != n_native:
        raise ValueError("Decoded stream is shorter than the source time grid")
    if tuple(full) == tuple(channels):
        reconstructed = expanded
    else:
        weights = _interpolation_weights(tuple(full), tuple(channels))
        reconstructed = weights @ expanded
    return reconstructed.astype(np.float32, copy=False), metadata


def _diagnostics(source: np.ndarray, reconstructed: np.ndarray, sfreq: float) -> dict:
    """Common-montage distortion, with bounded PSD/covariance diagnostics."""
    # Sum in double precision without materializing a full double-precision run.
    error_energy = 0.0
    source_energy = 0.0
    for start in range(0, source.shape[1], 100000):
        x = source[:, start:start + 100000].astype(np.float64)
        y = reconstructed[:, start:start + 100000].astype(np.float64)
        error_energy += float(np.square(y - x).sum())
        source_energy += float(np.square(x).sum())
    nmse = error_energy / source_energy if source_energy > 0 else (0.0 if error_energy == 0 else None)
    n_values = int(source.size)
    # Spread the bounded PSD budget across the whole run: OpenBMI can begin
    # with long idle periods. Welch is applied separately to contiguous windows
    # so artificial joins never introduce spectral discontinuities.
    spectral_budget = max(2, int(round(60 * sfreq)))
    if source.shape[1] <= spectral_budget:
        spectral_windows = [(0, source.shape[1])]
        spectral_domain = "full_run_contiguous_Welch_PSD"
    else:
        width = max(2, int(round(10 * sfreq)))
        starts = np.rint(np.linspace(0, source.shape[1] - width, 6)).astype(int)
        spectral_windows = [(int(start), int(start + width)) for start in starts]
        spectral_domain = "mean_of_separate_Welch_PSDs_in_six_uniformly_spaced_10_second_windows"
    p = q = None
    for start, end in spectral_windows:
        segment = min(1024, end - start)
        _, source_psd = welch(source[:, start:end], fs=sfreq, nperseg=segment, axis=-1)
        _, received_psd = welch(reconstructed[:, start:end], fs=sfreq, nperseg=segment, axis=-1)
        if p is None:
            p = np.asarray(source_psd, dtype=float)
            q = np.asarray(received_psd, dtype=float)
        else:
            p += source_psd
            q += received_psd
    p /= len(spectral_windows)
    q /= len(spectral_windows)
    floor = max(float(np.max(p)) * 1e-10, np.finfo(float).tiny)
    log_spectral = float(np.mean(np.abs(10 * np.log10((q + floor) / (p + floor)))))
    covariance_n = min(source.shape[1], 30000)
    indices = np.linspace(0, source.shape[1] - 1, covariance_n, dtype=int)
    cx = np.cov(source[:, indices].astype(float))
    cy = np.cov(reconstructed[:, indices].astype(float))
    denominator = float(np.linalg.norm(cx, "fro"))
    covariance = float(np.linalg.norm(cy - cx, "fro") / denominator) if denominator > 0 else None
    return {"nmse_full_montage": nmse,
            "rmse_uv_full_montage": math.sqrt(error_energy / n_values),
            "waveform_diagnostic_domain": "all_samples_all_original_channels",
            "log_spectral_distance_db": log_spectral,
            "spectral_diagnostic_duration_s": sum(end - start for start, end in spectral_windows) / float(sfreq),
            "spectral_diagnostic_windows_s": [[start / float(sfreq), end / float(sfreq)]
                                               for start, end in spectral_windows],
            "spectral_diagnostic_domain": spectral_domain,
            "covariance_relative_frobenius": covariance,
            "covariance_diagnostic_samples": covariance_n,
            "covariance_diagnostic_domain": "uniformly_spaced_samples_across_full_run"}


def encode_decode(run: Run, config_name: str, quantizer: dict | None,
                  stream_path: str | Path, save_stream: bool = True) -> tuple[Run, dict]:
    """Serialize, read back, reconstruct, and return an auditable byte ledger."""
    if config_name not in CONFIGURATIONS:
        raise ValueError(f"Unknown configuration: {config_name}")
    stream_path = Path(stream_path)
    stream_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_directory = None
    if save_stream:
        actual_path = stream_path
    else:
        temporary_directory = tempfile.TemporaryDirectory(prefix="codec-roundtrip-", dir=stream_path.parent)
        actual_path = Path(temporary_directory.name) / "stream.obmi"
    try:
        written = _write_stream(run, config_name, quantizer, actual_path)
        reconstructed, metadata = decode_stream(actual_path)
        duration = run.data_uv.shape[1] / float(run.sfreq)
        count = len(metadata["selected_channels"])
        bits = metadata["bits_per_sample"]
        n_blocks = metadata["n_blocks"]
        encoded_hz = metadata["encoded_sfreq"]
        valid_bits = count * metadata["encoded_samples"] * bits
        payload_bytes = n_blocks * count * encoded_hz * (bits // 8)
        padding_bits = payload_bytes * 8 - valid_bits
        block_bytes = n_blocks * BLOCK_HEADER.size
        total_bytes = actual_path.stat().st_size
        digest = hashlib.sha256()
        with actual_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        quantization_applied = metadata["sample_type"] != "float32"
        if quantization_applied:
            steps = np.asarray(metadata["ranges_uv"], dtype=float) / (2 ** (bits - 1) - 1)
            qstep_by_channel = dict(zip(metadata["selected_channels"], steps.tolist()))
            step_min, step_median, step_max = float(steps.min()), float(np.median(steps)), float(steps.max())
        else:
            qstep_by_channel = {}
            step_min = step_median = step_max = None
        metrics = {
            "configuration": config_name, "subject": int(run.subject),
            "session": int(run.session), "paradigm": _paradigm(run.paradigm),
            "canonical_name": metadata["canonical_name"],
            "precision": metadata["precision"], "sample_type": metadata["sample_type"],
            "control_name": metadata["control_name"],
            "quantization_applied": quantization_applied,
            "qstep_uv_min": step_min, "qstep_uv_median": step_median,
            "qstep_uv_max": step_max, "qstep_uv_by_channel": qstep_by_channel,
            "duration_s": duration, "channels_transmitted": count,
            "encoded_sfreq": encoded_hz, "bits_per_sample": bits,
            "nominal_payload_bps": count * encoded_hz * bits,
            "valid_payload_bits": valid_bits, "padding_bits": padding_bits,
            "payload_bytes": payload_bytes, "file_header_bytes": FILE_HEADER_BYTES,
            "block_header_bytes": block_bytes, "stream_bytes": total_bytes,
            "measured_bps": total_bytes * 8 / duration,
            "payload_bps": payload_bytes * 8 / duration,
            "framing_bps": (FILE_HEADER_BYTES + block_bytes) * 8 / duration,
            "padding_bps": padding_bits / duration,
            "n_blocks": n_blocks,
            "clipping_count": written["clipping_count"],
            "quantized_values": written["quantized_values"],
            "clipping_fraction": written["clipping_count"] / written["quantized_values"],
            "stream_sha256": digest.hexdigest(),
            "stream_path": str(stream_path) if save_stream else "",
            "stream_retained": bool(save_stream),
            "source_serialization": "float32 physical microvolts; not an ADC precision claim",
            "interpolation": INTERPOLATION,
            "resampling": metadata["resampling"],
            "fit_subjects": metadata["fit_subjects"],
        }
        metrics.update(_diagnostics(np.asarray(run.data_uv), reconstructed, run.sfreq))
        output = replace(run, data_uv=reconstructed,
                         audit={**run.audit, "configuration": config_name,
                                "codec_metadata": metadata})
        return output, metrics
    finally:
        if temporary_directory is not None:
            temporary_directory.cleanup()
