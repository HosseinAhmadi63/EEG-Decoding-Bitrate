from dataclasses import replace
from pathlib import Path
import json
import math
import zlib

import numpy as np
import pytest
from scipy.signal import resample_poly

from openbmi_pilot.codec import (
    BLOCK_HEADER, CHANNEL_SETS, CONFIGURATIONS, FILE_HEADER_BYTES,
    DEFAULT_CONFIGURATIONS, FILE_PREFIX, FLOAT_CONFIGURATIONS, GRID_CONFIGURATIONS,
    LEGACY_ALIASES, MAGIC, _diagnostics, channel_indices, configuration_spec,
    decode_stream, encode_decode, fit_quantizer,
)
from openbmi_pilot.contracts import Run


def make_run(paradigm="MI", subject=1, seconds=2.0):
    # Includes all three task masks plus additional genuine template electrodes.
    names = list(dict.fromkeys(CHANNEL_SETS["MI"] + CHANNEL_SETS["SSVEP"] + CHANNEL_SETS["ERP"] + ["Fp1", "Fp2", "F7", "F8", "T7", "T8"]))
    n = int(1000 * seconds)
    t = np.arange(n) / 1000.0
    rng = np.random.default_rng(27 + subject)
    data = np.array([(20 + i) * np.sin(2 * np.pi * (8 + i % 3) * t) + rng.normal(0, 0.1, n)
                     for i in range(len(names))], dtype=np.float32)
    return Run(subject, 1, paradigm, data, 1000.0, names,
               np.array([[100, 0], [800, 1]], dtype=int), "fixture.mat",
               {"reference": "nasion"})


def test_channel_sets_are_nested_and_missing_is_explicit():
    run = make_run()
    assert channel_indices(run.ch_names, "MI", 16)[:8] == channel_indices(run.ch_names, "MI", 8)
    with pytest.raises(ValueError, match="missing"):
        channel_indices(["C3", "C4"], "MI", 4)


def test_reference_is_exact_and_stream_ledger_closes(tmp_path):
    run = make_run(seconds=1.113)
    path = tmp_path / "reference.obmi"
    rec, stats = encode_decode(run, "reference", None, path)
    assert np.array_equal(run.data_uv, rec.data_uv)
    assert stats["nmse_full_montage"] == 0
    assert stats["stream_bytes"] == path.stat().st_size
    assert stats["stream_bytes"] == stats["file_header_bytes"] + stats["block_header_bytes"] + stats["payload_bytes"]
    assert stats["padding_bits"] > 0
    assert np.array_equal(decode_stream(path)[0], run.data_uv)
    assert np.array_equal(rec.events, run.events)


@pytest.mark.parametrize("configuration", GRID_CONFIGURATIONS)
def test_factorial_grid_actual_payload_and_reconstruction(configuration, tmp_path):
    training = make_run(subject=1)
    test = make_run(subject=2)
    quantizer = fit_quantizer([training], configuration, "MI")
    rec, stats = encode_decode(test, configuration, quantizer, tmp_path / (configuration + ".obmi"))
    assert quantizer["fit_subjects"] == [1]
    assert stats["fit_subjects"] == [1]
    spec = configuration_spec(configuration)
    expected_rate = spec["channels"] * spec["sfreq"] * spec["bits"]
    assert stats["nominal_payload_bps"] == expected_rate
    assert stats["payload_bytes"] == 2 * expected_rate // 8
    assert stats["block_header_bytes"] == 2 * BLOCK_HEADER.size
    assert stats["file_header_bytes"] == FILE_HEADER_BYTES
    assert stats["measured_bps"] == expected_rate + stats["framing_bps"]
    assert rec.data_uv.shape == test.data_uv.shape
    assert rec.ch_names == test.ch_names
    assert np.isfinite(rec.data_uv).all()
    assert stats["rmse_uv_full_montage"] >= 0
    assert stats["nmse_full_montage"] >= 0
    assert stats["quantization_applied"]
    steps = np.asarray(quantizer["ranges_uv"]) / (2 ** (spec["bits"] - 1) - 1)
    assert stats["qstep_uv_min"] == float(steps.min())
    assert stats["qstep_uv_median"] == float(np.median(steps))
    assert stats["qstep_uv_max"] == float(steps.max())
    assert stats["qstep_uv_by_channel"] == dict(zip(quantizer["channels"], steps.tolist()))
    assert stats["control_name"] == f"fp{spec['channels']:02d}_fs{spec['sfreq']}"
    _, meta = decode_stream(tmp_path / (configuration + ".obmi"))
    assert meta["sample_type"] == f"int{spec['bits']}"
    assert np.dtype(meta["dtype"]).itemsize == spec["bits"] // 8


def test_scientific_menu_is_19_unique_designs_without_alias_duplicates():
    assert len(GRID_CONFIGURATIONS) == 12
    assert len(FLOAT_CONFIGURATIONS) == 6
    assert len(DEFAULT_CONFIGURATIONS) == len(set(DEFAULT_CONFIGURATIONS)) == 19
    assert not set(DEFAULT_CONFIGURATIONS).intersection(LEGACY_ALIASES)
    rates = {CONFIGURATIONS[name]["channels"] * CONFIGURATIONS[name]["sfreq"] * CONFIGURATIONS[name]["bits"]
             for name in GRID_CONFIGURATIONS}
    assert rates == {4000, 8000, 16000, 32000, 64000}


@pytest.mark.parametrize("configuration", FLOAT_CONFIGURATIONS)
def test_float_controls_store_exact_resampled_float32_without_range_fitting(configuration, tmp_path):
    run = make_run(seconds=2)
    no_fit = fit_quantizer([], configuration, "MI")
    assert no_fit["fit_subjects"] == [] and no_fit["fit_runs"] == []
    path = tmp_path / (configuration + ".obmi")
    rec, stats = encode_decode(run, configuration, no_fit, path)
    spec = configuration_spec(configuration)
    picks = channel_indices(run.ch_names, "MI", spec["channels"])
    divisor = math.gcd(1000, spec["sfreq"])
    expected_sampled = resample_poly(run.data_uv[picks], spec["sfreq"] // divisor,
                                     1000 // divisor, axis=-1, padtype="line").astype(np.float32)
    with path.open("rb") as handle:
        handle.seek(FILE_HEADER_BYTES)
        block, valid, nbytes, _ = BLOCK_HEADER.unpack(handle.read(BLOCK_HEADER.size))
        payload = handle.read(nbytes)
    assert block == 0 and valid == spec["sfreq"]
    stored = np.frombuffer(payload, dtype="<f4").reshape(spec["channels"], spec["sfreq"])
    assert np.array_equal(stored, expected_sampled[:, :spec["sfreq"]])
    expected_restored = resample_poly(expected_sampled, 1000 // divisor,
                                      spec["sfreq"] // divisor, axis=-1, padtype="line").astype(np.float32)
    assert np.array_equal(rec.data_uv[picks], expected_restored)
    assert stats["nominal_payload_bps"] == spec["channels"] * spec["sfreq"] * 32
    assert stats["fit_subjects"] == []
    assert stats["clipping_count"] == 0
    assert not stats["quantization_applied"]
    assert stats["qstep_uv_min"] is None and stats["qstep_uv_median"] is None and stats["qstep_uv_max"] is None
    assert stats["qstep_uv_by_channel"] == {}
    _, metadata = decode_stream(path)
    assert metadata["sample_type"] == "float32"
    assert metadata["ranges_uv"] is None


@pytest.mark.parametrize("configuration", DEFAULT_CONFIGURATIONS)
def test_zero_signal_matches_native_reference_in_every_condition(configuration, tmp_path):
    run = make_run(seconds=1.113)
    zero = replace(run, data_uv=np.zeros_like(run.data_uv))
    fitted = fit_quantizer([zero], configuration, "MI")
    rec, stats = encode_decode(zero, configuration, fitted, tmp_path / (configuration + ".obmi"))
    assert np.array_equal(rec.data_uv, zero.data_uv)
    assert rec.sfreq == zero.sfreq
    assert stats["nmse_full_montage"] == 0


@pytest.mark.parametrize("alias,canonical", LEGACY_ALIASES.items())
def test_legacy_aliases_are_numerically_identical_to_factorial_names(alias, canonical, tmp_path):
    training, testing = make_run(subject=1), make_run(subject=2)
    q_old = fit_quantizer([training], alias, "MI")
    q_new = fit_quantizer([training], canonical, "MI")
    assert q_old["ranges_uv"] == q_new["ranges_uv"]
    assert q_old["fit_runs"] == q_new["fit_runs"]
    old, a = encode_decode(testing, alias, q_old, tmp_path / "legacy.obmi")
    new, b = encode_decode(testing, canonical, q_new, tmp_path / "canonical.obmi")
    # A legacy fitted quantizer may also be used through its canonical name.
    reused, _ = encode_decode(testing, canonical, q_old, tmp_path / "reused.obmi")
    assert np.array_equal(old.data_uv, new.data_uv)
    assert np.array_equal(reused.data_uv, new.data_uv)
    assert a["payload_bytes"] == b["payload_bytes"]
    assert a["nominal_payload_bps"] == b["nominal_payload_bps"] == 16000


@pytest.mark.parametrize("configuration", ["reference", "temporal_8ch_250hz_8bit", "precision_4ch_250hz_16bit"])
def test_decoder_reads_legacy_schema1_without_sample_type(configuration, tmp_path):
    run = make_run()
    fitted = fit_quantizer([run], configuration, "MI")
    path = tmp_path / "legacy_schema.obmi"
    current, _ = encode_decode(run, configuration, fitted, path)
    with path.open("r+b") as handle:
        magic, length, _ = FILE_PREFIX.unpack(handle.read(FILE_PREFIX.size))
        meta = json.loads(handle.read(length))
        for extension in ("sample_type", "precision", "canonical_name", "control_name"):
            meta.pop(extension)
        encoded = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()
        handle.seek(0)
        handle.write(FILE_PREFIX.pack(MAGIC, len(encoded), zlib.crc32(encoded)))
        handle.write(encoded)
        handle.write(bytes(FILE_HEADER_BYTES - FILE_PREFIX.size - len(encoded)))
    reconstructed, metadata = decode_stream(path)
    assert np.array_equal(current.data_uv, reconstructed)
    assert metadata["sample_type"] in {"float32", "int8", "int16"}


@pytest.mark.parametrize("configuration", ["temporal_8ch_250hz_8bit", "precision_4ch_250hz_16bit"])
def test_quantizer_zero_endpoints_and_clipping(configuration, tmp_path):
    run = make_run()
    quantizer = fit_quantizer([run], configuration, "MI")
    n_ch = CONFIGURATIONS[configuration]["channels"]
    quantizer["ranges_uv"] = [10.0] * n_ch
    # A constant avoids transients; reconstruction has the documented finite
    # polyphase FIR's small interpolation-phase gain ripple (<0.1%).
    for level, expected in [(0.0, 0.0), (10.0, 10.0), (-10.0, -10.0), (100.0, 10.0)]:
        constant = replace(run, data_uv=np.full_like(run.data_uv, level))
        rec, stats = encode_decode(constant, configuration, quantizer, tmp_path / "constant.obmi")
        picks = channel_indices(run.ch_names, "MI", n_ch)
        assert np.allclose(rec.data_uv[picks, 50:-50], expected, atol=1e-2)
        assert stats["clipping_fraction"] == (1.0 if level == 100 else 0.0)


def test_partial_final_block_padding_is_counted(tmp_path):
    run = make_run(seconds=1.113)
    name = "spatial_16ch_125hz_8bit"
    quantizer = fit_quantizer([run], name, "MI")
    rec, stats = encode_decode(run, name, quantizer, tmp_path / "partial.obmi")
    assert rec.data_uv.shape[1] == 1113
    assert stats["n_blocks"] == 2
    assert stats["payload_bytes"] == 4000
    assert stats["valid_payload_bits"] + stats["padding_bits"] == 8 * stats["payload_bytes"]
    assert stats["payload_bps"] > 16000
    assert stats["measured_bps"] == pytest.approx(stats["payload_bps"] + stats["framing_bps"])


def test_discard_still_roundtrips_but_leaves_no_stream(tmp_path):
    run = make_run()
    name = "precision_4ch_250hz_16bit"
    quantizer = fit_quantizer([run], name, "MI")
    rec, stats = encode_decode(run, name, quantizer, tmp_path / "discarded.obmi", save_stream=False)
    assert rec.data_uv.shape == run.data_uv.shape
    assert not stats["stream_retained"]
    assert not list(tmp_path.iterdir())


def test_corrupted_payload_is_rejected(tmp_path):
    run = make_run()
    path = tmp_path / "bad.obmi"
    encode_decode(run, "reference", None, path)
    with path.open("r+b") as handle:
        handle.seek(FILE_HEADER_BYTES + BLOCK_HEADER.size + 3)
        byte = handle.read(1)
        handle.seek(-1, 1)
        handle.write(bytes([byte[0] ^ 1]))
    with pytest.raises(ValueError, match="checksum"):
        decode_stream(path)


def test_corrupted_metadata_is_rejected(tmp_path):
    run = make_run()
    path = tmp_path / "bad_metadata.obmi"
    encode_decode(run, "reference", None, path)
    with path.open("r+b") as handle:
        handle.seek(20)
        byte = handle.read(1)
        handle.seek(-1, 1)
        handle.write(bytes([byte[0] ^ 1]))
    with pytest.raises(ValueError, match="metadata checksum"):
        decode_stream(path)


def test_truncated_stream_is_rejected(tmp_path):
    run = make_run()
    path = tmp_path / "truncated.obmi"
    encode_decode(run, "reference", None, path)
    with path.open("r+b") as handle:
        handle.truncate(path.stat().st_size - 1)
    with pytest.raises(ValueError, match="Stream size"):
        decode_stream(path)


def test_same_training_runs_same_seed_same_ranges_and_bytes(tmp_path):
    train = make_run()
    test = make_run(subject=9)
    name = "temporal_8ch_250hz_8bit"
    q1 = fit_quantizer([train], name, "MI", seed=4)
    q2 = fit_quantizer([train], name, "MI", seed=4)
    assert q1 == q2
    _, s1 = encode_decode(test, name, q1, tmp_path / "one.obmi")
    _, s2 = encode_decode(test, name, q2, tmp_path / "two.obmi")
    assert s1["stream_sha256"] == s2["stream_sha256"]


def test_spectral_diagnostic_detects_late_activity_and_records_windows():
    sfreq = 1000
    time = np.arange(180 * sfreq) / sfreq
    late = np.zeros(len(time), dtype=np.float32)
    late[time >= 120] = np.sin(2 * np.pi * 10 * time[time >= 120])
    source = np.stack([late, 2 * late])
    reconstruction = np.zeros_like(source)
    # A first-minute-only diagnostic would report zero spectral error here.
    assert np.array_equal(source[:, :60 * sfreq], reconstruction[:, :60 * sfreq])
    stats = _diagnostics(source, reconstruction, sfreq)
    assert stats["log_spectral_distance_db"] > 1
    windows = stats["spectral_diagnostic_windows_s"]
    assert len(windows) == 6
    assert windows[0][0] == 0
    assert windows[-1][1] == 180
    assert all(end - start == 10 for start, end in windows)
    assert all(windows[i][1] <= windows[i + 1][0] for i in range(5))
    assert stats["spectral_diagnostic_duration_s"] == 60
    assert "separate_Welch" in stats["spectral_diagnostic_domain"]


def test_short_spectral_diagnostic_uses_full_contiguous_run():
    source = make_run(seconds=1.113).data_uv
    stats = _diagnostics(source, source, 1000)
    assert stats["spectral_diagnostic_windows_s"] == [[0.0, 1.113]]
    assert stats["spectral_diagnostic_duration_s"] == 1.113
    assert stats["spectral_diagnostic_domain"] == "full_run_contiguous_Welch_PSD"
    assert stats["log_spectral_distance_db"] == 0
