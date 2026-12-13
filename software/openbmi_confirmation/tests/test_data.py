"""Meaningful data-integrity tests independent of any downloaded EEG."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat, savemat

from openbmi_pilot.data import download_record, load_run, records


def fixture_record(tmp_path, paradigm="MI", **changes):
    record = records(tmp_path, [1], [1], [paradigm])[0]
    path = Path(record["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    class_strings = {
        "MI": ["right", "left"],
        "SSVEP": ["up", "left", "right", "down"],
        "ERP": ["target", "nontarget"],
    }[paradigm]
    pairs = np.empty((len(class_strings), 2), dtype=object)
    for index, name in enumerate(class_strings):
        pairs[index] = [index + 1, name]
    n = len(class_strings)
    structure = {
        "x": np.arange(600, dtype=np.float64).reshape(200, 3),
        "fs": 1000, "chan": np.array(["C3", "Cz", "C4"], dtype=object),
        "t": np.arange(n) * 20 + 1, "y_dec": np.arange(n) + 1,
        "class": pairs,
    }
    structure.update(changes)
    # The deliberately invalid online variable must never be loaded.
    savemat(path, {f"EEG_{paradigm}_train": structure, f"EEG_{paradigm}_test": {"x": [np.nan]}})
    return record


@pytest.mark.parametrize("paradigm", ["MI", "SSVEP", "ERP"])
def test_offline_loader_units_orientation_indices_and_mapping(tmp_path, paradigm):
    record = fixture_record(tmp_path, paradigm)
    run = load_run(record)
    assert run.data_uv.shape == (3, 200)
    assert run.data_uv.dtype == np.float32
    assert run.data_uv[1, 3] == 10  # Original microvolt values, not incorrectly scaled volts.
    np.testing.assert_array_equal(run.events[:, 0], np.arange(len(run.events)) * 20)
    np.testing.assert_array_equal(run.events[:, 1], np.arange(len(run.events)))
    assert run.audit["offline_only"] is True
    assert run.audit["reference"] == "nasion"
    assert run.audit["source_dtype"] == "float64"
    assert run.audit["reference_dtype"] == "float32"
    assert "without unit scaling" in run.audit["reference_conversion"]
    assert len(run.audit["source_sha256"]) == 64
    assert run.audit["synthetic"] is False


def test_zero_based_override_is_explicit(tmp_path):
    record = fixture_record(tmp_path, t=[0, 50])
    with pytest.raises(ValueError, match="outside the recording"):
        load_run(record)
    run = load_run(record, event_index_base="zero")
    assert run.events[0, 0] == 0
    assert run.audit["event_index_base"] == "zero"


def test_swapped_class_mapping_is_rejected(tmp_path):
    pairs = np.array([[1, "left"], [2, "right"]], dtype=object)
    record = fixture_record(tmp_path, **{"class": pairs})
    with pytest.raises(ValueError, match="Refusing silent relabeling"):
        load_run(record)


@pytest.mark.parametrize("changes, message", [
    ({"t": [1, 999]}, "outside the recording"),
    ({"t": [1, 1]}, "Duplicate event samples"),
    ({"y_dec": [1, 1]}, "expected classes"),
    ({"t": [1.5, 80]}, "must be integers"),
    ({"x": np.full((200, 3), np.nan)}, "nonfinite"),
])
def test_invalid_sources_fail_loudly(tmp_path, changes, message):
    record = fixture_record(tmp_path, **changes)
    with pytest.raises(ValueError, match=message):
        load_run(record)


def test_online_only_file_is_rejected(tmp_path):
    record = fixture_record(tmp_path)
    savemat(record["path"], {"EEG_MI_test": {"x": np.zeros((10, 3))}})
    with pytest.raises(ValueError, match="no labelled offline variable"):
        load_run(record)


def test_unsorted_real_style_events_keep_sample_label_pairs_and_audit_permutation(tmp_path):
    # Local reversals occur in the original ERP release. Sorting must never
    # detach ground-truth labels from their event samples.
    record = fixture_record(
        tmp_path, paradigm="ERP", t=[101, 81, 121, 161, 141, 181],
        y_dec=[2, 1, 2, 1, 2, 2],
    )
    run = load_run(record)
    np.testing.assert_array_equal(run.events[:, 0], [80, 100, 120, 140, 160, 180])
    np.testing.assert_array_equal(run.events[:, 1], [0, 1, 1, 1, 0, 1])
    assert run.audit["source_events_out_of_order_pairs"] == 2
    assert run.audit["events_sorted_by_sample"] is True
    assert run.audit["n_event_rows_reordered"] == 4
    assert run.audit["source_row_for_chronological_event"] == [1, 0, 2, 4, 3, 5]


class FakeResponse:
    def __init__(self, status, headers, body):
        self.status_code, self.headers, self.body = status, headers, body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def raise_for_status(self):
        assert self.status_code in (200, 206)

    def iter_content(self, chunk_size):
        yield self.body


def test_resumed_download_appends_only_matching_range(tmp_path, monkeypatch):
    import requests
    record = records(tmp_path, [1], [1], ["MI"])[0]
    path = Path(record["path"])
    path.parent.mkdir(parents=True)
    body = b"MATLAB 5.0 MAT-file" + b"x" * 500
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(body[:128])
    seen = {}
    def get(url, **kwargs):
        seen.update(kwargs["headers"])
        return FakeResponse(206, {"Content-Range": f"bytes 128-{len(body)-1}/{len(body)}"}, body[128:])
    monkeypatch.setattr(requests, "get", get)
    outcome = download_record(record)
    assert seen["Range"] == "bytes=128-"
    assert path.read_bytes() == body
    assert outcome["bytes"] == len(body)
    assert not partial.exists()
    assert path.with_name(path.name + ".download.json").exists()


def test_ignored_range_restarts_instead_of_corrupting_file(tmp_path, monkeypatch):
    import requests
    record = records(tmp_path, [1], [1], ["MI"])[0]
    path = Path(record["path"])
    path.parent.mkdir(parents=True)
    body = b"MATLAB 5.0 MAT-file" + b"x" * 500
    path.with_name(path.name + ".part").write_bytes(body[:128])
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: FakeResponse(200, {"Content-Length": str(len(body))}, body))
    download_record(record)
    assert path.read_bytes() == body


def test_synthetic_root_refuses_real_download(tmp_path):
    (tmp_path / "SYNTHETIC_DATA.json").write_text("{}", encoding="utf-8")
    record = records(tmp_path, [1], [1], ["MI"])[0]
    with pytest.raises(ValueError, match="synthetic"):
        download_record(record)


def test_synthetic_marker_matches_loaded_record(tmp_path):
    record = fixture_record(tmp_path)
    (tmp_path / "SYNTHETIC_DATA.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Data-kind mismatch"):
        load_run(record)
    synthetic_record = records(tmp_path, [1], [1], ["MI"])[0]
    assert load_run(synthetic_record).audit["synthetic"] is True


def test_demo_writer_uses_real_layout_but_is_explicitly_synthetic(tmp_path):
    from openbmi_pilot.synthetic import create_demo
    output = create_demo(tmp_path, subjects=[1], sessions=[1], seed=42)
    assert len(output) == 3
    for record in output:
        run = load_run(record)
        assert run.data_uv.shape[0] == 62
        assert run.sfreq == 1000
        assert run.audit["synthetic"]
        assert set(np.unique(run.events[:, 1])) == set(range(len(run.audit["class_names_zero_based"])))


def test_repeated_demo_creation_preserves_hash_and_mtime(tmp_path):
    from openbmi_pilot.data import sha256_file
    from openbmi_pilot.synthetic import create_demo
    output = create_demo(tmp_path, subjects=[1], sessions=[1], seed=42)
    paths = [Path(record["path"]) for record in output] + [tmp_path / "SYNTHETIC_DATA.json"]
    before = {path: (sha256_file(path), path.stat().st_mtime_ns) for path in paths}
    create_demo(tmp_path, subjects=[1], sessions=[1], seed=42)
    assert before == {path: (sha256_file(path), path.stat().st_mtime_ns) for path in paths}


def test_demo_resume_generates_missing_file_only(tmp_path):
    from openbmi_pilot.data import sha256_file
    from openbmi_pilot.synthetic import create_demo
    output = create_demo(tmp_path, subjects=[1], sessions=[1], seed=42)
    retained = Path(output[0]["path"])
    missing = Path(output[1]["path"])
    before = (sha256_file(retained), retained.stat().st_mtime_ns)
    missing.unlink()
    create_demo(tmp_path, subjects=[1], sessions=[1], seed=42)
    assert missing.exists()
    assert before == (sha256_file(retained), retained.stat().st_mtime_ns)
    assert load_run(output[1]).audit["synthetic"]


def test_demo_parameter_changes_require_fresh_directory(tmp_path):
    from openbmi_pilot.data import sha256_file
    from openbmi_pilot.synthetic import create_demo
    output = create_demo(tmp_path, subjects=[1], sessions=[1], seed=42)
    path = Path(output[0]["path"])
    before = (sha256_file(path), path.stat().st_mtime_ns)
    with pytest.raises(ValueError, match="fresh demo data_dir and work_dir"):
        create_demo(tmp_path, subjects=[1], sessions=[1], seed=43)
    assert before == (sha256_file(path), path.stat().st_mtime_ns)
