"""Atomic status writes survive transient Windows file-sharing restrictions."""
from concurrent.futures import ThreadPoolExecutor
import errno
import json
from pathlib import Path
import threading

import numpy as np
import pytest

from openbmi_pilot import io_utils


def windows_error(code):
    error = PermissionError(errno.EACCES, "simulated Windows file lock")
    error.winerror = code
    return error


@pytest.mark.parametrize("code", [5, 32, 33])
def test_transient_windows_replace_failure_retries_atomically(tmp_path, monkeypatch, code):
    path = tmp_path / "status.json"
    path.write_text('{"old": true}', encoding="utf-8")
    replace = io_utils.os.replace
    seen, sleeps = [], []

    def locked_then_available(source, destination):
        seen.append(Path(source))
        assert io_utils.read_json(source) == {"new": True}
        if len(seen) < 3:
            assert io_utils.read_json(path) == {"old": True}
            raise windows_error(code)
        replace(source, destination)

    monkeypatch.setattr(io_utils.os, "replace", locked_then_available)
    monkeypatch.setattr(io_utils.time, "sleep", sleeps.append)
    io_utils.write_json(path, {"new": True})
    assert io_utils.read_json(path) == {"new": True}
    assert len(seen) == 3 and len(set(seen)) == 1
    assert sleeps == list(io_utils._JSON_REPLACE_RETRY_DELAYS[:2])
    assert not list(tmp_path.glob("*.tmp"))


def test_permanent_windows_replace_failure_is_bounded_and_cleans_temp(tmp_path, monkeypatch):
    path = tmp_path / "complete.json"
    path.write_text('{"complete": true}', encoding="utf-8")
    calls, sleeps = [], []
    error = windows_error(5)

    def locked(source, destination):
        calls.append(Path(source))
        raise error

    monkeypatch.setattr(io_utils.os, "replace", locked)
    monkeypatch.setattr(io_utils.time, "sleep", sleeps.append)
    with pytest.raises(PermissionError) as caught:
        io_utils.write_json(path, {"complete": False})
    assert caught.value is error
    assert len(calls) == len(io_utils._JSON_REPLACE_RETRY_DELAYS) + 1
    assert sleeps == list(io_utils._JSON_REPLACE_RETRY_DELAYS)
    assert io_utils.read_json(path) == {"complete": True}
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("error", [PermissionError(errno.EACCES, "ordinary permission failure"),
                                  OSError(errno.ENOSPC, "disk full"), windows_error(123)])
def test_nontransient_replace_failure_is_not_retried(tmp_path, monkeypatch, error):
    calls, sleeps = [], []

    def fail(source, destination):
        calls.append(source)
        raise error

    monkeypatch.setattr(io_utils.os, "replace", fail)
    monkeypatch.setattr(io_utils.time, "sleep", sleeps.append)
    with pytest.raises(OSError) as caught:
        io_utils.write_json(tmp_path / "status.json", {"value": 1})
    assert caught.value is error
    assert len(calls) == 1 and sleeps == []
    assert not list(tmp_path.glob("*.tmp"))


def test_concurrent_writers_use_distinct_temporary_files(tmp_path, monkeypatch):
    path = tmp_path / "status.json"
    replace = io_utils.os.replace
    barrier = threading.Barrier(2)
    seen = set()
    lock = threading.Lock()

    def synchronized_replace(source, destination):
        with lock:
            first_attempt = Path(source) not in seen
            seen.add(Path(source))
        if first_attempt:
            barrier.wait(timeout=5)
        replace(source, destination)

    monkeypatch.setattr(io_utils.os, "replace", synchronized_replace)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(io_utils.write_json, path, {"writer": number}) for number in range(2)]
        for future in futures:
            future.result(timeout=10)
    assert len(seen) == 2
    assert io_utils.read_json(path) in [{"writer": 0}, {"writer": 1}]
    assert not list(tmp_path.glob("*.tmp"))


def test_json_format_and_numpy_path_values_are_preserved(tmp_path):
    path = tmp_path / "nested" / "status.json"
    io_utils.write_json(path, {"array": np.array([1, 2]), "scalar": np.int64(3), "path": Path("EEG"),
                               "text": "microvolt \u00b5V"})
    assert io_utils.read_json(path) == {"array": [1, 2], "scalar": 3, "path": "EEG", "text": "microvolt \u00b5V"}
    assert path.read_text(encoding="utf-8") == json.dumps(io_utils.read_json(path), indent=2, allow_nan=False)


def test_invalid_json_value_does_not_touch_existing_file(tmp_path):
    path = tmp_path / "complete.json"
    io_utils.write_json(path, {"complete": True})
    with pytest.raises(ValueError):
        io_utils.write_json(path, {"score": float("nan")})
    assert io_utils.read_json(path) == {"complete": True}
    assert not list(tmp_path.glob("*.tmp"))


def test_cleanup_error_does_not_mask_replace_failure(tmp_path, monkeypatch):
    error = OSError(errno.ENOSPC, "disk full")

    def fail_replace(source, destination):
        raise error

    def fail_unlink(self, *args, **kwargs):
        raise PermissionError("temporary file locked during cleanup")

    monkeypatch.setattr(io_utils.os, "replace", fail_replace)
    monkeypatch.setattr(Path, "unlink", fail_unlink)
    with pytest.raises(OSError) as caught:
        io_utils.write_json(tmp_path / "status.json", {"value": 1})
    assert caught.value is error
