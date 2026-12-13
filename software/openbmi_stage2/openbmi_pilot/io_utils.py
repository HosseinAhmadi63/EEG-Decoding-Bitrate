from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


# Windows readers and antivirus/file-indexing tools can briefly prevent an
# atomic replacement. Keep the existing file intact while waiting, and give
# permanent permission failures a bounded, visible failure path.
_JSON_REPLACE_RETRY_DELAYS = (.05, .1, .2, .4, .8, 1.6, 2., 2., 2.)
_WINDOWS_RETRYABLE_REPLACE_ERRORS = {5, 32, 33}


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def write_json(path, value):
    path = Path(path)
    payload = json.dumps(value, indent=2, default=json_default, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        # Each writer owns a different sibling file. Close it before replacing
        # the destination, as Windows cannot rename an open temporary file.
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temp = Path(stream.name)
            stream.write(payload)
        for attempt in range(len(_JSON_REPLACE_RETRY_DELAYS) + 1):
            try:
                os.replace(temp, path)
                return
            except OSError as error:
                if (getattr(error, "winerror", None) not in _WINDOWS_RETRYABLE_REPLACE_ERRORS
                        or attempt == len(_JSON_REPLACE_RETRY_DELAYS)):
                    raise
                time.sleep(_JSON_REPLACE_RETRY_DELAYS[attempt])
    finally:
        if temp is not None:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                # Cleanup must not hide the original permission/write error.
                pass


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def experiment_hash(config):
    # Hardware/work locations affect execution, not the scientific configuration.
    scientific = {k: v for k, v in config.items() if k not in {
        "data_dir", "work_dir", "package_dir", "config_path", "n_jobs", "threads_per_worker"}}
    digest = hashlib.sha256(json.dumps(scientific, sort_keys=True).encode())
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def environment():
    distributions = ["numpy", "scipy", "scikit-learn", "mne", "pandas", "matplotlib",
                     "joblib", "threadpoolctl", "requests", "PyYAML"]
    return {
        "python": sys.version, "executable": sys.executable,
        "platform": platform.platform(), "machine": platform.machine(),
        "cpu_count": os.cpu_count(), "versions": {
            name: importlib.metadata.version(name) for name in distributions},
        "gpu_used": False,
        "compute_note": "The specified classical pilot uses CPU; CUDA/PyTorch are not required.",
    }
