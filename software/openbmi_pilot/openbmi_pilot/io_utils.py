from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np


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
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, default=json_default, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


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
