"""Connect stage 2 to the completed pilot without changing its files."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import struct
import sys
from pathlib import Path


def connect(prior, package_dir=None):
    root = Path(package_dir or Path(__file__).resolve().parent).resolve()
    prior = Path(str(prior).strip().strip('"')).expanduser().resolve()
    if root == prior or root.is_relative_to(prior):
        raise ValueError("Extract stage 2 beside the original pilot, into its own folder.")
    if not (prior / "openbmi_pilot" / "data.py").is_file():
        raise ValueError("Choose the original openbmi_pilot folder containing its numbered launchers.")
    if sys.version_info[:2] not in [(3, 11), (3, 12)] or struct.calcsize("P") != 8:
        raise ValueError("Use the original pilot's 64-bit Python 3.11/3.12 environment.")
    expected = {"numpy": "2.2.6", "scipy": "1.15.3", "scikit-learn": "1.6.1", "mne": "1.9.0",
                "pandas": "2.2.3", "matplotlib": "3.10.1", "joblib": "1.4.2", "PyYAML": "6.0.2"}
    for name, version in expected.items():
        actual = importlib.metadata.version(name)
        if actual != version:
            raise ValueError(f"The prior environment has {name} {actual}; expected {version}. "
                             "Use the environment that ran the completed pilot.")
    resolved_path = prior / "results" / "pilot" / "config_resolved.json"
    if resolved_path.exists():
        old = json.loads(resolved_path.read_text(encoding="utf-8"))
        data = Path(old["data_dir"])
        results = Path(old["work_dir"])
    else:
        import yaml
        old = yaml.safe_load((prior / "configs" / "pilot.yaml").read_text(encoding="utf-8"))
        data, results = Path(old["data_dir"]), Path(old["work_dir"])
        if not data.is_absolute():
            data = prior / data
        if not results.is_absolute():
            results = prior / results
    rebased = []
    if not data.is_dir() and (prior / "data" / "openbmi").is_dir():
        data = prior / "data" / "openbmi"; rebased.append("data_dir")
    if not results.is_dir() and (prior / "results" / "pilot").is_dir():
        results = prior / "results" / "pilot"; rebased.append("prior_results_dir")
    if not data.is_dir():
        raise ValueError(f"Neither the recorded data folder ({data}) nor the selected pilot's data/openbmi exists. "
                         "Restore the recording location or correct the original pilot configuration, then reconnect.")
    settings = {"schema": 1, "prior_pilot_dir": str(prior), "prior_results_dir": str(results.resolve()),
                "data_dir": str(data.resolve()), "python_executable": sys.executable,
                "source": "existing completed pilot; read-only source/cache reuse", "rebased_paths": rebased}
    (root / "local_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    (root / "_python_path.txt").write_text(sys.executable + "\n", encoding="utf-8")
    print("CONNECTED. The original pilot's data, results, and environment were not modified.")
    print("Existing recordings:", data)
    print("Prior results:", results)
    print("New results:", root / "results" / "experiment2")
    return settings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior_pilot_dir")
    args = parser.parse_args()
    try:
        connect(args.prior_pilot_dir)
    except Exception as error:
        print("CONNECTION FAILED:", error, file=sys.stderr)
        raise SystemExit(1)
