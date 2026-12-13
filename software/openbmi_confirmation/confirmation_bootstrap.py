"""Connect a separate confirmation package to the completed Windows development setup."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import struct
import sys


EXPECTED = {"numpy": "2.2.6", "scipy": "1.15.3", "scikit-learn": "1.6.1", "mne": "1.9.0",
            "pandas": "2.2.3", "matplotlib": "3.10.1", "joblib": "1.4.2", "PyYAML": "6.0.2",
            "requests": "2.32.3"}


def _path(value):
    return Path(str(value).strip().strip('"')).expanduser().resolve()


def connect(prior_stage2, package_dir=None):
    root = _path(package_dir or Path(__file__).resolve().parent)
    stage2 = _path(prior_stage2)
    if root == stage2 or root.is_relative_to(stage2) or stage2.is_relative_to(root):
        raise ValueError("Extract confirmation beside the existing stage-2 folder, in its own folder.")
    if not (stage2 / "openbmi_pilot" / "stage2_pipeline.py").is_file():
        raise ValueError("Choose the existing openbmi_stage2 folder containing its numbered launchers.")
    if sys.version_info[:2] not in {(3, 11), (3, 12)} or struct.calcsize("P") != 8:
        raise ValueError("Use the existing 64-bit Python 3.11/3.12 environment that ran stage 2.")
    for name, version in EXPECTED.items():
        actual = importlib.metadata.version(name)
        if actual != version:
            raise ValueError(f"The existing environment has {name} {actual}; expected {version}. "
                             "Use the original completed experiment's environment.")
    settings_path = stage2 / "local_settings.json"
    resolved = stage2 / "results" / "experiment2" / "config_resolved.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.is_file() else {}
    old = json.loads(resolved.read_text(encoding="utf-8")) if resolved.is_file() else {}
    prior = _path(settings.get("prior_pilot_dir") or old.get("prior_pilot_dir") or stage2.parent / "openbmi_pilot")
    rebased = []
    if not (prior / "openbmi_pilot" / "data.py").is_file():
        sibling = stage2.parent / "openbmi_pilot"
        if (sibling / "openbmi_pilot" / "data.py").is_file():
            prior = sibling.resolve(); rebased.append("prior_pilot_dir")
        else:
            raise ValueError("The original openbmi_pilot source/environment folder is unavailable. Restore it, then reconnect.")
    if root == prior or root.is_relative_to(prior) or prior.is_relative_to(root):
        raise ValueError("The confirmation folder must be separate from the original pilot folder.")
    data = _path(settings.get("data_dir") or old.get("data_dir") or prior / "data" / "openbmi")
    if not data.is_dir() and (prior / "data" / "openbmi").is_dir():
        data = (prior / "data" / "openbmi").resolve(); rebased.append("train_data_dir")
    if not data.is_dir():
        raise ValueError("The existing development recordings are unavailable. Restore their location before connecting.")
    prior_results = _path(settings.get("prior_results_dir") or old.get("prior_results_dir") or prior / "results" / "pilot")
    if not prior_results.is_dir() and (prior / "results" / "pilot").is_dir():
        prior_results = (prior / "results" / "pilot").resolve(); rebased.append("prior_results_dir")
    stage2_results = stage2 / "results" / "experiment2"
    completion = stage2_results / "completion_status.json"
    experiment = stage2_results / "experiment.json"
    if not completion.is_file() or not experiment.is_file():
        raise ValueError("The completed stage-2 results are unavailable; choose the folder with results/experiment2.")
    status = json.loads(completion.read_text(encoding="utf-8"))
    development = json.loads(experiment.read_text(encoding="utf-8"))
    if (status.get("complete") is not True or status.get("completed_conditions") != 570
            or status.get("completed_folds") != 30 or status.get("failures")
            or not development.get("run_hash")
            or status.get("run_hash") != development.get("run_hash")
            or development.get("subjects") != list(range(1, 11))
            or development.get("sessions") != [1, 2]
            or set(development.get("paradigms", [])) != {"MI", "SSVEP", "ERP"}):
        raise ValueError("The selected development run is not the completed 10-person, 570-condition stage-2 run.")
    result = {"schema": 1, "prior_stage2_dir": str(stage2), "prior_stage2_results_dir": str(stage2_results),
              "prior_pilot_dir": str(prior), "prior_results_dir": str(prior_results),
              "train_data_dir": str(data), "test_data_dir": str(root / "data" / "openbmi_confirmation"),
              "prior_test_search_dirs": [str(data)], "python_executable": sys.executable,
              "development_run_hash": development.get("run_hash"), "development_confirmed_complete": True,
              "rebased_paths": rebased,
              "source": "Existing completed development setup; old files and environment remain read-only"}
    (root / "local_settings.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (root / "_python_path.txt").write_text(sys.executable + "\n", encoding="utf-8")
    print("CONNECTED. Existing development data, results, and Python packages were not changed.")
    print("Training recordings (participants 1-10):", data)
    print("Additional test recordings (participants 11-54):", result["test_data_dir"])
    print("Confirmation results:", root / "results" / "confirmation")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior_stage2_dir")
    args = parser.parse_args()
    try:
        connect(args.prior_stage2_dir)
    except Exception as error:
        print("CONNECTION FAILED:", error, file=sys.stderr)
        raise SystemExit(1)
