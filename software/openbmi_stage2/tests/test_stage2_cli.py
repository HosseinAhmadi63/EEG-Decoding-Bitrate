"""Reject invalid stage-2 protocols before any output or logging is created."""
from pathlib import Path

import pytest
import yaml

from openbmi_pilot import stage2_cli as cli


@pytest.fixture
def config_file(tmp_path, monkeypatch):
    package = tmp_path / "new stage2"
    package.mkdir()
    monkeypatch.setattr(cli, "PACKAGE_DIR", package)
    config = {"name": "test", "data_dir": "data", "work_dir": "results", "shared_cache_dir": "cache",
              "prior_pilot_dir": str(tmp_path / "original"), "prior_results_dir": str(tmp_path / "original" / "results"),
              "subjects": [1, 2, 3, 4], "outer_test_subjects": [1, 2], "sessions": [1, 2],
              "paradigms": ["MI", "SSVEP", "ERP"], "event_index_base": "matlab", "outer_cv": "loso",
              "inner_splits": 3, "analysis_fs": 250, "seed": 42, "n_jobs": 1, "threads_per_worker": 2,
              "training_storage": "auto", "calibration_arms": ["logistic_oof", "temperature_oof", "prior_mix10", "uncalibrated_softmax"],
              "primary_calibration": "logistic_oof", "configurations": ["reference", "q16_fs125_b08"],
              "allow_synthetic": False}
    path = package / "config.yaml"

    def write(changes=None):
        path.write_text(yaml.safe_dump({**config, **(changes or {})}), encoding="utf-8")
        return path

    return package, config, write


def test_valid_config_resolves_relative_paths_against_new_package(config_file):
    package, _, write = config_file
    result = cli.load_config(write())
    assert result["work_dir"] == str(package / "results")
    assert result["shared_cache_dir"] == str(package / "cache")
    assert result["outer_test_subjects"] == [1, 2]


@pytest.mark.parametrize("changes", [
    {"configurations": ["unknown"]}, {"configurations": ["reference", "reference"]},
    {"calibration_arms": ["temperature_oof"]}, {"calibration_arms": ["logistic_oof", "unknown"]},
    {"calibration_arms": ["logistic_oof", "logistic_oof"]}, {"primary_calibration": "temperature_oof"},
    {"subjects": [1, 2, 3]}, {"subjects": [1, 2, 3, 3]}, {"subjects": [1, 2, 3, 55]},
    {"outer_test_subjects": [5]}, {"outer_test_subjects": [1, 1]}, {"sessions": [0]},
    {"sessions": [1, 1]}, {"paradigms": ["P300"]}, {"analysis_fs": 125},
    {"outer_cv": "random_trials"}, {"inner_splits": 4}, {"n_jobs": 0},
    {"training_storage": "unknown"}, {"event_index_base": "guess"},
])
def test_invalid_protocol_is_rejected(config_file, changes):
    _, _, write = config_file
    with pytest.raises(ValueError):
        cli.load_config(write(changes))


@pytest.mark.parametrize("key", ["work_dir", "shared_cache_dir"])
def test_paths_within_original_pilot_are_rejected_before_logging(config_file, key):
    package, config, write = config_file
    prior = Path(config["prior_pilot_dir"])
    path = write({key: str(prior / "results" / "pilot")})
    with pytest.raises(ValueError):
        cli.load_config(path)
    assert not prior.exists()
    assert not (package / "results").exists()


def test_auto_paths_require_explicit_prior_connection(config_file):
    _, _, write = config_file
    with pytest.raises(ValueError, match="CONNECT"):
        cli.load_config(write({"data_dir": "AUTO"}))
