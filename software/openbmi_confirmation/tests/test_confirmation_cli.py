"""CLI boundaries protect old data and keep the frozen confirmation workflow exclusive."""
from copy import deepcopy
import json
from pathlib import Path, PurePosixPath, PureWindowsPath

import pytest
import yaml

from openbmi_pilot import confirmation_cli as cli


@pytest.fixture
def configured(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[1] / "configs/full.yaml"
    baseline = yaml.safe_load(source.read_text(encoding="utf-8"))
    package = tmp_path / "new confirmation with spaces"
    package.mkdir()
    old = tmp_path / "existing setup"
    training = old / "openbmi_pilot" / "data" / "openbmi"
    baseline.update(prior_stage2_dir=str(old / "openbmi_stage2"),
                    prior_pilot_dir=str(old / "openbmi_pilot"),
                    prior_results_dir=str(old / "openbmi_pilot" / "results" / "pilot"),
                    train_data_dir=str(training), prior_test_search_dirs=[str(training)])
    monkeypatch.setattr(cli, "PACKAGE_DIR", package)
    path = package / "configuration.yaml"

    def write(changes=None):
        values = deepcopy(baseline)
        values.update(changes or {})
        path.write_text(json.dumps(values, indent=2), encoding="utf-8")
        return path

    return package, old, baseline, write


def test_relative_paths_use_the_new_package_without_creating_outputs(configured):
    package, old, _, write = configured
    config = cli.load_config(write())
    assert config["test_data_dir"] == str(package / "data/openbmi_confirmation")
    assert config["work_dir"] == str(package / "results/confirmation")
    assert config["training_cache_dir"] == str(package / "results/training_cache")
    assert config["test_cache_dir"] == str(package / "results/test_cache")
    assert config["training_subjects"] == list(range(1, 11))
    assert config["test_subjects"] == list(range(11, 55))
    assert not old.exists()
    assert not (package / "results").exists()


@pytest.mark.parametrize("key", ["work_dir", "training_cache_dir", "test_cache_dir", "test_data_dir"])
@pytest.mark.parametrize("location", ["inside_old", "old_ancestor"])
def test_all_write_paths_reject_protected_directories_before_any_logging(configured, key, location, monkeypatch):
    package, old, _, write = configured
    target = old / "openbmi_stage2" / "results" if location == "inside_old" else old
    calls = []
    monkeypatch.setattr(cli, "configure_logging", lambda *_: calls.append("logger"))
    path = write({key: str(target)})
    assert cli.main(["plan", "--config", str(path)]) == 1
    assert not calls
    assert not old.exists()
    assert not (package / "results").exists()


@pytest.mark.parametrize("location", ["same", "training_inside_test", "test_inside_training"])
def test_training_and_removable_test_caches_cannot_overlap(configured, location):
    package, _, _, write = configured
    first, second = "cache/train", "cache/test"
    if location == "same":
        first = second = "cache/shared"
    elif location == "training_inside_test":
        first, second = "cache/test/MI/subject_11", "cache/test"
    else:
        first, second = "cache/train", "cache/train/test"
    with pytest.raises(ValueError, match="separate and non-nested"):
        cli.load_config(write({"training_cache_dir": first, "test_cache_dir": second}))
    assert not (package / "cache").exists()


@pytest.mark.parametrize("changes", [
    {"test_subjects": list(range(11, 54))},
    {"training_subjects": list(range(1, 10))},
    {"training_subjects": list(range(2, 12))},
    {"test_subjects": list(range(11, 54)) + [53]},
    {"configurations": ["reference"]},
    {"primary_calibration": "temperature_oof"},
])
def test_real_cohort_and_analysis_panel_are_fixed(configured, changes):
    package, _, _, write = configured
    with pytest.raises(ValueError):
        cli.load_config(write(changes))
    assert not (package / "results").exists()


def test_doctor_checks_source_without_a_connection_or_data(configured, monkeypatch, capsys):
    package, _, _, _ = configured
    monkeypatch.setattr(cli, "environment", lambda: {"python": "fixture"})
    assert cli.main(["doctor"]) == 0
    output, _ = json.JSONDecoder().raw_decode(capsys.readouterr().out)
    assert output["active_package"] == str(package)
    assert output["python"] == "fixture"
    assert not (package / "results").exists()


@pytest.mark.parametrize("package", [
    PureWindowsPath(r"C:\Lab data\new confirmation with spaces"),
    PureWindowsPath("C:/Lab data/confirmation \u03b2"),
    PurePosixPath("/lab data/new confirmation with spaces"),
])
def test_doctor_json_round_trips_windows_unicode_and_posix_paths(package, monkeypatch, capsys):
    monkeypatch.setattr(cli, "PACKAGE_DIR", package)
    monkeypatch.setattr(cli, "environment", lambda: {"python": "fixture"})
    assert cli.main(["doctor"]) == 0
    text = capsys.readouterr().out
    output, end = json.JSONDecoder().raw_decode(text)
    assert output["active_package"] == str(package)
    assert output["python"] == "fixture"
    assert "New confirmation source selected" in text[end:]


@pytest.mark.parametrize("jobs", ["0", "-1"])
def test_invalid_worker_override_is_rejected_before_opening_outputs(configured, jobs):
    package, _, _, write = configured
    assert cli.main(["fit", "--config", str(write()), "--jobs", jobs]) == 1
    assert not (package / "results").exists()


def test_one_os_lock_excludes_another_command_and_releases_normally(tmp_path):
    root = tmp_path / "results with spaces"
    with cli.exclusive_command(root):
        with pytest.raises(ValueError, match="Another confirmation command"):
            with cli.exclusive_command(root):
                pytest.fail("Concurrent experiment command acquired the lock")
    # A persistent lock file is only a carrier; the OS lock is no longer held.
    assert (root / ".confirmation.lock").exists()
    with cli.exclusive_command(root):
        pass


def test_exception_releases_the_os_lock_without_manual_lock_deletion(tmp_path):
    root = tmp_path / "results"
    with pytest.raises(RuntimeError, match="interrupted"):
        with cli.exclusive_command(root):
            raise RuntimeError("interrupted")
    with cli.exclusive_command(root):
        pass


def test_failed_frozen_contract_blocks_execution_and_configuration_rewrite(configured, monkeypatch):
    from openbmi_pilot import confirmation_contract
    package, _, _, write = configured
    path = write()
    root = package / "results/confirmation"
    root.mkdir(parents=True)
    (root / "FROZEN_CONTRACT.json").write_text("{}", encoding="utf-8")
    logs = []
    monkeypatch.setattr(cli, "configure_logging", lambda *_: logs.append(True))

    def reject(*_):
        raise ValueError("Frozen fixture differs")

    monkeypatch.setattr(confirmation_contract, "verify_contract", reject)
    assert cli.main(["fit", "--config", str(path)]) == 1
    assert not logs
    assert not (root / "config_resolved.json").exists()
    with cli.exclusive_command(root):
        pass


def test_demo_refuses_real_configuration_without_creating_eeg_data(configured, monkeypatch):
    package, old, _, write = configured
    monkeypatch.setattr(cli, "configure_logging", lambda *_: None)
    assert cli.main(["demo", "--config", str(write())]) == 1
    assert not (package / "data").exists()
    assert not old.exists()
