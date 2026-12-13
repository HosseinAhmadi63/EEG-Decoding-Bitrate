"""Connection reads the completed development setup and writes only new settings."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def bootstrap(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "confirmation_bootstrap.py"
    spec = importlib.util.spec_from_file_location("confirmation_bootstrap_under_test", path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    monkeypatch.setattr(module.importlib.metadata, "version", lambda name: module.EXPECTED[name])
    monkeypatch.setattr(module.struct, "calcsize", lambda fmt: 8)
    return module


@pytest.fixture
def setup(tmp_path):
    prior = tmp_path / "original pilot"
    source = prior / "openbmi_pilot"; source.mkdir(parents=True)
    (source / "data.py").write_text("# Original source\n")
    data = prior / "data/openbmi"; data.mkdir(parents=True)
    (data / "keep.mat").write_bytes(b"original recording")
    results = prior / "results/pilot"; results.mkdir(parents=True)
    stage2 = tmp_path / "existing stage2"
    (stage2 / "openbmi_pilot").mkdir(parents=True)
    (stage2 / "openbmi_pilot/stage2_pipeline.py").write_text("# Existing stage-2 source\n")
    config = {"prior_pilot_dir": str(prior), "prior_results_dir": str(results), "data_dir": str(data)}
    (stage2 / "local_settings.json").write_text(json.dumps(config))
    output = stage2 / "results/experiment2"; output.mkdir(parents=True)
    (output / "config_resolved.json").write_text(json.dumps(config))
    (output / "completion_status.json").write_text(json.dumps({"complete": True, "completed_conditions": 570,
        "completed_folds": 30, "failures": [], "run_hash": "development-hash"}))
    (output / "experiment.json").write_text(json.dumps({"subjects": list(range(1, 11)), "sessions": [1, 2],
        "paradigms": ["MI", "SSVEP", "ERP"], "run_hash": "development-hash"}))
    new = tmp_path / "new confirmation"; new.mkdir()
    return prior, stage2, new


def manifest(root):
    return {str(path.relative_to(root)): (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
            for path in root.rglob("*") if path.is_file()}


def test_connection_preserves_both_old_folders(bootstrap, setup):
    prior, stage2, new = setup
    before = manifest(prior), manifest(stage2)
    settings = bootstrap.connect('"' + str(stage2) + '"', package_dir=new)
    assert settings["train_data_dir"] == str(prior / "data/openbmi")
    assert settings["test_data_dir"] == str(new / "data/openbmi_confirmation")
    assert settings["prior_stage2_dir"] == str(stage2)
    assert settings["development_confirmed_complete"] is True
    assert set(path.name for path in new.iterdir()) == {"local_settings.json", "_python_path.txt"}
    assert before == (manifest(prior), manifest(stage2))


@pytest.mark.parametrize("change", ["unfinished", "wrong_hash", "wrong_population", "missing_results"])
def test_connection_requires_completed_known_development(bootstrap, setup, change):
    prior, stage2, new = setup
    completion = stage2 / "results/experiment2/completion_status.json"
    if change == "missing_results": completion.unlink()
    elif change == "wrong_population":
        path = stage2 / "results/experiment2/experiment.json"; value = json.loads(path.read_text()); value["subjects"] = [1, 2]; path.write_text(json.dumps(value))
    else:
        value = json.loads(completion.read_text()); value["complete" if change == "unfinished" else "run_hash"] = False if change == "unfinished" else "wrong"
        completion.write_text(json.dumps(value))
    with pytest.raises(ValueError): bootstrap.connect(stage2, package_dir=new)
    assert not list(new.iterdir())


def test_connection_rejects_nested_confirmation_without_writes(bootstrap, setup):
    prior, stage2, new = setup
    with pytest.raises(ValueError, match="beside"): bootstrap.connect(stage2, package_dir=stage2 / "confirmation")


def test_wrong_environment_is_rejected_before_writing(bootstrap, setup, monkeypatch):
    prior, stage2, new = setup
    monkeypatch.setattr(bootstrap.importlib.metadata, "version", lambda name: "0.0.0")
    with pytest.raises(ValueError, match="expected"): bootstrap.connect(stage2, package_dir=new)
    assert not list(new.iterdir())


def test_relocated_layout_falls_back_to_selected_sibling(bootstrap, setup, tmp_path):
    prior, stage2, new = setup
    config = {"prior_pilot_dir": str(tmp_path / "gone"), "data_dir": str(tmp_path / "gone/data"),
              "prior_results_dir": str(tmp_path / "gone/results")}
    # A standard portable folder name is the intended relocation fallback.
    standard = prior.with_name("openbmi_pilot"); prior.rename(standard)
    (stage2 / "local_settings.json").write_text(json.dumps(config))
    settings = bootstrap.connect(stage2, package_dir=new)
    assert settings["prior_pilot_dir"] == str(standard)
    assert settings["train_data_dir"] == str(standard / "data/openbmi")
    assert set(settings["rebased_paths"]) == {"prior_pilot_dir", "train_data_dir", "prior_results_dir"}
