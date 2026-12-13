"""Connection writes stage-2 settings and leaves prior package bytes untouched."""
from pathlib import Path
import hashlib
import importlib.util
import json
import shutil

import pytest


EXPECTED = {"numpy": "2.2.6", "scipy": "1.15.3", "scikit-learn": "1.6.1", "mne": "1.9.0",
            "pandas": "2.2.3", "matplotlib": "3.10.1", "joblib": "1.4.2", "PyYAML": "6.0.2"}


@pytest.fixture
def bootstrap(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "bootstrap_windows.py"
    spec = importlib.util.spec_from_file_location("bootstrap_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.importlib.metadata, "version", lambda name: EXPECTED[name])
    monkeypatch.setattr(module.struct, "calcsize", lambda fmt: 8)
    return module


@pytest.fixture
def prior(tmp_path):
    old = tmp_path / "original pilot"
    (old / "openbmi_pilot").mkdir(parents=True)
    (old / "openbmi_pilot" / "data.py").write_text("# Original source fixture\n", encoding="utf-8")
    (old / "data" / "openbmi").mkdir(parents=True)
    (old / "data" / "openbmi" / "recording.mat").write_bytes(b"original data fixture")
    results = old / "results" / "pilot"
    results.mkdir(parents=True)
    config = {"data_dir": str(old / "data" / "openbmi"), "work_dir": str(results)}
    (results / "config_resolved.json").write_text(json.dumps(config), encoding="utf-8")
    (results / "keep_results.json").write_text('{"completed": true}', encoding="utf-8")
    return old


def _manifest(directory):
    return {str(p.relative_to(directory)): (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
            for p in directory.rglob("*") if p.is_file()}


def test_connection_uses_prior_environment_and_writes_only_new_settings(bootstrap, prior, tmp_path):
    new = tmp_path / "new stage2"
    new.mkdir()
    before = _manifest(prior)
    settings = bootstrap.connect('"' + str(prior) + '"', package_dir=new)
    assert settings["prior_pilot_dir"] == str(prior.resolve())
    assert settings["data_dir"] == str((prior / "data" / "openbmi").resolve())
    assert settings["python_executable"] == bootstrap.sys.executable
    assert set(p.name for p in new.iterdir()) == {"local_settings.json", "_python_path.txt"}
    assert (new / "_python_path.txt").read_text().strip() == bootstrap.sys.executable
    assert _manifest(prior) == before


@pytest.mark.parametrize("location", ["same", "nested"])
def test_connection_rejects_stage2_inside_original(bootstrap, prior, location):
    new = prior if location == "same" else prior / "stage2"
    new.mkdir(exist_ok=True)
    with pytest.raises(ValueError, match="beside the original"):
        bootstrap.connect(prior, package_dir=new)
    assert not (new / "local_settings.json").exists()


def test_connection_rejects_wrong_dependency_version_without_writing(bootstrap, prior, tmp_path, monkeypatch):
    new = tmp_path / "new"
    new.mkdir()
    monkeypatch.setattr(bootstrap.importlib.metadata, "version", lambda name: "0.0.0")
    before = _manifest(prior)
    with pytest.raises(ValueError, match="expected"):
        bootstrap.connect(prior, package_dir=new)
    assert not list(new.iterdir())
    assert _manifest(prior) == before


def test_connection_rejects_32bit_python_without_writing(bootstrap, prior, tmp_path, monkeypatch):
    new = tmp_path / "new"
    new.mkdir()
    monkeypatch.setattr(bootstrap.struct, "calcsize", lambda fmt: 4)
    with pytest.raises(ValueError, match="64-bit"):
        bootstrap.connect(prior, package_dir=new)
    assert not list(new.iterdir())


def test_connection_requires_original_source(bootstrap, tmp_path):
    old, new = tmp_path / "missing original", tmp_path / "new"
    old.mkdir(); new.mkdir()
    with pytest.raises(ValueError, match="original openbmi_pilot"):
        bootstrap.connect(old, package_dir=new)
    assert not list(new.iterdir())


def test_connection_requires_existing_recordings(bootstrap, prior, tmp_path):
    new = tmp_path / "new"
    new.mkdir()
    path = prior / "results" / "pilot" / "config_resolved.json"
    config = json.loads(path.read_text())
    config["data_dir"] = str(prior / "missing-data")
    path.write_text(json.dumps(config), encoding="utf-8")
    # Both the recorded location and the portable relocated layout are absent.
    shutil.rmtree(prior / "data" / "openbmi")
    before = _manifest(prior)
    with pytest.raises(ValueError, match="Neither the recorded data folder"):
        bootstrap.connect(prior, package_dir=new)
    assert not list(new.iterdir())
    assert _manifest(prior) == before


def test_connection_rebases_relocated_pilot_paths_without_changing_original(bootstrap, prior, tmp_path):
    new = tmp_path / "new"
    new.mkdir()
    path = prior / "results" / "pilot" / "config_resolved.json"
    config = json.loads(path.read_text())
    config["data_dir"] = str(tmp_path / "former-location" / "data" / "openbmi")
    config["work_dir"] = str(tmp_path / "former-location" / "results" / "pilot")
    path.write_text(json.dumps(config), encoding="utf-8")
    before = _manifest(prior)
    settings = bootstrap.connect(prior, package_dir=new)
    assert settings["data_dir"] == str((prior / "data" / "openbmi").resolve())
    assert settings["prior_results_dir"] == str((prior / "results" / "pilot").resolve())
    assert settings["rebased_paths"] == ["data_dir", "prior_results_dir"]
    assert _manifest(prior) == before
    assert json.loads((new / "local_settings.json").read_text())["rebased_paths"] == settings["rebased_paths"]


def test_yaml_fallback_resolves_paths_relative_to_original(bootstrap, prior, tmp_path):
    new = tmp_path / "new"
    new.mkdir()
    (prior / "results" / "pilot" / "config_resolved.json").unlink()
    configs = prior / "configs"
    configs.mkdir()
    (configs / "pilot.yaml").write_text("data_dir: data/openbmi\nwork_dir: results/pilot\n", encoding="utf-8")
    before = _manifest(prior)
    result = bootstrap.connect(prior, package_dir=new)
    assert result["data_dir"] == str((prior / "data" / "openbmi").resolve())
    assert result["prior_results_dir"] == str((prior / "results" / "pilot").resolve())
    assert _manifest(prior) == before
