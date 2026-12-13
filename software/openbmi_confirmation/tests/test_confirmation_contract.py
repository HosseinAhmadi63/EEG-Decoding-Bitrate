import copy
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from openbmi_pilot import confirmation_contract as contract
from openbmi_pilot.io_utils import file_sha256, read_json, write_json


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    config = yaml.safe_load((Path(__file__).parents[1] / "configs/full.yaml").read_text())
    config["work_dir"] = str(tmp_path / "results")
    monkeypatch.setattr(contract, "source_fingerprints", lambda: {"method": "a" * 64})
    monkeypatch.setattr(contract, "runtime_signature", lambda: {"python": "test", "versions": {"numpy": "test"}})
    prepared = [{"subject": s, "session": d, "paradigm": p,
                 "source_sha256": hashlib.sha256(f"{s}/{d}/{p}".encode()).hexdigest()}
                for s in config["training_subjects"] for d in config["sessions"] for p in config["paradigms"]]
    saved = contract.freeze_contract(config, prepared)
    return config, prepared, saved


def models(config):
    root = Path(config["work_dir"])
    saved = contract.verify_contract(config)
    groups = [config["training_subjects"][::3], config["training_subjects"][1::3], config["training_subjects"][2::3]]
    folds = [{"train_subjects": [s for s in config["training_subjects"] if s not in val], "validation_subjects": val}
             for val in groups]
    entries = []
    for paradigm in config["paradigms"]:
        for condition in config["configurations"]:
            rel = Path("trained") / paradigm / condition
            directory = root / rel
            directory.mkdir(parents=True)
            (directory / "decoder.joblib").write_bytes(b"inert model bytes; never deserialized in this test")
            trained = config["training_subjects"] if condition.startswith("q") else []
            write_json(directory / "quantizer.json", {"configuration": condition, "fit_subjects": trained})
            write_json(directory / "fit_audit.json", {"training_subjects": config["training_subjects"], "inner_folds": folds})
            entries.append({"paradigm": paradigm, "configuration": condition, "directory": rel.as_posix(),
                            "condition_hash": contract.condition_hash(saved["protocol_hash"], condition),
                            "artifacts": {name: file_sha256(directory / name) for name in
                                          ["decoder.joblib", "quantizer.json", "fit_audit.json"]}})
    return contract.write_models_manifest(config, entries)


def test_real_cohort_panel_and_inference_are_fixed(frozen):
    config, _, _ = frozen
    for key, wrong in [("test_subjects", list(range(11, 31))), ("training_subjects", [1, 2, 3, 11]),
                       ("seed", 123), ("signflip_resamples", 1000), ("primary_calibration", "temperature_oof"),
                       ("configurations", config["configurations"][:-1])]:
        changed = {**config, key: wrong}
        with pytest.raises(ValueError):
            contract.validate_scientific_config(changed)


def test_contract_resume_allows_execution_changes_without_rewriting(frozen):
    config, prepared, saved = frozen
    path = Path(config["work_dir"]) / "FROZEN_CONTRACT.json"
    before = path.read_bytes(), path.stat().st_mtime_ns
    changed = {**config, "n_jobs": 1, "training_storage": "memmap", "test_data_dir": "another/location"}
    assert contract.freeze_contract(changed, prepared)["protocol_hash"] == saved["protocol_hash"]
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before


def test_contract_rejects_changed_training_source_and_scientific_config(frozen):
    config, prepared, _ = frozen
    changed = copy.deepcopy(prepared)
    changed[0]["source_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="Development data changed"):
        contract.verify_contract(config, changed)
    with pytest.raises(ValueError, match="scientific code or settings changed"):
        contract.verify_contract({**config, "cohort_statement": "changed after freeze"})


def test_contract_rejects_source_and_runtime_drift(frozen, monkeypatch):
    config, _, _ = frozen
    monkeypatch.setattr(contract, "runtime_signature", lambda: {"python": "new"})
    with pytest.raises(ValueError, match="versions changed"):
        contract.verify_contract(config)
    monkeypatch.setattr(contract, "runtime_signature", lambda: {"python": "test", "versions": {"numpy": "test"}})
    monkeypatch.setattr(contract, "source_fingerprints", lambda: {"method": "b" * 64})
    with pytest.raises(ValueError, match="scientific code or settings changed"):
        contract.verify_contract(config)


def test_contract_detects_edited_receipt(frozen):
    config, _, _ = frozen
    path = Path(config["work_dir"]) / "FROZEN_CONTRACT.json"
    value = read_json(path)
    value["training_hash"] = "0" * 64
    write_json(path, value)
    with pytest.raises(ValueError, match="saved frozen contract"):
        contract.verify_contract(config)


def test_training_identity_refuses_test_people_duplicates_or_missing_records(frozen):
    config, prepared, _ = frozen
    for records in [prepared[:-1], prepared + prepared[:1], [{**prepared[0], "subject": 11}] + prepared[1:]]:
        with pytest.raises(ValueError, match="Training source records"):
            contract.training_identity(config, records)


def test_all24_frozen_models_are_required_and_artifacts_checked(frozen):
    config, _, _ = frozen
    with pytest.raises(ValueError, match="must be fitted"):
        contract.verify_models_manifest(config)
    manifest = models(config)
    assert len(manifest["models"]) == 24
    assert contract.verify_models_manifest(config)["manifest_digest"] == manifest["manifest_digest"]
    path = Path(config["work_dir"]) / manifest["models"][0]["directory"] / "decoder.joblib"
    path.write_bytes(b"modified model")
    with pytest.raises(ValueError, match="artifact changed"):
        contract.verify_models_manifest(config)


def test_inner_validation_partition_and_quantizer_cannot_use_confirmation(frozen):
    config, _, _ = frozen
    manifest = models(config)
    first = next(row for row in manifest["models"] if row["configuration"].startswith("q"))
    path = Path(config["work_dir"]) / first["directory"] / "quantizer.json"
    write_json(path, {"configuration": first["configuration"], "fit_subjects": config["training_subjects"] + [11]})
    first["artifacts"]["quantizer.json"] = file_sha256(path)
    with pytest.raises(ValueError, match="encoder was not fitted exclusively"):
        contract.write_models_manifest(config, manifest["models"])


def test_missing_or_overlapping_inner_fold_is_rejected(frozen):
    config, _, _ = frozen
    manifest = models(config)
    first = manifest["models"][0]
    path = Path(config["work_dir"]) / first["directory"] / "fit_audit.json"
    fit = read_json(path)
    fit["inner_folds"][0]["train_subjects"].append(fit["inner_folds"][0]["validation_subjects"][0])
    write_json(path, fit)
    first["artifacts"]["fit_audit.json"] = file_sha256(path)
    with pytest.raises(ValueError, match="participant separation"):
        contract.write_models_manifest(config, manifest["models"])


def test_catalog_digest_binds_all264_contents_not_transport_locations(frozen):
    config, _, _ = frozen
    models(config)
    records = [{"subject": s, "session": d, "paradigm": p, "sha256": hashlib.sha256(f"{s}/{d}/{p}".encode()).hexdigest(),
                "size_bytes": 1000, "path": f"old/{s}/{d}/{p}", "mtime_ns": 1, "status": "downloaded"}
               for s in config["test_subjects"] for d in config["sessions"] for p in config["paradigms"]]
    catalog = contract.write_test_catalog(config, records)
    context = contract.verify_evaluation_context(config)
    moved = [{**r, "path": r["path"].replace("old", "new"), "mtime_ns": 2, "status": "existing"} for r in records]
    assert contract.write_test_catalog(config, moved)["catalog_digest"] == catalog["catalog_digest"]
    assert contract.verify_evaluation_context(config)["run_hash"] == context["run_hash"]
    moved[0]["sha256"] = "f" * 64
    with pytest.raises(ValueError, match="content changed"):
        contract.write_test_catalog(config, moved)


def test_catalog_refuses_missing_duplicate_or_development_identity(frozen):
    config, _, _ = frozen
    models(config)
    record = {"subject": 11, "session": 1, "paradigm": "MI", "sha256": "a" * 64, "size_bytes": 1000}
    for records in [[record], [record, record], [{**record, "subject": 1}]]:
        with pytest.raises(ValueError, match="every frozen recording"):
            contract.write_test_catalog(config, records)


def test_reused_scientific_modules_are_byte_identical_to_development():
    current = Path(__file__).parents[1] / "openbmi_pilot"
    prior = current.parents[1] / "openbmi_stage2/openbmi_pilot"
    # Distribution users need only the self-contained new package. The cross-
    # release comparison additionally runs in the shared preparation workspace.
    if not prior.exists():
        pytest.skip("Original stage-2 source is not beside this extracted release.")
    for name in ["codec.py", "models.py", "metrics.py", "data.py", "contracts.py", "reuse.py", "io_utils.py"]:
        assert (current / name).read_bytes() == (prior / name).read_bytes(), name
