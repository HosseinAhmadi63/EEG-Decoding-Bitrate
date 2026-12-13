"""Immutable scientific contract and content-addressed confirmation artifacts."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

from .codec import configuration_spec
from .io_utils import file_sha256, read_json, write_json

FROZEN_CONFIGURATIONS = ["reference", "fp04_fs125", "fp08_fs125", "fp08_fs250",
                         "q04_fs125_b16", "q08_fs125_b08", "q08_fs125_b16", "q08_fs250_b08"]
CALIBRATION_ARMS = ["logistic_oof", "temperature_oof", "prior_mix10", "uncalibrated_softmax"]
PRIMARY_TESTS = [
    {"name": "SSVEP_precision_at_8k", "paradigm": "SSVEP", "first": "q04_fs125_b16", "second": "q08_fs125_b08", "alternative": "greater"},
    {"name": "P300_channels_at_8k", "paradigm": "ERP", "first": "q08_fs125_b08", "second": "q04_fs125_b16", "alternative": "greater"},
]
SCIENTIFIC_KEYS = ("training_subjects", "test_subjects", "sessions", "paradigms", "configurations",
                   "calibration_arms", "primary_calibration", "inner_splits", "seed", "analysis_fs",
                   "event_index_base", "bootstrap_resamples", "signflip_resamples", "alpha",
                   "primary_tests", "cohort_statement", "allow_synthetic")
SCIENTIFIC_SOURCE = ("confirmation_contract.py", "confirmation_pipeline.py", "confirmation_report.py",
                     "stage2_pipeline.py", "codec.py", "models.py", "metrics.py", "data.py", "contracts.py", "reuse.py")


def hash_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def condition_hash(run_hash, condition):
    # Same canonical convention as the completed stage-2 package.
    return hashlib.sha256((run_hash + condition + json.dumps(configuration_spec(condition), sort_keys=True)).encode()).hexdigest()


def scientific_config(config):
    return {key: config[key] for key in SCIENTIFIC_KEYS}


def validate_scientific_config(config):
    train, test = list(config["training_subjects"]), list(config["test_subjects"])
    if (len(train) < 4 or not test or len(train) != len(set(train)) or len(test) != len(set(test))
            or set(train) & set(test) or any(s < 1 or s > 54 for s in train + test)):
        raise ValueError("Training and confirmation cohorts must be distinct, nonempty participant sets; at least four training people are needed.")
    if (config["configurations"] != FROZEN_CONFIGURATIONS or config["calibration_arms"] != CALIBRATION_ARMS
            or config["primary_calibration"] != "logistic_oof" or config["primary_tests"] != PRIMARY_TESTS):
        raise ValueError("Use the complete frozen representation/calibration/primary-test panel.")
    if (config["analysis_fs"] != 250 or config["event_index_base"] != "matlab"
            or config["paradigms"] != ["MI", "SSVEP", "ERP"] or config["alpha"] != .05
            or not 2 <= int(config["inner_splits"]) <= len(train)):
        raise ValueError("Receiver analysis, paradigms, alpha, and grouped calibration settings do not match this protocol.")
    if not config.get("allow_synthetic"):
        if (train != list(range(1, 11)) or test != list(range(11, 55)) or config["sessions"] != [1, 2]
                or config["inner_splits"] != 3 or config["seed"] != 20261103
                or config["bootstrap_resamples"] != 20000 or config["signflip_resamples"] != 200000):
            raise ValueError("The real confirmation protocol is fixed to development 1-10, untouched 11-54, both days, and the supplied inference settings.")
    elif not config["sessions"] or not set(config["sessions"]).issubset({1, 2}):
        raise ValueError("Synthetic session IDs must be 1 and/or 2.")


def source_fingerprints():
    root = Path(__file__).parent
    result = {name: file_sha256(root / name) for name in SCIENTIFIC_SOURCE}
    result["FROZEN_PROTOCOL.md"] = file_sha256(root.parent / "FROZEN_PROTOCOL.md")
    return result


def runtime_signature():
    names = ("numpy", "scipy", "scikit-learn", "mne", "joblib", "threadpoolctl")
    return {"python": platform.python_version(),
            "versions": {name: importlib.metadata.version(name) for name in names}}


def training_identity(config, prepared):
    rows = [{"subject": int(row["subject"]), "session": int(row["session"]),
             "paradigm": row["paradigm"], "source_sha256": row["source_sha256"]} for row in prepared]
    expected = {(s, d, p) for s in config["training_subjects"] for d in config["sessions"] for p in config["paradigms"]}
    actual = [(row["subject"], row["session"], row["paradigm"]) for row in rows]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("Training source records do not exactly match the frozen development cohort.")
    if any(len(row["source_sha256"]) != 64 for row in rows):
        raise ValueError("A development source lacks its SHA-256 provenance hash.")
    return sorted(rows, key=lambda row: (row["subject"], row["session"], row["paradigm"]))


def freeze_contract(config, prepared):
    validate_scientific_config(config)
    root = Path(config["work_dir"])
    root.mkdir(parents=True, exist_ok=True)
    training = training_identity(config, prepared)
    core = {"schema": 1, "scientific_config": scientific_config(config),
            "source_sha256": source_fingerprints(), "runtime": runtime_signature(), "training_records": training,
            "training_hash": hash_json(training),
            "representation_specs": {name: configuration_spec(name) for name in config["configurations"]}}
    expected = hash_json(core)
    path = root / "FROZEN_CONTRACT.json"
    if path.exists():
        old = verify_contract(config, prepared)
        if old["protocol_hash"] != expected:
            raise ValueError("The existing confirmation contract differs. It cannot be overwritten or forced.")
        return old
    contract = {**core, "protocol_hash": expected,
                "frozen_utc": datetime.now(timezone.utc).isoformat(),
                "status": "Local prospective freeze; not an externally registered preregistration.",
                "cohort_provenance": "User explicitly requested confirmation on untouched participants; no confirmation EEG or labels were used to develop this package."}
    write_json(path, contract)
    (root / "FREEZE_SHA256.txt").write_text(expected + "\n", encoding="utf-8")
    write_json(root / "config_resolved.json", config)
    return contract


def verify_contract(config, prepared=None):
    validate_scientific_config(config)
    path = Path(config["work_dir"]) / "FROZEN_CONTRACT.json"
    if not path.is_file():
        raise ValueError("Run step 03 to audit development data and freeze the confirmation contract first.")
    contract = read_json(path)
    core = {key: contract[key] for key in ("schema", "scientific_config", "source_sha256", "runtime", "training_records", "training_hash", "representation_specs")}
    if hash_json(core) != contract.get("protocol_hash"):
        raise ValueError("The saved frozen contract has changed or is incomplete.")
    if contract["scientific_config"] != scientific_config(config) or contract["source_sha256"] != source_fingerprints():
        raise ValueError("Frozen scientific code or settings changed. Restore the frozen package; confirmation cannot use --force.")
    if contract["runtime"] != runtime_signature():
        raise ValueError("The frozen Python/numerical-library versions changed. Use the same existing lab environment.")
    if hash_json(contract["training_records"]) != contract["training_hash"]:
        raise ValueError("Development-data fingerprints disagree with the frozen contract.")
    if prepared is not None and training_identity(config, prepared) != contract["training_records"]:
        raise ValueError("Development data changed since the confirmation contract was frozen.")
    return contract


def _manifest_core(manifest):
    return {key: manifest[key] for key in ("schema", "protocol_hash", "training_hash", "models")}


def verify_models_manifest(config, require_complete=True):
    root = Path(config["work_dir"])
    contract = verify_contract(config)
    path = root / "trained_models_manifest.json"
    if not path.exists():
        if not require_complete:
            return None
        raise ValueError("All frozen development models must be fitted before confirmation data are evaluated or downloaded.")
    manifest = read_json(path)
    if (manifest.get("protocol_hash") != contract["protocol_hash"]
            or manifest.get("training_hash") != contract["training_hash"]
            or hash_json(_manifest_core(manifest)) != manifest.get("manifest_digest")):
        raise ValueError("The frozen-model manifest does not match the contract.")
    expected = {(p, c) for p in config["paradigms"] for c in config["configurations"]}
    actual = [(row["paradigm"], row["configuration"]) for row in manifest["models"]]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("The frozen-model manifest does not contain exactly the planned model panel.")
    train = sorted(config["training_subjects"])
    test = set(config["test_subjects"])
    for row in manifest["models"]:
        expected_dir = Path("trained") / row["paradigm"] / row["configuration"]
        if Path(row["directory"]) != expected_dir or row.get("condition_hash") != condition_hash(contract["protocol_hash"], row["configuration"]):
            raise ValueError("A frozen model has an incompatible condition or storage path.")
        directory = root / expected_dir
        if set(row["artifacts"]) != {"decoder.joblib", "quantizer.json", "fit_audit.json"}:
            raise ValueError("A frozen model lacks its required artifact checksums.")
        for name, expected_sha in row["artifacts"].items():
            if not (directory / name).is_file() or file_sha256(directory / name) != expected_sha:
                raise ValueError(f"Frozen model artifact changed or is missing: {directory / name}")
        fit = read_json(directory / "fit_audit.json")
        if sorted(fit.get("training_subjects", [])) != train or set(fit.get("training_subjects", [])) & test:
            raise ValueError("A model's training participants disagree with the frozen development cohort.")
        folds = fit.get("inner_folds", [])
        if len(folds) != config["inner_splits"]:
            raise ValueError("A model lacks the frozen grouped probability-calibration folds.")
        validation = []
        for fold in folds:
            a, b = set(fold["train_subjects"]), set(fold["validation_subjects"])
            if not a or not b or a & b or (a | b) != set(train) or (a | b) & test:
                raise ValueError("Inner probability-calibration folds violate participant separation.")
            validation.extend(fold["validation_subjects"])
        if sorted(validation) != train:
            raise ValueError("Development participants must appear in one inner-validation fold each.")
        quantizer = read_json(directory / "quantizer.json")
        expected_fit = train if configuration_spec(row["configuration"])["precision"] == "int" else []
        if quantizer.get("configuration") != row["configuration"] or sorted(quantizer.get("fit_subjects", [])) != expected_fit:
            raise ValueError("The frozen encoder was not fitted exclusively on its planned development cohort.")
    return manifest


def write_models_manifest(config, entries):
    contract = verify_contract(config)
    core = {"schema": 1, "protocol_hash": contract["protocol_hash"], "training_hash": contract["training_hash"],
            "models": sorted(entries, key=lambda row: (row["paradigm"], row["configuration"]))}
    result = {**core, "manifest_digest": hash_json(core), "complete": True}
    write_json(Path(config["work_dir"]) / "trained_models_manifest.json", result)
    return verify_models_manifest(config)


def catalog_core(records):
    return sorted([{"subject": int(row["subject"]), "session": int(row["session"]), "paradigm": row["paradigm"],
                    "sha256": row["sha256"], "size_bytes": int(row["size_bytes"])} for row in records],
                  key=lambda row: (row["subject"], row["session"], row["paradigm"]))


def write_test_catalog(config, records):
    contract = verify_contract(config)
    verify_models_manifest(config)
    expected = {(s, d, p) for s in config["test_subjects"] for d in config["sessions"] for p in config["paradigms"]}
    identities = [(int(row["subject"]), int(row["session"]), row["paradigm"]) for row in records]
    if len(identities) != len(set(identities)) or set(identities) != expected:
        raise ValueError("The confirmation source catalogue must contain every frozen recording exactly once.")
    if any(len(row.get("sha256", "")) != 64 for row in records):
        raise ValueError("Each additional original recording requires a SHA-256 provenance hash.")
    digest = hash_json(catalog_core(records))
    root = Path(config["work_dir"])
    path = root / "test_data_manifest.json"
    if path.exists():
        previous = read_json(path)
        if previous.get("catalog_digest") != digest:
            raise ValueError("Confirmation recording content changed after catalogue freeze. Existing results cannot be mixed.")
    catalog = {"schema": 1, "protocol_hash": contract["protocol_hash"], "records": records,
               "catalog_digest": digest, "complete": True,
               "scope": "Original-file provenance only; no confirmation labels used in model fitting."}
    write_json(path, catalog)
    return catalog


def evaluation_run_hash(protocol_hash, models_digest, test_data_digest):
    return hash_json({"protocol_hash": protocol_hash, "trained_models_digest": models_digest, "test_data_digest": test_data_digest})


def verify_evaluation_context(config):
    root = Path(config["work_dir"])
    contract = verify_contract(config)
    models = verify_models_manifest(config)
    catalog = read_json(root / "test_data_manifest.json")
    if catalog.get("protocol_hash") != contract["protocol_hash"] or hash_json(catalog_core(catalog["records"])) != catalog.get("catalog_digest"):
        raise ValueError("The confirmation recording catalogue changed or belongs to another protocol.")
    expected = {(s, d, p) for s in config["test_subjects"] for d in config["sessions"] for p in config["paradigms"]}
    actual = [(int(row["subject"]), int(row["session"]), row["paradigm"]) for row in catalog["records"]]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("Confirmation catalogue cohort differs from the frozen cohort.")
    run_hash = evaluation_run_hash(contract["protocol_hash"], models["manifest_digest"], catalog["catalog_digest"])
    return {"run_hash": run_hash, "contract": contract, "models": models, "catalog": catalog}
