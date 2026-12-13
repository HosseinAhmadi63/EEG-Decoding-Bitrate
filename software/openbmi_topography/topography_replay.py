"""Read-only replay of the completed OpenBMI confirmation panel."""

from dataclasses import replace
from pathlib import Path
import sys

SUBJECTS = list(range(11, 55))
SESSIONS = [1, 2]
TASKS = ["ERP", "SSVEP", "MI"]
CONDITIONS = [
    "reference", "fp04_fs125", "fp08_fs125", "fp08_fs250",
    "q04_fs125_b16", "q08_fs125_b08", "q08_fs125_b16", "q08_fs250_b08",
]
STUDY_RUN = "529305a398f0dc583d8ea36c3be1c1ab05f98d1147672cedfb978ac6a41eafdd"


def connect_source(confirmation):
    root = Path(confirmation).resolve()
    if not (root / "openbmi_pilot" / "confirmation_contract.py").is_file():
        raise ValueError(f"Expected the completed openbmi_confirmation folder at {root}")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root))
    import openbmi_pilot

    if Path(openbmi_pilot.__file__).resolve().parent != root / "openbmi_pilot":
        raise ValueError("The loaded Python package is not from the specified confirmation folder.")
    return root


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _resolve_record(confirmation, record):
    p, s, d = record["paradigm"], record["subject"], record["session"]
    relative = Path(f"session{d}") / f"s{s}" / f"sess{d:02d}_subj{s:02d}_EEG_{p}.mat"
    _require(Path(record["relative_path"]) == relative, f"Invalid frozen source path for {p}/{s}/{d}")
    for candidate in (Path(record["path"]), confirmation / "data" / "openbmi_confirmation" / relative):
        if candidate.is_file() and candidate.stat().st_size == record["size_bytes"]:
            path = candidate.resolve()
            stat = path.stat()
            return {**record, "path": str(path), "current_mtime_ns": stat.st_mtime_ns}
    raise FileNotFoundError(f"Original recording missing or wrong size: {record['path']}")


def read_study(confirmation, *, verify_sources=True):
    """Validate the exact completed study, quantizers and replay ledgers."""
    from openbmi_pilot.confirmation_contract import (
        catalog_core, condition_hash, evaluation_run_hash, hash_json, verify_contract,
    )
    from openbmi_pilot.io_utils import file_sha256, read_json

    root = confirmation / "results" / "confirmation"
    config = read_json(root / "config_resolved.json")
    config["work_dir"] = str(root)
    contract = verify_contract(config)
    protocol = contract["protocol_hash"]
    status = read_json(root / "completion_status.json")
    experiment = read_json(root / "experiment.json")
    _require(
        status.get("complete") is True and status.get("completed_conditions") == 1056
        and status.get("frozen_models_verified") is True and status.get("evaluation_context_verified") is True
        and experiment.get("data_kind") == "real" and config["allow_synthetic"] is False
        and status.get("run_hash") == experiment.get("run_hash") == STUDY_RUN
        and experiment.get("protocol_hash") == protocol,
        "This package requires the completed 44-participant OpenBMI confirmation run that was returned.",
    )
    catalog = read_json(root / "test_data_manifest.json")
    manifest = read_json(root / "trained_models_manifest.json")
    manifest_core = {key: manifest[key] for key in ("schema", "protocol_hash", "training_hash", "models")}
    _require(
        catalog["complete"] is True and manifest["complete"] is True
        and catalog["protocol_hash"] == manifest["protocol_hash"] == protocol
        and manifest["training_hash"] == contract["training_hash"]
        and catalog["catalog_digest"] == hash_json(catalog_core(catalog["records"]))
        and manifest["manifest_digest"] == hash_json(manifest_core)
        and evaluation_run_hash(protocol, manifest["manifest_digest"], catalog["catalog_digest"]) == STUDY_RUN,
        "The saved catalogue or frozen model manifest no longer matches the returned confirmation run.",
    )
    catalogue = {(row["paradigm"], row["subject"], row["session"]): row for row in catalog["records"]}
    expected_recordings = {(p, s, d) for p in TASKS for s in SUBJECTS for d in SESSIONS}
    _require(len(catalog["records"]) == len(catalogue) and set(catalogue) == expected_recordings,
             "The confirmation recording catalogue does not contain the complete cohort.")

    models = {(row["paradigm"], row["configuration"]): row for row in manifest["models"]}
    _require(len(manifest["models"]) == len(models) and set(models) == {(p, c) for p in TASKS for c in CONDITIONS},
             "The frozen encoder manifest does not contain all eight conditions per paradigm.")
    quantizers = {}
    for (p, c), entry in models.items():
        directory = Path("trained") / p / c
        path = root / directory / "quantizer.json"
        expected = entry["artifacts"]["quantizer.json"]
        _require(Path(entry["directory"]) == directory and file_sha256(path) == expected
                 and entry["condition_hash"] == condition_hash(protocol, c),
                 f"Frozen quantizer is missing or changed: {path}")
        q = read_json(path)
        fit = list(range(1, 11)) if c.startswith("q") else []
        _require(q["configuration"] == c and q.get("paradigm", p if not fit else None) == p
                 and q["fit_subjects"] == fit,
                 f"Frozen quantizer cohort or condition mismatch: {path}")
        quantizers[p, c] = q

    records = []
    for p in TASKS:
        for s in SUBJECTS:
            pair = [catalogue[p, s, d] for d in SESSIONS]
            pair_hash = [r["sha256"] for r in pair]
            checks = {d: {} for d in SESSIONS}
            for c in CONDITIONS:
                case = root / "folds" / p / f"heldout_{s:02d}" / c
                marker = read_json(case / "complete.json")
                _require(marker["run_hash"] == STUDY_RUN and marker["protocol_hash"] == protocol
                         and (marker["paradigm"], marker["subject"], marker["configuration"]) == (p, s, c)
                         and marker["condition_hash"] == condition_hash(STUDY_RUN, c)
                         and marker["test_source_sha256"] == pair_hash,
                         f"The completed confirmation marker differs from the frozen study: {case}")
                tables = {}
                for name in ("transmission_ledger.json", "epoch_audit.json"):
                    path = case / name
                    _require(file_sha256(path) == marker["artifacts"][name], f"Confirmation audit changed: {path}")
                    rows = read_json(path)
                    _require(len(rows) == 2 and {r["session"] for r in rows} == set(SESSIONS)
                             and all((r["paradigm"], r["subject"], r["configuration"]) == (p, s, c) for r in rows),
                             f"Invalid participant/session identities in {path}")
                    tables[name] = {r["session"]: r for r in rows}
                for d in SESSIONS:
                    ledger = tables["transmission_ledger.json"][d]
                    epoch = tables["epoch_audit.json"][d]
                    checks[d][c] = {
                        "stream_sha256": ledger["stream_sha256"], "stream_bytes": ledger["stream_bytes"],
                        "taskband_nmse": ledger["taskband_nmse_full_montage"],
                        "n_epochs": epoch["n_epochs"], "kept": epoch["kept_event_indices"],
                    }
            for original in pair:
                record = _resolve_record(confirmation, original) if verify_sources else original
                records.append({**record, "checks": checks[record["session"]]})
    return config, contract, catalog["catalog_digest"], records, quantizers


def replay_record(confirmation, record, quantizers, scratch):
    """One recording, one live reconstruction at a time, using frozen code."""
    import tempfile
    import numpy as np
    from threadpoolctl import threadpool_limits

    connect_source(confirmation)
    from openbmi_pilot.codec import _write_stream, decode_stream
    from openbmi_pilot.data import load_run
    from openbmi_pilot.io_utils import file_sha256
    from openbmi_pilot.models import extract_epochs
    from openbmi_pilot.stage2_pipeline import _assert_alignment
    from topography_features import compute_features

    task = record["paradigm"]
    path = Path(record["path"])
    with threadpool_limits(limits=1), tempfile.TemporaryDirectory(dir=scratch, prefix="stream-") as temporary:
        original = load_run(record, event_index_base="matlab")
        _require(original.audit["source_sha256"] == record["sha256"]
                 and original.audit["source_bytes"] == record["size_bytes"]
                 and path.stat().st_mtime_ns == record["current_mtime_ns"]
                 and not original.audit["synthetic"] and original.sfreq == 1000 and len(original.ch_names) == 62,
                 f"Original EEG differs from the frozen recording: {path}")

        identity = native_sample = None
        conditions = {}
        stream = Path(temporary) / "replay.obmi"
        for name in CONDITIONS:
            expected = record["checks"][name]
            _write_stream(original, name, quantizers[task, name], stream)
            digest = file_sha256(stream)
            _require(stream.stat().st_size == expected["stream_bytes"] and digest == expected["stream_sha256"],
                     f"Frozen codec stream could not be reproduced for {task}, subject {record['subject']}, "
                     f"session {record['session']}, {name}. Check the original environment and files.")
            decoded, metadata = decode_stream(stream)
            stream.unlink()
            ep = extract_epochs(replace(original, data_uv=decoded), task, analysis_fs=250)
            del decoded
            _require(ep["metadata"]["n_epochs"] == expected["n_epochs"]
                     and ep["metadata"]["kept_event_indices"] == expected["kept"],
                     f"Replay epoch selection differs from confirmation for {task}/{name}.")
            feature = compute_features(ep, task)
            selected = np.linspace(0, len(ep["y"]) - 1, min(32, len(ep["y"])), dtype=int)
            sample = ep["X"][selected].astype(np.float64)
            if name == "reference":
                identity = {key: ep[key] for key in ("y", "groups", "session", "event_samples")}
                native_sample = sample
            else:
                _assert_alignment(ep, identity)
            delta2 = np.square(sample - native_sample)
            native_energy = float(np.square(native_sample).sum())
            nmse = float(delta2.sum() / native_energy) if native_energy else 0.0
            _require(expected["taskband_nmse"] is not None
                     and np.isclose(nmse, expected["taskband_nmse"], rtol=1e-4, atol=1e-9),
                     f"Receiver task-band NMSE does not match confirmation for {task}/{name}: "
                     f"{nmse:.8g} versus {expected['taskband_nmse']}.")
            conditions[name] = {
                "feature": feature.tolist(), "transmitted": metadata["selected_channels"],
                "taskband_rmse_uv": np.sqrt(delta2.mean(axis=(0, 2))).tolist(),
                "stream_sha256": digest, "taskband_nmse": nmse, "n_epochs": len(ep["y"]),
            }
            del ep, sample, delta2

    return {"subject": record["subject"], "session": record["session"], "paradigm": task,
            "source_sha256": record["sha256"], "source_mtime_ns": record["current_mtime_ns"],
            "channels": original.ch_names, "conditions": conditions}
