"""Fit on development people once; evaluate frozen models on untouched people."""
from __future__ import annotations

from dataclasses import fields
from datetime import datetime, timezone
import gc
import io
import logging
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
import traceback

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .confirmation_contract import (catalog_core, condition_hash, evaluation_run_hash, freeze_contract,
                                    hash_json, verify_contract, verify_evaluation_context,
                                    verify_models_manifest, write_models_manifest, write_test_catalog)
from .confirmation_download import existing_records
from .contracts import Run
from .data import load_run
from .io_utils import environment, file_sha256, read_json, write_json
from .reuse import (record_key, read_cached_run, read_epoch_cache, matching_source_cache,
                    source_signature, epoch_cache_matches_run, epoch_method_fingerprint, loader_fingerprint)
from .stage2_pipeline import EpochStore, _assert_alignment, _band_diagnostics, prepare_inputs


def _status(directory, **values):
    write_json(Path(directory) / "status.json", {"updated_utc": datetime.now(timezone.utc).isoformat(), **values})


def _atomic_bytes(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temp = Path(stream.name)
            stream.write(payload)
        delays = (.05, .1, .2, .4, .8, 1.6, 2., 2., 2.)
        for attempt in range(len(delays) + 1):
            try:
                os.replace(temp, path)
                return
            except OSError as error:
                if getattr(error, "winerror", None) not in {5, 32, 33} or attempt == len(delays):
                    raise
                time.sleep(delays[attempt])
    finally:
        if temp is not None:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass


def _save_npz(path, arrays):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    _atomic_bytes(path, buffer.getvalue())


def _close_arrays(value):
    if isinstance(value, dict):
        for item in value.values():
            _close_arrays(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _close_arrays(item)
    elif isinstance(value, Run):
        _close_arrays(value.data_uv)
        _close_arrays(value.events)
    elif isinstance(value, np.memmap) and getattr(value, "_mmap", None) is not None:
        value._mmap.close()


def audit_training(config):
    """Reuse the original 60 source/reference caches read-only, never test data."""
    adapted = {**config, "data_dir": config["train_data_dir"], "subjects": config["training_subjects"],
               "shared_cache_dir": config["training_cache_dir"],
               "work_dir": str(Path(config["work_dir"]) / "training_audit")}
    prepared = prepare_inputs(adapted)
    if {r["subject"] for r in prepared} != set(config["training_subjects"]) or any(r["subject"] in config["test_subjects"] for r in prepared):
        raise AssertionError("Confirmation subjects entered the development source audit.")
    root = Path(config["work_dir"])
    write_json(root / "training_records.json", prepared)
    write_json(root / "cache_reuse_audit.json", read_json(root / "training_audit/cache_reuse_audit.json"))
    write_json(root / "environment.json", environment())
    if (root / "FROZEN_CONTRACT.json").exists():
        verify_contract(config, prepared)
    return prepared


def freeze(config):
    prepared = audit_training(config)
    result = freeze_contract(config, prepared)
    logging.info("FROZEN prospective protocol: %s", result["protocol_hash"])
    return result


def _training_entry(config, paradigm, condition, protocol_hash, training_hash):
    root = Path(config["work_dir"])
    directory = root / "trained" / paradigm / condition
    marker = directory / "complete.json"
    if not marker.exists():
        return None
    try:
        old = read_json(marker)
        if (old.get("protocol_hash") != protocol_hash or old.get("training_hash") != training_hash
                or old.get("condition_hash") != condition_hash(protocol_hash, condition)):
            return None
        if set(old["artifacts"]) != {"decoder.joblib", "quantizer.json", "fit_audit.json"}:
            return None
        for name, digest in old["artifacts"].items():
            if not (directory / name).is_file() or file_sha256(directory / name) != digest:
                return None
        fit = read_json(directory / "fit_audit.json")
        if sorted(fit["training_subjects"]) != sorted(config["training_subjects"]):
            return None
        return {key: old[key] for key in ("paradigm", "configuration", "directory", "condition_hash", "artifacts")}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _fit_one(config, prepared, paradigm, condition, contract):
    from .codec import fit_quantizer, encode_decode
    from .models import extract_epochs, fit_calibrated
    existing = _training_entry(config, paradigm, condition, contract["protocol_hash"], contract["training_hash"])
    if existing is not None:
        return existing
    directory = Path(config["work_dir"]) / "trained" / paradigm / condition
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "complete.json").unlink(missing_ok=True)
    training = [r for r in prepared if r["paradigm"] == paradigm]
    if not training or any(r["subject"] not in config["training_subjects"] or r["subject"] in config["test_subjects"] for r in training):
        raise AssertionError("Fitting is restricted to the development cohort.")
    status = dict(protocol_hash=contract["protocol_hash"], paradigm=paradigm, configuration=condition)
    runs, store = [], None
    started = time.monotonic()
    try:
        with threadpool_limits(limits=config["threads_per_worker"]):
            _status(directory, **status, stage="development-only quantizer fit")
            runs = [read_cached_run(r["cache_dir"]) for r in training]
            quantizer = fit_quantizer(runs, condition, paradigm, seed=config["seed"])
            if set(quantizer.get("fit_subjects", [])) & set(config["test_subjects"]):
                raise AssertionError("Confirmation participant entered the quantizer fit.")
            write_json(directory / "quantizer.json", quantizer)
            n_epochs = 0
            for record in training:
                ep = read_epoch_cache(record["epoch_cache_dir"])
                n_epochs += len(ep["y"])
                _close_arrays(ep)
            store = EpochStore(directory / "scratch", n_epochs, 250 if paradigm == "ERP" else 1000, config)
            for index, (record, run) in enumerate(zip(training, runs), 1):
                _status(directory, **status, stage=f"preparing development run {index}/{len(training)}", storage=store.mode)
                reference = read_epoch_cache(record["epoch_cache_dir"])
                rebuilt = None
                try:
                    if condition == "reference":
                        ep = reference
                    else:
                        rebuilt, _ = encode_decode(run, condition, quantizer, directory / "streams" / f"train_{record_key(record)}.obmi", save_stream=False)
                        ep = extract_epochs(rebuilt, paradigm, analysis_fs=250)
                        _assert_alignment(ep, reference)
                    store.append(ep)
                    del ep
                finally:
                    _close_arrays(reference)
                    del reference, rebuilt
            _close_arrays(runs)
            runs = []
            if store.position != n_epochs or set(np.unique(store.groups)) != set(config["training_subjects"]):
                raise AssertionError("Development training epoch population does not match the frozen cohort.")
            def callback(message):
                stage = str(message.get("event", "training")).replace("_", " ")
                if message.get("inner_fold") is not None:
                    stage += f" {message['inner_fold']}/{message.get('n_inner_folds', '?')}"
                _status(directory, **status, stage=stage, detail=message, storage=store.mode)
            model, audit = fit_calibrated(paradigm, store.X, store.y, store.groups,
                                         inner_splits=config["inner_splits"], seed=config["seed"],
                                         analysis_fs=250, progress_callback=callback)
            if sorted(audit["training_subjects"]) != sorted(config["training_subjects"]):
                raise AssertionError("Fitted decoder participants differ from the development cohort.")
            audit.update(protocol_hash=contract["protocol_hash"], training_hash=contract["training_hash"],
                         outer_training_subjects=config["training_subjects"], outer_test_subjects=[],
                         confirmation_test_subjects=config["test_subjects"], outer_subject_disjoint=True,
                         training_storage=store.mode,
                         quantizer_scope="development participants only, fixed across training-group probability folds",
                         evaluation_design="fixed development-trained model; no confirmation-cohort fitting or adaptation")
            write_json(directory / "fit_audit.json", audit)
            _save_npz(directory / "oof_training_scores.npz", {**model.oof_, "session": store.session,
                                                            "event_samples": store.event_samples})
            model.oof_ = None
            buffer = io.BytesIO()
            joblib.dump(model, buffer, compress=3)
            _atomic_bytes(directory / "decoder.joblib", buffer.getvalue())
            del model
            store.close()
            store = None
            artifacts = {name: file_sha256(directory / name) for name in ("decoder.joblib", "quantizer.json", "fit_audit.json")}
            entry = dict(paradigm=paradigm, configuration=condition,
                         directory=(Path("trained") / paradigm / condition).as_posix(),
                         condition_hash=condition_hash(contract["protocol_hash"], condition), artifacts=artifacts)
            write_json(directory / "complete.json", {**entry, **status, "training_hash": contract["training_hash"],
                                                       "seconds": time.monotonic() - started})
            (directory / "failure.json").unlink(missing_ok=True)
            _status(directory, **status, stage="complete")
            return entry
    except BaseException:
        write_json(directory / "failure.json", {**status, "error": traceback.format_exc()})
        raise
    finally:
        _close_arrays(runs)
        if store is not None:
            store.close()
        gc.collect()


class Progress:
    def __init__(self, config, phase, protocol_hash, run_hash=None):
        self.config, self.phase, self.protocol_hash, self.run_hash = config, phase, protocol_hash, run_hash
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.started = time.monotonic()

    def snapshot(self):
        root = Path(self.config["work_dir"])
        expected_models = len(self.config["paradigms"]) * len(self.config["configurations"])
        expected_conditions = expected_models * len(self.config["test_subjects"])
        trained = complete = 0
        active = []
        for directory in (root / "trained").glob("*/*"):
            try:
                marker = read_json(directory / "complete.json") if (directory / "complete.json").exists() else {}
                if marker.get("protocol_hash") == self.protocol_hash:
                    trained += 1
                elif (directory / "status.json").exists():
                    state = read_json(directory / "status.json")
                    if state.get("protocol_hash") == self.protocol_hash:
                        active.append(f"{state['paradigm']} {state['configuration']}: {state['stage']}")
            except (OSError, ValueError, KeyError):
                pass
        if self.run_hash:
            for path in (root / "folds").glob("*/*/status.json"):
                try:
                    state = read_json(path)
                    if state.get("run_hash") == self.run_hash and state.get("stage") != "complete":
                        active.append(f"{state['paradigm']} person {state['subject']:02d}: {state['stage']}")
                except (OSError, ValueError, KeyError):
                    pass
            for directory in (root / "folds").glob("*/*/*"):
                try:
                    marker = read_json(directory / "complete.json") if (directory / "complete.json").exists() else {}
                    if (marker.get("run_hash") == self.run_hash
                            and marker.get("condition_hash") == condition_hash(self.run_hash, directory.name)):
                        complete += 1
                    elif (directory / "status.json").exists():
                        state = read_json(directory / "status.json")
                        if state.get("run_hash") == self.run_hash and state.get("stage") != "complete":
                            active.append(f"{state['paradigm']} person {state['subject']:02d} {state['configuration']}: {state['stage']}")
                except (OSError, ValueError, KeyError):
                    pass
        elapsed = time.monotonic() - self.started
        logging.info("%s | trained %d/%d models | confirmation %d/%d conditions | elapsed %.1f min | %s",
                     self.phase, trained, expected_models, complete, expected_conditions, elapsed / 60,
                     " ; ".join(active[:self.config["n_jobs"]]) or "starting/completing work")
        write_json(root / "live_progress.json", {"phase": self.phase, "protocol_hash": self.protocol_hash,
                   "run_hash": self.run_hash, "completed_models": trained, "expected_models": expected_models,
                   "completed_conditions": complete, "expected_conditions": expected_conditions,
                   "active": active, "elapsed_seconds": elapsed, "aggregate_confirmation_scores_withheld": complete != expected_conditions})

    def safe_snapshot(self):
        try:
            self.snapshot()
        except OSError:
            logging.warning("Could not refresh optional progress file; scientific checkpoints remain separate.", exc_info=True)

    def loop(self):
        while not self.stop.wait(self.config.get("progress_seconds", 30)):
            self.safe_snapshot()

    def start(self):
        self.safe_snapshot()
        self.thread.start()

    def finish(self):
        self.stop.set()
        self.thread.join(timeout=12)
        self.safe_snapshot()


def fit_models(config):
    root = Path(config["work_dir"])
    if (root / "test_data_manifest.json").exists():
        # Once confirmation data have been bound to the models, restoring the
        # frozen artifacts is required; refitting after viewing test data is not.
        return verify_models_manifest(config)
    prepared = audit_training(config)
    contract = verify_contract(config, prepared)
    monitor = Progress(config, "Fitting development models", contract["protocol_hash"])
    monitor.start()
    try:
        tasks = [(p, c) for p in config["paradigms"] for c in config["configurations"]]
        if config["n_jobs"] == 1:
            entries = [_fit_one(config, prepared, p, c, contract) for p, c in tasks]
        else:
            entries = joblib.Parallel(n_jobs=config["n_jobs"], backend="loky", verbose=0)(
                joblib.delayed(_fit_one)(config, prepared, p, c, contract) for p, c in tasks)
        result = write_models_manifest(config, entries)
        logging.info("All %d final models frozen. Confirmation data may now be downloaded.", len(entries))
        return result
    finally:
        monitor.finish()


def catalog_existing(config, downloaded=None):
    """Bind complete source-file hashes before any confirmation EEG is loaded."""
    verify_models_manifest(config)
    root = Path(config["work_dir"])
    old = read_json(root / "test_data_manifest.json") if (root / "test_data_manifest.json").exists() else None
    known = downloaded or old
    if known is None and (root / "download_manifest.json").exists():
        known = read_json(root / "download_manifest.json")
    table = {(int(r["subject"]), int(r["session"]), r["paradigm"]): r for r in known.get("records", [])} if known else {}
    result = []
    for record in existing_records(config):
        if bool(record.get("synthetic", False)) != bool(config["allow_synthetic"]):
            raise ValueError("Real and generated confirmation roots must remain separate.")
        previous = table.get((record["subject"], record["session"], record["paradigm"]))
        if previous is None and not config["allow_synthetic"]:
            raise ValueError("Real confirmation originals need the verified missing-only download manifest from step 05.")
        expected_sha = previous.get("sha256", previous.get("source_sha256")) if previous else None
        if previous and (not expected_sha or len(expected_sha) != 64):
            raise ValueError("Confirmation source SHA-256 provenance is missing.")
        allowed = list(dict.fromkeys(Path(value).resolve() for value in record.get("candidate_paths", [record["path"]])))
        # A bad new-file shadow must not hide a verified original selected by
        # the downloader. A relocated copy is accepted only by exact content.
        candidates = ([Path(previous["path"]).resolve()] if previous and Path(previous["path"]).resolve() in allowed else []) + allowed
        selected = None
        for path in dict.fromkeys(candidates):
            if not path.is_file():
                continue
            stat = path.stat()
            if previous and stat.st_size != int(previous["size_bytes"]):
                continue
            fast = (previous and path == Path(previous["path"]).resolve()
                    and int(previous.get("mtime_ns", -1)) == stat.st_mtime_ns)
            digest = expected_sha if fast else file_sha256(path)
            if expected_sha is None or digest == expected_sha:
                selected = (path, stat, digest)
                break
        if selected is None:
            raise ValueError(f"No additional original matches the verified provenance for {record_key(record)}; run step 05 or restore its exact file.")
        path, stat, digest = selected
        result.append({**record, "path": str(path), "data_dir": str(path.parent.parent.parent),
                       "read_only_source": not path.is_relative_to(Path(config["test_data_dir"]).resolve()),
                       "sha256": digest, "source_sha256": digest, "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    return write_test_catalog(config, result)


def _prepare_test_run(config, record, base):
    from .models import extract_epochs
    source = base / "source" / record_key(record)
    reference = base / "reference" / record_key(record)
    if not matching_source_cache(source, record, config):
        source.mkdir(parents=True, exist_ok=True)
        (source / "complete.json").unlink(missing_ok=True)
        run = load_run(record, event_index_base=config["event_index_base"])
        if (run.subject not in config["test_subjects"] or run.subject in config["training_subjects"]
                or run.sfreq != 1000 or len(run.ch_names) != 62 or run.audit["source_sha256"] != record["sha256"]
                or bool(run.audit.get("synthetic", False)) != bool(config["allow_synthetic"])):
            raise ValueError("Loaded confirmation recording violates the frozen catalogue or native format.")
        np.save(source / "signal_uv.npy", run.data_uv)
        np.save(source / "events.npy", run.events)
        write_json(source / "run.json", {f.name: getattr(run, f.name) for f in fields(Run) if f.name not in {"data_uv", "events"}})
        write_json(source / "complete.json", source_signature(record, config["event_index_base"]))
        del run
        gc.collect()
    run = read_cached_run(source)
    if run.audit["source_sha256"] != record["sha256"]:
        _close_arrays(run)
        raise ValueError("Working source cache belongs to a different confirmation original.")
    signature = {"source_sha256": record["sha256"], "loader": loader_fingerprint(),
                 "epoch_method": epoch_method_fingerprint(), "event_index_base": config["event_index_base"]}
    valid = (reference / "complete.json").exists() and read_json(reference / "complete.json") == signature
    if valid:
        valid = epoch_cache_matches_run(reference, run)
    if not valid:
        reference.mkdir(parents=True, exist_ok=True)
        (reference / "complete.json").unlink(missing_ok=True)
        ep = extract_epochs(run, record["paradigm"], analysis_fs=250)
        for key in ("X", "y", "groups", "session", "event_samples"):
            np.save(reference / f"{key}.npy", ep[key])
        write_json(reference / "metadata.json", ep["metadata"])
        write_json(reference / "complete.json", signature)
        del ep
    root = Path(config["work_dir"])
    write_json(root / "test_audits" / record["paradigm"] / f"subject_{record['subject']:02d}_day{record['session']}.json", run.audit)
    return run, read_epoch_cache(reference)


def _case_complete(directory, run_hash, condition):
    directory = Path(directory)
    try:
        old = read_json(directory / "complete.json")
        if old.get("run_hash") != run_hash or old.get("condition_hash") != condition_hash(run_hash, condition):
            return False
        names = {"predictions.npz", "session_scores.json", "calibration_diagnostics.json", "transmission_ledger.json", "epoch_audit.json"}
        if set(old.get("artifacts", {})) != names:
            return False
        return all((directory / name).is_file() and file_sha256(directory / name) == sha for name, sha in old["artifacts"].items())
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _evaluate_one(config, context, paradigm, subject):
    from .codec import encode_decode
    from .models import extract_epochs
    from .metrics import score_predictions, calibration_diagnostics
    root, run_hash = Path(config["work_dir"]), context["run_hash"]
    fold = root / "folds" / paradigm / f"heldout_{subject:02d}"
    if all(_case_complete(fold / c, run_hash, c) for c in config["configurations"]):
        (fold / "failure.json").unlink(missing_ok=True)
        return "resumed"
    cache = Path(config["test_cache_dir"]) / paradigm / f"subject_{subject:02d}"
    cache.mkdir(parents=True, exist_ok=True)
    records = sorted([r for r in context["catalog"]["records"] if r["subject"] == subject and r["paradigm"] == paradigm],
                     key=lambda r: r["session"])
    if {r["session"] for r in records} != set(config["sessions"]) or subject in config["training_subjects"]:
        raise AssertionError("Confirmation evaluation subject/session population is invalid.")
    prepared = []
    current = None
    try:
        with threadpool_limits(limits=config["threads_per_worker"]):
            for record in records:
                _status(fold, run_hash=run_hash, paradigm=paradigm, subject=subject,
                        stage=f"preparing bounded source/reference cache for day {record['session']}")
                prepared.append(_prepare_test_run(config, record, cache))
            write_json(fold / "data_audit.json", [run.audit for run, _ in prepared])
            models = {(row["paradigm"], row["configuration"]): row for row in context["models"]["models"]}
            for condition in config["configurations"]:
                directory = fold / condition
                if _case_complete(directory, run_hash, condition):
                    continue
                current = directory
                directory.mkdir(parents=True, exist_ok=True)
                (directory / "complete.json").unlink(missing_ok=True)
                status = dict(run_hash=run_hash, paradigm=paradigm, subject=subject, configuration=condition)
                _status(fold, run_hash=run_hash, paradigm=paradigm, subject=subject, stage=f"evaluating {condition}")
                _status(directory, **status, stage="loading frozen development-trained model")
                entry = models[(paradigm, condition)]
                model_dir = root / entry["directory"]
                if any(file_sha256(model_dir / name) != digest for name, digest in entry["artifacts"].items()):
                    raise ValueError("A frozen model changed during confirmation evaluation.")
                model = joblib.load(model_dir / "decoder.joblib")
                quantizer = read_json(model_dir / "quantizer.json")
                if set(quantizer.get("fit_subjects", [])) & set(config["test_subjects"]):
                    raise AssertionError("A frozen encoder used confirmation participants.")
                scores, diagnostics, ledgers, epochs, blocks = [], [], [], [], []
                for record, (run, reference) in zip(records, prepared):
                    _status(directory, **status, stage=f"predicting frozen model on day {record['session']}")
                    rebuilt, ledger = encode_decode(run, condition, quantizer,
                        directory / "streams" / f"test_{record_key(record)}.obmi", save_stream=bool(config["keep_streams"]))
                    ep = reference if condition == "reference" else extract_epochs(rebuilt, paradigm, analysis_fs=250)
                    _assert_alignment(ep, reference)
                    identity = dict(fold=subject, subject=subject, session=record["session"], paradigm=paradigm, configuration=condition)
                    ledger.update(_band_diagnostics(ep, reference, run, condition, ledger))
                    ledgers.append({**identity, "duration_seconds": run.duration, **ledger})
                    epochs.append({**identity, **ep["metadata"]})
                    raw = model.decision_function(ep["X"])
                    variants = model.score_proba_variants(raw)
                    for arm in config["calibration_arms"]:
                        result = score_predictions(ep["y"], variants[arm], paradigm)
                        scores.append({**identity, "calibration": arm, **result})
                        diagnostics.append({**identity, "calibration": arm, **result, **calibration_diagnostics(ep["y"], variants[arm], paradigm)})
                    block = {key: np.asarray(ep[key]).copy() for key in ("y", "groups", "session", "event_samples")}
                    block.update(scores=raw, proba=variants["logistic_oof"])
                    block.update({f"proba_{arm}": variants[arm] for arm in config["calibration_arms"]})
                    blocks.append(block)
                    del ep, rebuilt
                prediction = {key: np.concatenate([block[key] for block in blocks]) for key in blocks[0]}
                _save_npz(directory / "predictions.npz", prediction)
                for name, value in [("session_scores.json", scores), ("calibration_diagnostics.json", diagnostics),
                                    ("transmission_ledger.json", ledgers), ("epoch_audit.json", epochs)]:
                    write_json(directory / name, value)
                artifact_names = ("predictions.npz", "session_scores.json", "calibration_diagnostics.json", "transmission_ledger.json", "epoch_audit.json")
                artifacts = {name: file_sha256(directory / name) for name in artifact_names}
                write_json(directory / "complete.json", {**status, "condition_hash": condition_hash(run_hash, condition),
                    "protocol_hash": context["contract"]["protocol_hash"], "model_sha256": entry["artifacts"]["decoder.joblib"],
                    "test_source_sha256": [r["sha256"] for r in records], "n_sessions": len(records),
                    "calibration_arms": config["calibration_arms"], "artifacts": artifacts})
                (directory / "failure.json").unlink(missing_ok=True)
                _status(directory, **status, stage="complete")
                del model, scores, diagnostics, ledgers, epochs, blocks, prediction
            write_json(fold / "complete.json", {"run_hash": run_hash, "subject": subject, "paradigm": paradigm,
                                                "conditions": config["configurations"], "evaluation_design": "fixed development-trained models"})
            (fold / "failure.json").unlink(missing_ok=True)
            _status(fold, run_hash=run_hash, paradigm=paradigm, subject=subject, stage="complete")
            return "complete"
    except BaseException:
        directory = current or fold
        write_json(directory / "failure.json", {"run_hash": run_hash, "subject": subject, "paradigm": paradigm,
                                                "error": traceback.format_exc()})
        raise
    finally:
        _close_arrays(prepared)
        prepared.clear()
        gc.collect()
        if not config.get("keep_test_caches", False):
            # Only the owned bounded working directory is removed. Original
            # MAT files, prior caches, models and completion outputs remain.
            base = Path(config["test_cache_dir"]).resolve()
            if not cache.resolve().is_relative_to(base):
                raise AssertionError("Working-cache cleanup escaped its confirmation root.")
            for attempt in range(6):
                try:
                    shutil.rmtree(cache)
                    break
                except FileNotFoundError:
                    break
                except OSError:
                    if attempt == 5:
                        logging.warning("A working cache is still locked; it can be reused/removed on restart: %s", cache)
                    else:
                        time.sleep(.1 * (attempt + 1))


def evaluate(config):
    from .confirmation_report import make_report, make_bundle
    catalog_existing(config)
    context = verify_evaluation_context(config)
    root = Path(config["work_dir"])
    path = root / "experiment.json"
    if path.exists() and read_json(path).get("run_hash") != context["run_hash"]:
        raise ValueError("The frozen model/data context differs from this confirmation run. Existing test results cannot be reused or forced.")
    folds = len(config["test_subjects"]) * len(config["paradigms"])
    write_json(path, {"schema": 3, "run_hash": context["run_hash"], "protocol_hash": context["contract"]["protocol_hash"],
        "data_kind": "synthetic" if config["allow_synthetic"] else "real", "training_subjects": config["training_subjects"],
        "test_subjects": config["test_subjects"], "subjects": config["test_subjects"], "sessions": config["sessions"],
        "paradigms": config["paradigms"], "configurations": config["configurations"], "calibration_arms": config["calibration_arms"],
        "primary_calibration": "logistic_oof", "expected_models": len(context["models"]["models"]),
        "expected_folds": folds, "expected_conditions": folds * len(config["configurations"]),
        "evaluation_design": "fixed development-trained models; untouched confirmation participants never fitted",
        "aggregate_interim_analysis": "withheld until the whole frozen panel is complete"})
    write_json(root / "config_resolved.json", config)
    monitor = Progress(config, "Confirmation prediction", context["contract"]["protocol_hash"], context["run_hash"])
    monitor.start()
    try:
        tasks = [(p, s) for p in config["paradigms"] for s in config["test_subjects"]]
        if config["n_jobs"] == 1:
            for p, s in tasks:
                _evaluate_one(config, context, p, s)
        else:
            joblib.Parallel(n_jobs=config["n_jobs"], backend="loky", verbose=0)(
                joblib.delayed(_evaluate_one)(config, context, p, s) for p, s in tasks)
    finally:
        monitor.finish()
        make_report(root)
        logging.info("Return bundle: %s", make_bundle(root))
    logging.info("CONFIRMATION COMPLETE. Open %s", root / "diagnostic_report.html")
