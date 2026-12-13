"""Fixed pilot orchestration; each outer test person is unseen during fitting."""
from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import time
import traceback
from dataclasses import fields
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .contracts import Run
from .data import records, load_run
from .io_utils import environment, experiment_hash, read_json, write_json


def _record_key(rec):
    return f"{rec['paradigm']}_s{int(rec['subject']):02d}_day{int(rec['session'])}"


def _read_cached_run(directory):
    directory = Path(directory)
    meta = read_json(directory / "run.json")
    return Run(data_uv=np.load(directory / "signal_uv.npy", mmap_mode="r"),
               events=np.load(directory / "events.npy"), **meta)


def prepare_inputs(config):
    """Audit original files once and create memory-mapped offline-only caches."""
    root = Path(config["work_dir"])
    root.mkdir(parents=True, exist_ok=True)
    data_root = Path(config["data_dir"])
    is_synthetic = (data_root / "SYNTHETIC_DATA.json").exists()
    if is_synthetic != bool(config.get("allow_synthetic", False)):
        raise ValueError("Real/synthetic mismatch: use demo.yaml only with generated demo data; "
                         "real EEG must use pilot.yaml or quick_real.yaml.")
    expected = records(data_root, config["subjects"], config["sessions"], config["paradigms"])
    missing = [rec["path"] for rec in expected if not Path(rec["path"]).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} original MAT file(s) missing. Run the download command. "
                                f"First missing file: {missing[0]}")
    prepared = []
    audits = []
    for i, rec in enumerate(expected, 1):
        path = Path(rec["path"])
        stat = path.stat()
        signature = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                     "source_path": str(path.resolve()), "event_index_base": config["event_index_base"],
                     "loader_schema": 1, "synthetic": is_synthetic,
                     "loader_sha256": hashlib.sha256(Path(__file__).with_name("data.py").read_bytes() +
                         Path(__file__).with_name("contracts.py").read_bytes()).hexdigest()}
        cache = root / "cache" / "source" / _record_key(rec)
        reusable = (cache / "complete.json").exists()
        if reusable:
            reusable = read_json(cache / "complete.json") == signature
        if not reusable:
            logging.info("Audit/cache %d/%d: %s", i, len(expected), _record_key(rec))
            run = load_run(rec, event_index_base=config["event_index_base"])
            if run.sfreq != 1000 or len(run.ch_names) != 62:
                raise ValueError("The pilot expects the ORIGINAL OpenBMI 62-channel, 1000-Hz release. "
                                 "Do not substitute preprocessed or reduced files.")
            if bool(run.audit.get("synthetic")) != is_synthetic:
                raise ValueError("A source file has mismatched synthetic/real provenance.")
            cache.mkdir(parents=True, exist_ok=True)
            # Completion marker is written last; interrupted caches are rebuilt.
            (cache / "complete.json").unlink(missing_ok=True)
            np.save(cache / "signal_uv.npy", run.data_uv)
            np.save(cache / "events.npy", run.events)
            meta = {f.name: getattr(run, f.name) for f in fields(Run)
                    if f.name not in {"data_uv", "events"}}
            write_json(cache / "run.json", meta)
            write_json(cache / "complete.json", signature)
            del run
            gc.collect()
        run = _read_cached_run(cache)
        audits.append(run.audit)
        prepared.append({**rec, "cache_dir": str(cache), "source_sha256": run.audit["source_sha256"]})
        del run
    write_json(root / "data_audit.json", audits)
    write_json(root / "prepared_records.json", prepared)
    write_json(root / "environment.json", environment())
    write_json(root / "config_resolved.json", config)
    return prepared


def _epoch_cache(run, cache_dir, config):
    from .models import extract_epochs
    path = Path(cache_dir) / "epochs_250hz"
    # Code fingerprint prevents reusing epochs after a method change.
    method = hashlib.sha256(Path(__file__).with_name("models.py").read_bytes()).hexdigest()
    epoch_signature = {"models_sha256": method, "source_sha256": run.audit["source_sha256"],
                       "event_index_base": config["event_index_base"],
                       "loader_sha256": hashlib.sha256(Path(__file__).with_name("data.py").read_bytes() +
                           Path(__file__).with_name("contracts.py").read_bytes()).hexdigest()}
    valid = (path / "complete.json").exists()
    if valid:
        valid = read_json(path / "complete.json") == epoch_signature
    if not valid:
        result = extract_epochs(run, run.paradigm, analysis_fs=config["analysis_fs"])
        path.mkdir(exist_ok=True)
        (path / "complete.json").unlink(missing_ok=True)
        for key in ("X", "y", "groups", "session", "event_samples"):
            np.save(path / f"{key}.npy", result[key])
        write_json(path / "metadata.json", result["metadata"])
        write_json(path / "complete.json", epoch_signature)
    return {**{key: np.load(path / f"{key}.npy", mmap_mode="r")
               for key in ("X", "y", "groups", "session", "event_samples")},
            "metadata": read_json(path / "metadata.json")}


def _stack_epochs(epoch_list):
    keys = ("X", "y", "groups", "session", "event_samples")
    return {key: np.concatenate([np.asarray(e[key]) for e in epoch_list], axis=0) for key in keys}


def _fold_worker(config, prepared, paradigm, held_out, run_hash, force=False):
    from .codec import fit_quantizer, encode_decode
    from .models import extract_epochs, fit_calibrated
    from .metrics import score_predictions
    directory = Path(config["work_dir"]) / "folds" / paradigm / f"heldout_{held_out:02d}"
    directory.mkdir(parents=True, exist_ok=True)
    done_path = directory / "complete.json"
    if done_path.exists() and not force:
        done = read_json(done_path)
        if done.get("run_hash") == run_hash:
            return {"paradigm": paradigm, "held_out": held_out, "status": "resumed"}
    done_path.unlink(missing_ok=True)
    records_p = [rec for rec in prepared if rec["paradigm"] == paradigm]
    training = [rec for rec in records_p if rec["subject"] != held_out]
    testing = [rec for rec in records_p if rec["subject"] == held_out]
    train_subjects = sorted({r["subject"] for r in training})
    if held_out in train_subjects or not testing:
        raise AssertionError("Outer subject separation failed.")
    started = time.monotonic()
    logging.info("START %s held-out subject %02d (%d training people)", paradigm, held_out, len(train_subjects))
    scores, transmissions, epoch_audits = [], [], []
    try:
        with threadpool_limits(limits=int(config["threads_per_worker"])):
            train_runs = [_read_cached_run(rec["cache_dir"]) for rec in training]
            test_runs = [_read_cached_run(rec["cache_dir"]) for rec in testing]
            channel_order = train_runs[0].ch_names
            if any(r.ch_names != channel_order for r in train_runs + test_runs):
                raise ValueError("Channel order differs between runs; explicit reconciliation is required.")
            for condition in config["configurations"]:
                condition_dir = directory / condition
                condition_dir.mkdir(exist_ok=True)
                quantizer = fit_quantizer(train_runs, condition, paradigm, seed=config["seed"])
                if held_out in quantizer.get("fit_subjects", []):
                    raise AssertionError("Held-out subject entered quantizer fitting.")
                write_json(condition_dir / "quantizer.json", quantizer)
                train_epochs, test_epochs = [], []
                for split, recs, runs, collector in (("train", training, train_runs, train_epochs),
                                                      ("test", testing, test_runs, test_epochs)):
                    for rec, run in zip(recs, runs):
                        if condition == "reference":
                            ep = _epoch_cache(run, rec["cache_dir"], config)
                            # Only held-out reference streams need serialization for rate verification.
                            if split == "test":
                                rebuilt, ledger = encode_decode(run, condition, quantizer,
                                    condition_dir / "streams" / f"{_record_key(rec)}.obmi",
                                    save_stream=bool(config["keep_streams"]))
                                del rebuilt
                        else:
                            rebuilt, ledger = encode_decode(run, condition, quantizer,
                                condition_dir / "streams" / f"{split}_{_record_key(rec)}.obmi",
                                save_stream=bool(config["keep_streams"]))
                            ep = extract_epochs(rebuilt, paradigm, analysis_fs=config["analysis_fs"])
                            if (split == "test" and run.subject == min(config["subjects"])
                                    and run.session == min(config["sessions"])):
                                from .preview import save_waveform_preview
                                save_waveform_preview(run, rebuilt, condition_dir / "waveform_preview.png")
                            del rebuilt
                        collector.append(ep)
                        if split == "test":
                            transmissions.append({"fold": held_out, "subject": run.subject,
                                "session": run.session, "paradigm": paradigm, "configuration": condition,
                                "duration_seconds": run.duration, **ledger})
                            epoch_audits.append({"fold": held_out, "subject": run.subject,
                                "session": run.session, "paradigm": paradigm, "configuration": condition,
                                **ep["metadata"]})
                train = _stack_epochs(train_epochs)
                del train_epochs
                model, fit_audit = fit_calibrated(paradigm, train["X"], train["y"], train["groups"],
                    inner_splits=config["inner_splits"], seed=config["seed"], analysis_fs=config["analysis_fs"])
                fit_audit.update({"outer_training_subjects": train_subjects,
                    "outer_test_subjects": [held_out], "outer_subject_disjoint": True,
                    "hyperparameter_selection": "none; fixed pilot settings",
                    "quantizer_scope": "outer training subjects only; no hyperparameter/rate search",
                    "note": "Inner folds cross-fit decision scores for calibration; this pilot is not a full nested tuning study."})
                write_json(condition_dir / "fit_audit.json", fit_audit)
                joblib.dump(model, condition_dir / "decoder.joblib", compress=3)
                del train
                prediction_blocks = []
                for run, ep in zip(test_runs, test_epochs):
                    proba = model.predict_proba(ep["X"])
                    score = score_predictions(ep["y"], proba, paradigm)
                    scores.append({"fold": held_out, "subject": run.subject, "session": run.session,
                        "paradigm": paradigm, "configuration": condition, **score})
                    prediction_blocks.append({**{key: np.asarray(ep[key]) for key in
                        ("y", "groups", "session", "event_samples")}, "proba": proba})
                prediction = {key: np.concatenate([p[key] for p in prediction_blocks])
                              for key in prediction_blocks[0]}
                np.savez_compressed(condition_dir / "predictions.npz", **prediction)
                del test_epochs, model, prediction, prediction_blocks
                gc.collect()
        write_json(directory / "session_scores.json", scores)
        write_json(directory / "transmission_ledger.json", transmissions)
        write_json(directory / "epoch_audit.json", epoch_audits)
        write_json(done_path, {"run_hash": run_hash, "paradigm": paradigm,
                              "held_out": held_out, "seconds": time.monotonic() - started})
        (directory / "failure.json").unlink(missing_ok=True)
        logging.info("DONE %s held-out subject %02d in %.1f s", paradigm, held_out, time.monotonic() - started)
        return {"paradigm": paradigm, "held_out": held_out, "status": "complete"}
    except Exception:
        write_json(directory / "failure.json", {"run_hash": run_hash, "paradigm": paradigm,
                   "held_out": held_out, "error": traceback.format_exc()})
        raise


def run_pilot(config, force=False):
    from .report import make_report, make_bundle
    prepared = prepare_inputs(config)
    run_hash = experiment_hash(config)
    run_hash = hashlib.sha256((run_hash + json.dumps(
        [r["source_sha256"] for r in prepared])).encode()).hexdigest()
    root = Path(config["work_dir"])
    previous = root / "experiment.json"
    if previous.exists() and read_json(previous).get("run_hash") != run_hash:
        if not force:
            raise ValueError("Code/configuration/data changed since this results directory was used. "
                             "Choose a new work_dir or pass --force to rebuild every fold.")
    write_json(previous, {"run_hash": run_hash, "data_kind": "synthetic" if config.get("allow_synthetic") else "real",
        "subjects": config["subjects"], "sessions": config["sessions"], "paradigms": config["paradigms"],
        "expected_folds": len(config["subjects"]) * len(config["paradigms"]),
        "method": "LOSO fixed baselines + subject-group cross-fitted probability calibration",
        "primary_analysis": "pilot diagnostics; no threshold or confirmatory hypothesis claim"})
    # Build raw epoch caches serially to avoid two fold workers racing on a file.
    with threadpool_limits(limits=int(config["threads_per_worker"])):
        for rec in prepared:
            run = _read_cached_run(rec["cache_dir"])
            _epoch_cache(run, rec["cache_dir"], config)
            del run
    tasks = [(paradigm, subject) for paradigm in config["paradigms"] for subject in config["subjects"]]
    try:
        if int(config["n_jobs"]) == 1:
            for paradigm, subject in tasks:
                _fold_worker(config, prepared, paradigm, subject, run_hash, force)
        else:
            joblib.Parallel(n_jobs=int(config["n_jobs"]), backend="loky", verbose=10)(
                joblib.delayed(_fold_worker)(config, prepared, p, s, run_hash, force) for p, s in tasks)
    finally:
        make_report(root)
        bundle = make_bundle(root)
        logging.info("Return bundle: %s", bundle)
    logging.info("Finished. Open %s", root / "diagnostic_report.html")
