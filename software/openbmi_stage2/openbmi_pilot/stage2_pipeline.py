"""Fixed-design stage 2, with read-only reuse and per-condition checkpoints."""
from __future__ import annotations
import gc
import hashlib
import json
import logging
import os
import shutil
import threading
import time
import traceback
from dataclasses import fields
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from .contracts import Run
from .data import records, load_run
from .io_utils import environment, read_json, write_json
from .reuse import (record_key, source_signature, matching_source_cache, read_cached_run,
                    prior_epoch_cache, read_epoch_cache, epoch_cache_matches_run, epoch_method_fingerprint, loader_fingerprint)


def prepare_inputs(config):
    prior = config.get("prior_pilot_dir")
    if prior and any(Path(config[k]).resolve().is_relative_to(Path(prior).resolve()) for k in ("work_dir", "shared_cache_dir")):
        raise ValueError("Stage-2 outputs/caches must be outside the original pilot folder.")
    root = Path(config["work_dir"]); root.mkdir(parents=True, exist_ok=True)
    shared = Path(config["shared_cache_dir"]); shared.mkdir(parents=True, exist_ok=True)
    synthetic = (Path(config["data_dir"]) / "SYNTHETIC_DATA.json").exists()
    if synthetic != bool(config["allow_synthetic"]):
        raise ValueError("Real/synthetic data mismatch; generated data require demo.yaml.")
    expected = records(config["data_dir"], config["subjects"], config["sessions"], config["paradigms"])
    missing = [r["path"] for r in expected if not Path(r["path"]).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} existing MAT files missing. No download is attempted. First: {missing[0]}")
    counts = dict(prior_sources=0, stage2_sources=0, new_sources=0, prior_reference_epochs=0,
                  stage2_reference_epochs=0, new_reference_epochs=0)
    prepared, audits = [], []
    for index, rec in enumerate(expected, 1):
        key = record_key(rec); own = shared / "source" / key; cache = None
        candidates = []
        if config.get("prior_results_dir") and config.get("reuse_prior_caches", True):
            candidates.append((Path(config["prior_results_dir"]) / "cache" / "source" / key, "prior_sources"))
        candidates.append((own, "stage2_sources"))
        for directory, kind in candidates:
            if matching_source_cache(directory, rec, config):
                cache = directory; counts[kind] += 1; break
        if cache is None:
            logging.info("Preparing existing recording %d/%d: %s", index, len(expected), key)
            run = load_run(rec, event_index_base=config["event_index_base"])
            if run.sfreq != 1000 or len(run.ch_names) != 62:
                raise ValueError("Use original 62-channel/1000-Hz OpenBMI recordings.")
            own.mkdir(parents=True, exist_ok=True); (own / "complete.json").unlink(missing_ok=True)
            np.save(own / "signal_uv.npy", run.data_uv); np.save(own / "events.npy", run.events)
            write_json(own / "run.json", {f.name: getattr(run, f.name) for f in fields(Run) if f.name not in {"data_uv", "events"}})
            write_json(own / "complete.json", source_signature(rec, config["event_index_base"]))
            del run; gc.collect(); cache = own; counts["new_sources"] += 1
        run = read_cached_run(cache)
        old_epochs = prior_epoch_cache(cache, run, config)
        if old_epochs is not None:
            epochs = old_epochs; counts["prior_reference_epochs"] += 1
        else:
            epochs = shared / "reference_epochs" / key
            signature = dict(source_sha256=run.audit["source_sha256"], loader=loader_fingerprint(),
                             epoch_method=epoch_method_fingerprint(), event_index_base=config["event_index_base"])
            valid = (epochs / "complete.json").exists() and read_json(epochs / "complete.json") == signature
            if valid: valid = epoch_cache_matches_run(epochs, run)
            if not valid:
                from .models import extract_epochs
                logging.info("Preparing reference epochs %d/%d: %s", index, len(expected), key)
                ep = extract_epochs(run, run.paradigm, analysis_fs=250)
                epochs.mkdir(parents=True, exist_ok=True); (epochs / "complete.json").unlink(missing_ok=True)
                for name in ("X", "y", "groups", "session", "event_samples"): np.save(epochs / f"{name}.npy", ep[name])
                write_json(epochs / "metadata.json", ep["metadata"]); write_json(epochs / "complete.json", signature)
                del ep; counts["new_reference_epochs"] += 1
            else: counts["stage2_reference_epochs"] += 1
        prepared.append({**rec, "cache_dir": str(cache), "epoch_cache_dir": str(epochs), "source_sha256": run.audit["source_sha256"]})
        audits.append(run.audit); del run
    for name, value in [("data_audit.json", audits), ("prepared_records.json", prepared),
                        ("cache_reuse_audit.json", counts), ("config_resolved.json", config), ("environment.json", environment())]:
        write_json(root / name, value)
    logging.info("Existing data ready: %s", counts)
    return prepared


def analysis_hash(config, prepared):
    ignored = {"data_dir", "work_dir", "shared_cache_dir", "package_dir", "config_path", "prior_pilot_dir", "prior_results_dir",
               "python_executable", "n_jobs", "threads_per_worker", "training_storage", "progress_seconds", "bootstrap_resamples",
               "keep_streams", "configurations", "outer_test_subjects", "reuse_prior_caches", "name"}
    scientific = {k: v for k, v in config.items() if k not in ignored}
    digest = hashlib.sha256(json.dumps(scientific, sort_keys=True).encode())
    for name in ("stage2_pipeline.py", "codec.py", "models.py", "metrics.py", "data.py", "contracts.py", "reuse.py"):
        digest.update(name.encode()); digest.update(Path(__file__).with_name(name).read_bytes())
    digest.update(json.dumps([r["source_sha256"] for r in prepared]).encode())
    return digest.hexdigest()


def _condition_hash(run_hash, name):
    from .codec import configuration_spec
    return hashlib.sha256((run_hash + name + json.dumps(configuration_spec(name), sort_keys=True)).encode()).hexdigest()


def _status(directory, **values):
    write_json(Path(directory) / "status.json", {"updated_utc": datetime.now(timezone.utc).isoformat(), **values})


def _memory_bytes():
    if os.name == "nt":
        import ctypes
        class Memory(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in
                ("total", "available", "total_page", "available_page", "total_virtual", "available_virtual", "extended")]
        value = Memory(); value.length = ctypes.sizeof(value)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)): return int(value.total)
    try: return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError): return 0


class EpochStore:
    """Direct-fill training matrix; memory or temporary disk for smaller PCs."""
    def __init__(self, directory, n_epochs, n_times, config):
        self.directory = Path(directory); self.directory.mkdir(parents=True, exist_ok=True)
        mode = config.get("training_storage", "auto"); total = _memory_bytes(); n_bytes = n_epochs * 62 * n_times * 4
        if mode == "auto": mode = "memory" if total and n_bytes * 2.5 * config["n_jobs"] + 6 * 1024**3 < total * .6 else "memmap"
        if mode not in {"memory", "memmap"}: raise ValueError("training_storage must be auto, memory or memmap")
        self.mode = mode; shape = (n_epochs, 62, n_times)
        self.X = np.empty(shape, np.float32) if mode == "memory" else np.lib.format.open_memmap(
            self.directory / "training_epochs.npy", mode="w+", dtype=np.float32, shape=shape)
        for key in ("y", "groups", "session", "event_samples"): setattr(self, key, np.empty(n_epochs, np.int64))
        self.position = 0

    def append(self, ep):
        start = self.position; end = start + len(ep["y"])
        self.X[start:end] = ep["X"]
        for key in ("y", "groups", "session", "event_samples"): getattr(self, key)[start:end] = ep[key]
        self.position = end

    def close(self):
        if isinstance(self.X, np.memmap): self.X.flush(); self.X._mmap.close()
        self.X = None; gc.collect(); shutil.rmtree(self.directory, ignore_errors=True)


def _assert_alignment(ep, reference):
    for key in ("y", "groups", "session", "event_samples"):
        if not np.array_equal(ep[key], reference[key]): raise AssertionError(f"Representation changed event/label alignment: {key}")


def _band_diagnostics(ep, reference, run, condition, ledger):
    from .codec import configuration_spec, channel_indices
    count = configuration_spec(condition)["channels"] or 62
    picks = list(range(62)) if count == 62 else channel_indices(run.ch_names, run.paradigm, count)
    indices = np.linspace(0, len(ep["y"]) - 1, min(32, len(ep["y"])), dtype=int)
    positions = np.arange(ep["X"].shape[-1])
    x = np.asarray(reference["X"][np.ix_(indices, np.arange(62), positions)], dtype=float)
    y = np.asarray(ep["X"][np.ix_(indices, np.arange(62), positions)], dtype=float)
    energy = float(np.square(x).sum()); retained_energy = float(np.square(x[:, picks]).sum())
    rms = np.sqrt(np.mean(np.square(x[:, picks]), axis=(0, 2))); steps = ledger.get("qstep_uv_by_channel", {})
    return {"taskband_nmse_full_montage": float(np.square(y - x).sum() / energy) if energy else None,
            "taskband_nmse_retained": float(np.square(y[:, picks] - x[:, picks]).sum() / retained_energy) if retained_energy else None,
            "taskband_rmse_uv": float(np.sqrt(np.mean(np.square(y - x)))), "taskband_diagnostic_epochs": len(indices),
            "taskband_diagnostic_domain": "up_to_32_uniform_epochs_after_fixed_receiver_filters",
            "taskband_source_rms_uv": {run.ch_names[p]: float(r) for p, r in zip(picks, rms)},
            "qstep_to_taskband_rms": {run.ch_names[p]: float(steps[run.ch_names[p]] / r)
                for p, r in zip(picks, rms) if r > 0 and run.ch_names[p] in steps}}


def _compare_prior(config, paradigm, held_out, condition, prediction):
    names = {"reference": "reference", "q16_fs125_b08": "spatial_16ch_125hz_8bit",
             "q08_fs250_b08": "temporal_8ch_250hz_8bit", "q04_fs250_b16": "precision_4ch_250hz_16bit"}
    if condition not in names or not config.get("prior_results_dir"): return {"eligible": False, "reason": "No matching original condition."}
    prior_root = Path(config["prior_results_dir"])
    if not (prior_root / "config_resolved.json").exists(): return {"eligible": False, "reason": "Prior configuration unavailable."}
    old = read_json(prior_root / "config_resolved.json")
    if any(old.get(k) != config.get(k) for k in ("subjects", "sessions", "inner_splits", "analysis_fs", "seed", "event_index_base")):
        return {"eligible": False, "reason": "Different training population/session/calibration settings."}
    path = prior_root / "folds" / paradigm / f"heldout_{held_out:02d}" / names[condition] / "predictions.npz"
    if not path.exists(): return {"eligible": False, "reason": "Prior predictions absent."}
    with np.load(path, allow_pickle=False) as old_predictions:
        aligned = all(np.array_equal(old_predictions[k], prediction[k]) for k in ("y", "groups", "session", "event_samples"))
        difference = float(np.max(np.abs(old_predictions["proba"] - prediction["proba"]))) if aligned else None
    return {"eligible": True, "alignment_matches": aligned, "max_absolute_probability_difference": difference,
            "matches_within_1e_6": aligned and difference <= 1e-6, "scope": "Original logistic arm only."}


def _run_condition(config, training, testing, paradigm, held_out, condition, run_hash, force=False):
    from .codec import fit_quantizer, encode_decode
    from .models import extract_epochs, fit_calibrated
    from .metrics import score_predictions, calibration_diagnostics
    directory = Path(config["work_dir"]) / "folds" / paradigm / f"heldout_{held_out:02d}" / condition
    directory.mkdir(parents=True, exist_ok=True); signature = _condition_hash(run_hash, condition); marker = directory / "complete.json"
    if marker.exists() and not force:
        old = read_json(marker)
        if old.get("run_hash") == run_hash and old.get("condition_hash") == signature: return "resumed"
    marker.unlink(missing_ok=True); train_subjects = sorted({r["subject"] for r in training})
    if held_out in train_subjects: raise AssertionError("Outer subject separation failed")
    started = time.monotonic(); store = None
    status = dict(run_hash=run_hash, paradigm=paradigm, subject=held_out, configuration=condition)
    try:
        _status(directory, **status, stage="training-only quantizer fit")
        train_runs = [read_cached_run(r["cache_dir"]) for r in training]
        quantizer = fit_quantizer(train_runs, condition, paradigm, seed=config["seed"])
        if held_out in quantizer.get("fit_subjects", []): raise AssertionError("Outer subject entered quantizer fit")
        write_json(directory / "quantizer.json", quantizer)
        n_epochs = sum(len(read_epoch_cache(r["epoch_cache_dir"])["y"]) for r in training)
        store = EpochStore(directory / "scratch", n_epochs, 250 if paradigm == "ERP" else 1000, config)
        for number, (record, run) in enumerate(zip(training, train_runs), 1):
            _status(directory, **status, stage=f"preparing training run {number}/{len(training)}", storage=store.mode)
            reference = read_epoch_cache(record["epoch_cache_dir"])
            if condition == "reference": ep = reference
            else:
                rebuilt, _ = encode_decode(run, condition, quantizer, directory / "streams" / f"train_{record_key(record)}.obmi", save_stream=False)
                ep = extract_epochs(rebuilt, paradigm, analysis_fs=250); del rebuilt; _assert_alignment(ep, reference)
            store.append(ep); del ep, reference
        del train_runs
        if store.position != n_epochs: raise AssertionError("Training epoch allocation did not close")
        def callback(message):
            stage = str(message.get("event", "training")).replace("_", " ")
            if message.get("inner_fold") is not None: stage += f" {message['inner_fold']}/{message.get('n_inner_folds', '?')}"
            _status(directory, **status, stage=stage, detail=message, storage=store.mode)
        model, fit = fit_calibrated(paradigm, store.X, store.y, store.groups, inner_splits=config["inner_splits"],
            seed=config["seed"], analysis_fs=250, progress_callback=callback)
        fit.update(outer_training_subjects=train_subjects, outer_test_subjects=[held_out], outer_subject_disjoint=True,
                   training_storage=store.mode, quantizer_scope="outer training subjects only; fixed across calibration folds",
                   study_scope="Fixed development experiment; all calibration arms reported without test selection.")
        write_json(directory / "fit_audit.json", fit)
        np.savez_compressed(directory / "oof_training_scores.npz", **model.oof_, session=store.session, event_samples=store.event_samples)
        model.oof_ = None; joblib.dump(model, directory / "decoder.joblib", compress=3); store.close(); store = None
        scores, diagnostics, ledgers, epochs, blocks = [], [], [], [], []
        for record in testing:
            _status(directory, **status, stage=f"evaluating held-out day {record['session']}")
            run = read_cached_run(record["cache_dir"]); reference = read_epoch_cache(record["epoch_cache_dir"])
            rebuilt, ledger = encode_decode(run, condition, quantizer, directory / "streams" / f"test_{record_key(record)}.obmi",
                                            save_stream=bool(config["keep_streams"]))
            ep = reference if condition == "reference" else extract_epochs(rebuilt, paradigm, analysis_fs=250)
            _assert_alignment(ep, reference)
            identity = dict(fold=held_out, subject=held_out, session=record["session"], paradigm=paradigm, configuration=condition)
            ledger.update(_band_diagnostics(ep, reference, run, condition, ledger))
            ledgers.append({**identity, "duration_seconds": run.duration, **ledger}); epochs.append({**identity, **ep["metadata"]})
            raw_scores = model.decision_function(ep["X"]); variants = model.score_proba_variants(raw_scores)
            for arm in config["calibration_arms"]:
                result = score_predictions(ep["y"], variants[arm], paradigm)
                scores.append({**identity, "calibration": arm, **result})
                diagnostics.append({**identity, "calibration": arm, **result, **calibration_diagnostics(ep["y"], variants[arm], paradigm)})
            block = {k: np.asarray(ep[k]) for k in ("y", "groups", "session", "event_samples")}
            block.update(scores=raw_scores, proba=variants["logistic_oof"])
            block.update({f"proba_{arm}": variants[arm] for arm in config["calibration_arms"]}); blocks.append(block)
            if (held_out == min(config["outer_test_subjects"]) and record["session"] == min(config["sessions"])
                    and condition in {"fp04_fs250", "q16_fs125_b08", "q08_fs250_b08", "q04_fs250_b16"}):
                from .preview import save_waveform_preview
                save_waveform_preview(run, rebuilt, directory / "waveform_preview.png")
            del rebuilt, run, reference, ep
        prediction = {key: np.concatenate([b[key] for b in blocks]) for key in blocks[0]}
        np.savez_compressed(directory / "predictions.npz", **prediction)
        for filename, value in [("session_scores.json", scores), ("calibration_diagnostics.json", diagnostics),
                                ("transmission_ledger.json", ledgers), ("epoch_audit.json", epochs),
                                ("prior_pilot_comparison.json", _compare_prior(config, paradigm, held_out, condition, prediction))]:
            write_json(directory / filename, value)
        write_json(marker, {**status, "condition_hash": signature, "seconds": time.monotonic() - started,
                            "n_sessions": len(testing), "calibration_arms": config["calibration_arms"]})
        (directory / "failure.json").unlink(missing_ok=True); _status(directory, **status, stage="complete")
        return "complete"
    except BaseException:
        write_json(directory / "failure.json", {**status, "error": traceback.format_exc()}); raise
    finally:
        if store is not None: store.close()
        gc.collect()


def _fold_worker(config, prepared, paradigm, held_out, run_hash, force=False):
    training = [r for r in prepared if r["paradigm"] == paradigm and r["subject"] != held_out]
    testing = [r for r in prepared if r["paradigm"] == paradigm and r["subject"] == held_out]
    started = time.monotonic()
    with threadpool_limits(limits=config["threads_per_worker"]):
        for condition in config["configurations"]: _run_condition(config, training, testing, paradigm, held_out, condition, run_hash, force)
    directory = Path(config["work_dir"]) / "folds" / paradigm / f"heldout_{held_out:02d}"
    write_json(directory / "complete.json", dict(run_hash=run_hash, paradigm=paradigm, held_out=held_out,
                                               seconds=time.monotonic() - started, conditions=config["configurations"]))


class ProgressMonitor:
    def __init__(self, config, run_hash):
        self.config, self.run_hash = config, run_hash; self.stop = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True); self.started = time.monotonic()

    def snapshot(self):
        root = Path(self.config["work_dir"]); complete = 0; active = []
        expected = len(self.config["outer_test_subjects"]) * len(self.config["paradigms"]) * len(self.config["configurations"])
        for path in (root / "folds").glob("*/*/*/status.json"):
            try:
                state = read_json(path)
                if (state.get("run_hash") != self.run_hash or state.get("configuration") not in self.config["configurations"]
                        or state.get("subject") not in self.config["outer_test_subjects"] or state.get("paradigm") not in self.config["paradigms"]): continue
                marker = path.parent / "complete.json"
                completed = read_json(marker) if marker.exists() else {}
                if (completed.get("run_hash") == self.run_hash
                        and completed.get("condition_hash") == _condition_hash(self.run_hash, state["configuration"])): complete += 1
                elif state.get("stage") != "complete": active.append(f"{state['paradigm']} person {state['subject']:02d} {state['configuration']}: {state['stage']}")
            except (OSError, ValueError, KeyError): continue
        logging.info("Progress %d/%d conditions | elapsed %.1f min | %s", complete, expected,
            (time.monotonic() - self.started) / 60, " ; ".join(active[:self.config["n_jobs"]]) or "starting/completing work")
        write_json(root / "live_progress.json", dict(run_hash=self.run_hash, completed_conditions=complete, expected_conditions=expected,
                                                    active=active, elapsed_seconds=time.monotonic() - self.started))

    def loop(self):
        while not self.stop.wait(self.config.get("progress_seconds", 30)): self.snapshot()

    def start(self): self.snapshot(); self.thread.start()
    def finish(self): self.stop.set(); self.thread.join(timeout=2); self.snapshot()


def run_pilot(config, force=False):
    from .stage2_report import make_report, make_bundle
    prepared = prepare_inputs(config); run_hash = analysis_hash(config, prepared); root = Path(config["work_dir"])
    previous = root / "experiment.json"
    if previous.exists() and read_json(previous).get("run_hash") != run_hash and not force:
        raise ValueError("Scientific code/configuration/data changed. Use a new work_dir or --force. Ordinary resume does not need --force.")
    n_folds = len(config["outer_test_subjects"]) * len(config["paradigms"])
    write_json(previous, dict(schema=2, run_hash=run_hash, data_kind="synthetic" if config["allow_synthetic"] else "real",
        subjects=config["subjects"], outer_test_subjects=config["outer_test_subjects"], sessions=config["sessions"],
        paradigms=config["paradigms"], configurations=config["configurations"], expected_folds=n_folds,
        expected_conditions=n_folds * len(config["configurations"]), calibration_arms=config["calibration_arms"],
        primary_calibration="logistic_oof", scope="Fixed factorial resource/calibration development experiment; exploratory comparisons."))
    monitor = ProgressMonitor(config, run_hash); monitor.start()
    try:
        tasks = [(p, s) for p in config["paradigms"] for s in config["outer_test_subjects"]]
        if config["n_jobs"] == 1:
            for paradigm, subject in tasks: _fold_worker(config, prepared, paradigm, subject, run_hash, force)
        else:
            joblib.Parallel(n_jobs=config["n_jobs"], backend="loky", verbose=0)(
                joblib.delayed(_fold_worker)(config, prepared, p, s, run_hash, force) for p, s in tasks)
    finally:
        monitor.finish(); make_report(root); bundle = make_bundle(root); logging.info("Return bundle: %s", bundle)
    logging.info("COMPLETE. Open %s", root / "diagnostic_report.html")
