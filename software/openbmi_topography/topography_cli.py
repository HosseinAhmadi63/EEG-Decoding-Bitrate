"""Windows entry point for the descriptive OpenBMI scalp-map replay."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
from datetime import datetime, timezone
import html
import logging
import os
from pathlib import Path
import shutil
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from topography_replay import CONDITIONS, SESSIONS, STUDY_RUN, SUBJECTS, TASKS
from topography_replay import connect_source, read_study, replay_record

HERE = Path(__file__).resolve().parent
TOTAL = len(SUBJECTS) * len(SESSIONS) * len(TASKS)
TABLES = ["session_features.csv", "participant_features.csv", "group_features.csv"]
FIGURES = [
    f"topography_{grid}.{ext}"
    for grid in ("main_3x3", "supplement_3x8")
    for ext in ("png", "pdf")
]
OUTPUTS = [*TABLES, *FIGURES, "diagnostic_report.html", "replay_provenance.json"]
BUNDLE_NAME = "bring_back_topography_results.zip"


def now():
    return datetime.now(timezone.utc).isoformat()


def analysis_definition():
    from openbmi_pilot.confirmation_contract import hash_json
    from openbmi_pilot.io_utils import file_sha256
    from topography_features import FEATURE_SPECS

    method = {
        "study_run_hash": STUDY_RUN, "schema": 1, "analysis_kind": "post hoc descriptive",
        "features": FEATURE_SPECS, "subjects": SUBJECTS, "sessions": SESSIONS,
        "paradigms": TASKS, "configurations": CONDITIONS, "analysis_fs": 250,
        "aggregation": "Equal-weight sessions within participant, then equal-weight participants.",
        "code_sha256": {name: file_sha256(HERE / name) for name in (
            "topography_cli.py", "topography_replay.py", "topography_features.py", "topography_plot.py",
        )},
    }
    return {**method, "analysis_sha256": hash_json(method)}


def protect_paths(confirmation, out):
    from openbmi_pilot.io_utils import read_json

    resolved = read_json(confirmation / "results" / "confirmation" / "config_resolved.json")
    protected = [confirmation, *(Path(value).resolve() for value in resolved["prior_test_search_dirs"])]
    protected.extend(Path(resolved[key]).resolve() for key in (
        "prior_pilot_dir", "prior_stage2_dir", "prior_results_dir", "train_data_dir", "test_data_dir",
        "training_cache_dir", "test_cache_dir", "work_dir",
    ) if resolved.get(key))
    if any(out.is_relative_to(path) or path.is_relative_to(out) for path in protected):
        raise ValueError("Choose a topography output folder separate from confirmation, prior packages and all EEG data.")


def preflight(confirmation, out, workers):
    from topography_plot import render_topographies  # Check plotting dependencies before any replay.
    from topography_features import compute_features

    if not callable(render_topographies) or not callable(compute_features):
        raise ValueError("Topography modules are missing or incompatible.")
    _, contract, catalog_digest, records, quantizers = read_study(confirmation)
    protect_paths(confirmation, out)
    for record in records:
        source = Path(record["path"])
        if source.is_relative_to(out) or out.is_relative_to(source.parent):
            raise ValueError(f"Topography output overlaps the EEG folder {source.parent}.")
    target = next(parent for parent in (out, *out.parents) if parent.is_dir())
    free = shutil.disk_usage(target).free
    reserve = workers * 4 * 1024**3
    if free < reserve:
        raise ValueError(f"{free / 1024**3:.1f} GiB free on {target}. Leave at least {reserve / 1024**3:.0f} GiB for {workers} worker(s).")
    logging.info("Verified the exact frozen study and %d source paths. Source content is checked as each recording is replayed.", len(records))
    logging.info("All 24 encoder JSON files and 1056 completed ledger/epoch pairs match their confirmation hashes.")
    logging.info("Output: %s. Workers: %d. Free disk: %.1f GiB.", out, workers, free / 1024**3)
    return contract, catalog_digest, records, quantizers


def key(record):
    return record["paradigm"], record["subject"], record["session"]


def checkpoint(out, record):
    task, participant, day = key(record)
    return out / "checkpoints" / task / f"subject_{participant:02d}_day{day}.json"


def existing_result(out, record, method_id):
    from openbmi_pilot.confirmation_contract import hash_json
    from openbmi_pilot.io_utils import read_json

    try:
        saved = read_json(checkpoint(out, record))
        result = saved["result"]
        if (
            saved["analysis_sha256"] == method_id and saved["payload_sha256"] == hash_json(result)
            and key(result) == key(record) and result["source_sha256"] == record["sha256"]
            and result["source_mtime_ns"] == record["current_mtime_ns"]
            and set(result["conditions"]) == set(CONDITIONS)
            and all(result["conditions"][c]["stream_sha256"] == record["checks"][c]["stream_sha256"] for c in CONDITIONS)
        ):
            return result
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def replay_panel(confirmation, out, records, quantizers, method_id, workers):
    from openbmi_pilot.confirmation_contract import hash_json
    from openbmi_pilot.io_utils import write_json

    results, pending = {}, []
    for record in records:
        result = existing_result(out, record, method_id)
        if result is None:
            pending.append(record)
        else:
            results[key(record)] = result
    logging.info("Reusing %d verified recording checkpoints. %d recordings to process.", len(results), len(pending))
    scratch = out / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)

    def save(record, result):
        write_json(checkpoint(out, record), {
            "analysis_sha256": method_id, "payload_sha256": hash_json(result), "result": result,
        })
        results[key(record)] = result
        task, participant, day = key(record)
        logging.info("Recording %d/%d complete | %s | participant %d | session %d | all 8 representations",
                     len(results), len(records), task, participant, day)

    if pending and workers == 1:
        for record in pending:
            logging.info("Replaying %s participant %d session %d...", *key(record))
            save(record, replay_record(confirmation, record, quantizers, scratch))
    elif pending:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(replay_record, confirmation, record, quantizers, scratch): record
                for record in pending
            }
            try:
                while futures:
                    done, _ = wait(futures, timeout=30, return_when=FIRST_COMPLETED)
                    if not done:
                        logging.info("Replay in progress | %d/%d recording checkpoints saved.", len(results), len(records))
                    for future in done:
                        record = futures.pop(future)
                        try:
                            save(record, future.result())
                        except Exception as error:
                            task, participant, day = key(record)
                            raise RuntimeError(f"Replay failed for {task}, participant {participant}, session {day}: {error}") from error
            finally:
                for future in futures:
                    future.cancel()
    return [results[key(record)] for record in records]


def make_rows(results):
    import numpy as np
    from topography_features import FEATURE_SPECS

    channels = results[0]["channels"]
    if len(channels) != 62 or len(set(channels)) != 62 or any(set(r["channels"]) != set(channels) for r in results):
        raise ValueError("The recording panel does not share one complete 62-electrode montage.")
    lookup = {key(record): record for record in results}
    expected = {(p, s, d) for p in TASKS for s in SUBJECTS for d in SESSIONS}
    if set(lookup) != expected or len(results) != len(expected):
        raise ValueError("All 264 verified recordings are required before export.")

    session_rows, participant_rows, group_rows = [], [], []
    for p in TASKS:
        unit = FEATURE_SPECS[p]["unit"]
        indices = [np.array([r["channels"].index(ch) for ch in channels]) for r in
                   (lookup[p, s, d] for s in SUBJECTS for d in SESSIONS)]
        native = np.array([lookup[p, s, d]["conditions"]["reference"]["feature"]
                           for s in SUBJECTS for d in SESSIONS])
        native = np.take_along_axis(native, np.array(indices), axis=1)
        for c in CONDITIONS:
            data = [lookup[p, s, d]["conditions"][c] for s in SUBJECTS for d in SESSIONS]
            masks = {tuple(r["transmitted"]) for r in data}
            if len(masks) != 1:
                raise ValueError(f"Transmitted electrodes vary across {p}/{c}.")
            mask = set(data[0]["transmitted"])
            values = np.take_along_axis(np.array([r["feature"] for r in data]), np.array(indices), axis=1)
            rmse = np.take_along_axis(np.array([r["taskband_rmse_uv"] for r in data]), np.array(indices), axis=1)
            paired = values - native
            subject_values = values.reshape(len(SUBJECTS), len(SESSIONS), 62).mean(axis=1)
            subject_rmse = rmse.reshape(len(SUBJECTS), len(SESSIONS), 62).mean(axis=1)
            subject_delta = paired.reshape(len(SUBJECTS), len(SESSIONS), 62).mean(axis=1)
            grand_mean = subject_values.mean(axis=0)
            grand_rmse = subject_rmse.mean(axis=0)
            grand_delta = subject_delta.mean(axis=0)
            grand_sd = subject_values.std(axis=0, ddof=1)
            delta_sd = subject_delta.std(axis=0, ddof=1)
            if not all(np.isfinite(a).all() for a in (values, rmse, grand_mean, grand_sd, delta_sd)):
                raise ValueError(f"Nonfinite electrode summaries in {p}/{c}.")
            for i, electrode in enumerate(channels):
                label = {"paradigm": p, "configuration": c, "electrode": electrode,
                         "transmitted": electrode in mask, "unit": unit}
                for j, s in enumerate(SUBJECTS):
                    for k, d in enumerate(SESSIONS):
                        ix = j * len(SESSIONS) + k
                        session_rows.append({
                            **label, "subject": s, "session": d, "n_epochs": data[ix]["n_epochs"],
                            "feature": values[ix, i], "feature_minus_native": paired[ix, i],
                            "taskband_rmse_uv": rmse[ix, i],
                        })
                    participant_rows.append({
                        **label, "subject": s, "feature": subject_values[j, i],
                        "feature_minus_native": subject_delta[j, i], "taskband_rmse_uv": subject_rmse[j, i],
                    })
                group_rows.append({
                    **label, "n_subjects": len(SUBJECTS), "mean_feature": grand_mean[i],
                    "sd_feature_between_subjects": grand_sd[i], "mean_feature_minus_native": grand_delta[i],
                    "sd_feature_minus_native_between_subjects": delta_sd[i],
                    "mean_taskband_rmse_uv": grand_rmse[i],
                })
    return session_rows, participant_rows, group_rows


def write_csv(path, rows):
    # Files are first written in the private report staging folder.
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(path, method, rows):
    features = method["features"]
    bullet = "".join(
        f"<li><b>{task}</b> ({html.escape(features[task]['unit'])}) "
        f"{html.escape(features[task]['method'])}</li>" for task in TASKS
    )
    items = "".join(
        f"<li><a href='{html.escape(name)}'>{html.escape(name)}</a></li>"
        for name in TABLES + ["replay_provenance.json"]
    )
    path.write_text(f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><title>OpenBMI topography replay</title>
<style>
body {{font:17px/1.55 system-ui,sans-serif; max-width:1100px; margin:40px auto; padding:0 24px; color:#23334a}}
img {{max-width:100%; height:auto}} code {{overflow-wrap:anywhere}}
</style>
<h1>OpenBMI topography replay</h1>
<p><b>Complete.</b> 44 held-out participants, both sessions, three tasks and eight frozen representations.
All {TOTAL} source checks and {TOTAL * len(CONDITIONS)} serialized stream and epoch checks passed.</p>
<p>Post hoc descriptive diagnostics of electrode-level features after the frozen receiver preprocessing.
The displayed scalp field is interpolated from the 62 output electrode values. The plotting legend
distinguishes transmitted electrodes from reconstructed positions. Color limits are shared within
each task across both figures.</p>
<ul>{bullet}</ul>
<p>Sessions were averaged within each participant, then participants were weighted equally.
The CSV files include paired changes from the native signal and per-electrode task-band RMSE over
the same uniformly spaced epoch subset as the confirmation distortion audit.</p>
<h2>Main 3 × 3 grid</h2>
<p><a href="topography_main_3x3.pdf">Download the main PDF</a></p>
<img src="topography_main_3x3.png" alt="Native, 4-channel 16-bit and 8-channel 8-bit scalp maps">
<h2>Eight-condition supplement</h2>
<p><a href="topography_supplement_3x8.pdf">Download the supplement PDF</a></p>
<img src="topography_supplement_3x8.png" alt="Three tasks across all eight frozen conditions">
<h2>Electrode summaries and provenance</h2>
<p>{rows:,} group electrode summaries. Analysis fingerprint <code>{method['analysis_sha256']}</code>.</p>
<ul>{items}</ul>
</html>""", encoding="utf-8")


def export(out, method, contract, catalog_digest, results):
    from openbmi_pilot.io_utils import file_sha256, write_json
    from topography_plot import render_topographies

    logging.info("All recording checkpoints verified. Preparing the two figure grids and electrode tables.")
    rows = make_rows(results)
    with tempfile.TemporaryDirectory(dir=out, prefix="report-") as temporary:
        staging = Path(temporary)
        for filename, data in zip(TABLES, rows):
            write_csv(staging / filename, data)
        render_topographies(rows[-1], staging)
        write_report(staging / "diagnostic_report.html", method, len(rows[-1]))
        write_json(staging / "replay_provenance.json", {
            **method, "confirmation_protocol_sha256": contract["protocol_hash"],
            "confirmation_catalog_sha256": catalog_digest, "confirmation_runtime": contract["runtime"],
            "exported_utc": now(), "source_recordings": TOTAL, "verified_streams": TOTAL * len(CONDITIONS),
            "receiver_nmse_tolerance": {"rtol": 1e-4, "atol": 1e-9},
            "source_checksums": [
                {"paradigm": r["paradigm"], "subject": r["subject"], "session": r["session"],
                 "sha256": r["source_sha256"]} for r in results
            ],
            "csv_row_counts": dict(zip(TABLES, map(len, rows))),
        })
        for filename in OUTPUTS:
            (staging / filename).replace(out / filename)
    write_json(out / "completion_status.json", {
        "complete": True, "analysis_sha256": method["analysis_sha256"], "recordings_completed": len(results),
        "updated_utc": now(), "artifacts": {name: file_sha256(out / name) for name in OUTPUTS},
    })


def bundle(out, method):
    from openbmi_pilot.io_utils import file_sha256, read_json

    status = read_json(out / "completion_status.json")
    if (
        status.get("complete") is not True or status.get("recordings_completed") != TOTAL
        or status.get("analysis_sha256") != method["analysis_sha256"]
        or set(status.get("artifacts", {})) != set(OUTPUTS)
        or any(file_sha256(out / name) != digest for name, digest in status["artifacts"].items())
    ):
        raise ValueError("The complete verified topography outputs are required. Rerun step 02.")
    destination = out / BUNDLE_NAME
    with tempfile.TemporaryDirectory(dir=out, prefix="bundle-") as temporary:
        path = Path(temporary) / BUNDLE_NAME
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as zipped:
            for name in (*OUTPUTS, "completion_status.json", "run.log"):
                zipped.write(out / name, name)
        with ZipFile(path) as zipped:
            if zipped.testzip() is not None:
                raise OSError("Result ZIP failed its integrity check.")
        path.replace(destination)
    logging.info("Return this ZIP: %s", destination)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "run", "bundle"))
    parser.add_argument("--confirmation", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "results" / "topography")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    try:
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[name] = "1"
        os.environ["MPLBACKEND"] = "Agg"
        os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
        out = args.out.resolve()
        confirmation = connect_source(args.confirmation)
        protect_paths(confirmation, out)
        os.environ.setdefault("MPLCONFIGDIR", str(out / ".plot_cache"))
        from openbmi_pilot.confirmation_cli import exclusive_command
        from openbmi_pilot.io_utils import read_json, write_json

        if args.command == "check":
            preflight(confirmation, out, args.workers)
            return 0

        with exclusive_command(out):
            handler = logging.FileHandler(out / "run.log", encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            logging.getLogger().addHandler(handler)
            try:
                method = analysis_definition()
                if args.command == "bundle":
                    bundle(out, method)
                else:
                    contract, catalog_digest, records, quantizers = preflight(confirmation, out, args.workers)
                    stamp = out / "analysis_definition.json"
                    if stamp.exists() and read_json(stamp) != method:
                        raise ValueError("This results folder belongs to another version. Use a new output folder.")
                    write_json(stamp, method)
                    write_json(out / "completion_status.json", {
                        "complete": False, "analysis_sha256": method["analysis_sha256"], "updated_utc": now(),
                    })
                    results = replay_panel(confirmation, out, records, quantizers, method["analysis_sha256"], args.workers)
                    export(out, method, contract, catalog_digest, results)
                    logging.info("Topography COMPLETE. Open %s", out / "diagnostic_report.html")
            except BaseException:
                logging.exception("Topography command stopped. Completed recording checkpoints can be reused.")
                raise
            finally:
                logging.getLogger().removeHandler(handler)
                handler.close()
        return 0
    except KeyboardInterrupt:
        logging.info("Interrupted. Run step 02 again to resume.")
        return 130
    except Exception as error:
        logging.error("%s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
