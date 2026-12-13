from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import yaml

from .io_utils import environment, write_json


PACKAGE_DIR = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PACKAGE_DIR / ".plot_cache"))


def load_config(path):
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Configuration must contain a YAML mapping.")
    config["package_dir"] = str(PACKAGE_DIR)
    config["config_path"] = str(path)
    for key in ("data_dir", "work_dir"):
        value = Path(config[key]).expanduser()
        config[key] = str(value if value.is_absolute() else PACKAGE_DIR / value)
    config["subjects"] = [int(x) for x in config["subjects"]]
    config["sessions"] = [int(x) for x in config["sessions"]]
    config["paradigms"] = [str(x).upper() for x in config["paradigms"]]
    if len(set(config["subjects"])) != len(config["subjects"]):
        raise ValueError("Subject IDs must be unique.")
    if len(config["subjects"]) < 4:
        raise ValueError("At least four subjects are needed for outer-held-out + grouped calibration.")
    if not all(1 <= s <= 54 for s in config["subjects"]):
        raise ValueError("OpenBMI subject IDs must lie in 1..54.")
    if not set(config["sessions"]).issubset({1, 2}) or not config["sessions"]:
        raise ValueError("sessions must be a non-empty subset of [1, 2].")
    if not set(config["paradigms"]).issubset({"MI", "SSVEP", "ERP"}):
        raise ValueError("paradigms must be MI, SSVEP and/or ERP.")
    if config.get("outer_cv", "loso") != "loso":
        raise ValueError("This fixed pilot supports leave-one-subject-out (loso) only.")
    if not 2 <= int(config["inner_splits"]) <= len(config["subjects"]) - 1:
        raise ValueError("inner_splits must be 2..(number of subjects - 1).")
    if int(config.get("n_jobs", 1)) < 1 or int(config.get("threads_per_worker", 1)) < 1:
        raise ValueError("n_jobs and threads_per_worker must be positive.")
    if float(config.get("analysis_fs", 250)) != 250:
        raise ValueError("The fixed pilot decoder contract uses analysis_fs: 250.")
    return config


def configure_logging(work_dir=None):
    handlers = [logging.StreamHandler(sys.stdout)]
    if work_dir:
        Path(work_dir).mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(Path(work_dir) / "run.log", encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=handlers, force=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="OpenBMI reproducible resource-allocation pilot")
    parser.add_argument("command", choices=["doctor", "plan", "download", "audit", "run", "report", "bundle", "demo"])
    parser.add_argument("--config", default=str(PACKAGE_DIR / "configs" / "pilot.yaml"))
    parser.add_argument("--jobs", type=int, help="Override concurrent fold workers (RAM demand increases).")
    parser.add_argument("--force", action="store_true", help="Recompute fold results; input caches remain validated.")
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            print(json.dumps(environment(), indent=2))
            print("Environment imports OK. Run 02_CHECK_SOFTWARE.bat for the offline end-to-end check.")
            return 0
        config = load_config(args.config)
        if args.jobs is not None:
            if args.jobs < 1:
                raise ValueError("--jobs must be positive")
            config["n_jobs"] = args.jobs
        configure_logging(config["work_dir"])
        from .data import records, download_record
        expected = records(config["data_dir"], config["subjects"], config["sessions"], config["paradigms"])
        if args.command == "plan":
            print(f"{len(expected)} MATLAB files; {len(config['subjects'])} subjects; {len(config['sessions'])} sessions.")
            print(f"Data: {config['data_dir']}\nResults: {config['work_dir']}")
            print("Download contains original offline + online arrays; the pilot reads OFFLINE train arrays only.")
            print("Allow substantial free disk space for original data and cache. Use the download manifest for actual sizes.")
            print("This pilot uses CPU/RAM. It does not require a GPU.")
            for rec in expected:
                path = Path(rec["path"])
                print(("FOUND " if path.is_file() else "NEEDED ") + str(path))
            write_json(Path(config["work_dir"]) / "download_plan.json", expected)
        elif args.command == "download":
            if config.get("allow_synthetic"):
                raise ValueError("The demo configuration must not download real recordings. Use demo.")
            if (Path(config["data_dir"]) / "SYNTHETIC_DATA.json").exists():
                raise ValueError("Refusing to download real EEG into a synthetic-data directory.")
            results = []
            for index, rec in enumerate(expected, 1):
                logging.info("Download %d/%d: %s", index, len(expected), rec["path"])
                results.append(download_record(rec))
                write_json(Path(config["work_dir"]) / "download_manifest.json", results)
        elif args.command == "demo":
            if not config.get("allow_synthetic"):
                raise ValueError("Use --config configs/demo.yaml for the synthetic software check.")
            from .synthetic import create_demo
            create_demo(config["data_dir"], config["subjects"], config["sessions"], config["seed"])
            from .pipeline import run_pilot
            run_pilot(config, force=args.force)
        elif args.command == "audit":
            from .pipeline import prepare_inputs
            prepare_inputs(config)
        elif args.command == "run":
            from .pipeline import run_pilot
            run_pilot(config, force=args.force)
        elif args.command == "report":
            from .report import make_report
            make_report(config["work_dir"])
        elif args.command == "bundle":
            from .report import make_bundle
            print(make_bundle(config["work_dir"]))
        return 0
    except KeyboardInterrupt:
        logging.error("Stopped. Rerun the same command to resume completed downloads/folds.")
        return 130
    except Exception:
        logging.exception("Pilot failed. Completed fold results remain resumable. Read the error above and run.log.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
