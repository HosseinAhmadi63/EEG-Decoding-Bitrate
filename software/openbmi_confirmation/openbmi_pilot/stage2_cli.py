"""Windows continuation entry point: existing data only, separate outputs."""
from __future__ import annotations
import argparse
import json
import logging
import os
import sys
from pathlib import Path
import yaml
from .io_utils import environment, read_json, write_json

PACKAGE_DIR = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PACKAGE_DIR / ".plot_cache"))
CALIBRATION_ARMS = ["logistic_oof", "temperature_oof", "prior_mix10", "uncalibrated_softmax"]


def load_config(path):
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict): raise ValueError("Configuration must be a YAML mapping.")
    local = PACKAGE_DIR / "local_settings.json"
    settings = read_json(local) if local.exists() else {}
    for key in ("data_dir", "prior_pilot_dir", "prior_results_dir"):
        if config.get(key) == "AUTO":
            if key not in settings:
                raise ValueError("Run 01_CONNECT_EXISTING_PILOT.bat first, or set explicit paths in the YAML.")
            config[key] = settings[key]
    config["package_dir"], config["config_path"] = str(PACKAGE_DIR), str(path)
    for key in ("data_dir", "work_dir", "shared_cache_dir", "prior_pilot_dir", "prior_results_dir"):
        if config.get(key) is not None:
            p = Path(config[key]).expanduser()
            config[key] = str(p.resolve() if p.is_absolute() else (PACKAGE_DIR / p).resolve())
    # Validate before opening any log/report: original data and results are read-only.
    protected = [Path(config[key]).resolve() for key in ("prior_pilot_dir", "prior_results_dir", "data_dir")
                 if config.get(key)]
    for key in ("work_dir", "shared_cache_dir"):
        target = Path(config[key]).resolve()
        if any(target.is_relative_to(old) or old.is_relative_to(target) for old in protected):
            raise ValueError(f"{key} must be separate from the original pilot/data folders.")
    if config.get("event_index_base") not in {"matlab", "zero"}:
        raise ValueError("event_index_base must be matlab or zero.")
    config["subjects"] = [int(s) for s in config["subjects"]]
    config["outer_test_subjects"] = [int(s) for s in config.get("outer_test_subjects", config["subjects"])]
    config["sessions"] = [int(s) for s in config["sessions"]]
    config["paradigms"] = [str(p).upper() for p in config["paradigms"]]
    if len(config["subjects"]) < 4 or len(set(config["subjects"])) != len(config["subjects"]):
        raise ValueError("Use at least four distinct training/evaluation subjects.")
    if any(s < 1 or s > 54 for s in config["subjects"]): raise ValueError("Subject IDs must be in 1..54.")
    if not config["outer_test_subjects"] or not set(config["outer_test_subjects"]).issubset(config["subjects"]):
        raise ValueError("outer_test_subjects must be a nonempty subset of subjects.")
    if len(set(config["outer_test_subjects"])) != len(config["outer_test_subjects"]):
        raise ValueError("outer_test_subjects must be unique.")
    if not config["sessions"] or len(set(config["sessions"])) != len(config["sessions"]) or not set(config["sessions"]).issubset({1, 2}):
        raise ValueError("sessions must be a nonempty, unique subset of [1,2].")
    if not config["paradigms"] or len(set(config["paradigms"])) != len(config["paradigms"]) or not set(config["paradigms"]).issubset({"MI", "SSVEP", "ERP"}):
        raise ValueError("paradigms must be a nonempty, unique subset of MI, SSVEP, ERP.")
    if config.get("outer_cv") != "loso" or config.get("analysis_fs") != 250:
        raise ValueError("This fixed protocol uses LOSO and 250-Hz receiver analysis.")
    if not 2 <= int(config["inner_splits"]) <= len(config["subjects"]) - 1:
        raise ValueError("inner_splits must be 2..(number of subjects minus one).")
    if any(int(config[k]) < 1 for k in ("n_jobs", "threads_per_worker")):
        raise ValueError("n_jobs and threads_per_worker must be positive.")
    if config.get("training_storage", "auto") not in {"auto", "memory", "memmap"}:
        raise ValueError("training_storage must be auto, memory or memmap.")
    if not set(config["calibration_arms"]).issubset(CALIBRATION_ARMS) or "logistic_oof" not in config["calibration_arms"]:
        raise ValueError("Use the declared calibration arms, including primary logistic_oof.")
    if len(set(config["calibration_arms"])) != len(config["calibration_arms"]): raise ValueError("Calibration arms must be unique.")
    from .codec import DEFAULT_CONFIGURATIONS
    if not config["configurations"] or not set(config["configurations"]).issubset(DEFAULT_CONFIGURATIONS):
        raise ValueError("Use canonical stage-2 configuration names from the supplied protocol.")
    if len(set(config["configurations"])) != len(config["configurations"]): raise ValueError("Configurations must be unique.")
    if config.get("primary_calibration") != "logistic_oof": raise ValueError("The primary calibration is fixed as logistic_oof.")
    return config


def configure_logging(directory):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True,
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(directory / "run.log", encoding="utf-8")])


def main(argv=None):
    parser = argparse.ArgumentParser(description="OpenBMI stage 2: existing recordings, factorial controls and calibration")
    parser.add_argument("command", choices=["doctor", "plan", "audit", "run", "demo", "report", "bundle"])
    parser.add_argument("--config", default=str(PACKAGE_DIR / "configs" / "full.yaml"))
    parser.add_argument("--jobs", type=int)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            from . import __version__
            print(json.dumps({"package_version": __version__, "active_package": str(PACKAGE_DIR), **environment()}, indent=2))
            print("Stage-2 imports/versions available. Run step 02 for full software checks.")
            return 0
        config = load_config(args.config)
        if args.jobs is not None:
            if args.jobs < 1: raise ValueError("--jobs must be positive")
            config["n_jobs"] = args.jobs
        configure_logging(config["work_dir"])
        if args.command == "plan":
            from .data import records
            items = records(config["data_dir"], config["subjects"], config["sessions"], config["paradigms"])
            missing = [r["path"] for r in items if not Path(r["path"]).is_file()]
            n_folds = len(config["paradigms"]) * len(config["outer_test_subjects"])
            print(f"Existing recordings: {len(items) - len(missing)}/{len(items)} found. No download step.")
            print(f"Data: {config['data_dir']}\nSeparate stage-2 results: {config['work_dir']}")
            print(f"{len(config['configurations'])} representations, {n_folds} outer evaluations, "
                  f"{n_folds * len(config['configurations'])} condition fits; {len(config['calibration_arms'])} probability arms share each decision fit.")
            print(f"Workers: {config['n_jobs']}. Native/reference caches are reused read-only when validated.")
            write_json(Path(config["work_dir"]) / "existing_data_inventory.json", {"records": items, "missing": missing})
            if missing: raise FileNotFoundError(f"Existing data location is incomplete. First missing: {missing[0]}")
        elif args.command in {"run", "audit", "demo"}:
            from .stage2_pipeline import prepare_inputs, run_pilot
            if args.command == "demo":
                if not config["allow_synthetic"]: raise ValueError("Use configs/demo.yaml for the generated-data software check.")
                from .synthetic import create_demo
                create_demo(config["data_dir"], config["subjects"], config["sessions"], config["seed"])
            if args.command == "audit": prepare_inputs(config)
            else: run_pilot(config, force=args.force)
        elif args.command == "report":
            from .stage2_report import make_report
            make_report(config["work_dir"])
        elif args.command == "bundle":
            from .stage2_report import make_bundle
            print(make_bundle(config["work_dir"]))
        return 0
    except KeyboardInterrupt:
        logging.error("Stopped. Completed conditions are retained; rerun the same command to resume.")
        return 130
    except Exception:
        logging.exception("Stage 2 failed. Completed condition results remain resumable; read run.log and failure.json.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
