"""Windows continuation commands with a prospective frozen confirmation cohort."""
from __future__ import annotations

from contextlib import contextmanager
import argparse
import json
import logging
import os
from pathlib import Path
import sys

import yaml

from .confirmation_contract import validate_scientific_config
from .io_utils import environment, read_json, write_json

PACKAGE_DIR = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PACKAGE_DIR / ".plot_cache"))


def load_config(path):
    path = Path(path).expanduser().resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping.")
    settings_path = PACKAGE_DIR / "local_settings.json"
    settings = read_json(settings_path) if settings_path.exists() else {}
    for key in ("prior_stage2_dir", "prior_pilot_dir", "prior_results_dir", "train_data_dir", "prior_test_search_dirs"):
        if config.get(key) == "AUTO":
            if key not in settings:
                raise ValueError("Run 01_CONNECT_EXISTING_SETUP.bat first.")
            config[key] = settings[key]
    config["package_dir"], config["config_path"] = str(PACKAGE_DIR), str(path)
    for key in ("prior_stage2_dir", "prior_pilot_dir", "prior_results_dir", "train_data_dir", "test_data_dir",
                "work_dir", "training_cache_dir", "test_cache_dir"):
        if config.get(key) is not None:
            value = Path(config[key]).expanduser()
            config[key] = str(value.resolve() if value.is_absolute() else (PACKAGE_DIR / value).resolve())
    config["prior_test_search_dirs"] = [str(Path(value).expanduser().resolve() if Path(value).expanduser().is_absolute()
                                                   else (PACKAGE_DIR / value).resolve())
                                          for value in config.get("prior_test_search_dirs", [])]
    for key in ("training_subjects", "test_subjects", "sessions"):
        config[key] = [int(value) for value in config[key]]
    config["paradigms"] = [str(value).upper() for value in config["paradigms"]]
    # Protect old folders before any logger, output, transfer, or cache is opened.
    protected = [Path(config[key]) for key in ("prior_stage2_dir", "prior_pilot_dir", "prior_results_dir", "train_data_dir")
                 if config.get(key)] + [Path(value) for value in config["prior_test_search_dirs"]]
    writes = [Path(config[key]) for key in ("work_dir", "training_cache_dir", "test_cache_dir", "test_data_dir")]
    for target in writes:
        if any(target.is_relative_to(old) or old.is_relative_to(target) for old in protected):
            raise ValueError("Confirmation outputs/downloads/caches must be separate from the existing data and prior package folders.")
    for key in ("training_cache_dir", "test_cache_dir"):
        target = Path(config[key])
        work = Path(config["work_dir"])
        if (target.is_relative_to(work) or work.is_relative_to(target)
                or target.is_relative_to(Path(config["test_data_dir"])) or Path(config["test_data_dir"]).is_relative_to(target)):
            raise ValueError("A removable working cache must be separate from recordings and scientific result files.")
    training_cache, test_cache = Path(config["training_cache_dir"]), Path(config["test_cache_dir"])
    if training_cache.is_relative_to(test_cache) or test_cache.is_relative_to(training_cache):
        raise ValueError("Training and confirmation working caches must be separate and non-nested.")
    if (Path(config["test_data_dir"]).is_relative_to(Path(config["work_dir"]))
            or Path(config["work_dir"]).is_relative_to(Path(config["test_data_dir"]))):
        raise ValueError("Additional recordings and scientific outputs must use separate directories.")
    if any(int(config[key]) < 1 for key in ("n_jobs", "threads_per_worker")):
        raise ValueError("Worker and numerical-library thread counts must be positive.")
    if config.get("training_storage") not in {"auto", "memory", "memmap"}:
        raise ValueError("training_storage must be auto, memory or memmap.")
    if not config.get("cohort_statement"):
        raise ValueError("The frozen cohort provenance statement is required.")
    validate_scientific_config(config)
    return config


def configure_logging(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True,
                       handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(root / "run.log", encoding="utf-8")])


@contextmanager
def exclusive_command(root):
    """OS-backed lock releases automatically if a command/process crashes."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    stream = (root / ".confirmation.lock").open("a+b")
    locked = False
    try:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"1")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except OSError as error:
            raise ValueError("Another confirmation command is running. Let it finish or stop it before starting another launcher.") from error
        yield
    finally:
        if locked:
            stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        stream.close()


def _download(config):
    from .confirmation_contract import verify_models_manifest
    from .confirmation_download import download_missing
    from .confirmation_pipeline import catalog_existing
    verify_models_manifest(config)
    manifest = download_missing(config)
    catalog_existing(config, manifest)
    logging.info("All additional originals verified and source catalogue frozen. Run step 06.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="OpenBMI frozen confirmation: development-only fitting, untouched participants, missing-only downloads")
    parser.add_argument("command", choices=["doctor", "plan", "audit-training", "freeze", "fit", "download",
                                            "audit-test", "evaluate", "run", "demo", "report", "bundle"])
    parser.add_argument("--config", default=str(PACKAGE_DIR / "configs/full.yaml"))
    parser.add_argument("--jobs", type=int)
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            from . import __version__
            print(json.dumps({"package_version": __version__, "active_package": str(PACKAGE_DIR), **environment()}, indent=2))
            print("New confirmation source selected. Existing lab environment reused; no installation step.")
            return 0
        config = load_config(args.config)
        if args.jobs is not None:
            if args.jobs < 1:
                raise ValueError("--jobs must be positive")
            config["n_jobs"] = args.jobs
        with exclusive_command(config["work_dir"]):
            if (Path(config["work_dir"]) / "FROZEN_CONTRACT.json").exists():
                from .confirmation_contract import verify_contract
                verify_contract(config)
            configure_logging(config["work_dir"])
            write_json(Path(config["work_dir"]) / "config_resolved.json", config)
            if args.command == "plan":
                from .confirmation_download import plan_download
                plan = plan_download(config)
                total = plan["transfer_bytes_known"]
                reserve = int(config.get("workspace_reserve_gib", 30) * 1024**3)
                print(f"Frozen development: {config['training_subjects']}; untouched test: {config['test_subjects']}")
                print(f"24 final development-trained models; {len(config['test_subjects']) * 3 * 8} participant/condition evaluations.")
                print(f"Additional recordings: {plan['missing_files']}/{plan['expected_files']} files still needed.")
                print(f"Known remaining transfer: {total / 10**9:.2f} GB ({total / 1024**3:.2f} GiB).")
                print(f"Reserve another {reserve / 1024**3:.0f} GiB for bounded working storage; rebuilding absent development caches requires more.")
                print(f"Download-volume free space: {plan['download_volume_free_bytes'] / 1024**3:.2f} GiB; known remaining transfer plus reserve: {plan['recommended_free_bytes_known'] / 1024**3:.2f} GiB.")
                print("This plan reads public headers and local file provenance only, not confirmation EEG labels.")
                if plan["unknown_size_files"]:
                    raise ValueError("Some missing-file sizes could not be verified. Resolve the network/probe error and rerun step 03 before freezing or downloading.")
                if plan["download_volume_free_bytes"] < plan["recommended_free_bytes_known"]:
                    raise OSError("Insufficient free space for the remaining additional recordings plus bounded workspace. Select a larger new test_data_dir before continuing.")
            elif args.command == "audit-training":
                from .confirmation_pipeline import audit_training
                audit_training(config)
            elif args.command == "freeze":
                from .confirmation_pipeline import freeze
                freeze(config)
            elif args.command == "fit":
                from .confirmation_pipeline import fit_models
                fit_models(config)
            elif args.command == "download":
                _download(config)
            elif args.command == "audit-test":
                from .confirmation_pipeline import catalog_existing
                from .confirmation_contract import verify_evaluation_context
                catalog_existing(config)
                context = verify_evaluation_context(config)
                print("All source-file hashes and frozen-model artifacts match:", context["run_hash"])
            elif args.command == "evaluate":
                from .confirmation_pipeline import evaluate
                evaluate(config)
            elif args.command == "run":
                from .confirmation_pipeline import freeze, fit_models, evaluate
                freeze(config)
                fit_models(config)
                _download(config)
                evaluate(config)
            elif args.command == "demo":
                if not config["allow_synthetic"]:
                    raise ValueError("Use configs/demo.yaml for generated-data software checks.")
                from .synthetic import create_demo
                from .confirmation_pipeline import freeze, fit_models, catalog_existing, evaluate
                create_demo(config["train_data_dir"], config["training_subjects"], config["sessions"], config["seed"])
                create_demo(config["test_data_dir"], config["test_subjects"], config["sessions"], config["seed"])
                freeze(config)
                fit_models(config)
                catalog_existing(config)
                evaluate(config)
            elif args.command == "report":
                from .confirmation_report import make_report
                make_report(config["work_dir"])
            elif args.command == "bundle":
                from .confirmation_report import make_bundle
                print(make_bundle(config["work_dir"]))
        return 0
    except KeyboardInterrupt:
        logging.error("Stopped. Frozen models, downloaded partials and completed predictions remain resumable.")
        return 130
    except Exception:
        logging.exception("Confirmation command failed. Keep existing data/results and read run.log; no --force is needed for ordinary resume.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
