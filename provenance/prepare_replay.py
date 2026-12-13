"""Restore the published scalp replay inputs into a fresh local directory."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import sys
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
METADATA = ROOT / "provenance" / "confirmation"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_archive(path, expected):
    with path.open("rb") as stream:
        observed = hashlib.file_digest(stream, "sha256").hexdigest()
    if observed != expected:
        raise ValueError(f"Archive SHA-256 mismatch: {path}")


def extract_archive(path, destination):
    with ZipFile(path) as archive:
        for name in archive.namelist():
            member = PurePosixPath(name)
            if member.is_absolute() or ".." in member.parts or "\\" in name:
                raise ValueError(f"Invalid archive member path: {name}")
        archive.extractall(destination)


def prepare(destination):
    destination = destination.resolve()
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError(f"Choose a new or empty replay directory: {destination}")

    integrity = read_json(ROOT / "provenance" / "integrity.json")
    software = ROOT / "software"
    evidence = ROOT / "data" / "confirmation" / "topography_replay_evidence.zip"
    check_archive(evidence, integrity["scalp_replay_evidence"]["sha256"])
    confirmation_sources = software / "openbmi_confirmation"
    scalp_sources = software / "openbmi_topography"
    contract = read_json(METADATA / "FROZEN_CONTRACT.json")
    for name, fingerprint in contract["source_sha256"].items():
        module = confirmation_sources / name
        if name.endswith(".py"):
            module = confirmation_sources / "openbmi_pilot" / name
        check_archive(module, fingerprint)
    # Verify the packaged scalp sources and launcher files against the public manifest.
    for record in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        fingerprint, name = record.split("  ", 1)
        if name.startswith("software/openbmi_topography/"):
            check_archive(ROOT / name, fingerprint)
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copytree(confirmation_sources, destination / confirmation_sources.name)
    shutil.copytree(scalp_sources, destination / scalp_sources.name)
    confirmation = destination / "openbmi_confirmation"
    results = confirmation / "results" / "confirmation"
    results.mkdir(parents=True)
    extract_archive(evidence, results)

    for name in ("FROZEN_CONTRACT.json", "completion_status.json", "experiment.json",
                 "trained_models_manifest.json", "FREEZE_SHA256.txt"):
        shutil.copyfile(METADATA / name, results / name)
    shutil.copyfile(METADATA / "config_resolved.portable.json", results / "config_resolved.json")

    catalogue = read_json(METADATA / "test_data_manifest.portable.json")
    data = confirmation / "data" / "openbmi_confirmation"
    data.mkdir(parents=True)
    for record in catalogue["records"]:
        filename = str(data / Path(record["relative_path"]))
        record.update(path=filename, data_dir=str(data), candidate_paths=[filename], download_path=filename)
    (results / "test_data_manifest.json").write_text(
        json.dumps(catalogue, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (confirmation / "_python_path.txt").write_text(sys.executable + "\n", encoding="utf-8")
    print(f"Replay prepared in {destination}")
    print(f"Place the public MAT recordings under {data}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=Path("replay"))
    args = parser.parse_args()
    try:
        prepare(args.destination)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Replay preparation failed: {error}\n")


if __name__ == "__main__":
    main()
