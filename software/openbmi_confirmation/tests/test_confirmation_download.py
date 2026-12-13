"""Missing-only transfers, provenance, and safe HTTP resume without real downloads."""
from pathlib import Path
import hashlib
import json
import os
from types import SimpleNamespace

import pytest
import requests

from openbmi_pilot import confirmation_download as dl


BODY = b"MATLAB 5.0 MAT-file" + b"x" * 600


class Response:
    def __init__(self, status=200, body=BODY, headers=None, fail_after=None):
        self.status_code, self.body = status, body
        self.headers = headers or {}
        self.fail_after = fail_after

    def __enter__(self): return self
    def __exit__(self, *args): return False
    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))
    def iter_content(self, chunk_size):
        if self.fail_after is None:
            yield self.body
        else:
            yield self.body[:self.fail_after]
            raise requests.ConnectionError("Interrupted fixture transfer")


@pytest.fixture
def config(tmp_path):
    old = tmp_path / "old pilot"
    old.mkdir()
    train = old / "data/openbmi"
    train.mkdir(parents=True)
    new = tmp_path / "confirmation"
    new.mkdir()
    return {"test_subjects": [11], "training_subjects": list(range(1, 11)), "sessions": [1], "paradigms": ["MI"],
            "test_data_dir": str(new / "data"), "train_data_dir": str(train), "work_dir": str(new / "results"),
            "prior_pilot_dir": str(old), "prior_test_search_dirs": [str(train)], "allow_synthetic": False,
            "workspace_reserve_gib": 0}


@pytest.fixture
def network(monkeypatch):
    monkeypatch.setattr(requests, "head", lambda *args, **kwargs:
                        Response(headers={"Content-Length": str(len(BODY)), "ETag": '"fixture-v1"'}))
    monkeypatch.setattr(dl.time, "sleep", lambda seconds: None)


def record(config):
    item = dl.existing_records(config)[0]
    return {**item, "expected_bytes": len(BODY), "size_bytes": len(BODY), "etag": '"fixture-v1"'}


def put_partial(config, body=BODY[:128], **identity):
    item = record(config)
    path = Path(item["download_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(body)
    metadata = {"url": item["url"], "etag": item["etag"], "size_bytes": len(BODY), "last_modified": None}
    metadata.update(identity)
    dl.write_json(str(partial) + ".json", metadata)
    return item, path, partial


def test_default_frozen_population_is_264_new_files(config):
    config.update(test_subjects=list(range(11, 55)), sessions=[1, 2], paradigms=["MI", "SSVEP", "ERP"])
    items = dl.existing_records(config)
    assert len(items) == 264
    assert {item["subject"] for item in items} == set(range(11, 55))
    assert items[0]["subject"] == 11 and items[-1]["subject"] == 54
    assert all(Path(item["download_path"]).is_relative_to(config["test_data_dir"]) for item in items)


@pytest.mark.parametrize("change", [{"test_subjects": [1]}, {"test_subjects": [11, 11]},
                                     {"test_subjects": [55]}, {"training_subjects": [11]}, {"allow_synthetic": True}])
def test_downloading_development_overlap_or_synthetic_is_rejected(config, change):
    config.update(change)
    with pytest.raises(ValueError): dl.plan_download(config)


def test_old_data_is_resolved_read_only_and_no_duplicate_is_downloaded(config, network, monkeypatch):
    item = record(config)
    old = Path(config["train_data_dir"]) / item["relative_path"]
    old.parent.mkdir(parents=True)
    old.write_bytes(BODY)
    before = (old.stat().st_mtime_ns, old.read_bytes())
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: pytest.fail("Existing file was downloaded again"))
    plan = dl.plan_download(config)
    assert plan["existing_files"] == 1 and plan["transfer_bytes_known"] == 0
    manifest = dl.download_missing(config, plan)
    assert manifest["complete"] and manifest["downloaded_files"] == 0
    saved = manifest["records"][0]
    assert saved["read_only_source"] and saved["path"] == str(old)
    assert saved["sha256"] == hashlib.sha256(BODY).hexdigest()
    assert saved["size_bytes"] == len(BODY) and saved["mtime_ns"] == old.stat().st_mtime_ns
    assert before == (old.stat().st_mtime_ns, old.read_bytes())
    assert not list(Path(config["test_data_dir"]).glob("**/*.mat"))
    assert not old.with_name(old.name + ".download.json").exists()


def test_matching_range_is_appended_and_published_only_after_complete(config, monkeypatch):
    item, path, partial = put_partial(config)
    seen = {}
    def get(*args, **kwargs):
        seen.update(kwargs["headers"])
        assert not path.exists()
        return Response(206, BODY[128:], {"Content-Range": f"bytes 128-{len(BODY)-1}/{len(BODY)}", "ETag": item["etag"]})
    monkeypatch.setattr(requests, "get", get)
    outcome = dl._download_one(item, config)
    assert seen["Range"] == "bytes=128-" and seen["If-Range"] == item["etag"]
    assert outcome["resumed"] and path.read_bytes() == BODY
    assert not partial.exists() and not Path(str(partial) + ".json").exists()


def test_ignored_range_restarts_safely(config, monkeypatch):
    item, path, partial = put_partial(config)
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs:
                        Response(200, BODY, {"Content-Length": str(len(BODY)), "ETag": item["etag"]}))
    result = dl._download_one(item, config)
    assert path.read_bytes() == BODY and not result["resumed"]


def test_416_exact_complete_partial_is_accepted(config, monkeypatch):
    item, path, partial = put_partial(config, BODY)
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs:
                        Response(416, b"", {"Content-Range": f"bytes */{len(BODY)}", "ETag": item["etag"]}))
    dl._download_one(item, config)
    assert path.read_bytes() == BODY


def test_changed_partial_source_is_preserved_not_appended(config, monkeypatch):
    item, path, partial = put_partial(config, etag='"other-version"')
    seen = {}
    def get(*args, **kwargs):
        seen.update(kwargs["headers"])
        return Response(200, BODY, {"Content-Length": str(len(BODY)), "ETag": item["etag"]})
    monkeypatch.setattr(requests, "get", get)
    dl._download_one(item, config)
    assert "Range" not in seen and path.read_bytes() == BODY
    assert len(list(path.parent.glob(path.name + ".part.unmatched-*"))) == 1


def test_resume_preserves_known_validators_when_new_probe_is_unavailable(config, monkeypatch):
    item, path, partial = put_partial(config)
    item.update(etag=None, expected_bytes=None, size_bytes=None)
    seen = {}
    def get(*args, **kwargs):
        seen.update(kwargs["headers"])
        return Response(206, BODY[128:], {"Content-Range": f"bytes 128-{len(BODY)-1}/{len(BODY)}", "ETag": '"fixture-v1"'})
    monkeypatch.setattr(requests, "get", get)
    dl._download_one(item, config)
    assert seen["If-Range"] == '"fixture-v1"' and path.read_bytes() == BODY


def test_plan_counts_only_remaining_matching_partial_bytes(config, network):
    item, path, partial = put_partial(config)
    plan = dl.plan_download(config)
    assert plan["records"][0]["resumable_partial_bytes"] == 128
    assert plan["transfer_bytes_known"] == len(BODY) - 128


def test_corrupt_partial_metadata_is_preserved_and_restarted(config, monkeypatch):
    item, path, partial = put_partial(config)
    Path(str(partial) + ".json").write_text("[]")
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs:
                        Response(200, BODY, {"Content-Length": str(len(BODY)), "ETag": item["etag"]}))
    dl._download_one(item, config)
    assert path.read_bytes() == BODY
    assert len(list(path.parent.glob(path.name + ".part.unmatched-*"))) == 1


def test_interrupted_response_resumes_on_retry(config, monkeypatch):
    item = record(config)
    calls = []
    monkeypatch.setattr(dl.time, "sleep", lambda delay: None)
    def get(*args, **kwargs):
        calls.append(dict(kwargs["headers"]))
        if len(calls) == 1:
            return Response(200, BODY, {"Content-Length": str(len(BODY)), "ETag": item["etag"]}, fail_after=160)
        return Response(206, BODY[160:], {"Content-Range": f"bytes 160-{len(BODY)-1}/{len(BODY)}", "ETag": item["etag"]})
    monkeypatch.setattr(requests, "get", get)
    outcome = dl._download_one(item, config)
    assert len(calls) == 2 and calls[1]["Range"] == "bytes=160-"
    assert Path(outcome["path"]).read_bytes() == BODY


@pytest.mark.parametrize("headers,body", [
    ({"Content-Length": str(len(BODY) + 1)}, BODY),
    ({"Content-Length": "20"}, b"x" * 20),
    ({}, BODY),
    ({"Content-Length": str(len(BODY) - 1)}, BODY),
])
def test_wrong_length_or_nonmat_never_becomes_final(config, monkeypatch, headers, body):
    item = record(config)
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: Response(200, body, headers))
    with pytest.raises(RuntimeError): dl._download_one(item, config)
    assert not Path(item["download_path"]).exists()


def test_inconsistent_range_and_changed_response_etag_are_rejected(config, monkeypatch):
    item, path, partial = put_partial(config)
    for headers in [{"Content-Range": f"bytes 127-{len(BODY)-1}/{len(BODY)}"},
                    {"Content-Range": f"bytes 128-{len(BODY)-1}/{len(BODY)}", "ETag": '"changed"'}]:
        monkeypatch.setattr(requests, "get", lambda *args, **kwargs: Response(206, BODY[128:], headers))
        with pytest.raises(RuntimeError): dl._download_one(item, config)
        assert partial.read_bytes() == BODY[:128] and not path.exists()


def test_existing_truncated_mat_header_does_not_pass_validation(config, network, monkeypatch):
    item = record(config)
    old = Path(config["train_data_dir"]) / item["relative_path"]
    old.parent.mkdir(parents=True); old.write_bytes(BODY[:200])
    before = old.read_bytes(), old.stat().st_mtime_ns
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs:
                        Response(200, BODY, {"Content-Length": str(len(BODY)), "ETag": item["etag"]}))
    manifest = dl.download_missing(config)
    assert manifest["downloaded_files"] == 1
    assert (old.read_bytes(), old.stat().st_mtime_ns) == before
    assert Path(item["download_path"]).read_bytes() == BODY


def test_offline_plan_uses_matching_local_provenance_length(config, monkeypatch):
    item = record(config)
    local = Path(item["download_path"]); local.parent.mkdir(parents=True); local.write_bytes(BODY)
    dl.write_json(str(local) + ".download.json", {"url": item["url"], "bytes": len(BODY), "sha256": hashlib.sha256(BODY).hexdigest()})
    monkeypatch.setattr(requests, "head", lambda *args, **kwargs: pytest.fail("Offline planning made an HTTP request"))
    plan = dl.plan_download(config, probe=False)
    assert plan["existing_files"] == 1


def test_head_failure_uses_metadata_only_range_without_consuming_body(config, monkeypatch):
    monkeypatch.setattr(requests, "head", lambda *args, **kwargs: Response(405))
    seen = {}
    class MetadataResponse(Response):
        def iter_content(self, chunk_size):
            pytest.fail("Metadata probe consumed an EEG body")
    def get(*args, **kwargs):
        seen.update(kwargs)
        return MetadataResponse(206, headers={"Content-Range": f"bytes 0-0/{len(BODY)}", "ETag": '"v1"'})
    monkeypatch.setattr(requests, "get", get)
    result = dl._remote(record(config))
    assert result["size_bytes"] == len(BODY) and result["probe_status"] == "range_get_metadata"
    assert seen["stream"] and seen["headers"]["Range"] == "bytes=0-0"


def test_existing_sha_mismatch_is_reported_without_changing_old_file(config, network):
    item = record(config)
    old = Path(config["train_data_dir"]) / item["relative_path"]
    old.parent.mkdir(parents=True); old.write_bytes(BODY)
    dl.write_json(str(old) + ".download.json", {"url": item["url"], "bytes": len(BODY), "sha256": "0" * 64})
    before = old.read_bytes(), old.stat().st_mtime_ns
    with pytest.raises(ValueError, match="SHA256 differs"): dl.download_missing(config)
    assert (old.read_bytes(), old.stat().st_mtime_ns) == before


def test_cached_verified_sha_reused_only_for_matching_size_and_mtime(config, network, monkeypatch):
    item = record(config)
    local = Path(item["download_path"]); local.parent.mkdir(parents=True); local.write_bytes(BODY)
    first = dl.download_missing(config)
    monkeypatch.setattr(dl, "file_sha256", lambda path: pytest.fail("Unchanged verified source was needlessly rehashed"))
    second = dl.download_missing(config)
    assert first["records"][0]["sha256"] == second["records"][0]["sha256"]


def test_changed_stat_rehashes_and_detects_changed_source(config, network, monkeypatch):
    item = record(config)
    local = Path(item["download_path"]); local.parent.mkdir(parents=True); local.write_bytes(BODY)
    dl.download_missing(config)
    old_ns = local.stat().st_mtime_ns
    os.utime(local, ns=(local.stat().st_atime_ns, old_ns + 1_000_000_000))
    real_hash = dl.file_sha256
    seen = []
    def hash_file(path):
        seen.append(str(path)); return real_hash(path)
    monkeypatch.setattr(dl, "file_sha256", hash_file)
    dl.download_missing(config)
    assert seen == [str(local)]
    local.write_bytes(BODY[:-1] + b"y")
    with pytest.raises(ValueError, match="SHA256 differs"): dl.download_missing(config)


def test_download_manifest_order_is_canonical_and_duplicate_plans_are_rejected(config, network, monkeypatch):
    config["test_subjects"] = [12, 11]
    for item in dl.existing_records(config):
        p = Path(item["download_path"]); p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(BODY)
    plan = dl.plan_download(config)
    plan["records"].reverse()
    result = dl.download_missing(config, plan)
    assert [item["subject"] for item in result["records"]] == [11, 12]
    plan["records"].append(plan["records"][0])
    with pytest.raises(ValueError, match="does not match"): dl.download_missing(config, plan)


def test_output_paths_cannot_write_into_old_data(config):
    config["test_data_dir"] = config["train_data_dir"]
    with pytest.raises(ValueError, match="separate from the protected"): dl.plan_download(config)


def test_synthetic_prior_search_directory_is_not_used_as_real_confirmation(config):
    (Path(config["train_data_dir"]) / "SYNTHETIC_DATA.json").write_text("{}")
    item = record(config)
    old = Path(config["train_data_dir"]) / item["relative_path"]
    old.parent.mkdir(parents=True); old.write_bytes(BODY)
    with pytest.raises(ValueError, match="synthetic"): dl.plan_download(config)


def test_known_whole_cohort_space_and_working_reserve_are_gated_before_transfer(config, network, monkeypatch):
    config["workspace_reserve_gib"] = 1
    monkeypatch.setattr(dl.shutil, "disk_usage", lambda location:
                        SimpleNamespace(free=len(BODY) + 1024**3 - 1))
    plan = dl.plan_download(config)
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: pytest.fail("An EEG transfer started before the disk-space gate"))
    with pytest.raises(OSError, match="No EEG-file transfer was started"):
        dl.download_missing(config, plan)
    assert not list(Path(config["test_data_dir"]).glob("**/*.part"))


def test_missing_metadata_fails_before_any_transfer(config, monkeypatch):
    plan = dl.plan_download(config, probe=False)
    assert plan["unknown_size_files"] == 1
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: pytest.fail("An unverified EEG transfer started"))
    with pytest.raises(ValueError, match="Complete lengths could not be verified"):
        dl.download_missing(config, plan)


def test_all_cached_files_can_be_planned_and_reused_offline(config, network, monkeypatch):
    item = record(config)
    old = Path(config["train_data_dir"]) / item["relative_path"]
    old.parent.mkdir(parents=True); old.write_bytes(BODY)
    first = dl.download_missing(config)
    assert not Path(str(old) + ".download.json").exists()
    monkeypatch.setattr(requests, "head", lambda *args, **kwargs: pytest.fail("Verified complete cohort made a HEAD request"))
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: pytest.fail("Verified complete cohort started a transfer"))
    monkeypatch.setattr(dl, "file_sha256", lambda path: pytest.fail("Unchanged cached SHA was recomputed"))
    plan = dl.plan_download(config)
    assert plan["existing_files"] == 1 and plan["unknown_size_files"] == 0
    assert plan["records"][0]["probe_status"] == "verified_local_manifest"
    second = dl.download_missing(config, plan)
    assert second["records"][0]["sha256"] == first["records"][0]["sha256"]


def test_default_workspace_reserve_is_thirty_gib(config, network, monkeypatch):
    config.pop("workspace_reserve_gib")
    monkeypatch.setattr(dl.shutil, "disk_usage", lambda location: SimpleNamespace(free=29 * 1024**3))
    plan = dl.plan_download(config)
    assert plan["workspace_reserve_bytes"] == 30 * 1024**3
    with pytest.raises(OSError, match="30.00 GiB working reserve"):
        dl.download_missing(config, plan)
