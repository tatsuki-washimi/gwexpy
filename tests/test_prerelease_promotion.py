"""Pre-release candidate promotion binding tests."""

from __future__ import annotations

import importlib.util
import json
import sys
from functools import partial
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_stable_gates_ignore_skipped_prerelease_jobs(helper, monkeypatch):
    yaml = pytest.importorskip("yaml")
    workflow = ROOT / ".github" / "workflows" / "publish-release.yml"
    names = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]
    counts = {
        "smoke": 4,
        "qualify": 19,
        "diaggui_qualification": 4,
        "cross_format_io": 8,
        "diaggui_qualification_evidence": 1,
        "cross_format_io_evidence": 1,
    }
    jobs = [
        {"name": names[gate]["name"], "status": "completed", "conclusion": "success"}
        for gate, count in counts.items()
        for _ in range(count)
    ]
    for gate in counts:
        suffix = "formal_qualification" if gate == "qualify" else gate
        jobs.append(
            {
                "name": names[f"prerelease_{suffix}"]["name"],
                "status": "completed",
                "conclusion": "skipped",
            }
        )
    monkeypatch.setattr(helper.promotion, "_api_pages", lambda *args: jobs)
    result = helper.promotion._candidate_gate_jobs("owner/repo", "token", 1, counts)
    assert [job["name"] for job in result] == list(counts)


@pytest.fixture
def helper(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts" / "ci"))
    spec = importlib.util.spec_from_file_location(
        "prerelease_promotion_test", ROOT / "scripts" / "ci" / "prerelease_promotion.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_payload_rejects_changed_files_and_source(helper):
    payload = {
        "gwexpy-0.3.0b1-py3-none-any.whl": b"wheel",
        "gwexpy-0.3.0b1.tar.gz": b"sdist",
    }
    data = {
        "schema": "gwexpy-prerelease-payload-v1",
        "source_sha": "a" * 40,
        "version": "0.3.0b1",
        "files": {
            "wheel": {
                "name": next(iter(payload)),
                "sha256": helper.promotion.sha256(b"wheel"),
            },
            "sdist": {
                "name": "gwexpy-0.3.0b1.tar.gz",
                "sha256": helper.promotion.sha256(b"sdist"),
            },
        },
    }
    sidecars = {
        "distribution-sha256.json": json.dumps(data).encode(),
        "LICENSE.sha256": b"a" * 64,
    }
    assert helper._payload(sidecars, payload, "0.3.0b1", "a" * 40) == data
    with pytest.raises(ValueError, match="hash mismatch"):
        helper._payload(
            sidecars,
            {**payload, "gwexpy-0.3.0b1.tar.gz": b"changed"},
            "0.3.0b1",
            "a" * 40,
        )
    with pytest.raises(ValueError, match="identity mismatch"):
        helper._payload(sidecars, payload, "0.3.0b1", "b" * 40)


def test_beta_does_not_require_rc_artifacts(helper):
    assert set(helper._names("a" * 40, "beta")) == {"payload", "sidecars"}
    assert set(helper._names("a" * 40, "release-candidate")) == {
        "payload",
        "sidecars",
        "qualification",
        "diaggui",
        "cross_format",
    }


def test_finalize_requires_successful_candidate_gates(helper, monkeypatch, tmp_path):
    monkeypatch.setattr(
        helper.prerelease_contract,
        "load_contract",
        lambda: {"versions": {"0.3.0b1": {"channel": "beta"}}},
    )
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.setenv("GITHUB_WORKFLOW_SHA", "b" * 40)
    monkeypatch.setenv(
        "GATE_RESULTS",
        json.dumps(
            {
                "prerelease_verify": {"result": "success"},
                "prerelease_build": {"result": "success"},
                "prerelease_smoke": {"result": "failure"},
            }
        ),
    )
    with pytest.raises(ValueError, match="gates incomplete"):
        helper.finalize(
            repository="tatsuki-washimi/gwexpy",
            token="token",
            run_id=987,
            source="a" * 40,
            tag="v0.3.0b1",
            output=tmp_path / "manifest.json",
        )
    assert not (tmp_path / "manifest.json").exists()


def test_finalize_records_exact_beta_artifacts(helper, monkeypatch, tmp_path):
    source = "a" * 40
    monkeypatch.setattr(
        helper.prerelease_contract,
        "load_contract",
        lambda: {"versions": {"0.3.0b1": {"channel": "beta"}}},
    )
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.setenv("GITHUB_WORKFLOW_SHA", "b" * 40)
    monkeypatch.setenv(
        "GATE_RESULTS",
        json.dumps(
            {
                name: {"result": "success"}
                for name in (
                    "prerelease_verify",
                    "prerelease_build",
                    "prerelease_smoke",
                )
            }
        ),
    )
    names = helper._names(source, "beta")
    payload = {
        "gwexpy-0.3.0b1-py3-none-any.whl": b"wheel",
        "gwexpy-0.3.0b1.tar.gz": b"sdist",
    }
    manifest = {
        "schema": "gwexpy-prerelease-payload-v1",
        "version": "0.3.0b1",
        "source_sha": source,
        "files": {
            "wheel": {
                "name": "gwexpy-0.3.0b1-py3-none-any.whl",
                "sha256": helper.promotion.sha256(b"wheel"),
            },
            "sdist": {
                "name": "gwexpy-0.3.0b1.tar.gz",
                "sha256": helper.promotion.sha256(b"sdist"),
            },
        },
    }
    artifacts = {
        names["payload"]: payload,
        names["sidecars"]: {
            "distribution-sha256.json": json.dumps(manifest).encode(),
            "LICENSE.sha256": b"c" * 64,
        },
    }
    monkeypatch.setattr(
        helper,
        "_artifact",
        lambda repo, token, run, name: (
            {"artifact_id": 10, "name": name, "digest": "sha256:" + "d" * 64},
            artifacts[name],
        ),
    )
    output = tmp_path / "promotion-manifest.json"
    helper.finalize(
        repository="tatsuki-washimi/gwexpy",
        token="token",
        run_id=987,
        source=source,
        tag="v0.3.0b1",
        output=output,
    )
    actual = helper.promotion.load_manifest(output.read_bytes())
    assert actual["source_sha"] == source
    assert (
        actual["artifacts"]["payload"]["files"]["gwexpy-0.3.0b1.tar.gz"]
        == manifest["files"]["sdist"]["sha256"]
    )


def test_verify_binds_go_to_completed_candidate_bytes(helper, monkeypatch, tmp_path):
    source, tag, repo = "a" * 40, "v0.3.0b1", "tatsuki-washimi/gwexpy"
    run_id, comment_id = 987, 123
    wheel, sdist = "gwexpy-0.3.0b1-py3-none-any.whl", "gwexpy-0.3.0b1.tar.gz"
    payload = {wheel: b"wheel", sdist: b"sdist"}
    files = {
        "wheel": {"name": wheel, "sha256": helper.promotion.sha256(b"wheel")},
        "sdist": {"name": sdist, "sha256": helper.promotion.sha256(b"sdist")},
    }
    sidecars = {
        "distribution-sha256.json": json.dumps(
            {
                "schema": "gwexpy-prerelease-payload-v1",
                "version": tag[1:],
                "source_sha": source,
                "files": files,
            }
        ).encode(),
        "LICENSE.sha256": b"d" * 64,
    }
    names = helper._names(source, "beta")
    api = {
        "artifact_id": 10,
        "name": names["payload"],
        "digest": "sha256:" + "c" * 64,
        "created_at": "2026-10-05T10:02:00Z",
    }
    side_api = {**api, "artifact_id": 11, "name": names["sidecars"]}
    manifest = {
        "schema": "gwexpy-prerelease-promotion-v1",
        "repository": repo,
        "run_id": run_id,
        "source_sha": source,
        "tag": tag,
        "channel": "beta",
        "workflow_sha": "b" * 40,
        "artifacts": {
            "payload": helper._entry(api, payload),
            "sidecars": helper._entry(side_api, sidecars),
        },
    }
    raw = helper.promotion.serialize_manifest(manifest)
    manifest_hash = helper.promotion.sha256(raw)
    artifact_map = {
        names["payload"]: (api, payload),
        names["sidecars"]: (side_api, sidecars),
        f"prerelease-promotion-manifest-{source}": (
            {**api, "created_at": "2026-10-05T10:03:00Z"},
            {"promotion-manifest.json": raw},
        ),
    }
    run = {
        "repository": {"full_name": repo},
        "head_repository": {"full_name": repo},
        "id": run_id,
        "path": ".github/workflows/publish-release.yml",
        "event": "workflow_dispatch",
        "head_branch": "main",
        "head_sha": "b" * 40,
        "status": "completed",
        "conclusion": "success",
        "run_attempt": 1,
        "updated_at": "2026-10-05T10:04:00Z",
    }
    go = "\n".join(
        [
            "GWEXPY-RELEASE-GO-v1",
            f"version={tag}",
            f"source_sha={source}",
            f"candidate_run_id={run_id}",
            f"promotion_manifest_sha256={manifest_hash}",
            f"sdist_sha256={files['sdist']['sha256']}",
            f"wheel_sha256={files['wheel']['sha256']}",
            "decision=GO",
        ]
    )
    comment = {
        "id": comment_id,
        "user": {"login": "tatsuki-washimi"},
        "issue_url": f"https://api.github.com/repos/{repo}/issues/42",
        "created_at": "2026-10-05T10:05:00Z",
        "updated_at": "2026-10-05T10:05:00Z",
        "body": go,
    }
    tag_body = "\n".join(
        [
            "GWEXPY-PROMOTION-v1",
            f"repository={repo}",
            f"tag={tag}",
            f"source_sha={source}",
            f"candidate_run_id={run_id}",
            f"promotion_manifest_sha256={manifest_hash}",
            f"release_go_comment_id={comment_id}",
        ]
    ).encode()
    monkeypatch.setattr(
        helper.prerelease_contract,
        "load_contract",
        lambda: {
            "versions": {
                tag[1:]: {
                    "channel": "beta",
                    "owner_login": "tatsuki-washimi",
                    "issue_number": 42,
                }
            }
        },
    )
    monkeypatch.setattr(helper.promotion, "_api_json", lambda *args: run)
    successful_jobs = [
        {"name": name, "status": "completed", "conclusion": "success"}
        for name in [
            "Verify Beta/RC source tag",
            "Build and hash Beta/RC distributions",
            "Finalize immutable Beta/RC candidate manifest",
            "Beta/RC smoke-test 1",
            "Beta/RC smoke-test 2",
            "Beta/RC smoke-test 3",
            "Beta/RC smoke-test 4",
        ]
    ]
    monkeypatch.setattr(helper.promotion, "_api_pages", lambda *args: successful_jobs)
    monkeypatch.setattr(
        helper,
        "_artifact",
        lambda repository, token, candidate_id, name: artifact_map[name],
    )
    monkeypatch.setattr(
        helper.verify_release_go, "fetch_comment", lambda *args, **kwargs: comment
    )
    verify_candidate = partial(
        helper.verify,
        repository=repo,
        token="token",
        source=source,
        tag=tag,
        tag_body=tag_body,
        output=tmp_path,
    )
    verify_candidate()
    assert (tmp_path / "payload" / wheel).read_bytes() == b"wheel"
    successful_jobs.append(
        {
            "name": "Beta/RC smoke-test 1",
            "status": "completed",
            "conclusion": "skipped",
        }
    )
    with pytest.raises(ValueError, match="candidate gate Beta/RC smoke-test"):
        verify_candidate()
    successful_jobs.pop()
    run["conclusion"] = "failure"
    with pytest.raises(ValueError, match="candidate run identity"):
        helper.verify(
            repository=repo,
            token="token",
            source=source,
            tag=tag,
            tag_body=tag_body,
            output=tmp_path,
        )
    run["conclusion"] = "success"
    original_go = comment["body"]
    comment["body"] = "not approved"
    with pytest.raises(ValueError, match="invalid pre-release GO"):
        helper.verify(
            repository=repo,
            token="token",
            source=source,
            tag=tag,
            tag_body=tag_body,
            output=tmp_path,
        )
    comment["body"] = original_go
    comment["user"]["login"] = "other"
    with pytest.raises(ValueError, match="author"):
        helper.verify(
            repository=repo,
            token="token",
            source=source,
            tag=tag,
            tag_body=tag_body,
            output=tmp_path,
        )
    comment["user"]["login"] = "tatsuki-washimi"
    payload[wheel] = b"tampered"
    with pytest.raises(ValueError, match="artifact changed"):
        helper.verify(
            repository=repo,
            token="token",
            source=source,
            tag=tag,
            tag_body=tag_body,
            output=tmp_path,
        )
