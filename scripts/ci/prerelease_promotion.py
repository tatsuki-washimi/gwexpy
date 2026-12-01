"""Bind a pre-release candidate's immutable artifacts to a release-owner GO."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

import prerelease_contract
import release_promotion as promotion
import verify_release_go


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise promotion.PromotionManifestError(message)


def _artifact(
    repository: str, token: str, run_id: int, name: str
) -> tuple[dict[str, Any], dict[str, bytes]]:
    records = promotion._api_pages(
        repository, token, f"actions/runs/{run_id}/artifacts", "artifacts"
    )
    matches = [record for record in records if record.get("name") == name]
    _require(len(matches) == 1, f"missing or ambiguous candidate artifact: {name}")
    record = matches[0]
    observed = promotion._artifact_observation(record)
    archive = promotion._download_artifact_archive(
        repository, token, observed["artifact_id"]
    )
    members = promotion.observe_archive(observed, archive, run_id)
    return {**observed, "created_at": record.get("created_at")}, members


def _names(source: str, channel: str) -> dict[str, str]:
    names = {
        "payload": f"prerelease-payload-{source}",
        "sidecars": f"prerelease-sidecars-{source}",
    }
    if channel == "release-candidate":
        names.update(
            {
                "qualification": f"gwexpy-prerelease-qualification-evidence-v1-{source}",
                "diaggui": f"prerelease-diaggui-qualification-evidence-{source}",
                "cross_format": f"prerelease-cross-format-io-evidence-{source}",
            }
        )
    return names


def _entry(api: dict[str, Any], members: dict[str, bytes]) -> dict[str, Any]:
    return {
        "artifact_id": api["artifact_id"],
        "name": api["name"],
        "digest": api["digest"],
        "files": {name: promotion.sha256(raw) for name, raw in sorted(members.items())},
    }


def _payload(
    sidecars: dict[str, bytes], payload: dict[str, bytes], version: str, source: str
) -> dict[str, Any]:
    _require(
        set(sidecars) == {"distribution-sha256.json", "LICENSE.sha256"},
        "invalid candidate sidecars",
    )
    data = json.loads(
        sidecars["distribution-sha256.json"], object_pairs_hook=promotion._pairs
    )
    _require(
        set(data) == {"schema", "version", "source_sha", "files"},
        "invalid payload manifest",
    )
    _require(
        data["schema"] == "gwexpy-prerelease-payload-v1"
        and data["version"] == version
        and data["source_sha"] == source,
        "candidate payload identity mismatch",
    )
    files = data["files"]
    _require(
        isinstance(files, dict) and set(files) == {"wheel", "sdist"},
        "invalid distribution set",
    )
    expected = {}
    for kind in ("wheel", "sdist"):
        item = files[kind]
        _require(
            isinstance(item, dict) and set(item) == {"name", "sha256"},
            "invalid distribution entry",
        )
        name, digest = item["name"], item["sha256"]
        _require(
            isinstance(name, str)
            and Path(name).name == name
            and isinstance(digest, str)
            and promotion.SHA256.fullmatch(digest) is not None,
            "invalid distribution identity",
        )
        _require(
            name.endswith(".whl" if kind == "wheel" else ".tar.gz"),
            "invalid distribution kind",
        )
        _require(
            name == f"gwexpy-{version}.tar.gz"
            if kind == "sdist"
            else re.fullmatch(
                rf"gwexpy-{re.escape(version)}-[^-]+-[^-]+-[^-]+\.whl", name
            )
            is not None,
            "distribution filename does not match candidate version",
        )
        expected[name] = digest
    _require(
        len(expected) == 2
        and {name: promotion.sha256(raw) for name, raw in payload.items()} == expected,
        "candidate payload hash mismatch",
    )
    return data


def finalize(
    *, repository: str, token: str, run_id: int, source: str, tag: str, output: Path
) -> None:
    version, channel = prerelease_contract.validate_tag(tag)
    prerelease_contract.validate_registered_tag(
        tag, prerelease_contract.load_contract()
    )
    _require(promotion.SHA40.fullmatch(source) is not None, "invalid source SHA")
    _require(
        os.environ.get("GITHUB_RUN_ATTEMPT") == "1", "candidate must use attempt 1"
    )
    needs = json.loads(os.environ["GATE_RESULTS"])
    required = ["prerelease_verify", "prerelease_build", "prerelease_smoke"]
    if channel == "release-candidate":
        required += [
            "prerelease_formal_qualification",
            "prerelease_qualification_evidence",
            "prerelease_diaggui_qualification",
            "prerelease_diaggui_qualification_evidence",
            "prerelease_cross_format_io",
            "prerelease_cross_format_io_evidence",
        ]
    _require(
        all(needs.get(job, {}).get("result") == "success" for job in required),
        "candidate gates incomplete",
    )
    entries, contents = {}, {}
    for role, name in _names(source, channel).items():
        api, members = _artifact(repository, token, run_id, name)
        entries[role] = _entry(api, members)
        contents[role] = members
    payload = _payload(contents["sidecars"], contents["payload"], version, source)
    for role in ("qualification", "diaggui", "cross_format"):
        if role not in contents:
            continue
        members = contents[role]
        _require(len(members) == 1, f"invalid {role} aggregate artifact")
        aggregate = json.loads(
            next(iter(members.values())), object_pairs_hook=promotion._pairs
        )
        _require(
            aggregate.get("version") == version
            and aggregate.get("source_sha") == source
            and aggregate.get("files") == payload["files"],
            f"{role} aggregate does not match candidate",
        )
    manifest = {
        "schema": "gwexpy-prerelease-promotion-v1",
        "repository": repository,
        "run_id": run_id,
        "source_sha": source,
        "tag": tag,
        "channel": channel,
        "workflow_sha": os.environ["GITHUB_WORKFLOW_SHA"],
        "artifacts": entries,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(promotion.serialize_manifest(manifest))


def verify(
    *, repository: str, token: str, source: str, tag: str, tag_body: bytes, output: Path
) -> None:
    """Verify a completed candidate and GO before releasing its exact bytes."""
    version, channel = prerelease_contract.validate_tag(tag)
    contract = prerelease_contract.load_contract()
    prerelease_contract.validate_registered_tag(tag, contract)
    tag_record = promotion.parse_promotion_tag(tag_body, prerelease=True)
    run_id = int(tag_record["candidate_run_id"])
    promotion.validate_promotion_tag(
        tag_record,
        annotated=True,
        tag_name=tag,
        target_sha=source,
        repository=repository,
        candidate_run_id=run_id,
        manifest_sha256=tag_record["promotion_manifest_sha256"],
        release_go_comment_id=int(tag_record["release_go_comment_id"]),
    )
    run = promotion._api_json(repository, token, f"actions/runs/{run_id}")
    _require(
        run.get("id") == run_id
        and run.get("path") == ".github/workflows/publish-release.yml"
        and run.get("repository", {}).get("full_name") == repository
        and run.get("head_repository", {}).get("full_name") == repository
        and run.get("event") == "workflow_dispatch"
        and run.get("head_branch") == "main"
        and run.get("status") == "completed"
        and run.get("conclusion") == "success"
        and type(run.get("run_attempt")) is int
        and run.get("run_attempt") == 1,
        "candidate run identity or conclusion is invalid",
    )
    jobs = promotion._api_pages(
        repository, token, f"actions/runs/{run_id}/attempts/1/jobs", "jobs"
    )
    required_jobs = {
        "Verify Beta/RC source tag": 1,
        "Build and hash Beta/RC distributions": 1,
        "Smoke-test ": 4,
        "Finalize immutable Beta/RC candidate manifest": 1,
    }
    if channel == "release-candidate":
        required_jobs.update(
            {
                "Qualify ": 19,
                "Qualify installed DiagGUI routes": 4,
                "Qualify installed cross-format I/O": 8,
                "Aggregate nineteen RC qualification cells": 1,
                "Aggregate four DiagGUI qualification cells": 1,
                "Aggregate eight cross-format I/O cells": 1,
            }
        )
    for prefix, count in required_jobs.items():
        matches = [
            job
            for job in jobs
            if job.get("name", "").startswith(prefix)
            and (
                prefix != "Qualify "
                or not job.get("name", "").startswith("Qualify installed ")
            )
            and job.get("conclusion") == "success"
        ]
        _require(
            len(matches) == count
            and all(job.get("status") == "completed" for job in matches),
            f"candidate gate {prefix} incomplete",
        )
    manifest_api, members = _artifact(
        repository, token, run_id, f"prerelease-promotion-manifest-{source}"
    )
    _require(
        set(members) == {"promotion-manifest.json"},
        "invalid candidate promotion manifest artifact",
    )
    raw = members["promotion-manifest.json"]
    _require(
        promotion.sha256(raw) == tag_record["promotion_manifest_sha256"],
        "promotion manifest hash mismatch",
    )
    manifest = promotion.load_manifest(raw)
    _require(
        set(manifest)
        == {
            "schema",
            "repository",
            "run_id",
            "source_sha",
            "tag",
            "channel",
            "workflow_sha",
            "artifacts",
        },
        "invalid promotion manifest fields",
    )
    _require(
        manifest["schema"] == "gwexpy-prerelease-promotion-v1"
        and manifest["repository"] == repository
        and manifest["run_id"] == run_id
        and manifest["source_sha"] == source
        and manifest["tag"] == tag
        and manifest["channel"] == channel
        and manifest["workflow_sha"] == run.get("head_sha"),
        "candidate manifest identity mismatch",
    )
    contents = {}
    _require(
        set(manifest["artifacts"]) == set(_names(source, channel)),
        "candidate artifact roles mismatch",
    )
    for role, name in _names(source, channel).items():
        api, artifact_members = _artifact(repository, token, run_id, name)
        _require(
            _entry(api, artifact_members) == manifest["artifacts"][role],
            f"{role} artifact changed",
        )
        contents[role] = artifact_members
    payload = _payload(contents["sidecars"], contents["payload"], version, source)
    expected = {
        "version": tag,
        "source_sha": source,
        "candidate_run_id": str(run_id),
        "promotion_manifest_sha256": promotion.sha256(raw),
        "sdist_sha256": payload["files"]["sdist"]["sha256"],
        "wheel_sha256": payload["files"]["wheel"]["sha256"],
    }
    authority = contract["versions"][version]
    comment_id = int(tag_record["release_go_comment_id"])
    comment = verify_release_go.fetch_comment(
        repository, comment_id, token=token, api_url="https://api.github.com"
    )
    verify_release_go.verify_prerelease_go(
        comment=comment,
        comment_id=comment_id,
        owner=authority["owner_login"],
        issue_number=authority["issue_number"],
        repository=repository,
        candidate_run=run,
        manifest_created_at=manifest_api["created_at"],
        expected=expected,
    )
    for role in ("payload", "sidecars"):
        directory = output / role
        directory.mkdir(parents=True, exist_ok=True)
        for name, data in contents[role].items():
            (directory / name).write_bytes(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--tag-body", type=Path)
    parser.add_argument("--source", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    common = {
        "repository": os.environ["GITHUB_REPOSITORY"],
        "token": os.environ["GITHUB_TOKEN"],
        "source": args.source,
        "tag": args.tag,
        "output": args.output,
    }
    if args.verify:
        if args.tag_body is None:
            parser.error("--tag-body is required with --verify")
        verify(**common, tag_body=args.tag_body.read_bytes())
    else:
        finalize(**common, run_id=int(os.environ["GITHUB_RUN_ID"]))


if __name__ == "__main__":
    main()
