"""Strict validation for candidate release promotion manifests."""

from __future__ import annotations

import copy
import http.server
import importlib.util
import json
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "ci" / "release_promotion.py"
FIXTURE = ROOT / "tests" / "fixtures" / "release" / "promotion-manifest-v1.json"
CONTRACTS = ROOT / "scripts" / "ci" / "release_contract.py"
PROMOTION_CONTRACT = (
    ROOT / "tests" / "fixtures" / "release" / "promotion-contract-v2.json"
)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def promotion():
    module = load_module(SCRIPT, "release_promotion_test")
    manifest = json.loads(FIXTURE.read_text(encoding="utf-8"))
    contract_module = load_module(CONTRACTS, "release_contract_for_promotion_test")
    contract = copy.deepcopy(contract_module.release_contract("v0.2.5"))
    contract["promotion"] = json.loads(PROMOTION_CONTRACT.read_text(encoding="utf-8"))[
        "promotion"
    ]
    return module, manifest, contract


def expected() -> dict[str, object]:
    sha = "3439fba41dcc644af12870d91bee794524098fb4"
    return {
        "repository": "example/gwexpy",
        "version": "0.2.5",
        "tag": "v0.2.5",
        "workflow_id": 123456,
        "workflow_path": ".github/workflows/publish-release.yml",
        "event": "workflow_dispatch",
        "dispatch_ref": sha,
        "workflow_ref": "example/gwexpy/.github/workflows/publish-release.yml@refs/heads/main",
        "workflow_sha": sha,
        "source_sha": sha,
        "release_sha": sha,
        "run_id": 987654,
        "review_evidence_sha256": "b" * 64,
        "release_notes_sha256": "c" * 64,
    }


def declared_package_hashes() -> dict[str, str]:
    return {
        "gwexpy-0.2.5-py3-none-any.whl": "d" * 64,
        "gwexpy-0.2.5.tar.gz": "e" * 64,
    }


def observed_inputs(manifest: dict[str, object]) -> dict[str, object]:
    artifacts = manifest["artifacts"]
    return {
        "run_attempt": 1,
        "jobs": [
            {"name": gate["job"], "status": "completed", "conclusion": "success"}
            for gate in manifest["gates"]
        ],
        "artifact_api": [
            {
                key: artifact[key]
                for key in (
                    "artifact_id",
                    "name",
                    "digest",
                    "size_in_bytes",
                    "run_id",
                    "expired",
                )
            }
            for artifact in artifacts
        ],
        "observed_files": {
            artifact["artifact_id"]: artifact["files"] for artifact in artifacts
        },
        "declared_package_hashes": declared_package_hashes(),
    }


def test_canonical_json_is_sorted_utf8_and_has_one_final_newline(promotion) -> None:
    module, manifest, _ = promotion
    raw = module.serialize_manifest({"z": "é", "a": 1})
    assert raw == '{\n  "a": 1,\n  "z": "é"\n}\n'.encode()
    assert raw.endswith(b"\n") and not raw.endswith(b"\n\n")
    assert module.load_manifest(raw) == {"a": 1, "z": "é"}


def test_prerelease_rc_contract_requires_registered_rc(
    promotion, tmp_path, monkeypatch
):
    import shutil

    module, _, _ = promotion
    source = Path(module.__file__).parent
    shutil.copy(source / "prerelease_contract.py", tmp_path / "prerelease_contract.py")
    contract = json.loads((source / "prerelease_contract.json").read_text())
    contract["versions"] = {
        "0.3.0rc1": {
            "channel": "release-candidate",
            "issue_number": 42,
            "owner_login": "tatsuki-washimi",
        },
        "0.3.0b1": {
            "channel": "beta",
            "issue_number": 42,
            "owner_login": "tatsuki-washimi",
        },
    }
    (tmp_path / "prerelease_contract.json").write_text(json.dumps(contract))
    monkeypatch.setattr(module, "__file__", str(tmp_path / "release_promotion.py"))
    assert (
        module.prerelease_rc_contract("0.3.0rc1")["payload_schema"]
        == "gwexpy-prerelease-payload-v1"
    )
    with pytest.raises(module.PromotionManifestError):
        module.prerelease_rc_contract("0.3.0rc2")
    with pytest.raises(module.PromotionManifestError):
        module.prerelease_rc_contract("0.3.0b1")


def test_release_go_and_tag_records_are_canonical(promotion) -> None:
    module, _, _ = promotion
    go = "\n".join(
        [
            "GWEXPY-RELEASE-GO-v1",
            "version=v0.2.6",
            f"source_sha={'a' * 40}",
            "candidate_run_id=987654",
            f"promotion_manifest_sha256={'b' * 64}",
            f"sdist_sha256={'c' * 64}",
            f"wheel_sha256={'d' * 64}",
            "decision=GO",
        ]
    )
    tag = "\n".join(
        [
            "GWEXPY-PROMOTION-v1",
            "repository=tatsuki-washimi/gwexpy",
            "tag=v0.2.6",
            f"source_sha={'a' * 40}",
            "candidate_run_id=987654",
            f"promotion_manifest_sha256={'b' * 64}",
            "release_go_comment_id=12345",
        ]
    )
    assert module.parse_release_go(go)["source_sha"] == "a" * 40
    pre_go = go.replace("v0.2.6", "v0.3.0b1")
    assert module.parse_release_go(pre_go, prerelease=True)["version"] == "v0.3.0b1"
    with pytest.raises(module.PromotionManifestError):
        module.parse_release_go(pre_go)
    pre_tag = tag.replace("v0.2.6", "v0.3.0rc1")
    assert module.parse_promotion_tag(pre_tag, prerelease=True)["tag"] == "v0.3.0rc1"
    with pytest.raises(module.PromotionManifestError):
        module.parse_promotion_tag(pre_tag)
    parsed = module.parse_promotion_tag(tag)
    module.validate_promotion_tag(
        parsed,
        annotated=True,
        tag_name="v0.2.6",
        target_sha="a" * 40,
        repository="tatsuki-washimi/gwexpy",
        candidate_run_id=987654,
        manifest_sha256="b" * 64,
        release_go_comment_id=12345,
    )


@pytest.mark.parametrize(
    "suffix", ["\nextra=x", "\nversion=v0.2.6", "\nunknown=x", "\r\nlast"]
)
def test_release_go_rejects_noncanonical_bodies(promotion, suffix: str) -> None:
    module, _, _ = promotion
    body = "\n".join(
        [
            "GWEXPY-RELEASE-GO-v1",
            "version=v0.2.6",
            f"source_sha={'a' * 40}",
            "candidate_run_id=987654",
            f"promotion_manifest_sha256={'b' * 64}",
            f"sdist_sha256={'c' * 64}",
            f"wheel_sha256={'d' * 64}",
            "decision=GO",
        ]
    )
    with pytest.raises(module.PromotionManifestError):
        module.parse_release_go(body + suffix)


def synthetic_aggregate(
    schema, actual, contract, version, source, files, license_digest
):
    evidence = {
        "schema": actual,
        "source_sha": source,
        "version": version,
        "files": files,
    }
    if schema == "gwexpy-qualification-evidence-v1":
        qualification = load_module(
            SCRIPT.parent / "qualification_evidence.py", "future_qualification_fixture"
        )
        evidence["baseline_sha256"] = qualification._no_skips_baseline(version).sha256
        evidence["cells"] = [
            {
                "cell": cell,
                "observed_optional_skips": [],
                "observed_required_skips": [],
                "observed_skips": [],
                "testcase_count": 1,
            }
            for cell in qualification.QUALIFICATION_CELLS
        ]
    elif schema == "gwexpy-diaggui-qualification-evidence-v1":
        evidence["cells"] = []
        for cell in ("base-wheel", "base-sdist", "dttxml-wheel", "dttxml-sdist"):
            kind = cell.rsplit("-", 1)[1]
            present = cell.startswith("dttxml-")
            evidence["cells"].append(
                {
                    "cell": cell,
                    "artifact": {
                        "filename": files[kind]["name"],
                        "kind": kind,
                        "sha256": files[kind]["sha256"],
                    },
                    "environment": {
                        "candidate_installed_from_payload": True,
                        "dttxml_present": present,
                        "dttxml_version": "1.1.8" if present else None,
                        "gwexpy_module_in_site_packages": True,
                        "gwexpy_version": version,
                    },
                    "observed_skips": [],
                    "test_status": "passed",
                    "testcase_count": 1,
                }
            )
    elif schema == "gwexpy-cross-format-io-evidence-v1":
        evidence["cells"] = []
        for mode in ("base", "optional"):
            for python in ("3.11", "3.12"):
                for kind in ("wheel", "sdist"):
                    evidence["cells"].append(
                        {
                            "schema": "gwexpy-cross-format-io-cell-v1",
                            "source_sha": source,
                            "version": version,
                            "cell": f"{mode}-{python}-{kind}",
                            "artifact": {
                                "filename": files[kind]["name"],
                                "kind": kind,
                                "sha256": files[kind]["sha256"],
                            },
                            "backend_presence": dict.fromkeys(
                                ("zarr", "xarray", "netCDF4"), mode == "optional"
                            ),
                            "candidate_installed_from_payload": True,
                            "test_status": "passed",
                            "testcase_count": 1,
                            "observed_skips": [],
                        }
                    )
    else:
        evidence.pop("files")
        evidence.update(
            artifact_name=contract["artifact_prefix"] + "-" + source,
            repository="example/gwexpy",
            run_id="987",
            workflow_sha=source,
            workflow_ref="example/gwexpy/.github/workflows/publish-release.yml@refs/heads/main",
            expected_tag="v" + version,
            payload=files,
            license_sha256=license_digest,
            smoke={},
        )
        for python in ("3.11", "3.12"):
            for kind in ("wheel", "sdist"):
                evidence["smoke"][f"python-{python}-{kind}"] = {
                    "source_sha": source,
                    "python": python,
                    "distribution": {
                        "kind": kind,
                        "file": files[kind]["name"],
                        "sha256": files[kind]["sha256"],
                    },
                    "repository_license_sha256": license_digest,
                    "embedded_license_sha256": license_digest,
                    "installed_version": version,
                    "import_ok": True,
                    "register_all_ok": True,
                    "smoke_ok": True,
                }
    if "cells" in evidence:
        evidence["cells"].sort(key=lambda cell: cell["cell"])
    return evidence


@pytest.mark.parametrize(
    "schema",
    [
        "gwexpy-qualification-evidence-v1",
        "gwexpy-diaggui-qualification-evidence-v1",
        "gwexpy-cross-format-io-evidence-v1",
    ],
)
@pytest.mark.parametrize("mutation", ["missing", "extra", "failed", "skip"])
def test_each_aggregate_reuses_cell_contracts(promotion, schema, mutation):
    module, _, contract = promotion
    version, source = "99.88.77", "a" * 40
    files = {
        "wheel": {"name": f"gwexpy-{version}-py3-none-any.whl", "sha256": "b" * 64},
        "sdist": {"name": f"gwexpy-{version}.tar.gz", "sha256": "c" * 64},
    }
    payload = {
        "schema": contract["payload_schema"],
        "version": version,
        "source_sha": source,
        "files": files,
    }
    evidence = synthetic_aggregate(
        schema,
        contract["promotion"]["evidence_schemas"][schema],
        contract,
        version,
        source,
        files,
        "d" * 64,
    )
    if mutation == "missing":
        evidence["cells"].pop()
    elif mutation == "extra":
        evidence["cells"].append(dict(evidence["cells"][0]))
    elif mutation == "failed":
        evidence["cells"][0]["testcase_count"] = 0
    else:
        evidence["cells"][0]["observed_skips"] = [["test", "case", "reason"]]
    with pytest.raises(module.PromotionManifestError):
        module.validate_candidate_aggregate(
            evidence,
            schema,
            contract,
            {"version": version, "source_sha": source},
            payload,
            "d" * 64,
        )


@pytest.mark.parametrize("mutation", ["missing", "extra", "failed", "identity"])
def test_integration_aggregate_reuses_smoke_contract(promotion, mutation):
    module, _, contract = promotion
    version, source = "99.88.77", "a" * 40
    schema = "gwexpy-integration-evidence-v1"
    files = {
        "wheel": {"name": f"gwexpy-{version}-py3-none-any.whl", "sha256": "b" * 64},
        "sdist": {"name": f"gwexpy-{version}.tar.gz", "sha256": "c" * 64},
    }
    payload = {
        "schema": contract["payload_schema"],
        "version": version,
        "source_sha": source,
        "files": files,
    }
    evidence = synthetic_aggregate(
        schema, schema, contract, version, source, files, "d" * 64
    )
    evidence["review_evidence"] = {"path": "synthetic.json"}
    metadata = {
        "version": version,
        "source_sha": source,
        "repository": "example/gwexpy",
        "run_id": 987,
        "workflow_sha": source,
        "workflow_ref": evidence["workflow_ref"],
        "tag": "v" + version,
    }
    if mutation == "missing":
        evidence["smoke"].pop("python-3.11-wheel")
    elif mutation == "extra":
        evidence["smoke"]["extra"] = dict(evidence["smoke"]["python-3.11-wheel"])
    elif mutation == "failed":
        evidence["smoke"]["python-3.11-wheel"]["smoke_ok"] = False
    else:
        evidence["workflow_sha"] = "f" * 40
    with pytest.raises(module.PromotionManifestError):
        module.validate_candidate_aggregate(
            evidence, schema, contract, metadata, payload, "d" * 64
        )


@pytest.mark.parametrize(
    "mutation",
    ["missing", "extra", "duplicate", "unknown", "wrong_sha", "bad_id"],
)
def test_promotion_tag_parser_rejects_malformed_records(
    promotion, mutation: str
) -> None:
    module, _, _ = promotion
    lines = [
        "GWEXPY-PROMOTION-v1",
        "repository=tatsuki-washimi/gwexpy",
        "tag=v0.2.6",
        f"source_sha={'a' * 40}",
        "candidate_run_id=987654",
        f"promotion_manifest_sha256={'b' * 64}",
        "release_go_comment_id=12345",
    ]
    if mutation == "missing":
        lines.pop()
    elif mutation == "extra":
        lines.append("unexpected=x")
    elif mutation == "duplicate":
        lines.append("tag=v0.2.6")
    elif mutation == "unknown":
        lines[1] = "repo=tatsuki-washimi/gwexpy"
    elif mutation == "wrong_sha":
        lines[3] = f"source_sha={'A' * 40}"
    else:
        lines[4] = "candidate_run_id=01"
    with pytest.raises(module.PromotionManifestError):
        module.parse_promotion_tag("\n".join(lines))


@pytest.mark.parametrize("separator", [b"\r\n", b"\r"])
def test_verify_tag_cli_rejects_non_lf_tag_body_before_api_calls(
    promotion, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, separator: bytes
) -> None:
    module, _, _ = promotion
    tag_body = tmp_path / "tag-body.txt"
    tag_body.write_bytes(
        separator.join(
            [
                b"GWEXPY-PROMOTION-v1",
                b"repository=tatsuki-washimi/gwexpy",
                b"tag=v0.2.6",
                b"source_sha=" + b"a" * 40,
                b"candidate_run_id=987654",
                b"promotion_manifest_sha256=" + b"b" * 64,
                b"release_go_comment_id=12345",
            ]
        )
    )
    monkeypatch.setenv("GITHUB_TOKEN", "synthetic-token")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "verify-tag",
            "--repo-root",
            str(ROOT),
            "--tag",
            "v0.2.6",
            "--source-sha",
            "a" * 40,
            "--tag-body",
            str(tag_body),
            "--repository",
            "tatsuki-washimi/gwexpy",
            "--output",
            str(tmp_path / "output"),
        ],
    )
    api_calls = []

    def unexpected_api_call(*args, **kwargs):
        api_calls.append((args, kwargs))
        raise AssertionError("API call occurred before canonical tag parsing")

    monkeypatch.setattr(module, "_api_json", unexpected_api_call)
    monkeypatch.setattr(module, "_api_pages", unexpected_api_call)
    monkeypatch.setattr(module, "_download_artifact_archive", unexpected_api_call)
    monkeypatch.setattr(module, "configured_contract", lambda version: {})
    monkeypatch.setattr(module, "candidate_profile", lambda contract: {})

    with pytest.raises(SystemExit, match="record body is not canonical"):
        module.main()
    assert not api_calls


@pytest.mark.parametrize(
    "observation",
    [
        {
            "annotated": False,
            "tag_name": "v0.2.6",
            "target_sha": "a" * 40,
            "repository": "tatsuki-washimi/gwexpy",
            "candidate_run_id": 987654,
            "manifest_sha256": "b" * 64,
            "release_go_comment_id": 12345,
        },
        {
            "annotated": True,
            "tag_name": "v0.2.7",
            "target_sha": "a" * 40,
            "repository": "tatsuki-washimi/gwexpy",
            "candidate_run_id": 987654,
            "manifest_sha256": "b" * 64,
            "release_go_comment_id": 12345,
        },
        {
            "annotated": True,
            "tag_name": "v0.2.6",
            "target_sha": "b" * 40,
            "repository": "tatsuki-washimi/gwexpy",
            "candidate_run_id": 987654,
            "manifest_sha256": "b" * 64,
            "release_go_comment_id": 12345,
        },
        {
            "annotated": True,
            "tag_name": "v0.2.6",
            "target_sha": "a" * 40,
            "repository": "example/gwexpy",
            "candidate_run_id": 987654,
            "manifest_sha256": "b" * 64,
            "release_go_comment_id": 12345,
        },
        {
            "annotated": True,
            "tag_name": "v0.2.6",
            "target_sha": "a" * 40,
            "repository": "tatsuki-washimi/gwexpy",
            "candidate_run_id": 1,
            "manifest_sha256": "b" * 64,
            "release_go_comment_id": 12345,
        },
        {
            "annotated": True,
            "tag_name": "v0.2.6",
            "target_sha": "a" * 40,
            "repository": "tatsuki-washimi/gwexpy",
            "candidate_run_id": 987654,
            "manifest_sha256": "e" * 64,
            "release_go_comment_id": 12345,
        },
        {
            "annotated": True,
            "tag_name": "v0.2.6",
            "target_sha": "a" * 40,
            "repository": "tatsuki-washimi/gwexpy",
            "candidate_run_id": 987654,
            "manifest_sha256": "b" * 64,
            "release_go_comment_id": 1,
        },
    ],
)
def test_promotion_tag_requires_annotated_correct_identity_and_release_sha(
    promotion, observation: dict[str, object]
) -> None:
    module, _, _ = promotion
    body = "\n".join(
        [
            "GWEXPY-PROMOTION-v1",
            "repository=tatsuki-washimi/gwexpy",
            "tag=v0.2.6",
            f"source_sha={'a' * 40}",
            "candidate_run_id=987654",
            f"promotion_manifest_sha256={'b' * 64}",
            "release_go_comment_id=12345",
        ]
    )
    record = module.parse_promotion_tag(body)
    with pytest.raises(module.PromotionManifestError):
        module.validate_promotion_tag(record, **observation)


def test_load_manifest_enforces_canonicality_for_string_input(promotion) -> None:
    module, _, _ = promotion
    with pytest.raises(module.PromotionManifestError, match="canonical"):
        module.load_manifest('{"z": 1, "a": 2}\n')
    with pytest.raises(module.PromotionManifestError, match="canonical"):
        module.load_manifest('{\n  "a": 1\n}')


def test_manifest_fixture_validates_against_contract_and_expected_context(
    promotion,
) -> None:
    module, manifest, contract = promotion
    module.validate_manifest(
        manifest,
        contract,
        expected(),
        **observed_inputs(manifest),
    )


def test_manifest_fixture_uses_workflow_artifact_and_archive_member_names(
    promotion,
) -> None:
    _, manifest, contract = promotion
    source = expected()["source_sha"]
    artifacts = {artifact["role"]: artifact for artifact in manifest["artifacts"]}

    assert artifacts["payload"]["name"] == (
        contract["promotion"]["artifact_naming"]["payload_prefix"] + source
    )
    for name in contract["promotion"]["artifact_naming"]["sidecar_names"]:
        artifact = artifacts[f"sidecar:{name}"]
        assert artifact["name"] == f"release-sidecar-{name}-{source}"
        assert [item["name"] for item in artifact["files"]] == [name]

    evidence_members = {
        "gwexpy-cross-format-io-evidence-v1": "cross-format-io-manifest.json",
        "gwexpy-diaggui-qualification-evidence-v1": (
            "diaggui-qualification-manifest.json"
        ),
        "gwexpy-integration-evidence-v1": "aggregate.json",
        "gwexpy-qualification-evidence-v1": "qualification-manifest.json",
    }
    for schema in contract["promotion"]["evidence_schema_ids"]:
        artifact = artifacts[f"evidence:{schema}"]
        assert artifact["name"] == f"{schema}-{source}"
        assert [item["name"] for item in artifact["files"]] == [
            evidence_members[schema]
        ]


@pytest.mark.parametrize(
    "missing", ["run_attempt", "jobs", "artifact_api", "observed_files"]
)
def test_manifest_rejects_missing_trusted_observations(promotion, missing: str) -> None:
    module, manifest, contract = promotion
    observations = observed_inputs(manifest)
    observations.pop(missing)
    with pytest.raises(module.PromotionManifestError):
        module.validate_manifest(manifest, contract, expected(), **observations)


@pytest.mark.parametrize("attempt", [True, 1.0])
def test_manifest_rejects_non_integer_actual_run_attempt(promotion, attempt) -> None:
    module, manifest, contract = promotion
    observations = observed_inputs(manifest)
    observations["run_attempt"] = attempt
    with pytest.raises(module.PromotionManifestError, match="run attempt"):
        module.validate_manifest(manifest, contract, expected(), **observations)


@pytest.mark.parametrize(
    "missing",
    [
        "repository",
        "version",
        "tag",
        "workflow_id",
        "workflow_path",
        "event",
        "dispatch_ref",
        "workflow_ref",
        "workflow_sha",
        "source_sha",
        "release_sha",
        "run_id",
    ],
)
def test_manifest_rejects_incomplete_expected_context(promotion, missing: str) -> None:
    module, manifest, contract = promotion
    context = expected()
    context.pop(missing)
    with pytest.raises(module.PromotionManifestError, match="expected context"):
        module.validate_manifest(
            manifest, contract, context, **observed_inputs(manifest)
        )


@pytest.mark.parametrize("missing", ["review_evidence_sha256", "release_notes_sha256"])
def test_manifest_rejects_missing_expected_descriptor_hash(
    promotion, missing: str
) -> None:
    module, manifest, contract = promotion
    context = {
        **expected(),
        "review_evidence_sha256": manifest["review_evidence"]["sha256"],
        "release_notes_sha256": manifest["release_notes"]["sha256"],
    }
    context.pop(missing)
    with pytest.raises(module.PromotionManifestError, match="expected context"):
        module.validate_manifest(
            manifest, contract, context, **observed_inputs(manifest)
        )


@pytest.mark.parametrize("mutation", ["missing", "extra", "hash", "size"])
def test_manifest_rejects_artifact_file_observation_mismatch(
    promotion, mutation: str
) -> None:
    module, manifest, contract = promotion
    observations = observed_inputs(manifest)
    files = observations["observed_files"]
    artifact_id = manifest["artifacts"][0]["artifact_id"]
    changed = [dict(row) for row in files[artifact_id]]
    if mutation == "missing":
        changed.pop()
    elif mutation == "extra":
        changed.append({"name": "extra.txt", "size_in_bytes": 1, "sha256": "f" * 64})
    elif mutation == "hash":
        changed[0]["sha256"] = "f" * 64
    else:
        changed[0]["size_in_bytes"] += 1
    files[artifact_id] = changed
    with pytest.raises(module.PromotionManifestError, match="file observation"):
        module.validate_manifest(manifest, contract, expected(), **observations)


def test_expected_descriptor_hashes_bind_nested_evidence_and_notes(promotion) -> None:
    module, manifest, contract = promotion
    inputs = observed_inputs(manifest)
    supplied = {
        **expected(),
        "review_evidence_sha256": manifest["review_evidence"]["sha256"],
        "release_notes_sha256": manifest["release_notes"]["sha256"],
    }
    module.validate_manifest(manifest, contract, supplied, **inputs)
    supplied["review_evidence_sha256"] = "f" * 64
    with pytest.raises(module.PromotionManifestError, match="review_evidence_sha256"):
        module.validate_manifest(manifest, contract, supplied, **inputs)
    supplied["review_evidence_sha256"] = manifest["review_evidence"]["sha256"]
    supplied["release_notes_sha256"] = "f" * 64
    with pytest.raises(module.PromotionManifestError, match="release_notes_sha256"):
        module.validate_manifest(manifest, contract, supplied, **inputs)


def test_duplicate_artifact_roles_and_extra_or_duplicate_jobs_reject(promotion) -> None:
    module, manifest, contract = promotion
    observations = observed_inputs(manifest)
    manifest["artifacts"][-1] = {
        **manifest["artifacts"][-1],
        "role": manifest["artifacts"][0]["role"],
    }
    with pytest.raises(module.PromotionManifestError, match="roles"):
        module.validate_manifest(manifest, contract, expected(), **observations)
    manifest["artifacts"][-1]["role"] = "evidence:gwexpy-qualification-evidence-v1"
    for mutation in ("extra", "duplicate"):
        module, manifest, contract = promotion
        observations = observed_inputs(manifest)
        observations["jobs"].append(
            observations["jobs"][0]
            if mutation == "duplicate"
            else {
                "name": "unexpected_job",
                "status": "completed",
                "conclusion": "success",
            }
        )
        with pytest.raises(module.PromotionManifestError, match="job"):
            module.validate_manifest(manifest, contract, expected(), **observations)


def test_manifest_rejects_duplicate_json_keys(promotion) -> None:
    module, _, _ = promotion
    with pytest.raises(module.PromotionManifestError, match="duplicate"):
        module.load_manifest(b'{"schema":"one","schema":"two"}\n')


@pytest.mark.parametrize("field", ["workflow_sha", "source_sha", "release_sha"])
def test_manifest_rejects_non_full_commit_shas(promotion, field: str) -> None:
    module, manifest, contract = promotion
    manifest[field] = "a" * 39
    with pytest.raises(module.PromotionManifestError):
        module.validate_manifest(
            manifest, contract, expected(), **observed_inputs(manifest)
        )


def test_manifest_requires_exact_schema_and_contract_binding(promotion) -> None:
    module, manifest, contract = promotion
    manifest["unexpected"] = True
    with pytest.raises(module.PromotionManifestError, match="field"):
        module.validate_manifest(
            manifest, contract, expected(), **observed_inputs(manifest)
        )


def test_manifest_job_checks_attempt_and_gate_conclusions_not_run_conclusion(
    promotion,
) -> None:
    module, manifest, contract = promotion
    module.validate_manifest(
        manifest,
        contract,
        expected(),
        run_attempt=1,
        jobs=[
            {"name": gate["job"], "status": "completed", "conclusion": "success"}
            for gate in manifest["gates"]
        ],
        overall_run={"status": "in_progress", "conclusion": None},
        declared_package_hashes=declared_package_hashes(),
        artifact_api=observed_inputs(manifest)["artifact_api"],
        observed_files=observed_inputs(manifest)["observed_files"],
    )
    with pytest.raises(module.PromotionManifestError, match="attempt"):
        module.validate_manifest(
            manifest,
            contract,
            expected(),
            **{**observed_inputs(manifest), "run_attempt": 2},
        )


def test_artifact_api_metadata_mismatches_are_checked_independently(promotion) -> None:
    module, manifest, _ = promotion
    record = {
        "role": "payload",
        "artifact_id": 101,
        "name": "release-payload-" + manifest["release_sha"],
        "digest": "sha256:" + "d" * 64,
        "size_in_bytes": 12,
        "run_id": manifest["run_id"],
        "expired": False,
        "files": [{"name": "a.tar.gz", "size_in_bytes": 12, "sha256": "d" * 64}],
    }
    manifest["artifacts"] = [record]
    api_record = {
        key: record[key]
        for key in (
            "artifact_id",
            "name",
            "digest",
            "size_in_bytes",
            "run_id",
            "expired",
        )
    }
    module.validate_artifact_records(
        manifest["artifacts"], [api_record], {101: record["files"]}, manifest["run_id"]
    )
    module.validate_artifact_api_metadata(record, api_record, manifest["run_id"])
    for field, wrong in (
        ("artifact_id", 102),
        ("name", "wrong"),
        ("digest", "sha256:" + "e" * 64),
        ("size_in_bytes", 13),
        ("run_id", 987655),
        ("expired", True),
    ):
        changed = {**record, field: wrong}
        with pytest.raises(module.PromotionManifestError):
            changed_api = {key: changed[key] for key in api_record}
            module.validate_artifact_records(
                [record], [changed_api], {101: record["files"]}, manifest["run_id"]
            )


@pytest.mark.parametrize("filename", ["../evil", "/etc/passwd", "a\\b", ""])
def test_manifest_rejects_unsafe_artifact_filenames(promotion, filename: str) -> None:
    module, _, _ = promotion
    record = {
        "role": "payload",
        "artifact_id": 1,
        "name": "artifact",
        "digest": "sha256:" + "a" * 64,
        "size_in_bytes": 1,
        "run_id": 2,
        "expired": False,
        "files": [{"name": filename, "size_in_bytes": 1, "sha256": "a" * 64}],
    }
    with pytest.raises(module.PromotionManifestError, match="unsafe artifact filename"):
        module.validate_artifact_records(
            [record],
            [
                {
                    key: record[key]
                    for key in (
                        "artifact_id",
                        "name",
                        "digest",
                        "size_in_bytes",
                        "run_id",
                        "expired",
                    )
                }
            ],
            {1: record["files"]},
            2,
        )


def test_manifest_artifact_uses_archive_metadata_and_separate_manifest_hash(
    promotion,
) -> None:
    module, manifest, _ = promotion
    manifest_raw = module.serialize_manifest(manifest)
    archive_raw = manifest_archive({"promotion-manifest.json": manifest_raw})
    assert len(archive_raw) != len(manifest_raw)
    assert module.sha256(archive_raw) != module.sha256(manifest_raw)
    api = {
        "name": f"release-promotion-manifest-{manifest['release_sha']}",
        "artifact_id": 501,
        "digest": "sha256:" + module.sha256(archive_raw),
        "size_in_bytes": len(archive_raw),
        "run_id": manifest["run_id"],
        "expired": False,
    }
    module.validate_manifest_artifact_metadata(
        api, manifest["release_sha"], manifest["run_id"]
    )
    for field, value in (
        ("name", "unexpected-name"),
        ("run_id", manifest["run_id"] + 1),
        ("expired", True),
        ("artifact_id", 0),
        ("digest", "malformed"),
        ("size_in_bytes", 0),
    ):
        with pytest.raises(module.PromotionManifestError):
            module.validate_manifest_artifact_metadata(
                {**api, field: value}, manifest["release_sha"], manifest["run_id"]
            )
    module.validate_manifest_artifact(
        api,
        archive_raw,
        manifest_raw,
        manifest["release_sha"],
        manifest["run_id"],
        module.sha256(manifest_raw),
    )
    assert module.select_manifest_artifact(
        [{**api, "run_id": manifest["run_id"]}],
        manifest["release_sha"],
        manifest["run_id"],
    ) == {**api, "run_id": manifest["run_id"]}
    with pytest.raises(module.PromotionManifestError, match="ambiguous"):
        module.select_manifest_artifact(
            [{**api, "run_id": manifest["run_id"]}] * 2,
            manifest["release_sha"],
            manifest["run_id"],
        )
    with pytest.raises(module.PromotionManifestError):
        module.validate_manifest_artifact(
            {**api, "artifact_id": 0},
            archive_raw,
            manifest_raw,
            manifest["release_sha"],
            manifest["run_id"],
            module.sha256(manifest_raw),
        )
    for changed_api, changed_raw, expected_hash in (
        (
            {**api, "size_in_bytes": len(archive_raw) + 1},
            archive_raw,
            module.sha256(manifest_raw),
        ),
        (
            {**api, "digest": "sha256:" + "f" * 64},
            archive_raw,
            module.sha256(manifest_raw),
        ),
        (api, manifest_raw + b"x", module.sha256(manifest_raw)),
        (api, manifest_raw, "f" * 64),
    ):
        with pytest.raises(module.PromotionManifestError):
            module.validate_manifest_artifact(
                changed_api,
                archive_raw,
                changed_raw,
                manifest["release_sha"],
                manifest["run_id"],
                expected_hash,
            )


def manifest_archive(members):
    import io
    import zipfile

    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name, raw in members.items():
            archive.writestr(name, raw)
    return stream.getvalue()


@pytest.mark.parametrize("mutation", ["missing", "extra", "different"])
def test_manifest_artifact_rejects_unrelated_member_bytes(promotion, mutation):
    module, manifest, _ = promotion
    raw = module.serialize_manifest(manifest)
    members = {"promotion-manifest.json": raw}
    if mutation == "missing":
        members = {"unrelated.json": raw}
    elif mutation == "extra":
        members["extra.json"] = b"{}\n"
    else:
        members["promotion-manifest.json"] = raw + b"\n"
    archive = manifest_archive(members)
    api = {
        "artifact_id": 501,
        "name": f"release-promotion-manifest-{manifest['release_sha']}",
        "run_id": manifest["run_id"],
        "expired": False,
        "size_in_bytes": len(archive),
        "digest": "sha256:" + module.sha256(archive),
    }
    with pytest.raises(module.PromotionManifestError):
        module.validate_manifest_artifact(
            api,
            archive,
            raw,
            manifest["release_sha"],
            manifest["run_id"],
            module.sha256(raw),
        )


@pytest.mark.parametrize(("archive_bytes", "api_size"), [(b"", 0), (b"x", True)])
def test_manifest_artifact_rejects_nonpositive_or_boolean_api_size(
    promotion, archive_bytes: bytes, api_size: object
) -> None:
    module, manifest, _ = promotion
    manifest_bytes = module.serialize_manifest(manifest)
    api = {
        "name": f"release-promotion-manifest-{manifest['release_sha']}",
        "artifact_id": 502,
        "digest": "sha256:" + module.sha256(archive_bytes),
        "size_in_bytes": api_size,
        "run_id": manifest["run_id"],
        "expired": False,
    }
    with pytest.raises(module.PromotionManifestError, match="size"):
        module.validate_manifest_artifact(
            api,
            archive_bytes,
            manifest_bytes,
            manifest["release_sha"],
            manifest["run_id"],
            module.sha256(manifest_bytes),
        )


def test_package_hash_mismatch_is_rejected(promotion) -> None:
    module, _, _ = promotion
    files = [{"name": "gwexpy-0.2.5.tar.gz", "size_in_bytes": 3, "sha256": "a" * 64}]
    module.validate_package_hashes(files, {"gwexpy-0.2.5.tar.gz": "a" * 64})
    with pytest.raises(module.PromotionManifestError, match="package hashes"):
        module.validate_package_hashes(files, {"gwexpy-0.2.5.tar.gz": "b" * 64})


def test_missing_required_evidence_artifact_is_rejected(promotion) -> None:
    module, manifest, contract = promotion
    manifest["artifacts"].pop()
    with pytest.raises(module.PromotionManifestError, match="required artifacts"):
        module.validate_manifest(
            manifest, contract, expected(), **observed_inputs(manifest)
        )


def test_builder_rehashes_existing_files_without_mutating_them(
    promotion, tmp_path: Path
) -> None:
    module, _, _ = promotion
    source = tmp_path / "wheel.whl"
    source.write_bytes(b"existing artifact")
    record = module.describe_existing_artifact(
        {
            "artifact_id": 7,
            "name": "release-payload-x",
            "digest": "sha256:" + "a" * 64,
            "size_in_bytes": 17,
            "run_id": 9,
            "expired": False,
        },
        {"wheel.whl": source},
    )
    assert record["files"] == [
        {
            "name": "wheel.whl",
            "size_in_bytes": 17,
            "sha256": module.sha256(b"existing artifact"),
        }
    ]
    assert source.read_bytes() == b"existing artifact"


def test_manifest_builder_only_reads_existing_artifacts(
    promotion, tmp_path: Path
) -> None:
    module, _, contract = promotion
    payload = tmp_path / "gwexpy-0.2.5.tar.gz"
    evidence = tmp_path / "review.yaml"
    notes = tmp_path / "notes.md"
    payload.write_bytes(b"payload bytes")
    evidence.write_bytes(b"review evidence")
    notes.write_bytes(b"release notes")
    api = {
        "artifact_id": 41,
        "name": "release-payload-x",
        "digest": "sha256:" + "f" * 64,
        "size_in_bytes": 13,
        "run_id": 99,
        "expired": False,
    }
    result = module.build_manifest(
        expected(),
        contract,
        [("payload", api, {payload.name: payload})],
        evidence,
        notes,
    )
    assert result["review_evidence"]["sha256"] == module.sha256(b"review evidence")
    assert result["release_notes"]["sha256"] == module.sha256(b"release notes")
    assert result["artifacts"][0]["files"][0]["sha256"] == module.sha256(
        b"payload bytes"
    )
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "gwexpy-0.2.5.tar.gz",
        "notes.md",
        "review.yaml",
    ]


def test_candidate_validation_loads_v026_yaml_review_document(
    promotion, tmp_path: Path
) -> None:
    module, _, _ = promotion
    path = tmp_path / "audit-manifest-v0.2.6-release-readiness.yaml"
    review = {
        "schema": "gwexpy-v026-review-evidence-v2",
        "entries": [],
        "human_approval": {
            "approver_login": "tatsuki-washimi",
            "role": "release-owner",
            "comment_id": 6265784106,
        },
        "large_report_probe": "x" * (70 * 1024),
    }
    raw = b"review_evidence_json: |\n" + b"".join(
        b"  " + line + b"\n"
        for line in json.dumps(review, indent=2).encode("utf-8").splitlines()
    )
    path.write_bytes(raw)
    assert len(raw) > 64 * 1024

    document = module.load_candidate_review_document(path, version="0.2.6")

    assert document.raw_bytes == raw
    assert document.raw_sha256 == module.sha256(raw)
    assert document.data["human_approval"]["comment_id"] == 6265784106


def test_candidate_validation_uses_v027_v2_document_size_profile(
    promotion, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    module, _, _ = promotion
    registry = SimpleNamespace(
        release_contract=lambda _tag: {
            "review_evidence_schema": "gwexpy-v027-review-evidence-v2"
        },
        review_evidence_profile=lambda _schema: "v2",
        ReleaseContractError=ValueError,
    )
    original = module._local_module
    monkeypatch.setattr(
        module,
        "_local_module",
        lambda name: registry if name == "release_contract" else original(name),
    )
    path = tmp_path / "v027-review.yaml"
    inner = json.dumps({"large_report_probe": "x" * (70 * 1024)}).encode("utf-8")
    raw = b"review_evidence_json: |\n" + b"".join(
        b"  " + line + b"\n" for line in inner.splitlines()
    )
    path.write_bytes(raw)

    document = module.load_candidate_review_document(path, version="0.2.7")

    assert document.raw_bytes == raw


def test_candidate_validation_keeps_legacy_review_document_size_limit(
    promotion, tmp_path: Path
) -> None:
    module, _, _ = promotion
    path = tmp_path / "legacy-review.yaml"
    inner = json.dumps({"padding": "x" * (70 * 1024)}).encode("utf-8")
    raw = b"review_evidence_json: |\n" + b"".join(
        b"  " + line + b"\n" for line in inner.splitlines()
    )
    path.write_bytes(raw)

    with pytest.raises(module.PromotionManifestError, match="too large"):
        module.load_candidate_review_document(path, version="0.2.5")


@pytest.mark.parametrize("current_attempt", [1, 2])
def test_tag_candidate_validation_accepts_v026_yaml_review_evidence(
    promotion, tmp_path: Path, monkeypatch, current_attempt: int
) -> None:
    from types import SimpleNamespace

    module, _, contract = promotion
    version = "0.2.6"
    source = "a" * 40
    candidate_id = 987654
    contract["review_evidence_path"] = (
        "docs/developers/plans/manifests/audit-manifest-v0.2.6-release-readiness.yaml"
    )
    (tmp_path / "LICENSE.txt").write_bytes(b"candidate license\n")
    notes = tmp_path / "release_notes" / "v0.2.6.md"
    notes.parent.mkdir()
    notes.write_text("candidate notes\n", encoding="utf-8")
    review = {
        "schema": "gwexpy-v026-review-evidence-v2",
        "entries": [],
        "human_approval": {"approver_login": "tatsuki-washimi", "comment_id": 7},
    }
    review_raw = b"review_evidence_json: |\n" + b"".join(
        b"  " + line + b"\n"
        for line in json.dumps(review, indent=2).encode("utf-8").splitlines()
    )
    review_path = tmp_path / contract["review_evidence_path"]
    review_path.parent.mkdir(parents=True)
    review_path.write_bytes(review_raw)

    profile = module.candidate_profile(contract)
    wheel_name = "gwexpy-0.2.6-py3-none-any.whl"
    sdist_name = "gwexpy-0.2.6.tar.gz"
    sidecar = {
        "schema": contract["payload_schema"],
        "version": version,
        "source_sha": source,
        "files": {
            "wheel": {"name": wheel_name, "sha256": "b" * 64},
            "sdist": {"name": sdist_name, "sha256": "c" * 64},
        },
    }
    artifact_records = []
    artifact_apis = {}
    members_by_id = {}
    artifact_roles = [
        ("payload", {wheel_name: b"wheel bytes", sdist_name: b"sdist bytes"}),
        (
            "sidecar:distribution-sha256.json",
            {"distribution-sha256.json": json.dumps(sidecar).encode("utf-8")},
        ),
        (
            "sidecar:LICENSE.sha256",
            {
                "LICENSE.sha256": (
                    module.sha256((tmp_path / "LICENSE.txt").read_bytes()).encode()
                    + b"\n"
                )
            },
        ),
    ]
    for role in profile["evidence_schema_ids"]:
        schema = profile["evidence_schemas"][role]
        evidence = {
            "schema": schema,
            "version": version,
            "source_sha": source,
            "payload": sidecar["files"],
        }
        if role == "gwexpy-integration-evidence-v1":
            evidence["review_evidence"] = {
                "path": contract["review_evidence_path"],
                "sha256": module.sha256(review_raw),
                "human_approval": review["human_approval"],
            }
        artifact_roles.append(
            (
                "evidence:" + role,
                {"aggregate.json": json.dumps(evidence).encode("utf-8")},
            )
        )
    for artifact_id, (role, members) in enumerate(artifact_roles, start=10):
        api = {
            "artifact_id": artifact_id,
            "name": "artifact-" + role,
            "run_id": candidate_id,
            "expired": False,
            "size_in_bytes": sum(len(value) for value in members.values()),
            "digest": "sha256:" + module.sha256(b"archive"),
        }
        artifact_apis[artifact_id] = api
        members_by_id[artifact_id] = members
        artifact_records.append(
            {
                **api,
                "role": role,
                "files": [
                    {
                        "name": name,
                        "size_in_bytes": len(content),
                        "sha256": module.sha256(content),
                    }
                    for name, content in members.items()
                ],
            }
        )

    manifest_raw = b"promotion manifest bytes"
    manifest_sha256 = module.sha256(manifest_raw)
    manifest_api = {
        "artifact_id": 1,
        "name": f"release-promotion-manifest-{source}",
        "run_id": candidate_id,
        "expired": False,
        "size_in_bytes": len(b"manifest archive"),
        "digest": "sha256:" + module.sha256(b"manifest archive"),
        "created_at": "2026-10-19T00:00:00Z",
    }
    candidate_run = {
        "id": candidate_id,
        "workflow_id": 42,
        "head_sha": source,
        "head_branch": "main",
        "run_attempt": current_attempt,
        "status": "completed",
        "conclusion": "success",
    }
    manifest = {
        "run_id": candidate_id,
        "artifacts": artifact_records,
    }
    captured: dict[str, object] = {}

    class StopAfterManifestValidation(Exception):
        pass

    def stop_after_manifest(manifest_arg, contract_arg, expected_arg, **kwargs):
        captured.update(expected_arg)
        captured["run_attempt"] = kwargs["run_attempt"]

    tag_body = "\n".join(
        [
            "GWEXPY-PROMOTION-v1",
            "repository=tatsuki-washimi/gwexpy",
            "tag=v0.2.6",
            f"source_sha={source}",
            f"candidate_run_id={candidate_id}",
            f"promotion_manifest_sha256={manifest_sha256}",
            "release_go_comment_id=7",
        ]
    )
    monkeypatch.setattr(module, "configured_contract", lambda _version: contract)

    def api_json(_repository, _token, endpoint):
        if endpoint == f"actions/runs/{candidate_id}":
            return candidate_run
        artifact_id = int(endpoint.rsplit("/", 1)[1])
        return artifact_apis[artifact_id]

    monkeypatch.setattr(module, "_api_json", api_json)
    monkeypatch.setattr(module, "_api_pages", lambda *_: [manifest_api])
    monkeypatch.setattr(module, "_artifact_observation", lambda value: value)
    monkeypatch.setattr(module, "select_manifest_artifact", lambda *args: manifest_api)
    monkeypatch.setattr(
        module, "validate_manifest_artifact_metadata", lambda *args: None
    )
    monkeypatch.setattr(
        module, "_download_artifact_archive", lambda *args: b"manifest archive"
    )
    monkeypatch.setattr(
        module,
        "observe_archive",
        lambda api, raw, run_id: (
            {"promotion-manifest.json": manifest_raw}
            if api["artifact_id"] == 1
            else members_by_id[api["artifact_id"]]
        ),
    )
    monkeypatch.setattr(module, "load_manifest", lambda _raw: manifest)
    monkeypatch.setattr(module, "validate_manifest_artifact", lambda *args: None)
    monkeypatch.setattr(module, "validate_candidate_run", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "validate_artifact_api_metadata", lambda *args: None)
    monkeypatch.setattr(module, "_candidate_gate_jobs", lambda *args: [])
    monkeypatch.setattr(module, "validate_candidate_aggregate", lambda *args: None)
    monkeypatch.setattr(module, "validate_manifest", stop_after_manifest)
    original_local_module = module._local_module
    monkeypatch.setattr(
        module,
        "_local_module",
        lambda name: (
            SimpleNamespace(verify_release_go=lambda **kwargs: None)
            if name == "verify_release_go"
            else original_local_module(name)
        ),
    )
    output = tmp_path / "verified"

    result = module.verify_tag_candidate(
        source_root=tmp_path,
        tag="v0.2.6",
        source_sha=source,
        tag_body=tag_body,
        repository="tatsuki-washimi/gwexpy",
        token="unused",
        output=output,
    )

    assert result["manifest_sha256"] == manifest_sha256
    assert captured["review_evidence_sha256"] == module.sha256(review_raw)
    assert captured["run_attempt"] == 1


def test_future_profile_selects_every_required_gate_and_schema(promotion):
    module, _, contract = promotion
    selected = module.candidate_profile(contract)
    assert selected["required_jobs"] == contract["promotion"]["required_jobs"]
    assert selected["evidence_schemas"] == contract["promotion"]["evidence_schemas"]
    broken = copy.deepcopy(contract)
    broken["promotion"]["required_jobs"].append("unknown_lane")
    with pytest.raises(module.PromotionManifestError):
        module.candidate_profile(broken)
    broken = copy.deepcopy(contract)
    broken["promotion"]["evidence_schemas"].pop("gwexpy-cross-format-io-evidence-v1")
    with pytest.raises(module.PromotionManifestError):
        module.candidate_profile(broken)


def test_archive_observation_binds_member_bytes_to_exact_archive(promotion):
    import io
    import zipfile

    module, _, _ = promotion
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("aggregate.json", b'{"ok":true}\n')
    raw = stream.getvalue()
    api = {
        "artifact_id": 123,
        "name": "evidence-abc",
        "run_id": 99,
        "expired": False,
        "size_in_bytes": len(raw),
        "digest": "sha256:" + module.sha256(raw),
    }
    assert module.observe_archive(api, raw, 99)["aggregate.json"] == b'{"ok":true}\n'
    with pytest.raises(module.PromotionManifestError):
        module.observe_archive(api, raw + b"x", 99)
    with pytest.raises(module.PromotionManifestError):
        module.observe_archive(api, raw, 100)


def test_candidate_run_is_bound_to_tag_contract_and_manifest(promotion):
    module, manifest, contract = promotion
    run = {
        "id": manifest["run_id"],
        "workflow_id": manifest["workflow_id"],
        "path": manifest["workflow_path"],
        "event": "workflow_dispatch",
        "head_branch": "main",
        "head_sha": manifest["workflow_sha"],
        "status": "completed",
        "conclusion": "success",
        "run_attempt": 1,
    }
    module.validate_candidate_run(
        manifest,
        contract,
        run,
        repository=manifest["repository"],
        tag=manifest["tag"],
        source_sha=manifest["source_sha"],
    )


def test_candidate_run_accepts_successful_retry_with_attempt_one_manifest(promotion):
    module, manifest, contract = promotion
    run = {
        "id": manifest["run_id"],
        "workflow_id": manifest["workflow_id"],
        "path": manifest["workflow_path"],
        "event": "workflow_dispatch",
        "head_branch": "main",
        "head_sha": manifest["workflow_sha"],
        "status": "completed",
        "conclusion": "success",
        "run_attempt": 2,
    }

    module.validate_candidate_run(
        manifest,
        contract,
        run,
        repository=manifest["repository"],
        tag=manifest["tag"],
        source_sha=manifest["source_sha"],
    )

    assert manifest["run_attempt"] == 1


def test_candidate_gate_jobs_reads_attempt_one(promotion, monkeypatch):
    module, manifest, _contract = promotion
    requested = []
    monkeypatch.setattr(
        module,
        "_api_pages",
        lambda repository, token, endpoint, key: (
            requested.append((repository, token, endpoint, key))
            or [
                {
                    "name": "Verify immutable release source",
                    "status": "completed",
                    "conclusion": "success",
                }
            ]
        ),
    )

    result = module._candidate_gate_jobs(
        manifest["repository"], "token", manifest["run_id"], ["verify"]
    )

    assert requested == [
        (
            manifest["repository"],
            "token",
            f"actions/runs/{manifest['run_id']}/attempts/1/jobs",
            "jobs",
        )
    ]
    assert result == [
        {"name": "verify", "status": "completed", "conclusion": "success"}
    ]


@pytest.mark.parametrize(
    ("status", "conclusion"),
    [("in_progress", None), ("completed", "failure"), ("completed", "skipped")],
)
def test_candidate_gate_jobs_rejects_unsuccessful_attempt_one(
    promotion, monkeypatch, status, conclusion
):
    module, manifest, _contract = promotion
    monkeypatch.setattr(
        module,
        "_api_pages",
        lambda *_: [
            {
                "name": "Verify immutable release source",
                "status": status,
                "conclusion": conclusion,
            }
        ],
    )

    with pytest.raises(
        module.PromotionManifestError, match="did not complete successfully"
    ):
        module._candidate_gate_jobs(
            manifest["repository"], "token", manifest["run_id"], ["verify"]
        )


def test_candidate_run_rejects_path_with_branch_suffix(promotion):
    module, manifest, contract = promotion
    run = {
        "id": manifest["run_id"],
        "workflow_id": manifest["workflow_id"],
        "path": manifest["workflow_path"] + "@main",
        "event": "workflow_dispatch",
        "head_branch": "main",
        "head_sha": manifest["workflow_sha"],
        "status": "completed",
        "conclusion": "success",
        "run_attempt": 1,
    }
    with pytest.raises(module.PromotionManifestError):
        module.validate_candidate_run(
            manifest,
            contract,
            run,
            repository=manifest["repository"],
            tag=manifest["tag"],
            source_sha=manifest["source_sha"],
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("id", 987655),
        ("workflow_id", 123457),
        ("path", ".github/workflows/other.yml"),
        ("event", "push"),
        ("head_branch", "release"),
        ("head_sha", "f" * 40),
        ("status", "in_progress"),
        ("conclusion", "failure"),
        ("run_attempt", 0),
        ("run_attempt", True),
    ],
)
def test_candidate_run_rejects_wrong_api_identity_or_state(promotion, field, value):
    module, manifest, contract = promotion
    run = {
        "id": manifest["run_id"],
        "workflow_id": manifest["workflow_id"],
        "path": manifest["workflow_path"],
        "event": "workflow_dispatch",
        "head_branch": "main",
        "head_sha": manifest["workflow_sha"],
        "status": "completed",
        "conclusion": "success",
        "run_attempt": 1,
    }
    run[field] = value
    with pytest.raises(module.PromotionManifestError):
        module.validate_candidate_run(
            manifest,
            contract,
            run,
            repository=manifest["repository"],
            tag=manifest["tag"],
            source_sha=manifest["source_sha"],
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("repository", "other/repo"),
        ("tag", "v0.2.4"),
        ("source_sha", "f" * 40),
    ],
)
def test_candidate_run_rejects_tag_and_source_mismatches(promotion, field, value):
    module, manifest, contract = promotion
    expected = {
        "repository": manifest["repository"],
        "tag": manifest["tag"],
        "source_sha": manifest["source_sha"],
    }
    expected[field] = value
    run = {
        "id": manifest["run_id"],
        "workflow_id": manifest["workflow_id"],
        "path": manifest["workflow_path"],
        "event": "workflow_dispatch",
        "head_branch": "main",
        "head_sha": manifest["workflow_sha"],
        "status": "completed",
        "conclusion": "success",
        "run_attempt": 1,
    }
    with pytest.raises(module.PromotionManifestError):
        module.validate_candidate_run(manifest, contract, run, **expected)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("workflow_id", 123457),
        ("workflow_path", ".github/workflows/other.yml"),
        ("event", "push"),
        ("dispatch_ref", "f" * 40),
        ("workflow_ref", "example/gwexpy/.github/workflows/other.yml@refs/heads/main"),
        ("workflow_sha", "f" * 40),
        ("source_sha", "f" * 40),
        ("release_sha", "f" * 40),
        ("version", "0.2.4"),
        ("run_attempt", 2),
    ],
)
def test_candidate_run_rejects_manifest_contract_or_tag_field_mismatch(
    promotion, field, value
):
    module, manifest, contract = promotion
    changed = {**manifest, field: value}
    run = {
        "id": manifest["run_id"],
        "workflow_id": manifest["workflow_id"],
        "path": manifest["workflow_path"],
        "event": "workflow_dispatch",
        "head_branch": "main",
        "head_sha": manifest["workflow_sha"],
        "status": "completed",
        "conclusion": "success",
        "run_attempt": 1,
    }
    with pytest.raises(module.PromotionManifestError):
        module.validate_candidate_run(
            changed,
            contract,
            run,
            repository=manifest["repository"],
            tag=manifest["tag"],
            source_sha=manifest["source_sha"],
        )


@pytest.mark.parametrize(
    "field", ["artifact_id", "name", "run_id", "expired", "digest", "size_in_bytes"]
)
def test_tag_verification_rechecks_exact_artifact_api_metadata(promotion, field):
    module, manifest, _ = promotion
    artifact = manifest["artifacts"][0]
    expected_api = {
        key: artifact[key]
        for key in (
            "artifact_id",
            "name",
            "run_id",
            "expired",
            "digest",
            "size_in_bytes",
        )
    }
    wrong = dict(expected_api)
    replacements = {
        "artifact_id": artifact["artifact_id"] + 1,
        "name": "wrong-name",
        "run_id": artifact["run_id"] + 1,
        "expired": True,
        "digest": "sha256:" + "f" * 64,
        "size_in_bytes": artifact["size_in_bytes"] + 1,
    }
    wrong[field] = replacements[field]
    with pytest.raises(module.PromotionManifestError):
        module.validate_artifact_records(
            [artifact],
            [wrong],
            {artifact["artifact_id"]: artifact["files"]},
            manifest["run_id"],
        )


def test_publisher_download_is_rehashed_against_exact_manifest_files(
    promotion, tmp_path: Path
) -> None:
    module, manifest, _ = promotion
    payload_dir = tmp_path / "payload"
    payload_dir.mkdir()
    payload_record = next(
        artifact for artifact in manifest["artifacts"] if artifact["role"] == "payload"
    )
    for entry in payload_record["files"]:
        path = payload_dir / entry["name"]
        path.write_bytes(b"x" * entry["size_in_bytes"])
        entry["sha256"] = module.sha256(path.read_bytes())
    module.validate_downloaded_artifact(manifest, "payload", payload_dir)

    first = payload_dir / payload_record["files"][0]["name"]
    first.write_bytes(b"tampered")
    with pytest.raises(module.PromotionManifestError, match="hashes"):
        module.validate_downloaded_artifact(manifest, "payload", payload_dir)

    first.write_bytes(b"x" * payload_record["files"][0]["size_in_bytes"])
    (payload_dir / "extra.whl").write_bytes(b"unexpected")
    with pytest.raises(module.PromotionManifestError, match="members"):
        module.validate_downloaded_artifact(manifest, "payload", payload_dir)


def test_artifact_retention_accepts_exact_policy_boundaries(promotion) -> None:
    import datetime

    module, _, contract = promotion
    run_started_at = datetime.datetime(2026, 10, 1, tzinfo=datetime.timezone.utc)
    created_at = run_started_at + datetime.timedelta(hours=1)
    expires_at = run_started_at + datetime.timedelta(days=90)
    record = {
        "created_at": created_at.isoformat().replace("+00:00", "Z"),
        "expires_at": expires_at.isoformat().replace("+00:00", "Z"),
    }

    module._validate_artifact_retention(
        record,
        run_started_at,
        contract["promotion"]["artifact_retention"],
    )


@pytest.mark.parametrize(
    "mutation",
    [
        None,
        "retention",
        "expired",
        "different_run",
        "missing_run_start",
        "naive_run_start",
        "bad_run_start",
        "missing_created_at",
        "naive_created_at",
        "missing_expires_at",
        "naive_expires_at",
        *[
            f"{bound}_retention_{role}"
            for bound in ("run", "created")
            for role in (
                "payload",
                "distribution_sidecar",
                "license_sidecar",
                "cross_format_evidence",
                "diaggui_evidence",
                "integration_evidence",
                "qualification_evidence",
            )
        ],
        "digest",
        "run_workflow_sha",
        "sidecar_source",
        "skipped",
        "missing_gate",
        "failed_gate",
        "rerun",
        "rerun_with_existing_manifest",
        "attempt2_replacement_artifacts",
        "artifact_created_at_finalizer_start",
        "missing_artifact",
        "duplicate",
        "schema",
        "approval_binding",
        "payload_binding",
        "license_syntax",
        "license_repository",
        "license_evidence",
        "missing_cells",
        "extra_cells",
        "failed_cells",
        "required_skip",
        "smoke_identity",
    ],
)
@pytest.mark.parametrize(
    "separate_workflow_source", [False, True], ids=["same-source", "separate-source"]
)
def test_finalizer_reads_original_ids_before_run_completion(
    promotion, tmp_path, monkeypatch, mutation, separate_workflow_source
):
    import io
    import zipfile

    module, _, contract = promotion
    version = "99.88.77"
    source = "a" * 40
    workflow = "b" * 40 if separate_workflow_source else source
    (tmp_path / "LICENSE.txt").write_bytes(b"Synthetic repository license\n")
    license_digest = module.sha256((tmp_path / "LICENSE.txt").read_bytes())
    contract["review_evidence_path"] = "review.yaml"
    review_payload = {
        "schema": "gwexpy-v026-review-evidence-v2",
        "entries": [],
        "human_approval": {"comment_id": 123},
    }
    review_raw = b"review_evidence_json: |\n" + b"".join(
        b"  " + line + b"\n"
        for line in json.dumps(review_payload, indent=2).encode("utf-8").splitlines()
    )
    (tmp_path / "review.yaml").write_bytes(review_raw)
    (tmp_path / "release_notes").mkdir()
    (tmp_path / "release_notes" / f"v{version}.md").write_text(
        "Synthetic future notes\n"
    )
    monkeypatch.setattr(module, "configured_contract", lambda v: contract)
    for key, value in {
        "GITHUB_REPOSITORY": "example/gwexpy",
        "GITHUB_TOKEN": "fake",
        "GITHUB_RUN_ID": "987",
        "GITHUB_RUN_ATTEMPT": "2"
        if isinstance(mutation, str)
        and (
            mutation.startswith("rerun") or mutation == "attempt2_replacement_artifacts"
        )
        else "1",
        "SOURCE_SHA": source,
        "GITHUB_WORKFLOW_SHA": workflow,
        "GITHUB_WORKFLOW_REF": "example/gwexpy/.github/workflows/publish-release.yml@refs/heads/main",
    }.items():
        monkeypatch.setenv(key, value)
    needs = {
        job: {"result": "success"} for job in contract["promotion"]["required_jobs"]
    }
    if mutation == "skipped":
        needs["cross_format_io"]["result"] = "skipped"
    if mutation == "missing_gate":
        del needs["cross_format_io"]
    if mutation == "failed_gate":
        needs["cross_format_io"]["result"] = "failure"
    monkeypatch.setenv("GATE_RESULTS", json.dumps(needs))
    prefixes = {
        "verify": "Verify immutable release source",
        "build": "Build and check release artifacts",
        "smoke": "Smoke-test ",
        "qualify": "Qualify ",
        "qualification_evidence": "Aggregate nineteen qualification cells",
        "diaggui_qualification": "Qualify installed DiagGUI ",
        "diaggui_qualification_evidence": "Aggregate four DiagGUI qualification cells",
        "cross_format_io": "Qualify installed cross-format I/O ",
        "cross_format_io_evidence": "Aggregate eight cross-format I/O cells",
        "evidence": "Collect same-run integration evidence",
    }
    counts = {
        "smoke": 4,
        "qualify": 19,
        "diaggui_qualification": 4,
        "cross_format_io": 8,
    }
    jobs = [
        {"name": prefix + str(index), "status": "completed", "conclusion": "success"}
        for job, prefix in prefixes.items()
        for index in range(counts.get(job, 1))
    ]
    jobs.append(
        {
            "name": "Finalize immutable candidate promotion manifest",
            "status": "completed"
            if isinstance(mutation, str)
            and (
                mutation.startswith("rerun")
                or mutation == "attempt2_replacement_artifacts"
            )
            else "in_progress",
            "conclusion": "failure"
            if mutation == "attempt2_replacement_artifacts"
            else None,
            "started_at": "2026-10-01T02:00:00Z",
            "completed_at": "2026-10-01T02:15:00Z"
            if isinstance(mutation, str)
            and (
                mutation.startswith("rerun")
                or mutation == "attempt2_replacement_artifacts"
            )
            else None,
        }
    )
    run = {
        "workflow_id": 42,
        "head_sha": "f" * 40 if mutation == "run_workflow_sha" else workflow,
        "event": "workflow_dispatch",
        "run_attempt": 1,
        "run_started_at": "2026-10-01T00:00:00Z",
        "status": "in_progress",
        "conclusion": None,
    }
    if mutation == "missing_run_start":
        del run["run_started_at"]
    elif mutation == "naive_run_start":
        run["run_started_at"] = "2026-10-01T00:00:00"
    elif mutation == "bad_run_start":
        run["run_started_at"] = "not-a-timestamp"
    current_run = {
        **run,
        "run_attempt": 2
        if isinstance(mutation, str) and mutation.startswith("rerun")
        else 1,
    }
    run_queries = []

    def api_json(repository, token, path):
        run_queries.append(path)
        if path.endswith("/attempts/1"):
            return run
        return current_run

    monkeypatch.setattr(module, "_api_json", api_json)
    payload = {
        f"gwexpy-{version}-py3-none-any.whl": b"synthetic wheel",
        f"gwexpy-{version}.tar.gz": b"synthetic sdist",
    }
    files = {
        kind: {"name": name, "sha256": module.sha256(payload[name])}
        for kind, name in zip(("wheel", "sdist"), payload, strict=True)
    }
    sidecar = {
        "schema": contract["payload_schema"],
        "version": version,
        "source_sha": "f" * 40 if mutation == "sidecar_source" else source,
        "files": files,
    }
    required = {
        "release-payload-" + source: payload,
        "release-sidecar-distribution-sha256.json-" + source: {
            "distribution-sha256.json": json.dumps(sidecar).encode()
        },
        "release-sidecar-LICENSE.sha256-" + source: {
            "LICENSE.sha256": license_digest.encode() + b"\n"
        },
    }
    if mutation == "missing_artifact":
        del required["release-payload-" + source]
    if mutation == "license_syntax":
        required["release-sidecar-LICENSE.sha256-" + source]["LICENSE.sha256"] = (
            b"garbage\n"
        )
    if mutation == "license_repository":
        required["release-sidecar-LICENSE.sha256-" + source]["LICENSE.sha256"] = (
            b"0" * 64 + b"\n"
        )
    for schema, actual in contract["promotion"]["evidence_schemas"].items():
        evidence = synthetic_aggregate(
            schema, actual, contract, version, source, files, license_digest
        )
        if "cells" in evidence and mutation == "missing_cells":
            evidence["cells"].pop()
        if "cells" in evidence and mutation == "extra_cells":
            evidence["cells"].append(dict(evidence["cells"][0]))
        if "cells" in evidence and mutation == "failed_cells":
            evidence["cells"][0]["testcase_count"] = 0
        if schema == "gwexpy-qualification-evidence-v1" and mutation == "required_skip":
            evidence["cells"][0]["observed_required_skips"] = [
                ["test", "case", "reason"]
            ]
        if schema == "gwexpy-integration-evidence-v1" and mutation == "smoke_identity":
            evidence["run_id"] = "other-run"
        if (
            schema == "gwexpy-integration-evidence-v1"
            and mutation == "license_evidence"
        ):
            evidence["license_sha256"] = "0" * 64
        if schema == "gwexpy-integration-evidence-v1":
            evidence["workflow_sha"] = workflow
            evidence["review_evidence"] = {
                "path": "review.yaml",
                "sha256": module.sha256(review_raw),
                "human_approval": {"comment_id": 123},
            }
            if mutation == "approval_binding":
                evidence["review_evidence"]["human_approval"]["comment_id"] = 456
        if mutation == "payload_binding":
            evidence["payload" if "payload" in evidence else "files"] = {}
        if mutation == "schema":
            evidence["schema"] = "wrong"
        required[schema + "-" + source] = {
            "aggregate.json": json.dumps(evidence).encode()
        }
    archives = {}
    artifacts = []
    for artifact_id, (name, members) in enumerate(required.items(), 100):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            for filename, content in members.items():
                archive.writestr(filename, content)
        raw = stream.getvalue()
        archives[artifact_id] = raw
        artifacts.append(
            {
                "id": artifact_id,
                "name": name,
                "workflow_run": {"id": 987},
                "expired": False,
                "digest": "sha256:" + module.sha256(raw),
                "size_in_bytes": len(raw),
                "created_at": "2026-10-01T00:00:01Z",
                "expires_at": "2026-12-30T00:00:00Z",
            }
        )
    if mutation == "retention":
        artifacts[-1]["expires_at"] = "2026-10-31T00:00:00Z"
    elif mutation == "expired":
        artifacts[-1]["expired"] = True
    elif mutation == "different_run":
        artifacts[-1]["workflow_run"]["id"] = 988
    elif mutation == "missing_created_at":
        del artifacts[-1]["created_at"]
    elif mutation == "naive_created_at":
        artifacts[-1]["created_at"] = "2026-10-01T00:00:01"
    elif mutation == "missing_expires_at":
        del artifacts[-1]["expires_at"]
    elif mutation == "naive_expires_at":
        artifacts[-1]["expires_at"] = "2026-12-30T00:00:00"
    elif isinstance(mutation, str) and (
        mutation.startswith("run_retention_")
        or mutation.startswith("created_retention_")
    ):
        bound, role = mutation.split("_retention_", maxsplit=1)
        names = {
            "payload": "release-payload-" + source,
            "distribution_sidecar": "release-sidecar-distribution-sha256.json-"
            + source,
            "license_sidecar": "release-sidecar-LICENSE.sha256-" + source,
            "cross_format_evidence": "gwexpy-cross-format-io-evidence-v1-" + source,
            "diaggui_evidence": "gwexpy-diaggui-qualification-evidence-v1-" + source,
            "integration_evidence": "gwexpy-integration-evidence-v1-" + source,
            "qualification_evidence": "gwexpy-qualification-evidence-v1-" + source,
        }
        target = next(item for item in artifacts if item["name"] == names[role])
        if bound == "run":
            target["expires_at"] = "2026-12-29T23:59:59Z"
        else:
            target["created_at"] = "2026-10-01T01:00:01Z"
    if mutation == "digest":
        artifacts[0]["digest"] = "sha256:" + "0" * 64
    if mutation == "attempt2_replacement_artifacts":
        for artifact in artifacts:
            old_id = artifact["id"]
            artifact["id"] = old_id + 1000
            artifact["created_at"] = "2026-10-01T03:00:00Z"
            archives[artifact["id"]] = archives[old_id]
    if mutation == "artifact_created_at_finalizer_start":
        for artifact in artifacts:
            artifact["created_at"] = "2026-10-01T02:00:00Z"
    if mutation == "duplicate":
        artifacts.append(dict(artifacts[0]))
    monkeypatch.setattr(
        module,
        "_api_pages",
        lambda repository, token, path, key: artifacts if key == "artifacts" else jobs,
    )
    downloads = []

    def download(request, timeout=60):
        artifact_id = int(request.full_url.split("/")[-2])
        downloads.append(artifact_id)
        return io.BytesIO(archives[artifact_id])

    monkeypatch.setattr(module, "_open_github_request", download)
    output = tmp_path / "promotion-manifest.json"
    github_output = tmp_path / "github-output.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(github_output))
    successful = mutation in (None, "rerun", "rerun_with_existing_manifest")
    if mutation and not successful:
        with pytest.raises(module.PromotionManifestError):
            module.finalize_candidate(tmp_path, version, output)
        assert not output.exists()
    else:
        module.finalize_candidate(tmp_path, version, output)
        manifest = module.load_manifest(output.read_bytes())
        assert manifest["run_attempt"] == 1
        assert manifest["workflow_sha"] == workflow
        assert manifest["source_sha"] == source
        assert ("actions/runs/987/attempts/1" in run_queries) is (
            current_run["run_attempt"] > 1
        )
        assert set(downloads) == set(archives)
        assert len(downloads) == len(archives)
        assert {a["artifact_id"] for a in manifest["artifacts"]} == set(archives)
        assert manifest["review_evidence"]["sha256"] == module.sha256(review_raw)
        assert manifest["review_evidence"]["sha256"] != module.sha256(
            json.dumps(review_payload, sort_keys=True).encode("utf-8")
        )
        assert all(
            a["name"] != "release-promotion-manifest-" + source
            for a in manifest["artifacts"]
        )
        assert "upload_manifest=true" in github_output.read_text(encoding="utf-8")
        if isinstance(mutation, str) and mutation.startswith("rerun"):
            assert current_run["run_attempt"] == 2
            assert run["run_attempt"] == 1
        if mutation == "rerun_with_existing_manifest":
            import io
            import zipfile

            manifest_id = max(archives) + 1
            archive_stream = io.BytesIO()
            with zipfile.ZipFile(archive_stream, "w") as archive:
                archive.writestr("promotion-manifest.json", output.read_bytes())
            manifest_archive = archive_stream.getvalue()
            archives[manifest_id] = manifest_archive
            artifacts.append(
                {
                    "id": manifest_id,
                    "name": "release-promotion-manifest-" + source,
                    "workflow_run": {"id": 987},
                    "expired": False,
                    "digest": "sha256:" + module.sha256(manifest_archive),
                    "size_in_bytes": len(manifest_archive),
                    "created_at": "2026-10-01T00:00:01Z",
                    "expires_at": "2026-12-30T00:00:00Z",
                }
            )
            reused_output = tmp_path / "reused-promotion-manifest.json"
            reused_github_output = tmp_path / "reused-github-output.txt"
            monkeypatch.setenv("GITHUB_OUTPUT", str(reused_github_output))
            downloads.clear()
            module.finalize_candidate(tmp_path, version, reused_output)
            assert reused_output.read_bytes() == output.read_bytes()
            assert manifest_id in downloads
            assert "upload_manifest=false" in reused_github_output.read_text(
                encoding="utf-8"
            )


class _RedirectingRecorder(http.server.BaseHTTPRequestHandler):
    """Record Authorization headers; /start redirects to the configured Location."""

    def do_GET(self) -> None:
        self.server.seen_authorization.append(self.headers.get("Authorization"))
        if self.path == "/start":
            self.send_response(302)
            self.send_header("Location", self.server.redirect_to)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *_args: object) -> None:
        pass


@pytest.fixture
def local_servers(monkeypatch):
    # Loopback must never be routed through an inherited proxy.
    for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    servers: list[http.server.ThreadingHTTPServer] = []

    def make() -> http.server.ThreadingHTTPServer:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RedirectingRecorder)
        server.seen_authorization = []  # type: ignore[attr-defined]
        server.redirect_to = ""  # type: ignore[attr-defined]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return server

    yield make
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("cross_origin", [True, False])
def test_github_token_is_sent_only_to_the_original_origin(
    promotion, local_servers, cross_origin
):
    module, _, _ = promotion
    origin = local_servers()
    target = local_servers() if cross_origin else origin
    origin.redirect_to = f"http://127.0.0.1:{target.server_address[1]}/blob"
    request = module.urllib.request.Request(
        f"http://127.0.0.1:{origin.server_address[1]}/start",
        headers={"Authorization": "Bearer probe-token"},
    )

    with module._open_github_request(request, timeout=10) as response:
        assert response.read() == b"ok"

    if cross_origin:
        assert origin.seen_authorization == ["Bearer probe-token"]
        assert target.seen_authorization == [None]
    else:
        assert origin.seen_authorization == ["Bearer probe-token"] * 2


@pytest.mark.parametrize(
    ("redirect_url", "keeps_token"),
    [
        ("https://api.github.com/b", True),
        ("https://API.github.com:443/b", True),
        ("http://api.github.com/b", False),
        ("https://api.github.com:8443/b", False),
        ("https://evil.example/b", False),
        ("https://api.github.com@evil.example/b", False),
    ],
)
def test_redirect_handler_keeps_token_only_for_same_scheme_host_and_port(
    promotion, redirect_url, keeps_token
):
    import urllib.request

    module, _, _ = promotion
    request = urllib.request.Request(
        "https://api.github.com/a", headers={"Authorization": "Bearer probe-token"}
    )
    handler = module._DropTokenOnCrossOriginRedirect()

    redirected = handler.redirect_request(request, None, 302, "Found", {}, redirect_url)

    assert redirected is not None
    assert redirected.has_header("Authorization") is keeps_token


def test_api_and_artifact_helpers_route_through_the_github_opener(
    promotion, monkeypatch
):
    import io

    module, _, _ = promotion
    seen: list[str] = []

    def fake_open(request, timeout=60):
        seen.append(request.full_url)
        return io.BytesIO(b'{"ok": true}')

    monkeypatch.setattr(module, "_open_github_request", fake_open)

    assert module._api_json("owner/repo", "probe-token", "actions/runs/1") == {
        "ok": True
    }
    assert module._download_artifact_archive("owner/repo", "probe-token", 7) == (
        b'{"ok": true}'
    )
    assert seen == [
        "https://api.github.com/repos/owner/repo/actions/runs/1",
        "https://api.github.com/repos/owner/repo/actions/artifacts/7/zip",
    ]
