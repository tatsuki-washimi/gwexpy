"""Contracts for versioned, fail-closed release-control configuration."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS_PATH = ROOT / "scripts" / "ci" / "release_contracts.json"
LOADER_PATH = ROOT / "scripts" / "ci" / "release_contract.py"
REVIEW_VALIDATOR_PATH = ROOT / "scripts" / "ci" / "validate_release_review_evidence.py"
RELEASE_VALIDATOR_PATH = ROOT / "scripts" / "validate_release.py"
V023_IMPLEMENTATION_BASE = "a8085b71446d3ef3417a7e5b5ac8efb156368eac"
V023_RELEASE_SOURCE = "75d3d1a89ebc8942af1f3228152fea99d2d3420e"
V024_RELEASE_SOURCE = "522e52a082925da4dd37966d82a7616bdd2a5248"
V025_RELEASE_SOURCE = "3439fba41dcc644af12870d91bee794524098fb4"
V027_RELEASE_SOURCE = "bcf6e0c98b01249b742124676330d8f98a3adab2"
V024_MANIFEST = (
    ROOT
    / "docs"
    / "developers"
    / "plans"
    / "manifests"
    / "audit-manifest-v0.2.4-release-readiness.yaml"
)
V024_PLAN = ROOT / "docs" / "developers" / "plans" / "20260926_v0.2.4_release_plan.md"
V023_PLAN = (
    ROOT
    / "docs"
    / "developers"
    / "plans"
    / "20260902_v0.2.3_gwpy_behavioral_compatibility.md"
)
V0114_MANIFEST = (
    ROOT
    / "docs"
    / "developers"
    / "plans"
    / "manifests"
    / "audit-manifest-v0.1.14-release-readiness.yaml"
)
PROMOTION_FIXTURE = (
    ROOT / "tests" / "fixtures" / "release" / "promotion-contract-v2.json"
)
LEGACY_PROMOTION_FIXTURE = (
    ROOT / "tests" / "fixtures" / "release" / "promotion-contract-v1.json"
)
V023_MANIFEST = (
    ROOT
    / "docs"
    / "developers"
    / "plans"
    / "manifests"
    / "audit-manifest-v0.2.3-release-readiness.yaml"
)


def load_contract_module():
    spec = importlib.util.spec_from_file_location("release_contract", LOADER_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_review_validator():
    spec = importlib.util.spec_from_file_location(
        "validate_release_review_evidence", REVIEW_VALIDATOR_PATH
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_release_validator():
    spec = importlib.util.spec_from_file_location(
        "validate_release_for_contract_tests", RELEASE_VALIDATOR_PATH
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _git_commit_available(revision: str) -> bool:
    result = subprocess.run(
        ["git", "cat-file", "-e", f"{revision}^{{commit}}"],
        cwd=ROOT,
        check=False,
        capture_output=True,
    )
    return result.returncode == 0


def git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def _candidate_revision() -> str:
    """Select the PR head instead of GitHub's synthetic merge commit when present."""
    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if event_path:
        try:
            event = json.loads(Path(event_path).read_text(encoding="utf-8"))
            revision = event["pull_request"]["head"]["sha"]
        except (KeyError, OSError, TypeError, json.JSONDecodeError):
            pass
        else:
            if (
                isinstance(revision, str)
                and len(revision) == 40
                and all(character in "0123456789abcdef" for character in revision)
                and _git_commit_available(revision)
            ):
                return revision
    return "HEAD"


def _v023_review_revision(candidate: str) -> str:
    """Keep the v0.2.3 review-scope check bound to the immutable release.

    Once the published source is an ancestor, later documentation and
    bookkeeping commits are outside the historical candidate-bound review
    scope.  Before publication (or without the tag source in a shallow
    checkout), retain the normal PR-head behavior.
    """
    if not _git_commit_available(V023_RELEASE_SOURCE):
        return candidate
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", V023_RELEASE_SOURCE, candidate],
        cwd=ROOT,
        check=False,
        capture_output=True,
    )
    return V023_RELEASE_SOURCE if result.returncode == 0 else candidate


def _v024_review_revision(candidate: str) -> str:
    """Pin populated v0.2.4 evidence checks to the immutable release source."""
    if not _git_commit_available(V024_RELEASE_SOURCE):
        return candidate
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", V024_RELEASE_SOURCE, candidate],
        cwd=ROOT,
        check=False,
        capture_output=True,
    )
    return V024_RELEASE_SOURCE if ancestor.returncode == 0 else candidate


def _v027_review_revision(candidate: str) -> str:
    """Pin populated v0.2.7 evidence checks to the immutable release source."""
    if not _git_commit_available(V027_RELEASE_SOURCE):
        return candidate
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", V027_RELEASE_SOURCE, candidate],
        cwd=ROOT,
        check=False,
        capture_output=True,
    )
    return V027_RELEASE_SOURCE if ancestor.returncode == 0 else candidate


def _git_file_at_revision(revision: str, path: str) -> bytes:
    result = subprocess.run(
        ["git", "show", f"{revision}:{path}"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    return result.stdout


def _review_scope_covers(path: str, scope: set[str]) -> bool:
    return any(path == entry or path.startswith(f"{entry}/") for entry in scope)


def _changed_paths_between(repo: Path, base: str, candidate: str) -> set[str]:
    result = subprocess.run(
        [
            "git",
            "diff",
            "--no-renames",
            "--name-only",
            "-z",
            "--diff-filter=ACDMRTUXB",
            f"{base}..{candidate}",
            "--",
        ],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    raw_paths = result.stdout
    if not isinstance(raw_paths, bytes) or (
        raw_paths and not raw_paths.endswith(b"\0")
    ):
        raise AssertionError("git diff did not return canonical NUL-delimited bytes")
    try:
        paths = [
            raw_path.decode("utf-8", errors="strict")
            for raw_path in raw_paths.split(b"\0")
        ]
    except UnicodeDecodeError as exc:
        raise AssertionError("git diff returned a non-UTF-8 path") from exc
    if paths[-1] != "" or any(not path for path in paths[:-1]):
        raise AssertionError("git diff returned a malformed path list")
    return set(paths[:-1])


def test_release_contracts_cover_frozen_releases_and_v023_lane() -> None:
    assert CONTRACTS_PATH.is_file()
    data = json.loads(CONTRACTS_PATH.read_text(encoding="utf-8"))

    assert data["schema"] == "gwexpy-release-contracts-v1"
    assert set(data["releases"]) == {
        "v0.1.13",
        "v0.1.14",
        "v0.2.0",
        "v0.2.2",
        "v0.2.3",
        "v0.2.4",
        "v0.2.5",
        "v0.2.6",
        "v0.2.7",
        "v0.2.8",
        "v0.2.9",
        "v0.2.10",
        "v0.2.11",
        "v0.2.12",
    }

    v0113 = data["releases"]["v0.1.13"]
    assert v0113["plan_path"] == (
        "docs/plans/2026-08-06-v0.1.13-sol-no-go-followup-plan.md"
    )
    assert v0113["review_evidence_path"].endswith(
        "audit-manifest-v0.1.13-sol-followup.yaml"
    )
    assert v0113["review_evidence_schema"] == ("gwexpy-v0113-review-evidence-v1")
    assert set(v0113["review_lanes"]) == {"A", "B"}
    assert v0113["artifact_prefix"] == "v0113-integration-evidence"
    assert v0113["protected_refs"] == ["main", "maint/0.1"]

    v0114 = data["releases"]["v0.1.14"]
    assert v0114["plan_path"] == "docs/plans/2026-08-08-v0114-release-plan.md"
    assert v0114["review_evidence_path"].endswith(
        "audit-manifest-v0.1.14-release-readiness.yaml"
    )
    assert v0114["review_evidence_schema"] == ("gwexpy-v0114-review-evidence-v1")
    assert set(v0114["review_lanes"]) == {
        "scientific",
        "release-security",
        "completion",
    }
    assert v0114["s_to_r_allowed_paths"] == [
        "docs/developers/plans/manifests/audit-manifest-v0.1.14-release-readiness.yaml",
        "docs/plans/2026-08-08-v0114-release-plan.md",
    ]
    assert v0114["artifact_prefix"] == "v0114-integration-evidence"
    assert v0114["protected_refs"] == ["main", "maint/0.1"]
    assert (
        "tests/docs/test_docs_redesign_public_content.py"
        in v0114["review_lanes"]["scientific"]
    )

    scope_union = {path for paths in v0114["review_lanes"].values() for path in paths}
    assert {
        "docs/web/en/user_guide/io_formats.md",
        "docs/web/ja/user_guide/io_formats.md",
        "docs_redesign/about/changelog.md",
        "docs_redesign/how-to/io_formats.md",
        "docs_redesign/locales/ja/LC_MESSAGES/about/changelog.po",
        "docs_redesign/locales/ja/LC_MESSAGES/how-to/io_formats.po",
        "gwexpy/frequencyseries/io/dttxml.py",
        "gwexpy/gui/loaders/loaders.py",
        "requirements-dev.txt",
        "tests/docs/test_docs_redesign_public_content.py",
        "tests/docs/test_docs_redesign_release_facts.py",
        "tests/test_release_gate_workflow_contract.py",
        "tests/test_run_gate_junit_contract.py",
        "tests/timeseries",
    } <= scope_union

    v020 = data["releases"]["v0.2.0"]
    assert v020["protected_refs"] == ["main", "maint/0.2"]

    v022 = data["releases"]["v0.2.2"]
    assert v022["plan_path"].endswith(
        "20260901_v0.2.2_gwpy_behavioral_compatibility.md"
    )
    assert v022["review_evidence_path"].endswith(
        "audit-manifest-v0.2.2-release-readiness.yaml"
    )
    assert set(v022["review_lanes"]) == {
        "scientific-compatibility",
        "performance",
        "release-security",
    }
    assert v022["artifact_prefix"] == "v022-integration-evidence"
    assert v022["protected_refs"] == ["main", "maint/0.2"]

    v023 = data["releases"]["v0.2.3"]
    assert v023["plan_path"] == (
        "docs/developers/plans/20260902_v0.2.3_gwpy_behavioral_compatibility.md"
    )
    assert v023["review_evidence_path"] == (
        "docs/developers/plans/manifests/audit-manifest-v0.2.3-release-readiness.yaml"
    )
    assert v023["review_evidence_schema"] == "gwexpy-v023-review-evidence-v1"
    assert v023["payload_schema"] == "gwexpy-v023-release-payload-v1"
    assert v023["integration_evidence_schema"] == (
        "gwexpy-v023-integration-evidence-v1"
    )
    assert set(v023["review_lanes"]) == {
        "data-model",
        "release-security",
        "scientific-compatibility",
    }
    assert {
        ".github/workflows/publish-release.yml",
        "scripts/ci",
        "tests/test_publish_release_workflow.py",
        "tests/test_qualification_skip_evidence.py",
        "tests/test_release_contracts.py",
    } <= set(v023["review_lanes"]["release-security"])
    assert {"gwexpy/fields", "gwexpy/types", "tests/fields", "tests/types"} <= set(
        v023["review_lanes"]["data-model"]
    )
    assert {
        ".github/workflows/test-compat-gwpy.yml",
        "docs/developers/contracts/public_io_contract.json",
        "docs/developers/contracts/public_io_contract.md",
        "gwexpy/analysis/coupling_result.py",
        "gwexpy/frequencyseries",
        "gwexpy/spectrogram",
        "gwexpy/time",
        "gwexpy/timeseries",
        "scripts/audit_gwpy_overrides.py",
        "tests/io/test_csv_txt_contract.py",
        "tests/io/test_gwpy_csv_phase4_compat.py",
        "tests/io/test_gwpy_hdf5_compat.py",
        "tests/io/test_gwpy_override_terminal_io.py",
        "tests/io/test_hdf5_timeseries_family.py",
        "tests/io/test_io_contract.py",
        "tests/io/test_io_docs_contract_sync.py",
        "tests/io/test_reader_start_end_contract.py",
        "tests/io_conformance/test_contract_schema_v3.py",
        "tests/io_conformance/test_read_conformance.py",
        "tests/test_compatibility_fixes.py",
        "tests/test_gwpy_constructor_terminal_compat.py",
        "tests/test_gwpy_override_inventory.py",
        "tests/test_import_order.py",
    } <= set(v023["review_lanes"]["scientific-compatibility"])
    assert v023["s_to_r_allowed_paths"] == [
        "docs/developers/plans/20260902_v0.2.3_gwpy_behavioral_compatibility.md",
        "docs/developers/plans/manifests/audit-manifest-v0.2.3-release-readiness.yaml",
    ]
    assert v023["artifact_prefix"] == "v023-integration-evidence"
    assert v023["protected_refs"] == ["main", "maint/0.2"]
    assert "qualification_profile" not in v023

    v024 = data["releases"]["v0.2.4"]
    assert v024["plan_path"] == (
        "docs/developers/plans/20260926_v0.2.4_release_plan.md"
    )
    assert v024["review_evidence_path"] == (
        "docs/developers/plans/manifests/audit-manifest-v0.2.4-release-readiness.yaml"
    )
    assert v024["review_evidence_schema"] == "gwexpy-v024-review-evidence-v1"
    assert v024["review_base_sha"] == V023_RELEASE_SOURCE
    assert set(v024["review_lanes"]) == {
        "scientific-data-model",
        "documentation",
        "release-security",
    }
    assert v024["review_lanes"]["scientific-data-model"] == [
        "gwexpy",
        "tests/io",
    ]
    assert v024["s_to_r_allowed_paths"] == [
        "docs/developers/plans/20260926_v0.2.4_release_plan.md",
        "docs/developers/plans/manifests/audit-manifest-v0.2.4-release-readiness.yaml",
    ]
    assert v024["artifact_prefix"] == "v024-integration-evidence"
    assert v024["protected_refs"] == ["main", "maint/0.2"]

    v025 = data["releases"]["v0.2.5"]
    assert v025["review_base_sha"] == "522e52a082925da4dd37966d82a7616bdd2a5248"
    assert v025["review_evidence_schema"] == "gwexpy-v025-review-evidence-v2"
    assert v025["review_lanes"]["scientific-data-model"] == [
        "benchmarks",
        "gwexpy",
        "tests/io",
        "tests/test_gwpy4_proxy_contract.py",
        "tests/test_gwpy_override_inventory.py",
        "tests/test_verify_spectrogram_extra.py",
        "tests/timeseries/test_gwf_parallel_contract.py",
        "tests/timeseries/test_hdf5_exact_t0.py",
    ]
    assert v025["artifact_prefix"] == "v025-integration-evidence"
    assert v025["protected_refs"] == ["main", "maint/0.2"]
    release_validator = load_release_validator()
    evidence_bytes = V024_MANIFEST.read_bytes()
    if evidence_bytes == release_validator.V024_EMPTY_REVIEW_EVIDENCE_PLACEHOLDER:
        # A reviewed source S must remain an exact empty placeholder with no
        # completion checkboxes pre-checked.
        plan = V024_PLAN.read_text(encoding="utf-8")
        assert "75d3d1a89ebc8942af1f3228152fea99d2d3420e" in plan
        assert "Release decision: **HOLD**" in plan
        assert "- [ ]" in plan
        assert "- [x]" not in plan
    else:
        # A source R is valid only when its populated evidence validates at S
        # and the S-to-R delta contains only the allowed checkbox transitions.
        # Once published, read the release contract, evidence, and plan from
        # the peeled tag tree so later main commits cannot rewrite approval.
        source_sha = _v024_review_revision(_candidate_revision())
        source_contract = json.loads(
            _git_file_at_revision(source_sha, "scripts/ci/release_contracts.json")
        )
        assert data["releases"]["v0.2.4"] == source_contract["releases"]["v0.2.4"]
        evidence_path = str(v024["review_evidence_path"])
        assert evidence_bytes == _git_file_at_revision(source_sha, evidence_path)
        plan_path = str(v024["plan_path"])
        plan = _git_file_at_revision(source_sha, plan_path).decode("utf-8")
        assert "75d3d1a89ebc8942af1f3228152fea99d2d3420e" in plan
        assert "Release decision: **HOLD**" in plan
        reviewed_commit = release_validator.validate_review_evidence(
            ROOT,
            V024_MANIFEST,
            source_sha,
            expected_tag="v0.2.4",
        )
        assert reviewed_commit != source_sha


def test_v023_contract_and_readiness_evidence_match_published_source() -> None:
    """Freeze v0.2.3 approval scope and evidence to the immutable tag source."""
    if not _git_commit_available(V023_RELEASE_SOURCE):
        pytest.fail("peeled v0.2.3 source is required to verify historical evidence")

    published_contract = subprocess.run(
        ["git", "show", f"{V023_RELEASE_SOURCE}:scripts/ci/release_contracts.json"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    current_contract = json.loads(CONTRACTS_PATH.read_text(encoding="utf-8"))
    tag_contract = json.loads(published_contract.stdout)
    assert current_contract["releases"]["v0.2.3"] == tag_contract["releases"]["v0.2.3"]
    assert "v0.2.4" in current_contract["releases"]

    published_evidence = subprocess.run(
        [
            "git",
            "show",
            f"{V023_RELEASE_SOURCE}:docs/developers/plans/manifests/audit-manifest-v0.2.3-release-readiness.yaml",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    assert V023_MANIFEST.read_bytes() == published_evidence.stdout


@pytest.mark.parametrize(
    ("tag", "expected_path"),
    [
        (
            "v0.2.2",
            "docs/developers/plans/manifests/audit-manifest-v0.2.2-release-readiness.yaml",
        ),
        (
            "v0.2.3",
            "docs/developers/plans/manifests/audit-manifest-v0.2.3-release-readiness.yaml",
        ),
        (
            "v0.2.4",
            "docs/developers/plans/manifests/audit-manifest-v0.2.4-release-readiness.yaml",
        ),
    ],
)
def test_release_contract_cli_prints_canonical_review_evidence_path(
    tag: str, expected_path: str
) -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(LOADER_PATH),
            "--review-evidence-path",
            tag,
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == expected_path


def test_v024_review_lanes_cover_every_change_since_peeled_v023_source() -> None:
    if not _git_commit_available(V023_RELEASE_SOURCE):
        pytest.fail(
            "peeled v0.2.3 source is unavailable; review coverage requires full history"
        )
    if not _git_commit_available(V024_RELEASE_SOURCE):
        pytest.fail("peeled v0.2.4 source is unavailable; full history is required")
    candidate = _v024_review_revision(_candidate_revision())
    assert candidate == V024_RELEASE_SOURCE
    changed_paths = _changed_paths_between(ROOT, V023_RELEASE_SOURCE, candidate)
    contracts = json.loads(CONTRACTS_PATH.read_text(encoding="utf-8"))
    lanes = contracts["releases"]["v0.2.4"]["review_lanes"]
    scope = {path for paths in lanes.values() for path in paths}
    uncovered = sorted(
        path for path in changed_paths if not _review_scope_covers(path, scope)
    )
    assert uncovered == []


def test_v025_review_lanes_cover_every_change_since_peeled_v024_source() -> None:
    source = V024_RELEASE_SOURCE
    if not _git_commit_available(source):
        pytest.fail("peeled v0.2.4 source is unavailable; full history is required")
    candidate = V025_RELEASE_SOURCE
    if not _git_commit_available(candidate):
        pytest.fail("peeled v0.2.5 source is unavailable; full history is required")
    changed_paths = _changed_paths_between(ROOT, source, candidate)
    contracts = json.loads(
        _git_file_at_revision(candidate, "scripts/ci/release_contracts.json")
    )
    lanes = contracts["releases"]["v0.2.5"]["review_lanes"]
    scope = {path for paths in lanes.values() for path in paths}
    assert (
        sorted(path for path in changed_paths if not _review_scope_covers(path, scope))
        == []
    )


def test_v024_review_coverage_checks_both_rename_paths_and_rejects_new_scope(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "coverage-repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.name", "Release Test")
    git(repo, "config", "user.email", "release-test@example.invalid")
    old_path = repo / "covered" / "old.txt"
    old_path.parent.mkdir()
    old_path.write_text("old path\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "baseline")
    base = git(repo, "rev-parse", "HEAD")
    new_path = repo / "uncovered" / "new.txt"
    new_path.parent.mkdir()
    git(repo, "mv", "covered/old.txt", "uncovered/new.txt")
    git(repo, "commit", "-am", "rename across review scopes")
    candidate = git(repo, "rev-parse", "HEAD")

    validator = load_review_validator()
    assert validator.changed_paths_between(repo, base, candidate) == {
        "covered/old.txt",
        "uncovered/new.txt",
    }
    contract = {
        "review_base_sha": base,
        "review_lanes": {"science": ["covered"]},
    }
    with pytest.raises(
        validator.ReleaseReviewEvidenceError,
        match="uncovered/new.txt",
    ):
        validator.validate_review_scope_coverage(repo, candidate, contract)


def test_v023_plan_limits_hdf5_private_augmentation_to_named_markers() -> None:
    plan = V023_PLAN.read_text(encoding="utf-8")

    for marker in (
        "`_gwexpy_sidecar_json_v1`",
        "`_gwexpy_sidecar_json_v2`",
        "dataset の `epoch` attribute",
    ):
        assert marker in plan
    assert (
        "これら以外の dataset/group topology、logical path、native attributes "
        "は、GWpy oracle と一致させる。"
    ) in plan


def test_v023_review_lanes_cover_every_fixed_base_candidate_change() -> None:
    if not _git_commit_available(V023_IMPLEMENTATION_BASE):
        pytest.fail(
            "fixed v0.2.3 implementation base is unavailable; "
            "the authoritative review-scope gate requires fetch-depth: 0"
        )
    candidate = _v023_review_revision(_candidate_revision())
    changed_paths = _changed_paths_between(ROOT, V023_IMPLEMENTATION_BASE, candidate)
    contracts = json.loads(CONTRACTS_PATH.read_text(encoding="utf-8"))
    lanes = contracts["releases"]["v0.2.3"]["review_lanes"]
    scope = {path for paths in lanes.values() for path in paths}

    uncovered = sorted(
        path for path in changed_paths if not _review_scope_covers(path, scope)
    )
    assert uncovered == []


def test_v023_signoff_report_is_in_all_same_candidate_review_lanes() -> None:
    contracts = json.loads(CONTRACTS_PATH.read_text(encoding="utf-8"))
    lanes = contracts["releases"]["v0.2.3"]["review_lanes"]
    signoff_report = (
        "docs/developers/reports/"
        "report_v0.2.3_human_scientific_data_model_signoff_20260903.md"
    )

    assert {lane for lane, paths in lanes.items() if signoff_report in paths} == {
        "data-model",
        "release-security",
        "scientific-compatibility",
    }


def test_review_scope_diff_preserves_both_paths_of_a_rename(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*arguments: str) -> str:
        result = subprocess.run(
            ["git", *arguments],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    git("init", "-q")
    git("config", "user.name", "Qualification Test")
    git("config", "user.email", "qualification@example.invalid")
    old_path = repo / "outside-scope.txt"
    old_path.write_text("same content\n", encoding="utf-8")
    git("add", "--all")
    git("commit", "-q", "-m", "base")
    base = git("rev-parse", "HEAD")

    new_path = repo / "covered" / "inside-scope.txt"
    new_path.parent.mkdir()
    old_path.rename(new_path)
    git("add", "--all")
    git("commit", "-q", "-m", "rename")

    changed_paths = _changed_paths_between(repo, base, "HEAD")

    assert changed_paths == {"outside-scope.txt", "covered/inside-scope.txt"}
    assert sorted(
        path for path in changed_paths if not _review_scope_covers(path, {"covered"})
    ) == ["outside-scope.txt"]


def test_review_scope_diff_preserves_newlines_in_paths(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*arguments: str) -> str:
        result = subprocess.run(
            ["git", *arguments],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    git("init", "-q")
    git("config", "user.name", "Qualification Test")
    git("config", "user.email", "qualification@example.invalid")
    git("commit", "-q", "--allow-empty", "-m", "base")
    base = git("rev-parse", "HEAD")

    changed_path = "covered/line\nbreak.txt"
    path = repo / changed_path
    path.parent.mkdir()
    path.write_text("content\n", encoding="utf-8")
    git("add", "--all")
    git("commit", "-q", "-m", "newline path")

    assert _changed_paths_between(repo, base, "HEAD") == {changed_path}


def test_release_contract_loader_rejects_unknown_tags() -> None:
    contracts = load_contract_module()

    with pytest.raises(contracts.ReleaseContractError, match="unsupported release tag"):
        contracts.release_contract("v0.1.15")


def _synthetic_promotion_document() -> dict[str, object]:
    base = json.loads(CONTRACTS_PATH.read_text(encoding="utf-8"))["releases"]["v0.2.5"]
    base.pop("review_base_sha", None)
    base["tagger_date_policy"] = "independent"
    base["source_metadata_date_policy"] = "independent"
    base["publication_tip_policy"] = "qualified_candidate_ancestor"
    return {
        "schema": "gwexpy-release-contracts-v1",
        "releases": {
            "v0.2.6": {
                **base,
                "promotion": json.loads(PROMOTION_FIXTURE.read_text(encoding="utf-8"))[
                    "promotion"
                ],
            }
        },
    }


def _load_synthetic_promotion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, promotion: object
):
    contracts = load_contract_module()
    data = _synthetic_promotion_document()
    data["releases"]["v0.2.6"]["promotion"] = promotion
    modified = tmp_path / "release_contracts.json"
    modified.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(contracts, "CONTRACT_PATH", modified)
    return contracts


def test_optional_promotion_contract_is_valid_and_fully_mapped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    contracts = _load_synthetic_promotion(
        monkeypatch,
        tmp_path,
        json.loads(PROMOTION_FIXTURE.read_text(encoding="utf-8"))["promotion"],
    )

    promotion = contracts.release_contract("v0.2.6")["promotion"]
    assert promotion["schema"] == "gwexpy-release-promotion-contract-v2"
    assert promotion["workflow_path"] == ".github/workflows/publish-release.yml"
    assert promotion["release_go"]["issue_number"] > 0
    assert promotion["release_go"]["owner_login"] == "release-owner"
    assert promotion["source_approval"] == {
        "format": "GWEXPY-SOURCE-APPROVAL-v1",
        "approver": "source-approver",
    }
    assert promotion["artifact_retention"] == {
        "configured_retention_days": 90,
        "expires_at_after_run_started_at_seconds": 90 * 24 * 60 * 60,
        "expires_at_after_created_at_seconds": (90 * 24 * 60 * 60) - (60 * 60),
    }
    assert promotion["qualification_profile"] == "gwexpy-standard-v1"
    assert promotion["required_jobs"] == [
        "build",
        "cross_format_io",
        "cross_format_io_evidence",
        "diaggui_qualification",
        "diaggui_qualification_evidence",
        "evidence",
        "qualification_evidence",
        "qualify",
        "smoke",
        "verify",
    ]
    assert promotion["evidence_schema_ids"] == [
        "gwexpy-cross-format-io-evidence-v1",
        "gwexpy-diaggui-qualification-evidence-v1",
        "gwexpy-integration-evidence-v1",
        "gwexpy-qualification-evidence-v1",
    ]


def test_v026_rejects_legacy_promotion_contract_schema(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    legacy = json.loads(LEGACY_PROMOTION_FIXTURE.read_text(encoding="utf-8"))[
        "promotion"
    ]
    contracts = _load_synthetic_promotion(monkeypatch, tmp_path, legacy)

    with pytest.raises(
        contracts.ReleaseContractError, match="invalid promotion contract for v0.2.6"
    ):
        contracts.release_contract("v0.2.6")


def test_future_contracts_must_select_date_and_publication_tip_policies(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    contracts = load_contract_module()
    document = json.loads(CONTRACTS_PATH.read_text(encoding="utf-8"))
    future = dict(document["releases"]["v0.2.6"])
    future.pop("review_base_sha")
    future.pop("recovery_dispatch_ref")
    future["review_base_sha"] = "a" * 40
    future["review_evidence_schema"] = "gwexpy-v027-review-evidence-v2"
    future["protected_refs"] = ["main"]
    future["tagger_date_policy"] = "independent"
    future["source_metadata_date_policy"] = "independent"
    future["publication_tip_policy"] = "qualified_candidate_ancestor"
    document["releases"] = {"v0.2.7": future}
    contract_path = tmp_path / "future-release-contracts.json"
    contract_path.write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setattr(contracts, "CONTRACT_PATH", contract_path)

    assert contracts.release_policies("v0.2.7") == {
        "tagger_date_policy": "independent",
        "source_metadata_date_policy": "independent",
        "publication_tip_policy": "qualified_candidate_ancestor",
        "recovery_dispatch_ref": None,
    }

    promotion = future.pop("promotion")
    contract_path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(
        contracts.ReleaseContractError,
        match="requires a promotion contract for qualified-candidate publication",
    ):
        contracts.release_contract("v0.2.7")
    future["promotion"] = promotion

    future["tagger_date_policy"] = "must_match_metadata"
    future["source_metadata_date_policy"] = "consistent"
    future["publication_tip_policy"] = "exact_tip"
    contract_path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(
        contracts.ReleaseContractError,
        match="must decouple source dates, tag dates, and qualified branch tips",
    ):
        contracts.release_contract("v0.2.7")

    future["tagger_date_policy"] = "independent"
    future["source_metadata_date_policy"] = "independent"
    future["publication_tip_policy"] = "qualified_candidate_ancestor"
    future.pop("tagger_date_policy")
    future.pop("source_metadata_date_policy")
    future.pop("publication_tip_policy")
    contract_path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(
        contracts.ReleaseContractError, match="requires an explicit publication policy"
    ):
        contracts.release_contract("v0.2.7")


def test_existing_release_contracts_remain_legacy_and_unchanged() -> None:
    contracts = load_contract_module()
    values = contracts._load_contracts()
    expected = json.loads(CONTRACTS_PATH.read_text(encoding="utf-8"))["releases"]
    assert values == expected
    assert set(values) == {
        "v0.1.13",
        "v0.1.14",
        "v0.2.0",
        "v0.2.2",
        "v0.2.3",
        "v0.2.4",
        "v0.2.5",
        "v0.2.6",
        "v0.2.7",
        "v0.2.8",
        "v0.2.9",
        "v0.2.10",
        "v0.2.11",
        "v0.2.12",
    }
    legacy_releases = {
        tag: contract
        for tag, contract in values.items()
        if tag
        not in {"v0.2.6", "v0.2.7", "v0.2.8", "v0.2.9", "v0.2.10", "v0.2.11", "v0.2.12"}
    }
    assert all("promotion" not in contract for contract in legacy_releases.values())
    assert all(
        key not in contract
        for tag, contract in values.items()
        if tag
        not in {"v0.2.6", "v0.2.7", "v0.2.8", "v0.2.9", "v0.2.10", "v0.2.11", "v0.2.12"}
        for key in (
            "tagger_date_policy",
            "source_metadata_date_policy",
            "publication_tip_policy",
            "recovery_dispatch_ref",
        )
    )
    assert (
        values["v0.2.5"]["review_evidence_schema"] == "gwexpy-v025-review-evidence-v2"
    )
    assert "promotion" in values["v0.2.6"]


def test_v027_registered_contract_and_source_or_candidate_readiness_are_operational() -> (
    None
):
    contracts = load_contract_module()
    contract = contracts.release_contract("v0.2.7")
    plan_path = ROOT / contract["plan_path"]
    evidence_path = ROOT / contract["review_evidence_path"]

    assert contract["review_base_sha"] == "a1ff8e2f18ef4e599727d6df6fdff61fce7019bd"
    assert contract["protected_refs"] == ["main"]
    assert contract["review_evidence_schema"] == "gwexpy-v027-review-evidence-v2"
    assert contract["payload_schema"] == "gwexpy-v027-release-payload-v1"
    assert (
        contract["integration_evidence_schema"] == "gwexpy-v027-integration-evidence-v1"
    )
    assert contract["artifact_prefix"] == "v027-integration-evidence"
    assert "recovery_dispatch_ref" not in contract
    assert contract["promotion"]["release_go"] == {
        "issue_number": 844,
        "owner_login": "tatsuki-washimi",
    }
    expected_promotion = load_contract_module().release_contract("v0.2.6")["promotion"]
    expected_promotion["release_go"] = {
        "issue_number": 844,
        "owner_login": "tatsuki-washimi",
    }
    assert contract["promotion"] == expected_promotion
    assert contract["promotion"]["source_approval"] == {
        "format": "GWEXPY-SOURCE-APPROVAL-v2",
        "approver": "tatsuki-washimi",
    }
    assert contract["promotion"]["qualification_profile"] == "gwexpy-standard-v1"
    assert (
        contract["promotion"]["artifact_retention"]["configured_retention_days"] == 90
    )
    assert contract["tagger_date_policy"] == "independent"
    assert contract["source_metadata_date_policy"] == "independent"
    assert contract["publication_tip_policy"] == "qualified_candidate_ancestor"
    assert contract["s_to_r_allowed_paths"] == sorted(
        [contract["plan_path"], contract["review_evidence_path"]]
    )
    assert plan_path.is_file()
    validator = load_release_validator()
    plan_checkboxes = re.findall(
        r"^- \[([ xX])\]", plan_path.read_text(encoding="utf-8"), re.MULTILINE
    )
    assert plan_checkboxes
    expected_placeholder = validator._v027_empty_review_evidence_placeholder(
        contract["review_base_sha"]
    )
    if evidence_path.read_bytes() == expected_placeholder:
        # Source S is deliberately unapproved and leaves every preparation
        # checklist item open.
        assert set(plan_checkboxes) == {" "}
    else:
        # Candidate R must carry valid candidate-phase evidence bound to S and
        # may complete only the first four preparation steps.
        review_validator = load_review_validator()
        review = review_validator.validate_review_evidence(
            evidence_path,
            None,
            set(contract["review_lanes"]),
            ROOT,
            expected_tag="v0.2.7",
            phase="candidate",
        )
        reviewed = review["source_sha"]
        candidate = _v027_review_revision(_candidate_revision())
        reviewed_plan = subprocess.check_output(
            ["git", "show", f"{reviewed}:{contract['plan_path']}"],
            cwd=ROOT,
            text=True,
        )
        reviewed_checkboxes = re.findall(r"^- \[([ xX])\]", reviewed_plan, re.MULTILINE)
        assert reviewed_checkboxes == [" "] * 8
        validator.validate_s_to_r(ROOT, reviewed, candidate, expected_tag="v0.2.7")
        assert plan_checkboxes == ["x"] * 4 + [" "] * 4


def test_v027_review_lanes_cover_all_changes_from_frozen_review_base() -> None:
    contracts = load_contract_module()
    contract = contracts.release_contract("v0.2.7")
    candidate = _v027_review_revision(_candidate_revision())
    ancestry = subprocess.run(
        [
            "git",
            "merge-base",
            "--is-ancestor",
            contract["review_base_sha"],
            candidate,
        ],
        cwd=ROOT,
        check=False,
    )
    assert ancestry.returncode == 0, "v0.2.7 Review Base must precede current source"
    changed_paths = _changed_paths_between(ROOT, contract["review_base_sha"], candidate)
    scope = {path for paths in contract["review_lanes"].values() for path in paths}

    uncovered = sorted(
        path for path in changed_paths if not _review_scope_covers(path, scope)
    )

    assert not uncovered, f"v0.2.7 review lanes omit changed paths: {uncovered}"


def test_v027_operational_files_pass_registered_s_to_r_transition(
    tmp_path: Path,
) -> None:
    contract = load_contract_module().release_contract("v0.2.7")
    validator = load_release_validator()
    repo = tmp_path / "v027-operational-transition"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.name", "Release Test")
    git(repo, "config", "user.email", "release-test@example.invalid")

    evidence_document = yaml.safe_load(
        (ROOT / contract["review_evidence_path"]).read_text(encoding="utf-8")
    )
    review = json.loads(evidence_document["review_evidence_json"])
    reviewed_source = review["source_sha"] or _candidate_revision()
    for field in ("plan_path", "review_evidence_path"):
        relative = contract[field]
        target = repo / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        source_bytes = subprocess.check_output(
            ["git", "show", f"{reviewed_source}:{relative}"],
            cwd=ROOT,
        )
        target.write_bytes(source_bytes)

    git(repo, "add", contract["plan_path"], contract["review_evidence_path"])
    git(repo, "commit", "-m", "S: registered v0.2.7 operational files")
    reviewed = git(repo, "rev-parse", "HEAD")

    plan = repo / contract["plan_path"]
    plan.write_text(
        plan.read_text(encoding="utf-8").replace("- [ ]", "- [x]", 1),
        encoding="utf-8",
    )
    evidence = repo / contract["review_evidence_path"]
    evidence.write_text(
        'review_evidence_json: |\n  {"schema":"gwexpy-v027-review-evidence-v2"}\n',
        encoding="utf-8",
    )
    git(repo, "add", contract["plan_path"], contract["review_evidence_path"])
    git(repo, "commit", "-m", "R: populate coordinator-owned evidence")
    source = git(repo, "rev-parse", "HEAD")

    validator.validate_s_to_r(repo, reviewed, source, expected_tag="v0.2.7")


def test_v026_uses_platform_independent_review_and_approval_contract() -> None:
    contract = load_contract_module().release_contract("v0.2.6")

    assert contract["review_evidence_schema"] == "gwexpy-v026-review-evidence-v2"
    assert contract["promotion"]["source_approval"] == {
        "format": "GWEXPY-SOURCE-APPROVAL-v2",
        "approver": "tatsuki-washimi",
    }
    assert contract["promotion"]["schema"] == "gwexpy-release-promotion-contract-v2"
    assert contract["tagger_date_policy"] == "independent"
    assert contract["source_metadata_date_policy"] == "independent"
    assert contract["publication_tip_policy"] == "qualified_candidate_ancestor"
    assert contract["recovery_dispatch_ref"] == (
        "refs/tags/v0.2.6-recovery-control-release-readback"
    )
    assert contract["promotion"]["artifact_retention"] == {
        "configured_retention_days": 90,
        "expires_at_after_run_started_at_seconds": 90 * 24 * 60 * 60,
        "expires_at_after_created_at_seconds": (90 * 24 * 60 * 60) - (60 * 60),
    }
    assert set(contract["review_lanes"]) == {
        "documentation",
        "release-security",
        "scientific-data-model",
    }
    assert (
        "tests/test_v026_review_evidence_v2.py"
        in contract["review_lanes"]["release-security"]
    )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.pop("workflow_path"),
        lambda p: p.pop("artifact_retention"),
        lambda p: p["artifact_retention"].update(
            expires_at_after_run_started_at_seconds=1
        ),
        lambda p: p["artifact_retention"].update(
            expires_at_after_created_at_seconds=7772401
        ),
        lambda p: p["artifact_retention"].update(configured_retention_days=91),
        lambda p: p["artifact_retention"].update(configured_retention_days=True),
        lambda p: p["artifact_retention"].update(unexpected=1),
        lambda p: p["release_go"].update(issue_number=0),
        lambda p: p["release_go"].update(issue_number="42"),
        lambda p: p["release_go"].update(owner_login="Bad Login"),
        lambda p: p.update(required_jobs=["build", "qualification", "evidence"]),
        lambda p: p.update(required_jobs=["build", "build", "evidence"]),
        lambda p: p.update(workflow_path=".github/workflows/other.yml"),
        lambda p: p["artifact_naming"].update(
            manifest_prefix="alternate-promotion-manifest-"
        ),
        lambda p: p["artifact_naming"].update(payload_prefix="candidate-payload-"),
        lambda p: p.update(qualification_profile="unknown-profile"),
        lambda p: p.update(evidence_schema_ids=[]),
        lambda p: p.update(evidence_schema_ids=["unknown-schema"]),
        lambda p: p.update(qualification_profiles={}),
        lambda p: p["qualification_profiles"]["gwexpy-standard-v1"].update(
            required_jobs=["build", "evidence"]
        ),
        lambda p: (
            p.update(required_jobs=["build", "evidence"]),
            p["qualification_profiles"]["gwexpy-standard-v1"].update(
                required_jobs=["build", "evidence"]
            ),
        ),
        lambda p: p["evidence_schemas"].update({"unexpected": "schema-v1"}),
    ],
)
def test_promotion_contract_rejects_invalid_or_incomplete_mapping(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mutate
) -> None:
    promotion = json.loads(PROMOTION_FIXTURE.read_text(encoding="utf-8"))["promotion"]
    mutate(promotion)
    contracts = _load_synthetic_promotion(monkeypatch, tmp_path, promotion)
    with pytest.raises(contracts.ReleaseContractError):
        contracts.release_contract("v0.2.6")


def test_release_contract_loader_rejects_unknown_schema(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    contracts = load_contract_module()
    data = json.loads(CONTRACTS_PATH.read_text(encoding="utf-8"))
    data["schema"] = "gwexpy-release-contracts-v2"
    modified = tmp_path / "release_contracts.json"
    modified.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(contracts, "CONTRACT_PATH", modified)

    with pytest.raises(
        contracts.ReleaseContractError, match="invalid release contracts"
    ):
        contracts.release_contract("v0.1.14")


def test_release_contract_loader_returns_defensive_values() -> None:
    contracts = load_contract_module()
    first = contracts.release_contract("v0.1.13")
    first["s_to_r_allowed_paths"].append("unexpected")

    second = contracts.release_contract("v0.1.13")
    assert "unexpected" not in second["s_to_r_allowed_paths"]


def test_release_contract_loader_rejects_unsafe_artifact_prefix(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    contracts = load_contract_module()
    data = json.loads(CONTRACTS_PATH.read_text(encoding="utf-8"))
    data["releases"]["v0.1.14"]["artifact_prefix"] = "safe\nartifact_prefix=untrusted"
    modified = tmp_path / "release_contracts.json"
    modified.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(contracts, "CONTRACT_PATH", modified)

    with pytest.raises(contracts.ReleaseContractError, match="artifact_prefix"):
        contracts.release_contract("v0.1.14")


@pytest.mark.parametrize(
    "protected_refs",
    [
        ["main"],
        ["main", "main"],
        ["main", "maint/0.2", "maint/0.1"],
        ["main", "../maint/0.2"],
        ["main", "refs/heads/maint/0.2"],
        ["main", "main//evil"],
        ["main", ".hidden"],
        ["main", "main/.hidden"],
        ["main", "main/foo.lock"],
        ["main", "maint/\x00evil"],
        ["main", 2],
    ],
)
def test_release_contract_loader_rejects_invalid_protected_refs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    protected_refs: list[object],
) -> None:
    contracts = load_contract_module()
    data = json.loads(CONTRACTS_PATH.read_text(encoding="utf-8"))
    data["releases"]["v0.1.14"]["protected_refs"] = protected_refs
    modified = tmp_path / "release_contracts.json"
    modified.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(contracts, "CONTRACT_PATH", modified)

    with pytest.raises(contracts.ReleaseContractError, match="protected refs"):
        contracts.release_contract("v0.1.14")


def test_release_contract_loader_rejects_branch_checkout_shorthand(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repo = tmp_path / "checkout-history"
    repo.mkdir()
    for args in (
        ("init", "-b", "main"),
        ("config", "user.name", "Release Test"),
        ("config", "user.email", "release-test@example.invalid"),
        ("commit", "--allow-empty", "-m", "initial"),
        ("branch", "previous"),
        ("checkout", "previous"),
        ("checkout", "main"),
    ):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

    contracts = load_contract_module()
    data = json.loads(CONTRACTS_PATH.read_text(encoding="utf-8"))
    data["releases"]["v0.1.14"]["protected_refs"] = ["@{-1}", "main"]
    modified = tmp_path / "release_contracts.json"
    modified.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(contracts, "CONTRACT_PATH", modified)
    monkeypatch.chdir(repo)

    with pytest.raises(contracts.ReleaseContractError, match="protected refs"):
        contracts.release_contract("v0.1.14")


def test_v026_rejects_the_superseded_recovery_control_ref() -> None:
    contracts = load_contract_module()
    candidate = contracts.release_contract("v0.2.6")
    candidate["recovery_dispatch_ref"] = "refs/tags/v0.2.6-recovery-control"

    with pytest.raises(
        contracts.ReleaseContractError, match="invalid recovery_dispatch_ref"
    ):
        contracts._validate_contract("v0.2.6", candidate)


def test_v026_rejects_the_superseded_pypi_reconcile_control_ref() -> None:
    contracts = load_contract_module()
    candidate = contracts.release_contract("v0.2.6")
    candidate["recovery_dispatch_ref"] = (
        "refs/tags/v0.2.6-recovery-control-pypi-reconcile"
    )

    with pytest.raises(
        contracts.ReleaseContractError, match="invalid recovery_dispatch_ref"
    ):
        contracts._validate_contract("v0.2.6", candidate)


def test_release_contract_cli_emits_exact_tag_protected_refs() -> None:
    contracts = load_contract_module()

    assert contracts.protected_refs("v0.2.0") == ["main", "maint/0.2"]
    assert contracts.protected_refs("v0.2.2") == ["main", "maint/0.2"]
    assert contracts.protected_refs("v0.2.3") == ["main", "maint/0.2"]


def test_release_contract_cli_emits_v026_publication_policies() -> None:
    result = subprocess.run(
        [sys.executable, str(LOADER_PATH), "--release-policy", "v0.2.6"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout.splitlines() == [
        "tagger_date_policy=independent",
        "source_metadata_date_policy=independent",
        "publication_tip_policy=qualified_candidate_ancestor",
        "recovery_dispatch_ref=refs/tags/v0.2.6-recovery-control-release-readback",
    ]


def test_v0114_manifest_is_a_sanitized_review_evidence_container() -> None:
    assert V0114_MANIFEST.is_file()
    source = V0114_MANIFEST.read_text(encoding="utf-8")

    assert source.count("review_evidence_json:") == 1
    assert source.startswith("review_evidence_json: |\n")
    assert '"schema": "gwexpy-v0114-review-evidence-v1"' in source


def _assert_v023_sanitized_review_evidence_container(path: Path) -> None:
    source = path.read_text(encoding="utf-8")

    assert source.startswith("review_evidence_json: |\n")
    assert all(line.startswith("  ") for line in source.splitlines()[1:] if line)
    payload = json.loads(
        "\n".join(line[2:] for line in source.splitlines()[1:] if line)
    )
    assert isinstance(payload, dict)
    assert set(payload) == {"schema", "entries"}
    assert payload["schema"] == "gwexpy-v023-review-evidence-v1"
    assert isinstance(payload["entries"], list)
    if payload["entries"]:
        validator = load_review_validator()
        validator.validate_review_evidence(
            path,
            None,
            None,
            ROOT,
            expected_tag="v0.2.3",
        )


def test_v023_manifest_is_a_sanitized_review_evidence_container() -> None:
    assert V023_MANIFEST.is_file()

    _assert_v023_sanitized_review_evidence_container(V023_MANIFEST)


def test_v023_manifest_container_accepts_populated_final_state(
    tmp_path: Path,
) -> None:
    contracts = json.loads(CONTRACTS_PATH.read_text(encoding="utf-8"))
    lanes = contracts["releases"]["v0.2.3"]["review_lanes"]
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    entries = []
    for lane, configured_paths in sorted(lanes.items()):
        paths = sorted(set(configured_paths), key=lambda item: item.encode("utf-8"))
        tree = subprocess.run(
            ["git", "ls-tree", "-r", "-z", "--full-tree", commit, "--", *paths],
            cwd=ROOT,
            check=True,
            capture_output=True,
        ).stdout
        entries.append(
            {
                "lane": lane,
                "role": "reviewer",
                "model": "gpt-5.6-terra",
                "effort": "high",
                "reviewed_commit": commit,
                "scope_paths": paths,
                "scope_digest": hashlib.sha256(tree).hexdigest(),
                "verdict": "APPROVED",
                "timestamp_utc": "2026-09-03T00:00:00Z",
                "raw_report_sha256": "b" * 64,
                "finding_ids": [],
            }
        )
    populated = tmp_path / "audit-manifest-v0.2.3-release-readiness.yaml"
    payload = json.dumps(
        {
            "schema": "gwexpy-v023-review-evidence-v1",
            "entries": entries,
        },
        indent=2,
    )
    populated.write_text(
        "review_evidence_json: |\n"
        + "\n".join(f"  {line}" for line in payload.splitlines())
        + "\n",
        encoding="utf-8",
    )
    _assert_v023_sanitized_review_evidence_container(populated)


def test_v023_empty_placeholder_is_rejected_by_executable_review_gate(
    tmp_path: Path,
) -> None:
    validator = load_review_validator()
    placeholder = tmp_path / "audit-manifest-v0.2.3-release-readiness.yaml"
    placeholder.write_text(
        "review_evidence_json: |\n"
        "  {\n"
        '    "schema": "gwexpy-v023-review-evidence-v1",\n'
        '    "entries": []\n'
        "  }\n",
        encoding="utf-8",
    )

    with pytest.raises(
        validator.ReleaseReviewEvidenceError,
        match="exactly one reviewed commit",
    ):
        validator.validate_review_evidence(
            placeholder,
            None,
            None,
            ROOT,
            expected_tag="v0.2.3",
        )


@pytest.mark.parametrize(
    "lane",
    ["data-model", "release-security", "scientific-compatibility"],
)
def test_v023_configured_review_scope_paths_exist_in_source_tree(lane: str) -> None:
    data = json.loads(CONTRACTS_PATH.read_text(encoding="utf-8"))
    paths = data["releases"]["v0.2.3"]["review_lanes"][lane]

    missing = [path for path in paths if not (ROOT / path).exists()]

    assert missing == []


def test_v0211_uses_only_the_protected_maintenance_source() -> None:
    contracts = load_contract_module()
    entry = contracts.release_contract("v0.2.11")
    assert entry["protected_refs"] == ["maint/0.2"]
    assert entry["review_base_sha"] == "d92c8e4e442fe3d187d160a757e6bcbae2af5288"
    assert entry["review_evidence_schema"] == "gwexpy-v0211-review-evidence-v2"
    assert entry["promotion"]["release_go"]["issue_number"] == 1088
    for refs in ([], ["main"], ["main", "maint/0.2"], ["release/v0.2.11-prep"]):
        with pytest.raises(contracts.ReleaseContractError, match="protected refs"):
            contracts._validate_contract("v0.2.11", {**entry, "protected_refs": refs})


def test_v0212_uses_only_the_protected_maintenance_source() -> None:
    contracts = load_contract_module()
    entry = contracts.release_contract("v0.2.12")
    assert entry["protected_refs"] == ["maint/0.2"]
    assert entry["review_base_sha"] == "e681f6ff1ebd4b0fd2bea94b88ce56240c74c599"
    assert entry["review_evidence_schema"] == "gwexpy-v0212-review-evidence-v2"
    assert entry["promotion"]["release_go"]["issue_number"] == 1250
    for refs in ([], ["main"], ["main", "maint/0.2"], ["release/v0.2.12-prep"]):
        with pytest.raises(contracts.ReleaseContractError, match="protected refs"):
            contracts._validate_contract("v0.2.12", {**entry, "protected_refs": refs})
