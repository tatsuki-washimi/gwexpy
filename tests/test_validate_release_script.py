"""Contract tests for the release workflow validator."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "validate_release.py"
CONTRACTS_PATH = SCRIPT_PATH.parent / "ci" / "release_contracts.json"
V023_PLAN_PATH = (
    "docs/developers/plans/20260902_v0.2.3_gwpy_behavioral_compatibility.md"
)
V023_REVIEW_EVIDENCE_PATH = (
    "docs/developers/plans/manifests/audit-manifest-v0.2.3-release-readiness.yaml"
)
V024_PLAN_PATH = "docs/developers/plans/20260926_v0.2.4_release_plan.md"
V024_REVIEW_EVIDENCE_PATH = (
    "docs/developers/plans/manifests/audit-manifest-v0.2.4-release-readiness.yaml"
)
UNRELATED_POST_RELEASE_AUDIT_PATH = (
    "docs/developers/plans/manifests/audit-manifest-v0.2.10-post-release.yaml"
)
V023_EMPTY_REVIEW_EVIDENCE = """\
review_evidence_json: |
  {
    "schema": "gwexpy-v023-review-evidence-v1",
    "entries": []
  }
"""
V023_POPULATED_REVIEW_EVIDENCE = """\
review_evidence_json: |
  {
    "schema": "gwexpy-v023-review-evidence-v1",
    "entries": [
      {
        "lane": "release-security"
      }
    ]
}
"""
V024_EMPTY_REVIEW_EVIDENCE = """\
review_evidence_json: |
  {
    "schema": "gwexpy-v024-review-evidence-v1",
    "entries": [],
    "human_approval": {
      "approver_login": "",
      "role": "",
      "reviewed_commit": "",
      "scope_paths": [],
      "scope_digest": "",
      "timestamp_utc": "",
      "verdict": "",
      "comment_id": 0
    }
  }
"""


def load_validator():
    spec = importlib.util.spec_from_file_location("validate_release", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def git(repo: Path, *args: str, env: dict[str, str] | None = None) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        text=True,
        capture_output=True,
        env=env,
    )
    return result.stdout.strip()


def v023_review_lanes() -> dict[str, list[str]]:
    contracts = json.loads(CONTRACTS_PATH.read_text(encoding="utf-8"))
    return contracts["releases"]["v0.2.3"]["review_lanes"]


def materialize_v023_review_scope(repo: Path) -> None:
    scope_paths = {path for paths in v023_review_lanes().values() for path in paths}
    for path in sorted(scope_paths):
        if path == V023_REVIEW_EVIDENCE_PATH:
            continue
        candidate = repo / path
        if candidate.exists():
            continue
        if any(other.startswith(f"{path}/") for other in scope_paths):
            candidate.mkdir(parents=True)
        else:
            candidate.parent.mkdir(parents=True, exist_ok=True)
            candidate.write_text(f"review scope fixture: {path}\n", encoding="utf-8")


def make_repo(
    tmp_path: Path,
    *,
    version: str = "0.1.13",
    date: str = "2026-07-30",
    maintenance_branch: str | None = "maint/0.1",
) -> Path:
    repo = tmp_path / "release-repo"
    repo.mkdir(parents=True)
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.name", "Release Test")
    git(repo, "config", "user.email", "release-test@example.invalid")
    (repo / "gwexpy").mkdir()
    (repo / "gwexpy" / "_version.py").write_text(
        f'__version__ = "{version}"\n', encoding="utf-8"
    )
    (repo / "CITATION.cff").write_text(
        f"version: {version}\ndate-released: {date}\n", encoding="utf-8"
    )
    (repo / ".zenodo.json").write_text(
        json.dumps({"version": version, "publication_date": date}), encoding="utf-8"
    )
    (repo / "CHANGELOG.md").write_text(f"## [{version}] - {date}\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "release candidate")
    if maintenance_branch is not None:
        git(repo, "branch", maintenance_branch)
    return repo


def make_v023_s_to_r_repo(
    tmp_path: Path,
    *,
    source_manifest: str | None = V023_EMPTY_REVIEW_EVIDENCE,
) -> tuple[Path, Path, Path, str]:
    repo = tmp_path / "review-repo"
    repo.mkdir(parents=True)
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.name", "Release Test")
    git(repo, "config", "user.email", "release-test@example.invalid")
    plan = repo / V023_PLAN_PATH
    manifest = repo / V023_REVIEW_EVIDENCE_PATH
    plan.parent.mkdir(parents=True)
    manifest.parent.mkdir(parents=True)
    plan.write_text("- [ ] coordinator evidence\n", encoding="utf-8")
    if source_manifest is not None:
        manifest.write_text(source_manifest, encoding="utf-8")
    materialize_v023_review_scope(repo)
    git(repo, "add", ".")
    git(repo, "commit", "-m", "S")
    return repo, plan, manifest, git(repo, "rev-parse", "HEAD")


def commit_v023_r(
    repo: Path,
    plan: Path,
    manifest: Path,
    *,
    update_plan: bool = False,
) -> str:
    reviewed_commit = git(repo, "rev-parse", "HEAD")
    if update_plan:
        plan.write_text("- [x] coordinator evidence\n", encoding="utf-8")
    entries = []
    for lane, configured_paths in sorted(v023_review_lanes().items()):
        paths = sorted(set(configured_paths), key=lambda item: item.encode("utf-8"))
        tree = subprocess.run(
            [
                "git",
                "ls-tree",
                "-r",
                "-z",
                "--full-tree",
                reviewed_commit,
                "--",
                *paths,
            ],
            cwd=repo,
            check=True,
            capture_output=True,
        ).stdout
        entries.append(
            {
                "lane": lane,
                "role": "reviewer",
                "model": "gpt-5.6-terra",
                "effort": "high",
                "reviewed_commit": reviewed_commit,
                "scope_paths": paths,
                "scope_digest": hashlib.sha256(tree).hexdigest(),
                "verdict": "APPROVED",
                "timestamp_utc": "2026-09-03T00:00:00Z",
                "raw_report_sha256": hashlib.sha256(
                    f"{lane}-report".encode()
                ).hexdigest(),
                "finding_ids": [],
            }
        )
    payload = json.dumps(
        {
            "schema": "gwexpy-v023-review-evidence-v1",
            "entries": entries,
        },
        indent=2,
    )
    manifest.write_text(
        "review_evidence_json: |\n"
        + "".join(f"  {line}\n" for line in payload.splitlines()),
        encoding="utf-8",
    )
    git(repo, "add", ".")
    git(repo, "commit", "-m", "R")
    return git(repo, "rev-parse", "HEAD")


def make_v024_s_to_r_repo(
    tmp_path: Path,
    *,
    source_manifest: str | None = V024_EMPTY_REVIEW_EVIDENCE,
) -> tuple[Path, Path, Path, str]:
    repo = tmp_path / "v024-review-repo"
    repo.mkdir(parents=True)
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.name", "Release Test")
    git(repo, "config", "user.email", "release-test@example.invalid")
    plan = repo / V024_PLAN_PATH
    manifest = repo / V024_REVIEW_EVIDENCE_PATH
    plan.parent.mkdir(parents=True)
    manifest.parent.mkdir(parents=True)
    plan.write_text(
        "- [ ] candidate review evidence\n- [ ] qualification\n",
        encoding="utf-8",
    )
    if source_manifest is not None:
        manifest.write_text(source_manifest, encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "v0.2.4 source S")
    return repo, plan, manifest, git(repo, "rev-parse", "HEAD")


def commit_v024_r(
    repo: Path,
    plan: Path,
    manifest: Path,
    *,
    update_plan: bool = False,
    extra_file: bool = False,
) -> str:
    if update_plan:
        plan.write_text(
            "- [x] candidate review evidence\n- [x] qualification\n",
            encoding="utf-8",
        )
    manifest.write_text(
        'review_evidence_json: |\n  {"schema": "gwexpy-v024-review-evidence-v1"}\n',
        encoding="utf-8",
    )
    if extra_file:
        (repo / "outside.txt").write_text("not allowed\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "v0.2.4 review evidence R")
    return git(repo, "rev-parse", "HEAD")


def tag_annotated(
    repo: Path, tag: str, date: str = "2026-07-30T12:00:00+00:00"
) -> None:
    env = os.environ | {"GIT_COMMITTER_DATE": date, "GIT_AUTHOR_DATE": date}
    git(repo, "tag", "-a", tag, "-m", tag, env=env)


def test_release_tag_regex_rejects_leading_zeroes():
    validator = load_validator()
    assert validator.is_release_tag("v0.1.12")
    assert not validator.is_release_tag("v01.1.12")
    assert not validator.is_release_tag("v0.1.12-rc1")
    assert not validator.is_release_tag("v0.1")


def test_candidate_mode_resolves_only_full_sha_and_requires_absent_tag(tmp_path: Path):
    validator = load_validator()
    repo = make_repo(tmp_path)
    source_sha = git(repo, "rev-parse", "HEAD")

    result = validator.validate_release(repo, source_sha, "v0.1.13")

    assert result.mode == "candidate"
    assert result.source_sha == source_sha
    assert result.artifact_prefix == "v0113-integration-evidence"
    with pytest.raises(validator.ReleaseValidationError, match="full 40-character"):
        validator.validate_release(repo, "main", "v0.1.13")
    tag_annotated(repo, "v0.1.13")
    with pytest.raises(
        validator.ReleaseValidationError, match="must not already exist"
    ):
        validator.validate_release(repo, source_sha, "v0.1.13")


def test_historical_mode_requires_annotated_tag_peel_and_utc_date(tmp_path: Path):
    validator = load_validator()
    repo = make_repo(tmp_path)
    tag_annotated(repo, "v0.1.13")

    result = validator.validate_release(repo, "v0.1.13", "v0.1.13")

    assert result.mode == "strict"
    assert result.source_sha == git(repo, "rev-parse", "HEAD")

    light_repo = make_repo(tmp_path / "light")
    git(light_repo, "tag", "v0.1.13")
    with pytest.raises(validator.ReleaseValidationError, match="annotated"):
        validator.validate_release(light_repo, "v0.1.13", "v0.1.13")


def test_strict_mode_rejects_tagger_date_mismatch_and_missing_maintenance_branch(
    tmp_path: Path,
):
    validator = load_validator()
    repo = make_repo(tmp_path, version="0.1.13", date="2026-07-30")
    tag_annotated(repo, "v0.1.13", "2026-07-29T23:59:59+00:00")
    with pytest.raises(validator.ReleaseValidationError, match="tagger date"):
        validator.validate_release(repo, "v0.1.13", "v0.1.13")

    repo = make_repo(
        tmp_path / "maintenance", version="0.1.13", maintenance_branch=None
    )
    tag_annotated(repo, "v0.1.13")
    with pytest.raises(validator.ReleaseValidationError, match="maint/0.1"):
        validator.validate_release(repo, "v0.1.13", "v0.1.13")


def test_v026_strict_mode_accepts_independent_tagger_date_and_advanced_tips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    validator = load_validator()
    repo = make_repo(
        tmp_path,
        version="0.2.6",
        date="2026-10-24",
        maintenance_branch="maint/0.2",
    )
    source_sha = git(repo, "rev-parse", "HEAD")
    tag_annotated(repo, "v0.2.6", "2026-10-25T03:00:00+00:00")

    git(repo, "commit", "--allow-empty", "-m", "ordinary protected-branch advance")
    advanced_sha = git(repo, "rev-parse", "HEAD")
    git(repo, "branch", "-f", "maint/0.2", advanced_sha)
    git(repo, "update-ref", "refs/remotes/origin/main", advanced_sha)
    git(repo, "update-ref", "refs/remotes/origin/maint/0.2", advanced_sha)
    git(repo, "checkout", "--detach", source_sha)
    tree = git(repo, "rev-parse", f"{source_sha}^{{tree}}")
    stale_local_tip = git(repo, "commit-tree", tree, "-m", "stale local branch tip")
    git(repo, "branch", "-f", "main", stale_local_tip)
    git(repo, "branch", "-f", "maint/0.2", stale_local_tip)
    monkeypatch.setattr(
        validator, "validate_review_evidence", lambda *a, **k: source_sha
    )

    result = validator.validate_release(
        repo,
        "v0.2.6",
        "v0.2.6",
        review_evidence=repo / "review-evidence.yaml",
    )

    assert result.mode == "strict"
    assert result.source_sha == source_sha
    assert result.metadata_dates == {
        "CITATION.cff": "2026-10-24",
        ".zenodo.json": "2026-10-24",
        "CHANGELOG.md": "2026-10-24",
    }
    assert advanced_sha != source_sha
    assert stale_local_tip != source_sha


def test_v026_strict_mode_accepts_individually_valid_source_metadata_dates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    validator = load_validator()
    repo = make_repo(
        tmp_path,
        version="0.2.6",
        date="2026-10-24",
        maintenance_branch="maint/0.2",
    )
    zenodo = json.loads((repo / ".zenodo.json").read_text(encoding="utf-8"))
    zenodo["publication_date"] = "2026-10-25"
    (repo / ".zenodo.json").write_text(json.dumps(zenodo), encoding="utf-8")
    changelog = (repo / "CHANGELOG.md").read_text(encoding="utf-8")
    (repo / "CHANGELOG.md").write_text(
        changelog.replace("2026-10-24", "2026-10-26"), encoding="utf-8"
    )
    git(repo, "add", ".zenodo.json", "CHANGELOG.md")
    git(repo, "commit", "-m", "independent metadata dates")
    source_sha = git(repo, "rev-parse", "HEAD")
    git(repo, "branch", "-f", "maint/0.2", source_sha)
    tag_annotated(repo, "v0.2.6", "2026-10-25T03:00:00+00:00")
    monkeypatch.setattr(
        validator, "validate_review_evidence", lambda *a, **k: source_sha
    )

    result = validator.validate_release(
        repo,
        "v0.2.6",
        "v0.2.6",
        review_evidence=repo / "review-evidence.yaml",
    )

    assert result.metadata_dates == {
        "CITATION.cff": "2026-10-24",
        ".zenodo.json": "2026-10-25",
        "CHANGELOG.md": "2026-10-26",
    }


def test_v026_strict_mode_rejects_invalid_calendar_date_in_any_source_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    validator = load_validator()
    repo = make_repo(
        tmp_path,
        version="0.2.6",
        date="2026-10-24",
        maintenance_branch="maint/0.2",
    )
    zenodo = json.loads((repo / ".zenodo.json").read_text(encoding="utf-8"))
    zenodo["publication_date"] = "2026-02-30"
    (repo / ".zenodo.json").write_text(json.dumps(zenodo), encoding="utf-8")
    git(repo, "add", ".zenodo.json")
    git(repo, "commit", "-m", "invalid metadata calendar date")
    source_sha = git(repo, "rev-parse", "HEAD")
    git(repo, "branch", "-f", "maint/0.2", source_sha)
    tag_annotated(repo, "v0.2.6", "2026-10-25T03:00:00+00:00")
    monkeypatch.setattr(
        validator, "validate_review_evidence", lambda *a, **k: source_sha
    )

    with pytest.raises(
        validator.ReleaseValidationError,
        match=r"\.zenodo\.json release date is invalid: 2026-02-30",
    ):
        validator.validate_release(
            repo,
            "v0.2.6",
            "v0.2.6",
            review_evidence=repo / "review-evidence.yaml",
        )


def test_historical_contract_keeps_source_metadata_dates_consistent(
    tmp_path: Path,
):
    validator = load_validator()
    repo = make_repo(
        tmp_path,
        version="0.1.13",
        date="2026-10-24",
        maintenance_branch="maint/0.1",
    )
    zenodo = json.loads((repo / ".zenodo.json").read_text(encoding="utf-8"))
    zenodo["publication_date"] = "2026-10-25"
    (repo / ".zenodo.json").write_text(json.dumps(zenodo), encoding="utf-8")
    git(repo, "add", ".zenodo.json")
    git(repo, "commit", "-m", "historical metadata date mismatch")
    source_sha = git(repo, "rev-parse", "HEAD")
    git(repo, "branch", "-f", "maint/0.1", source_sha)
    tag_annotated(repo, "v0.1.13", "2026-10-24T03:00:00+00:00")

    with pytest.raises(validator.ReleaseValidationError, match="release dates differ"):
        validator.validate_release(repo, "v0.1.13", "v0.1.13")


def test_v026_strict_mode_rejects_a_protected_branch_without_candidate_ancestry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    validator = load_validator()
    repo = make_repo(
        tmp_path,
        version="0.2.6",
        date="2026-10-24",
        maintenance_branch="maint/0.2",
    )
    source_sha = git(repo, "rev-parse", "HEAD")
    tag_annotated(repo, "v0.2.6", "2026-10-25T03:00:00+00:00")
    tree = git(repo, "rev-parse", f"{source_sha}^{{tree}}")
    unrelated = git(repo, "commit-tree", tree, "-m", "unrelated history")
    git(repo, "branch", "-f", "maint/0.2", unrelated)
    git(repo, "update-ref", "refs/remotes/origin/main", source_sha)
    git(repo, "update-ref", "refs/remotes/origin/maint/0.2", unrelated)
    monkeypatch.setattr(
        validator, "validate_review_evidence", lambda *a, **k: source_sha
    )

    with pytest.raises(
        validator.ReleaseValidationError, match="not an ancestor of maint/0.2"
    ):
        validator.validate_release(
            repo,
            "v0.2.6",
            "v0.2.6",
            review_evidence=repo / "review-evidence.yaml",
        )


def test_duplicate_changelog_release_heading_is_rejected(tmp_path: Path):
    """Two headings for one version must fail, not resolve to the first.

    ``tools/gen_release_notes.py`` refuses to generate from a duplicated
    heading. A first-match read here would let the validator pass on a tree
    whose release notes cannot be produced, splitting the two contracts.
    """
    validator = load_validator()
    repo = make_repo(tmp_path)
    changelog = repo / "CHANGELOG.md"
    changelog.write_text(
        "## [0.1.13] - 2026-07-30\n\nfirst\n\n## [0.1.13] - 2026-07-31\n\nsecond\n",
        encoding="utf-8",
    )
    git(repo, "commit", "-am", "duplicate heading")
    source_sha = git(repo, "rev-parse", "HEAD")

    with pytest.raises(validator.ReleaseValidationError, match="2 release headings"):
        validator.validate_release(repo, source_sha, "v0.1.13")


@pytest.mark.parametrize(
    ("field", "duplicate_line"),
    [("version", "version: 0.1.99"), ("date-released", "date-released: 2026-01-01")],
)
def test_duplicate_citation_cff_field_is_rejected(
    tmp_path: Path, field: str, duplicate_line: str
):
    """A duplicated top-level CFF field is ambiguous release metadata.

    Reading only the first occurrence would let a stale second value ship in
    the published citation record while validation reports success.
    """
    validator = load_validator()
    repo = make_repo(tmp_path / field)
    citation = repo / "CITATION.cff"
    citation.write_text(
        citation.read_text(encoding="utf-8") + f"{duplicate_line}\n", encoding="utf-8"
    )
    git(repo, "commit", "-am", f"duplicate {field}")
    source_sha = git(repo, "rev-parse", "HEAD")

    with pytest.raises(
        validator.ReleaseValidationError, match=f"2 top-level '{field}' fields"
    ):
        validator.validate_release(repo, source_sha, "v0.1.13")


def test_frozen_tip_requires_both_fetched_remote_branches_at_source_sha(tmp_path: Path):
    validator = load_validator()
    repo = make_repo(tmp_path, version="0.1.13")
    source_sha = git(repo, "rev-parse", "HEAD")

    with pytest.raises(validator.ReleaseValidationError, match="origin/main"):
        validator.validate_frozen_tip(repo, source_sha)

    git(repo, "update-ref", "refs/remotes/origin/main", source_sha)
    git(repo, "update-ref", "refs/remotes/origin/maint/0.1", source_sha)
    validator.validate_frozen_tip(repo, source_sha)

    git(repo, "commit", "--allow-empty", "-m", "branch moved")
    moved_sha = git(repo, "rev-parse", "HEAD")
    git(repo, "update-ref", "refs/remotes/origin/main", moved_sha)
    with pytest.raises(validator.ReleaseValidationError, match="origin/main"):
        validator.validate_frozen_tip(repo, source_sha)


def test_v020_requires_its_exact_contract_protected_refs(tmp_path: Path):
    validator = load_validator()
    repo = make_repo(
        tmp_path,
        version="0.2.0",
        maintenance_branch="maint/0.2",
    )
    source_sha = git(repo, "rev-parse", "HEAD")
    git(repo, "update-ref", "refs/remotes/origin/main", source_sha)
    git(repo, "update-ref", "refs/remotes/origin/maint/0.2", source_sha)

    result = validator.validate_release(
        repo,
        source_sha,
        "v0.2.0",
        frozen_tip=True,
        review_evidence=None,
    )

    assert result.version == "0.2.0"
    git(repo, "update-ref", "-d", "refs/remotes/origin/maint/0.2")
    with pytest.raises(validator.ReleaseValidationError, match="origin/maint/0.2"):
        validator.validate_frozen_tip(repo, source_sha, expected_tag="v0.2.0")


def test_release_validation_rejects_missing_review_evidence(tmp_path: Path):
    validator = load_validator()
    repo = make_repo(tmp_path)
    source_sha = git(repo, "rev-parse", "HEAD")

    with pytest.raises(validator.ReleaseValidationError, match="review evidence"):
        validator.validate_release(
            repo,
            source_sha,
            "v0.1.13",
            review_evidence=repo / "missing-review-evidence.json",
        )


def test_release_validation_rejects_noncontract_review_evidence_path(
    tmp_path: Path,
):
    validator = load_validator()
    repo = make_repo(tmp_path)
    source_sha = git(repo, "rev-parse", "HEAD")
    alternate = repo / "alternate-review.json"
    alternate.write_text("{}\n", encoding="utf-8")

    with pytest.raises(
        validator.ReleaseValidationError,
        match="configured review evidence path",
    ):
        validator.validate_release(
            repo,
            source_sha,
            "v0.1.13",
            review_evidence=alternate,
        )


def test_release_validation_rejects_unconfigured_semver_tag(tmp_path: Path):
    validator = load_validator()
    repo = make_repo(tmp_path, version="0.1.15")
    source_sha = git(repo, "rev-parse", "HEAD")

    with pytest.raises(
        validator.ReleaseValidationError, match="unsupported release tag"
    ):
        validator.validate_release(repo, source_sha, "v0.1.15")


def test_s_to_r_rejects_any_plan_delta_beyond_checkbox_transition(tmp_path: Path):
    validator = load_validator()
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.name", "Release Test")
    git(repo, "config", "user.email", "release-test@example.invalid")
    plan = repo / "docs" / "plans" / "2026-08-06-v0.1.13-sol-no-go-followup-plan.md"
    plan.parent.mkdir(parents=True)
    plan.write_text("- [ ] original task\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "S")
    reviewed_commit = git(repo, "rev-parse", "HEAD")
    plan.write_text("- [x] rewritten task\n", encoding="utf-8")
    git(repo, "commit", "-am", "invalid R")
    source_sha = git(repo, "rev-parse", "HEAD")

    with pytest.raises(validator.ReleaseValidationError, match="plan delta"):
        validator.validate_s_to_r(repo, reviewed_commit, source_sha)


def test_s_to_r_rejects_non_task_list_checkbox_change(tmp_path: Path):
    validator = load_validator()
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.name", "Release Test")
    git(repo, "config", "user.email", "release-test@example.invalid")
    plan = repo / "docs" / "plans" / "2026-08-06-v0.1.13-sol-no-go-followup-plan.md"
    plan.parent.mkdir(parents=True)
    plan.write_text("Narrative [ ] marker\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "S")
    reviewed_commit = git(repo, "rev-parse", "HEAD")
    plan.write_text("Narrative [x] marker\n", encoding="utf-8")
    git(repo, "commit", "-am", "invalid R")

    with pytest.raises(validator.ReleaseValidationError, match="plan delta"):
        validator.validate_s_to_r(repo, reviewed_commit, git(repo, "rev-parse", "HEAD"))


def test_s_to_r_uses_v0114_plan_and_allowed_paths(tmp_path: Path):
    validator = load_validator()
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.name", "Release Test")
    git(repo, "config", "user.email", "release-test@example.invalid")
    plan = repo / "docs" / "plans" / "2026-08-08-v0114-release-plan.md"
    manifest = (
        repo
        / "docs"
        / "developers"
        / "plans"
        / "manifests"
        / "audit-manifest-v0.1.14-release-readiness.yaml"
    )
    plan.parent.mkdir(parents=True)
    manifest.parent.mkdir(parents=True)
    plan.write_text("- [ ] evidence commit\n", encoding="utf-8")
    manifest.write_text("review_evidence_json: |\n  {}\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "S")
    reviewed_commit = git(repo, "rev-parse", "HEAD")

    plan.write_text("- [x] evidence commit\n", encoding="utf-8")
    manifest.write_text(
        'review_evidence_json: |\n  {"entries": []}\n', encoding="utf-8"
    )
    git(repo, "commit", "-am", "R")
    source_sha = git(repo, "rev-parse", "HEAD")

    validator.validate_s_to_r(repo, reviewed_commit, source_sha, expected_tag="v0.1.14")


@pytest.mark.parametrize(
    "expected_tag",
    ["v0.1.13", "v0.1.14", "v0.2.0", "v0.2.2"],
)
def test_historical_s_to_r_contracts_retain_same_commit_behavior(
    tmp_path: Path,
    expected_tag: str,
) -> None:
    validator = load_validator()
    repo = make_repo(tmp_path)
    commit = git(repo, "rev-parse", "HEAD")

    validator.validate_s_to_r(
        repo,
        commit,
        commit,
        expected_tag=expected_tag,
    )


def test_v023_s_to_r_rejects_the_same_reviewed_and_source_commit(
    tmp_path: Path,
) -> None:
    validator = load_validator()
    repo, _plan, _manifest, reviewed_commit = make_v023_s_to_r_repo(tmp_path)

    with pytest.raises(validator.ReleaseValidationError, match="distinct commits"):
        validator.validate_s_to_r(
            repo,
            reviewed_commit,
            reviewed_commit,
            expected_tag="v0.2.3",
        )


@pytest.mark.parametrize(
    "source_manifest",
    [
        pytest.param(None, id="absent"),
        pytest.param(V023_POPULATED_REVIEW_EVIDENCE, id="already-populated"),
        pytest.param(
            f"unreviewed: true\n{V023_EMPTY_REVIEW_EVIDENCE}",
            id="extra-yaml",
        ),
        pytest.param(
            "review_evidence_json: |\n"
            '  {"schema": "gwexpy-v023-review-evidence-v1", "entries": []}\n',
            id="alternate-json-format",
        ),
        pytest.param(
            "review_evidence_json: >\n"
            '  {"schema":"gwexpy-v023-review-evidence-v1","entries":[]}\n',
            id="malformed-block",
        ),
    ],
)
def test_v023_s_to_r_rejects_noncanonical_source_placeholder(
    tmp_path: Path,
    source_manifest: str | None,
) -> None:
    validator = load_validator()
    repo, plan, manifest, reviewed_commit = make_v023_s_to_r_repo(
        tmp_path,
        source_manifest=source_manifest,
    )
    source_sha = commit_v023_r(repo, plan, manifest, update_plan=True)

    with pytest.raises(
        validator.ReleaseValidationError,
        match="exact empty review evidence placeholder",
    ):
        validator.validate_s_to_r(
            repo,
            reviewed_commit,
            source_sha,
            expected_tag="v0.2.3",
        )


@pytest.mark.parametrize("update_plan", [False, True])
def test_v023_s_to_r_accepts_distinct_source_with_exact_empty_placeholder(
    tmp_path: Path,
    update_plan: bool,
) -> None:
    validator = load_validator()
    repo, plan, manifest, reviewed_commit = make_v023_s_to_r_repo(tmp_path)
    source_sha = commit_v023_r(repo, plan, manifest, update_plan=update_plan)

    validated_commit = validator.validate_review_evidence(
        repo,
        manifest,
        source_sha,
        expected_tag="v0.2.3",
    )

    assert validated_commit == reviewed_commit


def test_v024_s_to_r_rejects_the_same_reviewed_and_source_commit(
    tmp_path: Path,
) -> None:
    validator = load_validator()
    repo, _plan, _manifest, reviewed_commit = make_v024_s_to_r_repo(tmp_path)

    with pytest.raises(validator.ReleaseValidationError, match="distinct commits"):
        validator.validate_s_to_r(
            repo,
            reviewed_commit,
            reviewed_commit,
            expected_tag="v0.2.4",
        )


def test_git_name_only_path_parser_preserves_whitespace_and_empty_output() -> None:
    validator = load_validator()

    assert validator._parse_git_name_only_paths(b"") == set()
    assert validator._parse_git_name_only_paths(b" \tpath\0") == {" \tpath"}


@pytest.mark.parametrize(
    ("output", "message"),
    [
        (b"path", "malformed NUL-delimited"),
        (b"path\0\0", "malformed NUL-delimited"),
        (b"\0", "malformed NUL-delimited"),
        (b"\xff\0", "non-UTF-8"),
        (b"path\0path\0", "duplicate paths"),
    ],
)
def test_git_name_only_path_parser_rejects_noncanonical_output(
    output: bytes,
    message: str,
) -> None:
    validator = load_validator()

    with pytest.raises(validator.ReleaseValidationError, match=message):
        validator._parse_git_name_only_paths(output)


@pytest.mark.parametrize(
    "source_manifest",
    [
        pytest.param(None, id="absent"),
        pytest.param(
            V024_EMPTY_REVIEW_EVIDENCE.replace('"entries": []', '"entries": [{}]'),
            id="populated-entries",
        ),
        pytest.param(
            V024_EMPTY_REVIEW_EVIDENCE.replace('"comment_id": 0', '"comment_id": 1'),
            id="approval-already-populated",
        ),
        pytest.param(
            f"unreviewed: true\n{V024_EMPTY_REVIEW_EVIDENCE}",
            id="extra-yaml",
        ),
        pytest.param(
            "review_evidence_json: >\n"
            '  {"schema":"gwexpy-v024-review-evidence-v1","entries":[]}\n',
            id="malformed-block",
        ),
    ],
)
def test_v024_s_to_r_rejects_noncanonical_source_placeholder(
    tmp_path: Path,
    source_manifest: str | None,
) -> None:
    validator = load_validator()
    repo, plan, manifest, reviewed_commit = make_v024_s_to_r_repo(
        tmp_path,
        source_manifest=source_manifest,
    )
    source_sha = commit_v024_r(repo, plan, manifest, update_plan=True)

    with pytest.raises(
        validator.ReleaseValidationError,
        match="exact empty review evidence placeholder",
    ):
        validator.validate_s_to_r(
            repo,
            reviewed_commit,
            source_sha,
            expected_tag="v0.2.4",
        )


@pytest.mark.parametrize("update_plan", [False, True])
def test_v024_s_to_r_accepts_distinct_review_evidence_and_plan_checkboxes(
    tmp_path: Path,
    update_plan: bool,
) -> None:
    validator = load_validator()
    repo, plan, manifest, reviewed_commit = make_v024_s_to_r_repo(tmp_path)
    source_sha = commit_v024_r(repo, plan, manifest, update_plan=update_plan)

    validator.validate_s_to_r(
        repo,
        reviewed_commit,
        source_sha,
        expected_tag="v0.2.4",
    )


def test_v024_s_to_r_rejects_plan_text_changes_outside_checkbox_transition(
    tmp_path: Path,
) -> None:
    validator = load_validator()
    repo, plan, manifest, reviewed_commit = make_v024_s_to_r_repo(tmp_path)
    plan.write_text(
        "- [x] candidate review evidence\n- [ ] qualification changed\n",
        encoding="utf-8",
    )
    source_sha = commit_v024_r(repo, plan, manifest)

    with pytest.raises(
        validator.ReleaseValidationError,
        match=r"only transition existing checkbox \[ \] to \[x\]",
    ):
        validator.validate_s_to_r(
            repo,
            reviewed_commit,
            source_sha,
            expected_tag="v0.2.4",
        )


def test_v024_s_to_r_rejects_paths_outside_evidence_and_plan(
    tmp_path: Path,
) -> None:
    validator = load_validator()
    repo, plan, manifest, reviewed_commit = make_v024_s_to_r_repo(tmp_path)
    source_sha = commit_v024_r(repo, plan, manifest, extra_file=True)

    with pytest.raises(
        validator.ReleaseValidationError,
        match="outside coordinator audit paths",
    ):
        validator.validate_s_to_r(
            repo,
            reviewed_commit,
            source_sha,
            expected_tag="v0.2.4",
        )


@pytest.mark.parametrize("prefix", [" ", "\t", "\n"], ids=["space", "tab", "newline"])
def test_v024_s_to_r_rejects_leading_whitespace_path_even_with_allowed_plan_delta(
    tmp_path: Path,
    prefix: str,
) -> None:
    validator = load_validator()
    repo, plan, manifest, reviewed_commit = make_v024_s_to_r_repo(tmp_path)
    commit_v024_r(repo, plan, manifest, update_plan=True)

    hidden_path = repo / f"{prefix}{V024_PLAN_PATH}"
    hidden_path.parent.mkdir(parents=True, exist_ok=True)
    hidden_path.write_text("unreviewed path\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "add whitespace-prefixed out-of-scope path")
    source_sha = git(repo, "rev-parse", "HEAD")

    with pytest.raises(
        validator.ReleaseValidationError,
        match="outside coordinator audit paths",
    ):
        validator.validate_s_to_r(
            repo,
            reviewed_commit,
            source_sha,
            expected_tag="v0.2.4",
        )


def test_v024_s_to_r_rejects_rename_from_out_of_scope_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    validator = load_validator()
    repo, _plan, _manifest, _reviewed_commit = make_v024_s_to_r_repo(tmp_path)
    old_path = repo / "unreviewed-source.txt"
    old_path.write_text("renamed content\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "--amend", "--no-edit")
    reviewed_commit = git(repo, "rev-parse", "HEAD")

    allowed_destination = repo / "coordinator-owned.txt"
    old_path.rename(allowed_destination)
    git(repo, "add", "--all")
    git(repo, "commit", "-m", "rename an out-of-scope path into the allowed set")
    source_sha = git(repo, "rev-parse", "HEAD")
    monkeypatch.setattr(
        validator,
        "_release_contract",
        lambda _tag: {
            "plan_path": V024_PLAN_PATH,
            "review_evidence_path": V024_REVIEW_EVIDENCE_PATH,
            "s_to_r_allowed_paths": ["coordinator-owned.txt"],
        },
    )

    with pytest.raises(
        validator.ReleaseValidationError,
        match="outside coordinator audit paths",
    ):
        validator.validate_s_to_r(
            repo,
            reviewed_commit,
            source_sha,
            expected_tag="v0.2.4",
        )


def test_v024_candidate_release_requires_review_evidence(tmp_path: Path) -> None:
    validator = load_validator()
    repo = make_repo(tmp_path, version="0.2.4", date="2026-09-26")
    source_sha = git(repo, "rev-parse", "HEAD")

    with pytest.raises(
        validator.ReleaseValidationError,
        match="v0.2.4 requires release review evidence",
    ):
        validator.validate_release(repo, source_sha, "v0.2.4")


def test_v025_candidate_requires_review_evidence(tmp_path: Path) -> None:
    validator = load_validator()
    repo = make_repo(tmp_path, version="0.2.5", date="2026-09-27")
    with pytest.raises(
        validator.ReleaseValidationError,
        match="v0.2.5 requires release review evidence",
    ):
        validator.validate_release(repo, git(repo, "rev-parse", "HEAD"), "v0.2.5")


def test_v025_s_to_r_accepts_only_evidence_and_existing_checkboxes(
    tmp_path: Path,
) -> None:
    validator = load_validator()
    repo = tmp_path / "v025-review-repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.name", "Release Test")
    git(repo, "config", "user.email", "release-test@example.invalid")
    plan = repo / "docs/developers/plans/20260927_v0.2.5_release_plan.md"
    evidence = (
        repo
        / "docs/developers/plans/manifests/audit-manifest-v0.2.5-release-readiness.yaml"
    )
    plan.parent.mkdir(parents=True)
    evidence.parent.mkdir(parents=True)
    plan.write_text("- [ ] review\n", encoding="utf-8")
    evidence.write_bytes(validator.V025_EMPTY_REVIEW_EVIDENCE_PLACEHOLDER)
    git(repo, "add", ".")
    git(repo, "commit", "-m", "S")
    reviewed = git(repo, "rev-parse", "HEAD")
    plan.write_text("- [x] review\n", encoding="utf-8")
    evidence.write_text(
        'review_evidence_json: |\n  {"schema":"gwexpy-v025-review-evidence-v2"}\n',
        encoding="utf-8",
    )
    git(repo, "add", ".")
    git(repo, "commit", "-m", "R")
    source = git(repo, "rev-parse", "HEAD")
    validator.validate_s_to_r(repo, reviewed, source, expected_tag="v0.2.5")
    with pytest.raises(validator.ReleaseValidationError, match="distinct commits"):
        validator.validate_s_to_r(repo, source, source, expected_tag="v0.2.5")


def _make_v027_s_to_r_repo(tmp_path: Path, *, valid_placeholder: bool = True):
    validator = load_validator()
    repo = tmp_path / "v027-review-repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.name", "Release Test")
    git(repo, "config", "user.email", "release-test@example.invalid")
    plan_path = "docs/developers/plans/v027-release-plan.md"
    evidence_path = "docs/developers/plans/manifests/v027-review.json"
    plan = repo / plan_path
    evidence = repo / evidence_path
    plan.parent.mkdir(parents=True)
    evidence.parent.mkdir(parents=True)
    plan.write_text("- [ ] source review\n", encoding="utf-8")
    contract = {
        "plan_path": plan_path,
        "review_evidence_path": evidence_path,
        "review_base_sha": "a" * 40,
        "s_to_r_allowed_paths": sorted([plan_path, evidence_path]),
    }
    evidence.write_bytes(
        validator._v027_empty_review_evidence_placeholder(contract["review_base_sha"])
        if valid_placeholder
        else b"not the v0.2.7 placeholder\n"
    )
    git(repo, "add", ".")
    git(repo, "commit", "-m", "S")
    reviewed = git(repo, "rev-parse", "HEAD")
    validator._release_contract = lambda _tag: contract
    return validator, repo, plan, evidence, reviewed


def test_v027_s_to_r_accepts_exact_placeholder_and_checkbox_approval(tmp_path: Path):
    validator, repo, plan, evidence, reviewed = _make_v027_s_to_r_repo(tmp_path)
    plan.write_text("- [x] source review\n", encoding="utf-8")
    evidence.write_text(
        '{"schema":"gwexpy-v027-review-evidence-v2"}\n', encoding="utf-8"
    )
    git(repo, "add", ".")
    git(repo, "commit", "-m", "R")
    source = git(repo, "rev-parse", "HEAD")

    validator.validate_s_to_r(repo, reviewed, source, expected_tag="v0.2.7")


def test_v027_s_to_r_rejects_nonplaceholder_and_out_of_allowlist_delta(tmp_path: Path):
    validator, repo, plan, evidence, reviewed = _make_v027_s_to_r_repo(
        tmp_path, valid_placeholder=False
    )
    evidence.write_text(
        '{"schema":"gwexpy-v027-review-evidence-v2"}\n', encoding="utf-8"
    )
    plan.write_text("- [x] source review\n", encoding="utf-8")
    (repo / "unreviewed.txt").write_text("not coordinator-owned\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "invalid R")
    source = git(repo, "rev-parse", "HEAD")

    with pytest.raises(
        validator.ReleaseValidationError,
        match="exact empty review evidence placeholder",
    ):
        validator.validate_s_to_r(repo, reviewed, source, expected_tag="v0.2.7")


def test_v027_s_to_r_rejects_out_of_allowlist_delta(tmp_path: Path):
    validator, repo, plan, evidence, reviewed = _make_v027_s_to_r_repo(tmp_path)
    plan.write_text("- [x] source review\n", encoding="utf-8")
    evidence.write_text(
        '{"schema":"gwexpy-v027-review-evidence-v2"}\n', encoding="utf-8"
    )
    (repo / "unreviewed.txt").write_text("not coordinator-owned\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "R with unrelated change")
    source = git(repo, "rev-parse", "HEAD")

    with pytest.raises(
        validator.ReleaseValidationError, match="outside coordinator audit paths"
    ):
        validator.validate_s_to_r(repo, reviewed, source, expected_tag="v0.2.7")


def test_v027_s_to_r_rejects_same_commit(tmp_path: Path):
    validator, repo, _plan, _evidence, reviewed = _make_v027_s_to_r_repo(tmp_path)

    with pytest.raises(validator.ReleaseValidationError, match="distinct commits"):
        validator.validate_s_to_r(repo, reviewed, reviewed, expected_tag="v0.2.7")


def _make_versioned_v2_s_to_r_repo(tmp_path: Path, repo_name: str, expected_tag: str):
    validator = load_validator()
    contracts = json.loads(CONTRACTS_PATH.read_text(encoding="utf-8"))
    contract = contracts["releases"][expected_tag]
    repo = tmp_path / repo_name
    repo.mkdir(parents=True)
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.name", "Release Test")
    git(repo, "config", "user.email", "release-test@example.invalid")
    plan = repo / contract["plan_path"]
    evidence = repo / contract["review_evidence_path"]
    unrelated = repo / UNRELATED_POST_RELEASE_AUDIT_PATH
    plan.parent.mkdir(parents=True)
    evidence.parent.mkdir(parents=True)
    plan.write_text("- [ ] coordinator evidence\n", encoding="utf-8")
    evidence.write_bytes(
        validator._empty_v2_review_evidence_placeholder(
            contract["review_evidence_schema"], contract["review_base_sha"]
        )
    )
    unrelated.write_text("prior post-release audit: original\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "S")
    reviewed = git(repo, "rev-parse", "HEAD")
    return validator, repo, plan, evidence, unrelated, reviewed


def _commit_versioned_v2_r(
    repo: Path,
    plan: Path,
    evidence: Path,
    unrelated: Path,
    *,
    include_unrelated: bool,
) -> str:
    plan.write_text("- [x] coordinator evidence\n", encoding="utf-8")
    evidence.write_text(
        'review_evidence_json: |\n  {"entries": []}\n', encoding="utf-8"
    )
    if include_unrelated:
        unrelated.write_text("prior post-release audit: changed\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "R")
    return git(repo, "rev-parse", "HEAD")


def test_v0211_s_to_r_accepts_exact_approved_paths(tmp_path: Path):
    validator, repo, plan, evidence, unrelated, reviewed = (
        _make_versioned_v2_s_to_r_repo(tmp_path, "v0211-accepted", "v0.2.11")
    )
    source = _commit_versioned_v2_r(
        repo, plan, evidence, unrelated, include_unrelated=False
    )

    validator.validate_s_to_r(repo, reviewed, source, expected_tag="v0.2.11")


def test_v0211_s_to_r_rejects_unrelated_post_release_audit_manifest(tmp_path: Path):
    validator, repo, plan, evidence, unrelated, reviewed = (
        _make_versioned_v2_s_to_r_repo(tmp_path, "v0211-rejected", "v0.2.11")
    )
    source = _commit_versioned_v2_r(
        repo, plan, evidence, unrelated, include_unrelated=True
    )

    with pytest.raises(
        validator.ReleaseValidationError, match="outside coordinator audit paths"
    ):
        validator.validate_s_to_r(repo, reviewed, source, expected_tag="v0.2.11")


def test_v0212_s_to_r_accepts_exact_approved_paths(tmp_path: Path):
    validator, repo, plan, evidence, unrelated, reviewed = (
        _make_versioned_v2_s_to_r_repo(tmp_path, "v0212-accepted", "v0.2.12")
    )
    source = _commit_versioned_v2_r(
        repo, plan, evidence, unrelated, include_unrelated=False
    )

    validator.validate_s_to_r(repo, reviewed, source, expected_tag="v0.2.12")


def test_v0212_s_to_r_rejects_unrelated_post_release_audit_manifest(tmp_path: Path):
    validator, repo, plan, evidence, unrelated, reviewed = (
        _make_versioned_v2_s_to_r_repo(tmp_path, "v0212-rejected", "v0.2.12")
    )
    source = _commit_versioned_v2_r(
        repo, plan, evidence, unrelated, include_unrelated=True
    )

    with pytest.raises(
        validator.ReleaseValidationError, match="outside coordinator audit paths"
    ):
        validator.validate_s_to_r(repo, reviewed, source, expected_tag="v0.2.12")


def test_historical_v0210_s_to_r_still_excludes_post_release_audit_manifest(
    tmp_path: Path,
):
    validator, repo, plan, evidence, unrelated, reviewed = (
        _make_versioned_v2_s_to_r_repo(tmp_path, "v0210-historical", "v0.2.10")
    )
    source = _commit_versioned_v2_r(
        repo, plan, evidence, unrelated, include_unrelated=True
    )

    validator.validate_s_to_r(repo, reviewed, source, expected_tag="v0.2.10")
