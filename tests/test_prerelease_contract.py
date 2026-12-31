from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from scripts.ci.prerelease_contract import (
    EXPECTED_CONTRACT,
    PrereleaseContractError,
    load_contract,
    validate_candidate_source,
    validate_git_source,
    validate_registered_tag,
    validate_source,
    validate_tag,
)


@pytest.mark.parametrize(
    ("tag", "version", "channel"),
    [
        ("v0.3.0b1", "0.3.0b1", "beta"),
        ("v0.3.0rc1", "0.3.0rc1", "release-candidate"),
        ("v1.12.4b12", "1.12.4b12", "beta"),
    ],
)
def test_validate_supported_prerelease_tags(
    tag: str, version: str, channel: str
) -> None:
    assert validate_tag(tag) == (version, channel)


@pytest.mark.parametrize(
    "tag",
    [
        "v0.3.0",
        "v0.3.0a1",
        "v0.3.0b0",
        "v0.3.0rc0",
        "v0.3.0.dev1",
        "0.3.0b1",
        "v01.3.0b1",
        "v0.3.0b1+local",
    ],
)
def test_validate_tag_rejects_non_beta_rc_and_noncanonical_forms(tag: str) -> None:
    with pytest.raises(PrereleaseContractError):
        validate_tag(tag)


def test_validate_source_matches_package_version(tmp_path: Path) -> None:
    version_file = tmp_path / "gwexpy" / "_version.py"
    version_file.parent.mkdir()
    version_file.write_text('__version__ = "0.3.0b1"\n', encoding="utf-8")

    assert validate_source("v0.3.0b1", tmp_path) == {
        "version": "0.3.0b1",
        "channel": "beta",
        "tag": "v0.3.0b1",
    }


def test_validate_source_rejects_version_mismatch(tmp_path: Path) -> None:
    version_file = tmp_path / "gwexpy" / "_version.py"
    version_file.parent.mkdir()
    version_file.write_text('__version__ = "0.3.0"\n', encoding="utf-8")

    with pytest.raises(PrereleaseContractError, match="does not match"):
        validate_source("v0.3.0b1", tmp_path)


def test_prerelease_policy_is_separate_from_stable_release_contracts() -> None:
    contract = load_contract()

    expected = json.loads(json.dumps(EXPECTED_CONTRACT))
    expected["versions"] = {
        "0.3.0b1": {
            "channel": "beta",
            "issue_number": 959,
            "owner_login": "tatsuki-washimi",
        },
        "0.3.0b2": {
            "channel": "beta",
            "issue_number": 1196,
            "owner_login": "tatsuki-washimi",
        },
    }
    assert contract == expected
    assert contract["publication"] == {
        "github_release": "prerelease",
        "pypi": True,
        "conda_forge": False,
        "zenodo": False,
    }
    assert contract["qualification"]["beta"]["formal_release_qualification"] is False
    assert contract["qualification"]["rc"]["formal_release_qualification"] is True


def test_prerelease_policy_rejects_unapproved_changes(tmp_path: Path) -> None:
    altered = json.loads(json.dumps(EXPECTED_CONTRACT))
    altered["publication"]["zenodo"] = True
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(altered), encoding="utf-8")

    with pytest.raises(PrereleaseContractError, match="unsupported or modified"):
        load_contract(path)


def test_prerelease_registry_accepts_only_matching_canonical_entries(
    tmp_path: Path,
) -> None:
    path = tmp_path / "contract.json"
    contract = json.loads(json.dumps(EXPECTED_CONTRACT))
    contract["versions"] = {
        "0.3.0b1": {
            "channel": "beta",
            "issue_number": 42,
            "owner_login": "tatsuki-washimi",
        },
        "0.3.0rc1": {
            "channel": "release-candidate",
            "issue_number": 42,
            "owner_login": "tatsuki-washimi",
        },
    }
    path.write_text(json.dumps(contract), encoding="utf-8")
    assert load_contract(path)["versions"] == contract["versions"]
    validate_registered_tag("v0.3.0b1", load_contract(path))
    with pytest.raises(PrereleaseContractError, match="unregistered"):
        validate_registered_tag("v0.3.0b2", load_contract(path))
    contract["versions"]["0.3.0b1"]["channel"] = "release-candidate"
    path.write_text(json.dumps(contract), encoding="utf-8")
    with pytest.raises(PrereleaseContractError, match="invalid registered"):
        load_contract(path)


def test_validate_git_source_requires_annotated_tag_on_main(tmp_path: Path) -> None:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    git("init", "--initial-branch=main")
    git("config", "user.name", "Release Test")
    git("config", "user.email", "release-test@example.invalid")
    version_file = tmp_path / "gwexpy" / "_version.py"
    version_file.parent.mkdir()
    version_file.write_text('__version__ = "0.3.0rc1"\n', encoding="utf-8")
    git("add", "gwexpy/_version.py")
    git("commit", "-m", "test source")
    source_sha = git("rev-parse", "HEAD")
    with pytest.raises(PrereleaseContractError, match="commit in main"):
        validate_candidate_source("v0.3.0rc1", tmp_path)
    git("update-ref", "refs/remotes/origin/main", source_sha)
    assert validate_candidate_source("v0.3.0rc1", tmp_path)["source_sha"] == source_sha
    git("tag", "-a", "v0.3.0rc1", "-m", "test rc")

    result = validate_git_source("v0.3.0rc1", tmp_path)

    assert result["source_sha"] == source_sha
    assert len(result["tag_object_sha"]) == 40
    assert result["channel"] == "release-candidate"
