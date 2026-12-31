"""Validate reusable Beta/RC release policy and source-tag identity."""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CONTRACT_PATH = Path(__file__).with_name("prerelease_contract.json")
TAG_PATTERN = re.compile(
    r"^v(?P<version>(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\."
    r"(?:0|[1-9][0-9]*)(?P<pre>b[1-9][0-9]*|rc[1-9][0-9]*))$"
)
EXPECTED_CONTRACT = {
    "schema": "gwexpy-prerelease-contract-v1",
    "payload_schema": "gwexpy-prerelease-payload-v1",
    "versions": {},
    "channels": {"b": "beta", "rc": "release-candidate"},
    "publication": {
        "github_release": "prerelease",
        "pypi": True,
        "conda_forge": False,
        "zenodo": False,
    },
    "qualification": {
        "beta": {
            "required": [
                "build-sdist-wheel",
                "install-smoke-wheel-sdist",
                "pypi-hash-readback",
            ],
            "formal_release_qualification": False,
        },
        "rc": {
            "required": [
                "formal-release-qualification",
                "build-sdist-wheel",
                "install-smoke-wheel-sdist",
                "pypi-hash-readback",
            ],
            "formal_release_qualification": True,
        },
    },
    "rc_policy": (
        "Freeze the stable release scope; limit changes to release-blocking fixes. "
        "This is a release-management policy, not a CI-enforced feature freeze."
    ),
}


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise PrereleaseContractError("duplicate policy key")
        result[key] = value
    return result


def _same_typed_value(actual: Any, expected: Any) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _same_typed_value(actual[key], value) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _same_typed_value(left, right)
            for left, right in zip(actual, expected, strict=True)
        )
    return actual == expected


class PrereleaseContractError(ValueError):
    """Raised when a pre-release tag or policy is invalid."""


def load_contract(path: Path = CONTRACT_PATH) -> dict[str, Any]:
    try:
        contract = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise PrereleaseContractError("invalid pre-release contract") from exc
    versions = contract.get("versions") if isinstance(contract, dict) else None
    policy = {**contract, "versions": {}} if isinstance(contract, dict) else None
    if not _same_typed_value(policy, EXPECTED_CONTRACT) or not isinstance(
        versions, dict
    ):
        raise PrereleaseContractError("unsupported or modified pre-release policy")
    for version, entry in versions.items():
        actual_version, actual_channel = validate_tag(f"v{version}")
        if (
            actual_version != version
            or not isinstance(entry, dict)
            or set(entry) != {"channel", "issue_number", "owner_login"}
            or entry["channel"] != actual_channel
            or type(entry["issue_number"]) is not int
            or entry["issue_number"] <= 0
            or not isinstance(entry["owner_login"], str)
            or re.fullmatch(
                r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?", entry["owner_login"]
            )
            is None
        ):
            raise PrereleaseContractError("invalid registered pre-release version")
    return contract


def validate_tag(tag: str) -> tuple[str, str]:
    """Return (PEP 440 version, channel) for a supported v-prefixed tag."""
    match = TAG_PATTERN.fullmatch(tag)
    if match is None:
        raise PrereleaseContractError(
            "tag must be vMAJOR.MINOR.PATCHbN or vMAJOR.MINOR.PATCHrcN"
        )
    version = match.group("version")
    channel = "beta" if match.group("pre").startswith("b") else "release-candidate"
    return version, channel


def validate_registered_tag(tag: str, contract: dict[str, Any]) -> None:
    """Reject pre-release versions that are absent from the reviewed registry."""
    version, channel = validate_tag(tag)
    entry = contract["versions"].get(version)
    if not isinstance(entry, dict) or entry.get("channel") != channel:
        raise PrereleaseContractError("unregistered pre-release version")


def validate_source(tag: str, source_root: Path) -> dict[str, str]:
    """Require the source's package version to match the selected pre-release tag."""
    version, channel = validate_tag(tag)
    version_file = source_root / "gwexpy" / "_version.py"
    try:
        tree = ast.parse(version_file.read_text(encoding="utf-8"))
    except (OSError, SyntaxError) as exc:
        raise PrereleaseContractError("cannot read package version metadata") from exc
    package_version = None
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            if any(
                isinstance(target, ast.Name) and target.id == "__version__"
                for target in statement.targets
            ):
                if isinstance(statement.value, ast.Constant) and isinstance(
                    statement.value.value, str
                ):
                    package_version = statement.value.value
    if package_version != version:
        raise PrereleaseContractError(
            f"tag version {version} does not match package version {package_version!r}"
        )
    return {"version": version, "channel": channel, "tag": tag}


def validate_git_source(tag: str, source_root: Path) -> dict[str, str]:
    """Require an annotated tag at a source commit already merged to main."""
    result = validate_source(tag, source_root)
    try:
        source_sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=source_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        tag_type = subprocess.run(
            ["git", "cat-file", "-t", f"refs/tags/{tag}"],
            cwd=source_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        tagged_sha = subprocess.run(
            ["git", "rev-parse", f"refs/tags/{tag}^{{commit}}"],
            cwd=source_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        tag_object_sha = subprocess.run(
            ["git", "rev-parse", f"refs/tags/{tag}"],
            cwd=source_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        subprocess.run(
            [
                "git",
                "merge-base",
                "--is-ancestor",
                source_sha,
                "refs/remotes/origin/main",
            ],
            cwd=source_root,
            check=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise PrereleaseContractError(
            "pre-release source must be an annotated tag on a commit in main"
        ) from exc
    if tag_type != "tag" or tagged_sha != source_sha:
        raise PrereleaseContractError("tag must be annotated and point to HEAD")
    result["source_sha"] = source_sha
    result["tag_object_sha"] = tag_object_sha
    return result


def validate_candidate_source(tag: str, source_root: Path) -> dict[str, str]:
    """Validate a candidate commit in main without requiring a release tag."""
    result = validate_source(tag, source_root)
    try:
        source_sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=source_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        subprocess.run(
            [
                "git",
                "merge-base",
                "--is-ancestor",
                source_sha,
                "refs/remotes/origin/main",
            ],
            cwd=source_root,
            check=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise PrereleaseContractError(
            "candidate source must be a commit in main"
        ) from exc
    result["source_sha"] = source_sha
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("policy")
    validate = commands.add_parser("validate")
    validate.add_argument("--tag", required=True)
    validate.add_argument("--source", type=Path, default=ROOT)
    candidate = commands.add_parser("candidate")
    candidate.add_argument("--tag", required=True)
    candidate.add_argument("--source", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    try:
        contract = load_contract()
        if args.command == "policy":
            print(json.dumps(contract, sort_keys=True))
        else:
            validate_registered_tag(args.tag, contract)
            result = (
                validate_candidate_source
                if args.command == "candidate"
                else validate_git_source
            )(args.tag, args.source)
            print("".join(f"{key}={value}\n" for key, value in result.items()), end="")
    except PrereleaseContractError as exc:
        print(f"pre-release contract failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
