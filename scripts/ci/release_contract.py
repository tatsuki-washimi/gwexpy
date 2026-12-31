"""Load strict, versioned release-control contracts."""

from __future__ import annotations

import argparse
import copy
import json
import re
import subprocess
from pathlib import Path
from typing import Any

CONTRACT_PATH = Path(__file__).with_name("release_contracts.json")
CONTRACT_SCHEMA = "gwexpy-release-contracts-v1"
RELEASE_TAG = re.compile(r"^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")
ARTIFACT_PREFIX = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
PROMOTION_MANIFEST_PREFIX = "release-promotion-manifest-"
PROMOTION_PAYLOAD_PREFIX = "release-payload-"
SHA40 = re.compile(r"^[0-9a-f]{40}$")
PROMOTION_SCHEMA = "gwexpy-release-promotion-contract-v2"
V026_RECOVERY_CONTROL_REF = "refs/tags/v0.2.6-recovery-control-release-readback"
V2_REVIEW_EVIDENCE_SCHEMAS = {
    "gwexpy-v026-review-evidence-v2",
    "gwexpy-v027-review-evidence-v2",
    "gwexpy-v028-review-evidence-v2",
    "gwexpy-v029-review-evidence-v2",
    "gwexpy-v0210-review-evidence-v2",
    "gwexpy-v0211-review-evidence-v2",
    "gwexpy-v0212-review-evidence-v2",
}
LEGACY_REVIEW_EVIDENCE_SCHEMAS = {
    "gwexpy-v0113-review-evidence-v1",
    "gwexpy-v0114-review-evidence-v1",
    "gwexpy-v020-review-evidence-v1",
    "gwexpy-v022-review-evidence-v1",
    "gwexpy-v023-review-evidence-v1",
    "gwexpy-v024-review-evidence-v1",
    "gwexpy-v025-review-evidence-v2",
}
LOGIN = re.compile(r"^(?!-)(?!.*--)[A-Za-z0-9-]{1,39}(?<!-)$")
IDENTIFIER = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
JOB_IDENTIFIER = re.compile(r"^[a-z0-9]+(?:[-_][a-z0-9]+)*$")
SCHEMA_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
PROMOTION_PROFILE_ID = "gwexpy-standard-v1"
PROMOTION_PROFILE_JOBS = (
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
)
PROMOTION_PROFILE_EVIDENCE_IDS = (
    "gwexpy-cross-format-io-evidence-v1",
    "gwexpy-diaggui-qualification-evidence-v1",
    "gwexpy-integration-evidence-v1",
    "gwexpy-qualification-evidence-v1",
)
PROMOTION_ARTIFACT_RETENTION = {
    "configured_retention_days": 90,
    "expires_at_after_run_started_at_seconds": 90 * 24 * 60 * 60,
    "expires_at_after_created_at_seconds": (90 * 24 * 60 * 60) - (60 * 60),
}
CONTRACT_KEYS = {
    "plan_path",
    "review_evidence_path",
    "review_evidence_schema",
    "payload_schema",
    "integration_evidence_schema",
    "review_lanes",
    "s_to_r_allowed_paths",
    "artifact_prefix",
    "protected_refs",
}
PUBLICATION_POLICY_KEYS = {
    "tagger_date_policy",
    "source_metadata_date_policy",
    "publication_tip_policy",
}
HISTORICAL_STRICT_TAGS = {
    "v0.1.13",
    "v0.1.14",
    "v0.2.0",
    "v0.2.2",
    "v0.2.3",
    "v0.2.4",
    "v0.2.5",
}
PUBLICATION_POLICIES = {
    "tagger_date_policy": {"must_match_metadata", "independent"},
    "source_metadata_date_policy": {"consistent", "independent"},
    "publication_tip_policy": {"exact_tip", "qualified_candidate_ancestor"},
}


class ReleaseContractError(ValueError):
    """Raised when release-control configuration is invalid or unsupported."""


class _DuplicateJSONKey(ValueError):
    """Raised when a release contract contains an ambiguous JSON object."""


def review_evidence_profile(schema: str) -> str:
    """Return the explicitly registered validator profile for a schema."""
    if schema in V2_REVIEW_EVIDENCE_SCHEMAS:
        return "v2"
    if schema in LEGACY_REVIEW_EVIDENCE_SCHEMAS:
        return "legacy"
    raise ReleaseContractError(f"unsupported review evidence schema: {schema}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateJSONKey(key)
        result[key] = value
    return result


def _safe_path(value: object) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and not value.startswith("/")
        and ".." not in Path(value).parts
    )


def _sorted_unique(values: object) -> bool:
    return (
        isinstance(values, list)
        and bool(values)
        and all(_safe_path(value) for value in values)
        and values == sorted(set(values), key=lambda item: item.encode("utf-8"))
    )


def _sorted_identifiers(values: object, pattern: re.Pattern[str] = IDENTIFIER) -> bool:
    return (
        isinstance(values, list)
        and bool(values)
        and all(isinstance(value, str) and pattern.fullmatch(value) for value in values)
        and values == sorted(set(values), key=lambda item: item.encode("utf-8"))
    )


def _validate_promotion(tag: str, value: object) -> dict[str, Any]:
    required = {
        "schema",
        "workflow_path",
        "release_go",
        "source_approval",
        "artifact_naming",
        "artifact_retention",
        "qualification_profile",
        "qualification_profiles",
        "evidence_schemas",
        "required_jobs",
        "evidence_schema_ids",
    }
    if not isinstance(value, dict) or set(value) != required:
        raise ReleaseContractError(f"invalid promotion contract for {tag}")
    if (
        value["schema"] != PROMOTION_SCHEMA
        or value["workflow_path"] != ".github/workflows/publish-release.yml"
    ):
        raise ReleaseContractError(
            f"invalid promotion schema or workflow path for {tag}"
        )
    go = value["release_go"]
    if (
        not isinstance(go, dict)
        or set(go) != {"issue_number", "owner_login"}
        or isinstance(go["issue_number"], bool)
        or not isinstance(go["issue_number"], int)
        or go["issue_number"] <= 0
        or not isinstance(go["owner_login"], str)
        or LOGIN.fullmatch(go["owner_login"]) is None
    ):
        raise ReleaseContractError(f"invalid release GO authority for {tag}")
    source = value["source_approval"]
    if (
        not isinstance(source, dict)
        or set(source) != {"format", "approver"}
        or not isinstance(source["format"], str)
        or SCHEMA_IDENTIFIER.fullmatch(source["format"]) is None
        or not isinstance(source["approver"], str)
        or LOGIN.fullmatch(source["approver"]) is None
    ):
        raise ReleaseContractError(f"invalid source approval authority for {tag}")
    naming = value["artifact_naming"]
    if (
        not isinstance(naming, dict)
        or set(naming) != {"manifest_prefix", "payload_prefix", "sidecar_names"}
        or naming.get("manifest_prefix") != PROMOTION_MANIFEST_PREFIX
        or naming.get("payload_prefix") != PROMOTION_PAYLOAD_PREFIX
        or any(
            not isinstance(naming.get(key), str)
            or not naming[key].endswith("-")
            or ARTIFACT_PREFIX.fullmatch(naming[key][:-1]) is None
            for key in ("manifest_prefix", "payload_prefix")
        )
        or not isinstance(naming["sidecar_names"], list)
        or len(naming["sidecar_names"]) != 2
        or not all(isinstance(name, str) for name in naming["sidecar_names"])
        or set(naming["sidecar_names"])
        != {"LICENSE.sha256", "distribution-sha256.json"}
    ):
        raise ReleaseContractError(f"invalid artifact naming rules for {tag}")
    retention = value["artifact_retention"]
    if (
        not isinstance(retention, dict)
        or set(retention) != set(PROMOTION_ARTIFACT_RETENTION)
        or any(
            type(retention[key]) is not int or retention[key] != minimum_seconds
            for key, minimum_seconds in PROMOTION_ARTIFACT_RETENTION.items()
        )
    ):
        raise ReleaseContractError(f"invalid artifact retention rules for {tag}")
    selected = value["qualification_profile"]
    profiles = value["qualification_profiles"]
    schemas = value["evidence_schemas"]
    jobs = value["required_jobs"]
    evidence_ids = value["evidence_schema_ids"]
    if (
        not isinstance(selected, str)
        or not IDENTIFIER.fullmatch(selected)
        or not isinstance(profiles, dict)
        or set(profiles) != {selected}
        or not isinstance(schemas, dict)
        or not schemas
        or not _sorted_identifiers(jobs, JOB_IDENTIFIER)
        or not _sorted_identifiers(evidence_ids)
    ):
        raise ReleaseContractError(
            f"invalid qualification or evidence profile for {tag}"
        )
    profile = profiles[selected]
    if (
        selected != PROMOTION_PROFILE_ID
        or tuple(jobs) != PROMOTION_PROFILE_JOBS
        or tuple(evidence_ids) != PROMOTION_PROFILE_EVIDENCE_IDS
        or not isinstance(profile, dict)
        or set(profile) != {"required_jobs", "evidence_schema_ids"}
        or profile["required_jobs"] != jobs
        or profile["evidence_schema_ids"] != evidence_ids
        or set(schemas) != set(evidence_ids)
        or any(
            not isinstance(schema, str) or SCHEMA_IDENTIFIER.fullmatch(schema) is None
            for schema in schemas.values()
        )
    ):
        raise ReleaseContractError(
            f"incomplete qualification or evidence mapping for {tag}"
        )
    return value


def _protected_refs(values: object, *, allow_main_only: bool = False) -> bool:
    if (
        not isinstance(values, list)
        or len(values) not in ({1, 2} if allow_main_only else {2})
        or not all(isinstance(value, str) for value in values)
    ):
        return False
    return (
        values == sorted(set(values), key=lambda item: item.encode("utf-8"))
        and "main" in values
        and all(
            not value.startswith("refs/") and _safe_branch_ref(value)
            for value in values
        )
    )


def _safe_branch_ref(value: str) -> bool:
    """Return whether *value* satisfies Git's complete branch-name grammar."""
    try:
        result = subprocess.run(
            ["git", "check-ref-format", f"refs/heads/{value}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except (OSError, ValueError):
        return False
    return result.returncode == 0


def _validate_contract(tag: str, contract: object) -> dict[str, Any]:
    if not isinstance(contract, dict) or frozenset(contract) not in {
        frozenset(CONTRACT_KEYS),
        frozenset(CONTRACT_KEYS | {"review_base_sha"}),
        frozenset(CONTRACT_KEYS | {"promotion"}),
        frozenset(CONTRACT_KEYS | {"review_base_sha", "promotion"}),
        frozenset(CONTRACT_KEYS | PUBLICATION_POLICY_KEYS),
        frozenset(CONTRACT_KEYS | PUBLICATION_POLICY_KEYS | {"review_base_sha"}),
        frozenset(CONTRACT_KEYS | PUBLICATION_POLICY_KEYS | {"promotion"}),
        frozenset(
            CONTRACT_KEYS | PUBLICATION_POLICY_KEYS | {"review_base_sha", "promotion"}
        ),
        frozenset(
            CONTRACT_KEYS
            | PUBLICATION_POLICY_KEYS
            | {"recovery_dispatch_ref", "promotion"}
        ),
        frozenset(
            CONTRACT_KEYS
            | PUBLICATION_POLICY_KEYS
            | {"review_base_sha", "recovery_dispatch_ref", "promotion"}
        ),
    }:
        raise ReleaseContractError(f"invalid release contract for {tag}")
    has_publication_policy = PUBLICATION_POLICY_KEYS <= set(contract)
    if bool(PUBLICATION_POLICY_KEYS & set(contract)) != has_publication_policy:
        raise ReleaseContractError(f"incomplete publication policy for {tag}")
    if tag not in HISTORICAL_STRICT_TAGS and not has_publication_policy:
        raise ReleaseContractError(f"{tag} requires an explicit publication policy")
    if has_publication_policy:
        for field, choices in PUBLICATION_POLICIES.items():
            if not isinstance(contract[field], str) or contract[field] not in choices:
                raise ReleaseContractError(f"invalid {field} for {tag}")
        if (
            contract["publication_tip_policy"] == "qualified_candidate_ancestor"
            and "promotion" not in contract
        ):
            raise ReleaseContractError(
                f"{tag} requires a promotion contract for qualified-candidate publication"
            )
        if tag not in HISTORICAL_STRICT_TAGS and (
            contract["tagger_date_policy"] != "independent"
            or contract["source_metadata_date_policy"] != "independent"
            or contract["publication_tip_policy"] != "qualified_candidate_ancestor"
        ):
            raise ReleaseContractError(
                f"{tag} must decouple source dates, tag dates, and qualified branch tips"
            )
        if (
            contract["tagger_date_policy"] == "must_match_metadata"
            and contract["source_metadata_date_policy"] != "consistent"
        ):
            raise ReleaseContractError(
                f"{tag} cannot match one tag date to independent source metadata dates"
            )
    if "recovery_dispatch_ref" in contract:
        if tag != "v0.2.6" or "promotion" not in contract or not has_publication_policy:
            raise ReleaseContractError(f"recovery dispatch is unsupported for {tag}")
        recovery_ref = contract["recovery_dispatch_ref"]
        if (
            not isinstance(recovery_ref, str)
            or recovery_ref != V026_RECOVERY_CONTROL_REF
            or recovery_ref == f"refs/tags/{tag}"
        ):
            raise ReleaseContractError(f"invalid recovery_dispatch_ref for {tag}")
    review_base_sha = contract.get("review_base_sha")
    if review_base_sha is not None and (
        tag
        not in {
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
        or not isinstance(review_base_sha, str)
        or SHA40.fullmatch(review_base_sha) is None
    ):
        raise ReleaseContractError(f"invalid review_base_sha for {tag}")
    if not _safe_path(contract["plan_path"]) or not _safe_path(
        contract["review_evidence_path"]
    ):
        raise ReleaseContractError(f"invalid release path for {tag}")
    for field in (
        "review_evidence_schema",
        "payload_schema",
        "integration_evidence_schema",
    ):
        if not isinstance(contract[field], str) or not contract[field]:
            raise ReleaseContractError(f"invalid {field} for {tag}")
    review_profile = review_evidence_profile(contract["review_evidence_schema"])
    frozen_review_schemas = {
        "v0.2.7": "gwexpy-v027-review-evidence-v2",
        "v0.2.8": "gwexpy-v028-review-evidence-v2",
        "v0.2.9": "gwexpy-v029-review-evidence-v2",
        "v0.2.10": "gwexpy-v0210-review-evidence-v2",
        "v0.2.11": "gwexpy-v0211-review-evidence-v2",
        "v0.2.12": "gwexpy-v0212-review-evidence-v2",
    }
    if tag in frozen_review_schemas and (
        review_profile != "v2"
        or contract["review_evidence_schema"] != frozen_review_schemas[tag]
        or review_base_sha is None
    ):
        raise ReleaseContractError(f"{tag} requires its frozen v2 review profile")
    artifact_prefix = contract["artifact_prefix"]
    if (
        not isinstance(artifact_prefix, str)
        or ARTIFACT_PREFIX.fullmatch(artifact_prefix) is None
    ):
        raise ReleaseContractError(f"invalid artifact_prefix for {tag}")
    lanes = contract["review_lanes"]
    if (
        not isinstance(lanes, dict)
        or not lanes
        or any(not isinstance(lane, str) or not lane for lane in lanes)
        or any(not _sorted_unique(paths) for paths in lanes.values())
    ):
        raise ReleaseContractError(f"invalid review lanes for {tag}")
    if not _sorted_unique(contract["s_to_r_allowed_paths"]):
        raise ReleaseContractError(f"invalid S-to-R paths for {tag}")
    if contract["plan_path"] not in contract["s_to_r_allowed_paths"]:
        raise ReleaseContractError(f"S-to-R paths omit the plan for {tag}")
    if contract["review_evidence_path"] not in contract["s_to_r_allowed_paths"]:
        raise ReleaseContractError(f"S-to-R paths omit review evidence for {tag}")
    # Dispatch still uses trusted main. Only the selected maintenance tip
    # can supply the source for this release.
    if tag in {"v0.2.11", "v0.2.12"}:
        if contract["protected_refs"] != ["maint/0.2"]:
            raise ReleaseContractError(f"invalid protected refs for {tag}")
    elif not _protected_refs(
        contract["protected_refs"],
        allow_main_only=tag in {"v0.2.7", "v0.2.8", "v0.2.9", "v0.2.10"},
    ) or (
        tag in {"v0.2.7", "v0.2.8", "v0.2.9", "v0.2.10"}
        and contract["protected_refs"] != ["main"]
    ):
        raise ReleaseContractError(f"invalid protected refs for {tag}")
    if "promotion" in contract:
        _validate_promotion(tag, contract["promotion"])
    return contract


def _load_contracts() -> dict[str, dict[str, Any]]:
    try:
        data = json.loads(
            CONTRACT_PATH.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
        )
    except (OSError, json.JSONDecodeError, _DuplicateJSONKey) as exc:
        raise ReleaseContractError("invalid release contracts document") from exc
    if (
        not isinstance(data, dict)
        or set(data) != {"schema", "releases"}
        or data["schema"] != CONTRACT_SCHEMA
        or not isinstance(data["releases"], dict)
        or not data["releases"]
    ):
        raise ReleaseContractError("invalid release contracts document")
    releases: dict[str, dict[str, Any]] = {}
    for tag, contract in data["releases"].items():
        if not isinstance(tag, str) or RELEASE_TAG.fullmatch(tag) is None:
            raise ReleaseContractError("release contracts contain an invalid tag")
        releases[tag] = _validate_contract(tag, contract)
    return releases


def release_contract(tag: str) -> dict[str, Any]:
    """Return a defensive copy of the exact contract for *tag*.

    SemVer syntax alone is not authorization: unlisted releases fail closed.
    """
    try:
        contract = _load_contracts()[tag]
    except KeyError as exc:
        raise ReleaseContractError(f"unsupported release tag: {tag}") from exc
    return copy.deepcopy(contract)


def protected_refs(tag: str) -> list[str]:
    """Return the validated protected branch names for an exact release tag."""
    return list(release_contract(tag)["protected_refs"])


def release_policies(tag: str) -> dict[str, str | None]:
    """Return source-date, tag-date, protected-tip, and recovery-ref policy.

    Contracts that predate these explicit fields retain their historical
    strict defaults: consistent source dates, tagger date matching metadata,
    and exact protected tips. The v0.2.6 recovery entry explicitly decouples
    those dates and allows qualified candidates to remain ancestors of
    advanced protected tips.
    """
    contract = release_contract(tag)
    return {
        "tagger_date_policy": str(
            contract.get("tagger_date_policy", "must_match_metadata")
        ),
        "source_metadata_date_policy": str(
            contract.get("source_metadata_date_policy", "consistent")
        ),
        "publication_tip_policy": str(
            contract.get("publication_tip_policy", "exact_tip")
        ),
        "recovery_dispatch_ref": (
            str(contract["recovery_dispatch_ref"])
            if "recovery_dispatch_ref" in contract
            else None
        ),
    }


def main(argv: list[str] | None = None) -> int:
    """Print an exact-tag workflow value selected from the release contract."""
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--protected-ref", metavar="EXPECTED_TAG")
    selection.add_argument("--review-evidence-path", metavar="EXPECTED_TAG")
    selection.add_argument("--release-policy", metavar="EXPECTED_TAG")
    args = parser.parse_args(argv)
    try:
        if args.protected_ref is not None:
            print(*protected_refs(args.protected_ref), sep="\n")
        elif args.review_evidence_path is not None:
            contract = release_contract(args.review_evidence_path)
            print(contract["review_evidence_path"])
        else:
            policies = release_policies(args.release_policy)
            for key, value in policies.items():
                print(f"{key}={value if value is not None else ''}")
    except ReleaseContractError as exc:
        print(f"release contract failed: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
