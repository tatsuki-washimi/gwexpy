#!/usr/bin/env python3
"""Docs notebook shadow-CI trial harness (Step 1 only, manual dispatch).

Two workflows use this harness:

* ``docs-notebook-seed-shadow.yml`` builds one hardcoded, already-merged
  ``main`` snapshot cold (empty jupyter-cache) and uploads a seed artifact
  containing the executed notebook records.
* ``docs-notebook-shadow-trial.yml`` runs the same snapshot cold and warm in
  one job (paired sequential, so both phases share one environment setup),
  importing only verified eligible seed records into the warm build, then
  compares per-notebook outputs between the two builds.

Safety invariants enforced here:

* Snapshots are hardcoded full SHAs of already-merged commits; dispatch
  inputs can only select among them, never supply arbitrary code.  The
  one extra choice, ``head``, selects the dispatched protected-``main``
  HEAD itself (``github.sha``, from the trusted context, not an input).
  A ``head`` seed is then accepted only by a ``head`` trial dispatched on
  the very same commit: seed source == REST producer head == trial study
  == trial harness HEAD (``dispatch-head`` binding).  The original
  ``fixed-1037`` binding for #1038/#1039 is unchanged.
* The harness is checked out separately from the study source and only
  harness code (from the dispatched ``main`` ref) drives the trial.  The
  study checkout is the snapshot under test.
* Seed artifacts are accepted only from a trusted producer run looked up by
  run ID over the GitHub REST API (``main`` branch, ``workflow_dispatch``,
  successful conclusion, matching workflow/attempt, SHA in protected
  history ancestry), and the server-provided artifact SHA-256 digest is
  verified against the downloaded ZIP bytes *before* safe extraction.
* Common-fingerprint mismatch, MD5 hash collisions between distinct
  books, digest/provenance failures, or eligible-book output mismatches
  fail the trial.  The explicit ``code-change-control`` mode instead
  expects a fingerprint mismatch (synthetic comment) and requires zero
  warm hits.
* The 17 conservative exclusion stems are always executed fresh in EN;
  JA builds read the current run's EN cache records, never seed records
  directly.

The reference wall time for snapshot #1039's Docs PR documentation job
(1459 seconds) is recorded in every trial report for scale.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SEED_SCHEMA = "gwexpy-docs-notebook-seed-v1"
FP_SCHEMA = "shadow-fp-v1"
SEED_WORKFLOW_PATH = ".github/workflows/docs-notebook-seed-shadow.yml"
REFERENCE_1039_SECONDS = 1459

# Hardcoded, already-merged main snapshots (PR number -> merge commit).
SNAPSHOTS = {
    "1037": "75f7f639f8210e644c155139e8bf667ea06a422d",
    "1038": "fa90eef2ebed4c49af906ceb6f2f4a82c1d5df85",
    "1039": "876d1c211d3eb75317160dd66df7095c76508083",
}
TRIAL_SNAPSHOTS = ("1038", "1039")
# Pseudo-snapshot selecting the dispatched protected-main HEAD itself
# (``github.sha``).  Seed and trial are then bound to one identical SHA:
# seed source == REST producer head == trial study == trial harness HEAD.
HEAD_SNAPSHOT = "head"
FIXED_BINDING = "fixed-1037"
HEAD_BINDING = "dispatch-head"
SEED_BINDINGS = (FIXED_BINDING, HEAD_BINDING)
FULL_SHA_RE = re.compile(r"^[0-9a-f]{40}$")

# Conservative cross-run reuse exclusions (17 books, by notebook stem).
# These books use time/host/temp paths, randomness, or write/read sidecar
# files, so warm reuse is never attempted for them in this trial.
EXCLUDED_STEMS = (
    "advanced_arima",
    "calibration_units_contract",
    "case_dttxml_calibration",
    "case_gbd_format",
    "case_hdf5_provenance",
    "case_segment_analysis",
    "chunked_long_data",
    "control_frd_roundtrip",
    "event_catalog_timeseries",
    "intro_histogram",
    "intro_interop",
    "intro_noise",
    "intro_segment_table",
    "intro_timeseries",
    "long_term_trend",
    "resonance_discovery_q",
    "root_to_python_migration",
)

EXECUTION_CODE_FILES = (
    "scripts/prepare_public_docs.py",
    "scripts/verify_public_examples.py",
    "scripts/check_public_docs.py",
    "docs_redesign/conf.py",
)
DATA_DIRS = (
    "tests/data",
    "tests/fixtures/data",
    "tests/sample-data",
    "docs/_static/samples",
    "docs_redesign/_static/samples",
)
ENV_KEYS = (
    "MPLBACKEND",
    "CUDA_VISIBLE_DEVICES",
    "GWEXPY_DOCS_BUILD",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "GWEXPY_NB_TIMEOUT",
)
ARTIFACT_NAME_RE = re.compile(r"^docs-notebook-seed-v1-(\d+)-(\d+)$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
MAX_ZIP_TOTAL_BYTES = 2_000_000_000
MAX_ZIP_FILE_BYTES = 512_000_000
CONTROL_MARKER = (
    "# gwexpy shadow-trial synthetic fingerprint control (no behavior change)"
)
CONTROL_TARGET = "gwexpy/__init__.py"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 64), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def run_git(
    repo: Path, *args: str, check: bool = True
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        text=True,
        capture_output=True,
        check=check,
    )


def git_head(repo: Path) -> str:
    return run_git(repo, "rev-parse", "HEAD").stdout.strip()


def git_tree(repo: Path) -> str:
    """Source tree ID (``HEAD^{tree}``) of a checkout."""
    return run_git(repo, "rev-parse", "HEAD^{tree}").stdout.strip()


def working_tree_info(repo: Path) -> dict[str, Any]:
    """Uncommitted working-tree changes vs HEAD, with content digests.

    Distinguishes the committed tree (``git_tree``) from the content
    actually tested when the working tree is dirty, as in the explicit
    code-change-control mode.
    """
    changed: dict[str, str] = {}
    diff = run_git(repo, "diff", "--name-only", "-z", "HEAD", check=False)
    rels = [p for p in diff.stdout.split("\0") if p] if diff.returncode == 0 else []
    untracked = run_git(repo, "ls-files", "-o", "--exclude-standard", "-z", check=False)
    if untracked.returncode == 0:
        rels.extend(p for p in untracked.stdout.split("\0") if p)
    for rel in sorted(set(rels)):
        path = repo / rel
        if path.is_file():
            changed[rel] = sha256_file(path)
    return {"dirty": bool(changed), "changed_sha256": changed}


def is_ancestor(repo: Path, ancestor: str, descendant: str) -> bool:
    return (
        run_git(
            repo, "merge-base", "--is-ancestor", ancestor, descendant, check=False
        ).returncode
        == 0
    )


# ---------------------------------------------------------------------------
# Fingerprints
# ---------------------------------------------------------------------------


def tracked_files(repo: Path, prefix: str) -> list[str]:
    """Tracked files under ``prefix`` (falls back to a filesystem walk)."""
    result = run_git(repo, "ls-files", "-z", "--", prefix, check=False)
    if result.returncode == 0:
        return sorted(p for p in result.stdout.split("\0") if p)
    root = repo / prefix
    return sorted(
        path.relative_to(repo).as_posix()
        for path in root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    )


def file_inventory(root: Path, relatives: list[str]) -> list[dict[str, str]]:
    return [
        {"path": rel, "sha256": sha256_file(root / rel)}
        for rel in relatives
        if (root / rel).is_file()
    ]


def data_inventory(root: Path) -> list[dict[str, str]]:
    inventory: list[dict[str, str]] = []
    for directory in DATA_DIRS:
        base = root / directory
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file():
                inventory.append(
                    {
                        "path": path.relative_to(root).as_posix(),
                        "sha256": sha256_file(path),
                    }
                )
    return inventory


def blas_component() -> str:
    try:
        import numpy as np

        config = getattr(np.__config__, "CONFIG", None)
        return repr(config) if config is not None else "numpy-config-unavailable"
    except Exception:  # pragma: no cover - numpy is present in the docs env
        return "numpy-unavailable"


def compute_common_fingerprint(study_root: Path) -> dict[str, Any]:
    """Fingerprint everything that must match for cross-run reuse.

    Covers the tracked ``gwexpy`` resources (``.py``, ``.md``, ``py.typed``
    and any other tracked file), the execution/preparation code, shared
    data fixtures, the interpreter, resolved packages, BLAS/backend
    configuration, and the execution-relevant environment variables.
    The components are returned alongside the digest so mismatch reports
    can name exactly which component drifted.
    """
    from importlib.metadata import distributions

    packages = sorted(
        [str(d.metadata["Name"]), d.version]
        for d in distributions()
        if d.metadata.get("Name")
    )
    components: dict[str, Any] = {
        "fp_schema": FP_SCHEMA,
        "python": sys.version,
        "platform_machine": platform.machine(),
        "platform_system": platform.system(),
        "packages": packages,
        "blas_config": blas_component(),
        "env": {key: os.environ.get(key, "") for key in ENV_KEYS},
        "gwexpy_tracked": file_inventory(
            study_root, tracked_files(study_root, "gwexpy")
        ),
        "execution_code": file_inventory(study_root, list(EXECUTION_CODE_FILES)),
        "data_fixtures": data_inventory(study_root),
    }
    return {
        "sha256": sha256_bytes(canonical_json_bytes(components)),
        "components": components,
    }


def _inventory_diff(
    name: str, left: list[dict[str, str]], right: list[dict[str, str]]
) -> dict[str, Any]:
    left_by_path = {row["path"]: row["sha256"] for row in left}
    right_by_path = {row["path"]: row["sha256"] for row in right}
    return {
        "component": name,
        "added": sorted(set(right_by_path) - set(left_by_path)),
        "removed": sorted(set(left_by_path) - set(right_by_path)),
        "changed": sorted(
            path
            for path in set(left_by_path) & set(right_by_path)
            if left_by_path[path] != right_by_path[path]
        ),
    }


def fingerprint_component_diffs(
    seed_components: dict[str, Any], study_components: dict[str, Any]
) -> list[dict[str, Any]]:
    """Summarize which fingerprint components differ (seed vs study)."""
    diffs: list[dict[str, Any]] = []
    for key in sorted(set(seed_components) | set(study_components)):
        seed_value = seed_components.get(key)
        study_value = study_components.get(key)
        if seed_value == study_value:
            continue
        if key in {"gwexpy_tracked", "execution_code", "data_fixtures"}:
            diffs.append(_inventory_diff(key, seed_value or [], study_value or []))
        elif key == "packages":
            seed_pkgs = {row[0]: row[1] for row in seed_value or []}
            study_pkgs = {row[0]: row[1] for row in study_value or []}
            diffs.append(
                {
                    "component": "packages",
                    "added": sorted(set(study_pkgs) - set(seed_pkgs)),
                    "removed": sorted(set(seed_pkgs) - set(study_pkgs)),
                    "changed": [
                        {
                            "name": name,
                            "seed": seed_pkgs[name],
                            "study": study_pkgs[name],
                        }
                        for name in sorted(set(seed_pkgs) & set(study_pkgs))
                        if seed_pkgs[name] != study_pkgs[name]
                    ],
                }
            )
        elif isinstance(seed_value, dict) and isinstance(study_value, dict):
            changed_keys = [
                k
                for k in sorted(set(seed_value) | set(study_value))
                if seed_value.get(k) != study_value.get(k)
            ]
            diffs.append({"component": key, "changed_keys": changed_keys})
        else:
            diffs.append(
                {
                    "component": key,
                    "seed": str(seed_value)[:200],
                    "study": str(study_value)[:200],
                }
            )
    return diffs


def list_public_books(docs_root: Path) -> list[str]:
    """Public notebook paths relative to ``docs_redesign`` (``_build`` excluded)."""
    books = []
    for path in sorted(docs_root.rglob("*.ipynb")):
        rel = path.relative_to(docs_root)
        if "_build" in rel.parts:
            continue
        books.append(rel.as_posix())
    return books


def join_source(source: Any) -> str:
    if isinstance(source, str):
        return source
    if isinstance(source, list):
        return "".join(str(part) for part in source)
    return ""


def book_fingerprint(docs_root: Path, rel: str) -> str:
    """Per-book fingerprint: relative path, code cells, kernelspec, siblings.

    Sibling files (non-notebook files in the notebook's directory tree) are
    included conservatively: any shared-input change next to the book
    invalidates it, even if the book does not read that particular file.
    """
    notebook = read_json(docs_root / rel)
    cells = [
        {
            "source": join_source(cell.get("source", "")),
            "metadata": cell.get("metadata", {}),
        }
        for cell in notebook.get("cells", [])
        if cell.get("cell_type") == "code"
    ]
    parent = (docs_root / rel).parent
    siblings = [
        {
            "path": path.relative_to(docs_root).as_posix(),
            "sha256": sha256_file(path),
        }
        for path in sorted(parent.rglob("*"))
        if path.is_file()
        and path.suffix != ".ipynb"
        and "_build" not in path.relative_to(docs_root).parts
        and "__pycache__" not in path.parts
    ]
    payload = {
        "path": rel,
        "kernelspec": notebook.get("metadata", {}).get("kernelspec"),
        "cells": cells,
        "siblings": siblings,
    }
    return sha256_bytes(canonical_json_bytes(payload))


def jupyter_md5_hashkey(notebook: dict[str, Any]) -> str | None:
    """MD5 hashkey from jupyter-cache itself, or ``None`` when unavailable.

    Loads the notebook JSON through nbformat and delegates to
    ``JupyterCacheBase.create_hashed_notebook`` so the trial always uses
    the installed library's own algorithm (no copied implementation).
    Returns ``None`` only when nbformat/jupyter-cache are not importable
    in the current environment; the docs build environment always has
    both via myst-nb, and the import step re-verifies through the cache.
    """
    try:
        import nbformat as nbf
        from jupyter_cache.cache.main import JupyterCacheBase
    except ImportError:
        return None
    payload = copy.deepcopy(notebook)
    # Normalize cell sources to the joined-string form nbformat's reader
    # produces: jupyter-cache hashes the serialized notebook, and list
    # vs string source forms hash differently for some notebooks
    # (verified identical to the nbf.read form on all public books).
    for cell in payload.get("cells", []):
        source = cell.get("source")
        if isinstance(source, list):
            cell["source"] = "".join(str(part) for part in source)
    nb = nbf.from_dict(payload)
    cache = JupyterCacheBase("shadow-hashkey-probe")  # create_hashed_notebook is pure
    _, hashkey = cache.create_hashed_notebook(nb)
    return hashkey


def study_book_records(study_root: Path, prepared_docs: Path) -> list[dict[str, Any]]:
    docs_root = study_root / "docs_redesign"
    records = []
    for rel in list_public_books(docs_root):
        notebook = read_json(prepared_docs / rel)
        records.append(
            {
                "path": rel,
                "stem": Path(rel).stem,
                "excluded": Path(rel).stem in EXCLUDED_STEMS,
                "book_fingerprint": book_fingerprint(docs_root, rel),
                "md5_hashkey": jupyter_md5_hashkey(notebook),
            }
        )
    return records


# ---------------------------------------------------------------------------
# Seed bundle: extraction, verification, eligibility planning
# ---------------------------------------------------------------------------


def parse_sqlite_timestamp(value: str) -> float | None:
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            parsed = datetime.strptime(value, fmt).replace(tzinfo=UTC)
            return parsed.timestamp()
        except ValueError:
            continue
    return None


def discover_cache_dir(docs_src: Path) -> Path:
    cache_root = docs_src / "_build" / "jupyter-cache"
    candidates = (
        sorted(p for p in cache_root.glob("*") if p.is_dir())
        if cache_root.is_dir()
        else []
    )
    if len(candidates) != 1:
        raise SystemExit(
            f"Expected exactly one jupyter-cache fingerprint dir, found {candidates}"
        )
    return candidates[0]


def executed_map(cache_dir: Path, docs_src: Path) -> dict[str, dict[str, Any]]:
    """Map book-relative path -> executed record, via the cache sqlite DB."""
    db_path = cache_dir / "global.db"
    if not db_path.is_file():
        raise SystemExit(f"jupyter-cache DB not found: {db_path}")
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            "SELECT uri, hashkey, created, data FROM nbcache"
        ).fetchall()
    finally:
        connection.close()
    resolved_src = docs_src.resolve()
    result: dict[str, dict[str, Any]] = {}
    for uri, hashkey, created, data in rows:
        try:
            rel = Path(uri).resolve().relative_to(resolved_src).as_posix()
        except ValueError:
            continue
        execution_seconds = None
        if data:
            try:
                execution_seconds = json.loads(data).get("execution_seconds")
            except (TypeError, ValueError):
                execution_seconds = None
        result[rel] = {
            "hashkey": hashkey,
            "created": created,
            "created_ts": parse_sqlite_timestamp(str(created)) if created else None,
            "execution_seconds": execution_seconds,
            "executed_path": str(cache_dir / "executed" / hashkey / "base.ipynb"),
        }
    return result


def cold_classification_problems(build_info: dict[str, Any]) -> list[str]:
    """Problems with a cold build's classification/JA evidence.

    A genuine cold build from an empty cache must execute every book in
    EN (all misses, crosscheck clean) and must re-execute nothing in JA:
    every JA book reads the current run's EN record (zero JA executions,
    JA cached lines equal to the book count).
    """
    problems: list[str] = []
    classification = build_info.get("classification", {})
    if not classification.get("crosscheck_ok"):
        detail = classification.get("problems") or ["crosscheck failed"]
        problems.extend(f"classification: {item}" for item in detail)
    books = classification.get("books", [])
    non_miss = [row["path"] for row in books if row.get("decision") != "miss"]
    if non_miss:
        problems.append(f"cold books not all misses: {non_miss}")
    if build_info.get("ja_executed_lines", 0) != 0:
        problems.append(
            f"JA re-executed {build_info.get('ja_executed_lines')} books (expected 0)"
        )
    ja_cached = build_info.get("ja_cached_lines")
    if ja_cached is not None and ja_cached != len(books):
        problems.append(f"JA cached lines ({ja_cached}) != book count ({len(books)})")
    return problems


def extract_seed_bundle(
    *,
    study_root: Path,
    docs_src: Path,
    seed_out: Path,
    producer: dict[str, Any],
    build_json: Path | None,
    source_kind: str = FIXED_BINDING,
) -> dict[str, Any]:
    if source_kind not in SEED_BINDINGS:
        raise ValueError(f"unknown seed source kind: {source_kind!r}")
    # A seed may only be extracted from a verified all-miss cold build;
    # otherwise the producer must not upload an artifact at all.
    if build_json is not None and build_json.is_file():
        cold_problems = cold_classification_problems(read_json(build_json))
        if cold_problems:
            raise SystemExit(
                "cold seed classification check failed: " + "; ".join(cold_problems)
            )
    source_revision = git_head(study_root)
    # A dispatch-head seed is valid only when the study source *is* the
    # producer run's dispatched main HEAD (one SHA for source and harness).
    if source_kind == HEAD_BINDING and source_revision != producer.get("head_sha"):
        raise SystemExit(
            f"dispatch-head seed source {source_revision!r} is not the producer "
            f"dispatched head {producer.get('head_sha')!r}"
        )
    cache_dir = discover_cache_dir(docs_src)
    executed = executed_map(cache_dir, docs_src)
    docs_root = study_root / "docs_redesign"
    books: list[dict[str, Any]] = []
    for rel in list_public_books(docs_src):
        record = executed.get(rel)
        if record is None:
            raise SystemExit(f"No executed record for book {rel} in seed cold build")
        executed_path = Path(record["executed_path"])
        target = seed_out / "records" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(executed_path, target)
        books.append(
            {
                "path": rel,
                "stem": Path(rel).stem,
                "excluded": Path(rel).stem in EXCLUDED_STEMS,
                "book_fingerprint": book_fingerprint(docs_root, rel),
                "md5_hashkey": record["hashkey"],
                "execution_seconds": record["execution_seconds"],
                "record_file": Path("records", rel).as_posix(),
                "record_sha256": sha256_file(target),
            }
        )
    fingerprint = compute_common_fingerprint(study_root)
    manifest: dict[str, Any] = {
        "schema": SEED_SCHEMA,
        "fp_schema": FP_SCHEMA,
        "producer": producer,
        "source": {"revision": source_revision, "ref": "main", "kind": source_kind},
        "common_fingerprint": fingerprint,
        "excluded_stems": list(EXCLUDED_STEMS),
        "books": books,
    }
    seed_out.mkdir(parents=True, exist_ok=True)
    write_json(seed_out / "manifest.json", manifest)
    if build_json is not None and build_json.is_file():
        shutil.copyfile(build_json, seed_out / "producer-build.json")
    return manifest


def verify_seed_files(seed_dir: Path, manifest: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for book in manifest.get("books", []):
        target = seed_dir / book["record_file"]
        if not target.is_file():
            errors.append(f"missing seed record file: {book['record_file']}")
        elif sha256_file(target) != book["record_sha256"]:
            errors.append(f"seed record digest mismatch: {book['record_file']}")
    return errors


def find_md5_collisions(entries: list[dict[str, Any]]) -> list[str]:
    """Distinct books (different fingerprints) sharing one MD5 hashkey."""
    by_hashkey: dict[str, set[str]] = defaultdict(set)
    paths_by_hashkey: dict[str, set[str]] = defaultdict(set)
    for entry in entries:
        hashkey = entry.get("md5_hashkey")
        if not hashkey:
            continue
        by_hashkey[hashkey].add(entry["book_fingerprint"])
        paths_by_hashkey[hashkey].add(entry["path"])
    return [
        f"md5 hashkey {hashkey} collides across books {sorted(paths_by_hashkey[hashkey])}"
        for hashkey, fingerprints in sorted(by_hashkey.items())
        if len(fingerprints) > 1
    ]


def build_plan(
    *,
    manifest: dict[str, Any],
    study_books: list[dict[str, Any]],
    common_match: bool,
    mode: str,
) -> dict[str, Any]:
    """Decide import vs fresh execution per book. Pure: dicts in, plan out."""
    failures: list[str] = []
    seed_books = manifest.get("books", [])
    path_counts = Counter(book["path"] for book in seed_books)
    for path, count in sorted(path_counts.items()):
        if count > 1:
            failures.append(f"duplicate seed record for {path}")
    failures.extend(find_md5_collisions(seed_books))
    failures.extend(find_md5_collisions(study_books))
    if mode == "code-change-control" and common_match:
        failures.append(
            "code-change-control expected a fingerprint mismatch but fingerprints match"
        )

    seed_by_path = {book["path"]: book for book in seed_books}
    plan_books: list[dict[str, Any]] = []
    for book in sorted(study_books, key=lambda row: row["path"]):
        seed_book = seed_by_path.get(book["path"])
        if book["excluded"]:
            decision, reason = "miss", "excluded-stem"
        elif mode == "code-change-control":
            decision, reason = "miss", "code-change-control-fingerprint-mismatch"
        elif not common_match:
            decision, reason = "miss", "common-fingerprint-mismatch"
        elif seed_book is None:
            decision, reason = "miss", "not-in-seed"
        elif seed_book["book_fingerprint"] != book["book_fingerprint"]:
            decision, reason = "miss", "book-fingerprint-mismatch"
        elif (
            seed_book.get("md5_hashkey")
            and book.get("md5_hashkey")
            and seed_book["md5_hashkey"] != book["md5_hashkey"]
        ):
            decision, reason = "miss", "md5-hashkey-mismatch"
        else:
            decision, reason = "import", "eligible"
        plan_books.append(
            {
                "path": book["path"],
                "stem": book["stem"],
                "excluded": book["excluded"],
                "decision": decision,
                "reason": reason,
                "md5_hashkey": book.get("md5_hashkey"),
                "book_fingerprint": book["book_fingerprint"],
            }
        )
    return {
        "mode": mode,
        "common_fingerprint_match": common_match,
        "failures": failures,
        "books": plan_books,
        "import_count": sum(1 for row in plan_books if row["decision"] == "import"),
    }


# ---------------------------------------------------------------------------
# Seed provenance / SHA binding checks
# ---------------------------------------------------------------------------


def verify_seed_bindings(
    manifest: dict[str, Any],
    provenance: dict[str, Any],
    *,
    study_sha: str,
    harness_head: str,
    seed_ancestor_of_study: bool,
    seed_ancestor_of_harness_head: bool,
    study_ancestor_of_harness_head: bool,
    run_head_ancestor_of_harness_head: bool,
    binding: str = FIXED_BINDING,
) -> list[str]:
    """Bind the manifest and REST producer run to the selected study revision.

    ``binding`` is chosen by the *consumer's* own dispatch input, never by
    the manifest.  ``fixed-1037`` (default) keeps the original contract
    below.  ``dispatch-head`` instead requires a single identical SHA:
    manifest source revision == REST-verified producer ``run.head_sha`` ==
    trial study SHA == consumer harness HEAD, and the manifest must
    declare ``source.kind == "dispatch-head"``.  All other producer/REST
    checks apply unchanged in both bindings.

    For the fixed-1037 binding, the following SHAs have distinct roles:

    * ``producer.head_sha`` / REST ``run.head_sha``: the dispatched
      ``main`` HEAD (harness revision) of the producer run.  This is
      normally *newer* than the seed snapshot.
    * ``manifest.source.revision``: the pinned, already-merged study
      snapshot the seed was built from (one of ``SNAPSHOTS`` values).

    The seed snapshot must be an ancestor of both the trial study SHA
    and the current harness ``main`` HEAD; the study SHA and the
    producer run head must each be ancestors of the current harness
    HEAD (protected-history membership).  Ancestry booleans are computed
    by the caller with a full-history harness checkout.
    """
    if binding not in SEED_BINDINGS:
        raise ValueError(f"unknown seed binding: {binding!r}")
    errors: list[str] = []
    if manifest.get("schema") != SEED_SCHEMA:
        errors.append(f"unexpected seed schema: {manifest.get('schema')!r}")
    producer = manifest.get("producer", {})
    run = provenance.get("run", {})
    if str(producer.get("run_id")) != str(run.get("id")):
        errors.append("manifest producer run_id does not match REST run")
    if str(producer.get("run_attempt")) != str(run.get("run_attempt")):
        errors.append("manifest producer run_attempt does not match REST run")
    if producer.get("head_sha") != run.get("head_sha"):
        errors.append("manifest producer head_sha does not match REST run head_sha")
    if producer.get("workflow_path") != SEED_WORKFLOW_PATH:
        errors.append("manifest producer workflow_path mismatch")
    if producer.get("ref_name") != "main":
        errors.append("manifest producer ref_name is not main")
    if producer.get("ref") != "refs/heads/main":
        errors.append("manifest producer ref is not refs/heads/main")
    source = manifest.get("source", {})
    seed_sha = source.get("revision")
    source_kind = source.get("kind")
    if binding == FIXED_BINDING:
        # Seeds produced before ``source.kind`` existed carry no kind.
        if source_kind not in (None, FIXED_BINDING):
            errors.append(
                f"manifest source kind {source_kind!r} cannot satisfy the fixed #1037 binding"
            )
        if seed_sha != SNAPSHOTS["1037"]:
            errors.append(
                f"manifest source revision is not the fixed baseline #1037 snapshot: {seed_sha!r}"
            )
    else:
        if source_kind != HEAD_BINDING:
            errors.append(
                f"manifest source kind {source_kind!r} is not {HEAD_BINDING!r}"
            )
        if not seed_sha or seed_sha != run.get("head_sha"):
            errors.append(
                "manifest source revision is not the producer run head_sha "
                f"(dispatch-head binding): {seed_sha!r}"
            )
        if study_sha != seed_sha:
            errors.append(
                f"study SHA {study_sha!r} is not the dispatch-head seed source {seed_sha!r}"
            )
        if harness_head != seed_sha:
            errors.append(
                f"consumer harness HEAD {harness_head!r} is not the dispatch-head seed "
                f"source {seed_sha!r}; dispatch seed and trial on the same main commit"
            )
    if not seed_ancestor_of_study:
        errors.append("seed snapshot SHA is not an ancestor of the study SHA")
    if not seed_ancestor_of_harness_head:
        errors.append("seed snapshot SHA is not an ancestor of the current main HEAD")
    if not study_ancestor_of_harness_head:
        errors.append("study SHA is not an ancestor of the current main HEAD")
    if not run_head_ancestor_of_harness_head:
        errors.append(
            "producer run head SHA is not an ancestor of the current main HEAD"
        )
    return errors


# ---------------------------------------------------------------------------
# GitHub REST seed fetching, digest verification, safe extraction
# ---------------------------------------------------------------------------


def parse_artifact_digest(digest: Any) -> str:
    if not isinstance(digest, str):
        raise ValueError("artifact digest is missing")
    value = digest.strip().lower().removeprefix("sha256:")
    if not SHA256_RE.fullmatch(value):
        raise ValueError(f"malformed artifact digest: {digest!r}")
    return value


def verify_run_provenance(
    run: dict[str, Any], *, repo: str, workflow_id: Any, workflow_path: str
) -> list[str]:
    """Pure provenance checks on a workflow-run REST payload."""
    errors: list[str] = []
    if run.get("head_branch") != "main":
        errors.append(
            f"producer run head_branch is not main: {run.get('head_branch')!r}"
        )
    if run.get("event") != "workflow_dispatch":
        errors.append(
            f"producer run event is not workflow_dispatch: {run.get('event')!r}"
        )
    if run.get("status") != "completed" or run.get("conclusion") != "success":
        errors.append(
            f"producer run did not succeed: status={run.get('status')!r} conclusion={run.get('conclusion')!r}"
        )
    if run.get("path") != workflow_path:
        errors.append(
            f"producer run path is not the seed workflow: {run.get('path')!r}"
        )
    if workflow_id is not None and run.get("workflow_id") != workflow_id:
        errors.append("producer run workflow_id does not match the seed workflow")
    head_repo = run.get("head_repository")
    if head_repo is not None and head_repo.get("full_name") != repo:
        errors.append(
            f"producer run head repository is not {repo}: {head_repo.get('full_name')!r}"
        )
    if not isinstance(run.get("head_sha"), str) or not re.fullmatch(
        r"[0-9a-f]{40}", run["head_sha"]
    ):
        errors.append("producer run head_sha is not a full SHA")
    return errors


def workflow_api_id(workflow_path: str) -> str:
    """Workflow identifier for ``GET /actions/workflows/{id}``.

    The REST endpoint accepts the workflow file *basename* (a full path
    such as ``.github/workflows/docs-pr.yml`` returns 404).
    """
    return Path(workflow_path).name


def select_seed_artifact(
    artifacts: list[dict[str, Any]], *, run_id: int, run_attempt: int
) -> dict[str, Any]:
    candidates = []
    for artifact in artifacts:
        match = ARTIFACT_NAME_RE.fullmatch(str(artifact.get("name", "")))
        if (
            match
            and int(match.group(1)) == run_id
            and int(match.group(2)) == run_attempt
        ):
            candidates.append(artifact)
    live = [a for a in candidates if a.get("expired") is not True]
    if len(live) != 1:
        raise ValueError(
            f"expected exactly one live seed artifact for run {run_id} attempt {run_attempt}, "
            f"found {len(live)} (total matching: {len(candidates)})"
        )
    return live[0]


def safe_extract_zip(zip_path: Path, dest: Path) -> list[str]:
    """Extract a ZIP defensively: no traversal, links, duplicates, or oversize."""
    dest.mkdir(parents=True, exist_ok=True)
    resolved_dest = dest.resolve()
    seen: set[str] = set()
    extracted: list[str] = []
    total = 0
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            name = info.filename
            if name.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", name):
                raise ValueError(f"unsafe absolute zip entry: {name!r}")
            parts = [part for part in name.split("/") if part not in ("", ".")]
            if any(part == ".." for part in parts):
                raise ValueError(f"unsafe traversal zip entry: {name!r}")
            if name in seen:
                raise ValueError(f"duplicate zip entry: {name!r}")
            seen.add(name)
            mode = (info.external_attr >> 16) & 0o170000
            if mode not in (0, 0o100000, 0o040000):
                raise ValueError(
                    f"unsafe non-regular zip entry (mode {mode:o}): {name!r}"
                )
            if info.file_size > MAX_ZIP_FILE_BYTES:
                raise ValueError(f"zip entry too large: {name!r}")
            total += info.file_size
            if total > MAX_ZIP_TOTAL_BYTES:
                raise ValueError("zip exceeds total size cap")
            target = (
                (resolved_dest / "/".join(parts)).resolve() if parts else resolved_dest
            )
            if resolved_dest not in target.parents and target != resolved_dest:
                raise ValueError(f"zip entry escapes destination: {name!r}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, target.open("wb") as out:
                shutil.copyfileobj(source, out, length=1024 * 64)
            extracted.append("/".join(parts))
    return extracted


def _gh_api_json(args: list[str]) -> Any:
    result = subprocess.run(["gh", "api", *args], text=True, capture_output=True)
    if result.returncode != 0:
        raise SystemExit(f"gh api {' '.join(args)} failed: {result.stderr.strip()}")
    return json.loads(result.stdout)


def _gh_api_to_file(args: list[str], target: Path) -> None:
    with target.open("wb") as handle:
        result = subprocess.run(
            ["gh", "api", *args], stdout=handle, stderr=subprocess.PIPE
        )
    if result.returncode != 0:
        raise SystemExit(
            f"gh api {' '.join(args)} failed: {result.stderr.decode(errors='replace').strip()}"
        )


def fetch_seed(
    *,
    repo: str,
    run_id: int,
    out_dir: Path,
    work_dir: Path,
    workflow_path: str = SEED_WORKFLOW_PATH,
) -> dict[str, Any]:
    """Look up the trusted producer run, verify its artifact digest, extract.

    Uses the ``gh`` CLI (preinstalled on GitHub runners) so the token comes
    from the environment only and redirect handling for the ZIP download
    stays inside GitHub's client.  The downloaded ZIP's SHA-256 must equal
    the server-provided artifact digest before any extraction happens.
    """
    if shutil.which("gh") is None:
        raise SystemExit("gh CLI is required to fetch the seed artifact")
    started = time.time()
    workflow = _gh_api_json(
        [f"repos/{repo}/actions/workflows/{workflow_api_id(workflow_path)}"]
    )
    run = _gh_api_json([f"repos/{repo}/actions/runs/{run_id}"])
    if int(run.get("id", -1)) != run_id:
        raise SystemExit(f"run lookup returned a different run: {run.get('id')!r}")
    errors = verify_run_provenance(
        run, repo=repo, workflow_id=workflow.get("id"), workflow_path=workflow_path
    )
    if errors:
        raise SystemExit("producer run provenance rejected: " + "; ".join(errors))
    attempt = int(run["run_attempt"])
    artifacts: list[dict[str, Any]] = []
    page = 1
    while True:
        payload = _gh_api_json(
            [f"repos/{repo}/actions/runs/{run_id}/artifacts?per_page=100&page={page}"]
        )
        batch = payload.get("artifacts", [])
        artifacts.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    try:
        artifact = select_seed_artifact(artifacts, run_id=run_id, run_attempt=attempt)
        expected_digest = parse_artifact_digest(artifact.get("digest"))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    lookup_seconds = time.time() - started

    work_dir.mkdir(parents=True, exist_ok=True)
    zip_path = work_dir / "seed-artifact.zip"
    download_started = time.time()
    _gh_api_to_file([f"repos/{repo}/actions/artifacts/{artifact['id']}/zip"], zip_path)
    download_seconds = time.time() - download_started
    actual_digest = sha256_file(zip_path)
    if actual_digest != expected_digest:
        raise SystemExit(
            f"seed artifact digest mismatch: server {expected_digest}, downloaded {actual_digest}"
        )
    extract_started = time.time()
    extracted = safe_extract_zip(zip_path, out_dir)
    extract_seconds = time.time() - extract_started
    provenance = {
        "repo": repo,
        "run": {
            "id": run_id,
            "run_attempt": attempt,
            "head_sha": run["head_sha"],
            "head_branch": run["head_branch"],
            "event": run["event"],
            "conclusion": run["conclusion"],
            "path": run["path"],
            "workflow_id": run.get("workflow_id"),
        },
        "artifact": {
            "id": artifact["id"],
            "name": artifact["name"],
            "digest_sha256": expected_digest,
            "size_in_bytes": artifact.get("size_in_bytes"),
        },
        "extracted_files": extracted,
        "timings_seconds": {
            "lookup": round(lookup_seconds, 3),
            "download": round(download_seconds, 3),
            "extract": round(extract_seconds, 3),
            "fetch_total": round(time.time() - started, 3),
        },
    }
    write_json(out_dir / "provenance.json", provenance)
    return provenance


# ---------------------------------------------------------------------------
# Cache import and hit classification
# ---------------------------------------------------------------------------


def import_seed_records(
    *, cache_dir: Path, docs_src: Path, seed_dir: Path, plan: dict[str, Any]
) -> dict[str, Any]:
    """Import eligible executed records into an empty jupyter-cache.

    Records are inserted through jupyter-cache's own API (recomputing the
    MD5 hashkey), never by copying the seed sqlite DB.  The recomputed
    hashkey must equal the manifest hashkey.  ``check_validity=False``
    mirrors myst-nb's own caching call: executed records legitimately
    carry ``execution_count=None`` for blank code cells (verified against
    the real execution path), so jupyter-cache's strict consecutive-count
    validation would reject genuine records.  Integrity is instead
    enforced by the manifest digest, fingerprint equality (checked during
    planning), hashkey equality here, and rejection of error outputs.
    """
    import nbformat as nbf
    from jupyter_cache import get_cache
    from jupyter_cache.base import CacheBundleIn

    manifest = read_json(seed_dir / "manifest.json")
    seed_by_path = {book["path"]: book for book in manifest["books"]}
    cache = get_cache(str(cache_dir))
    if cache.list_cache_records():
        raise SystemExit("target jupyter-cache is not empty before import")
    imported: dict[str, Any] = {}
    for row in plan["books"]:
        if row["decision"] != "import":
            continue
        seed_book = seed_by_path[row["path"]]
        notebook = nbf.read(str(seed_dir / seed_book["record_file"]), nbf.NO_CONVERT)
        for cell in notebook.cells:
            for output in cell.get("outputs", []):
                if output.get("output_type") == "error":
                    raise SystemExit(
                        f"seed record for {row['path']} contains an error output"
                    )
        _, hashkey = cache.create_hashed_notebook(notebook)
        if seed_book["md5_hashkey"] != hashkey:
            raise SystemExit(
                f"hashkey drift for {row['path']}: manifest {seed_book['md5_hashkey']}, "
                f"jupyter-cache recomputed {hashkey}"
            )
        record = cache.cache_notebook_bundle(
            CacheBundleIn(
                notebook,
                str(docs_src / row["path"]),
                data={
                    "execution_seconds": seed_book.get("execution_seconds"),
                    "shadow_seed_run_id": manifest["producer"].get("run_id"),
                },
            ),
            check_validity=False,
            overwrite=False,
        )
        imported[row["path"]] = {"hashkey": hashkey, "pk": record.pk}
    return {"imported": imported, "count": len(imported)}


def discover_conf_cache_path(docs_src: Path, python: str, study_root: Path) -> Path:
    """Ask the study ``conf.py`` itself where its jupyter-cache lives."""
    snippet = (
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('shadow_conf_probe', sys.argv[1])\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "print(mod.nb_execution_cache_path)\n"
    )
    result = subprocess.run(
        [python, "-c", snippet, str(docs_src / "conf.py")],
        text=True,
        capture_output=True,
        cwd=str(study_root),
        timeout=300,
    )
    if result.returncode != 0:
        raise SystemExit(f"conf.py cache-path probe failed: {result.stderr.strip()}")
    cache_path = Path(result.stdout.strip())
    cache_path.mkdir(parents=True, exist_ok=True)
    return cache_path


def classify_books(
    *,
    docs_src: Path,
    cache_dir: Path,
    docs_books: list[str],
    imported_hashkeys: set[str],
    build_start_ts: float,
    en_log: Path,
) -> dict[str, Any]:
    """Actual hit/miss per book from DB timestamps + EN log cross-check.

    A book counts as a warm hit only when its cache record predates the EN
    build start and is one of the imported hashkeys.  Records created at
    or after the build start were executed during this build.  The number
    of "Executed notebook in" lines in the EN log must equal the miss
    count; a disagreement means the evidence is inconsistent.
    """
    executed = executed_map(cache_dir, docs_src)
    unknown_records = sorted(set(executed) - set(docs_books))
    per_book: list[dict[str, Any]] = []
    for rel in docs_books:
        notebook = read_json(docs_src / rel)
        hashkey = jupyter_md5_hashkey(notebook)
        record = executed.get(rel)
        if record is None or hashkey != record["hashkey"]:
            evidence = "no-matching-cache-record"
            decision = "missing"
        elif record["created_ts"] is not None and record["created_ts"] < build_start_ts:
            evidence = "record-created-before-en-build"
            decision = (
                "hit" if record["hashkey"] in imported_hashkeys else "hit-unexpected"
            )
        else:
            evidence = "record-created-during-en-build"
            decision = "miss"
        per_book.append(
            {
                "path": rel,
                "stem": Path(rel).stem,
                "excluded": Path(rel).stem in EXCLUDED_STEMS,
                "decision": decision,
                "evidence": evidence,
                "md5_hashkey": hashkey,
                "record_created": record["created"] if record else None,
                "execution_seconds": record["execution_seconds"] if record else None,
            }
        )
    log_text = (
        en_log.read_text(encoding="utf-8", errors="replace") if en_log.is_file() else ""
    )
    executed_lines = sum(
        1 for line in log_text.splitlines() if "Executed notebook in" in line
    )
    cached_lines = sum(
        1 for line in log_text.splitlines() if "Using cached notebook" in line
    )
    # Counts are over unique books (one decision per public book), then
    # cross-checked against the actual EN log line counts.
    unique_hits = sorted({row["path"] for row in per_book if row["decision"] == "hit"})
    unique_misses = sorted(
        {row["path"] for row in per_book if row["decision"] in {"miss", "missing"}}
    )
    excluded_hits = sorted(
        row["path"] for row in per_book if row["excluded"] and row["decision"] != "miss"
    )
    problems: list[str] = []
    if unknown_records:
        problems.append(f"unknown cache records not in public books: {unknown_records}")
    if excluded_hits:
        problems.append(f"excluded books did not execute fresh in EN: {excluded_hits}")
    unexpected_hits = [
        row["path"] for row in per_book if row["decision"] == "hit-unexpected"
    ]
    if unexpected_hits:
        problems.append(
            f"books hit cache records that were not imported: {unexpected_hits}"
        )
    missing_books = [row["path"] for row in per_book if row["decision"] == "missing"]
    if missing_books:
        problems.append(
            f"books without a matching cache record after EN: {missing_books}"
        )
    if executed_lines != len(unique_misses):
        problems.append(
            f"EN executed log lines ({executed_lines}) != unique miss books ({len(unique_misses)})"
        )
    if cached_lines != len(unique_hits):
        problems.append(
            f"EN cached log lines ({cached_lines}) != unique hit books ({len(unique_hits)})"
        )
    return {
        "books": per_book,
        "en_executed_lines": executed_lines,
        "en_cached_lines": cached_lines,
        "unique_hit_books": unique_hits,
        "unique_miss_books": unique_misses,
        "excluded_hits": excluded_hits,
        "unknown_records": unknown_records,
        "problems": problems,
        "miss_count": len(unique_misses),
        "hit_count": len(unique_hits),
        "crosscheck_ok": not problems,
        "build_start_ts": build_start_ts,
    }


# ---------------------------------------------------------------------------
# Per-notebook output comparison
# ---------------------------------------------------------------------------


def _output_preview(value: str, limit: int = 200) -> str:
    return value[:limit] + ("..." if len(value) > limit else "")


def _mime_digest(mime: str, value: Any) -> tuple[str, str]:
    """Return (digest, preview) for one output mime payload.

    Image payloads are compared on the actual decoded figure bytes
    (full SHA-256 plus byte length), never on a textual preview.
    """
    if mime.startswith("image/") and isinstance(value, str):
        import base64

        try:
            decoded = base64.b64decode(value)
            return sha256_bytes(decoded), f"<image bytes len={len(decoded)}>"
        except Exception:
            return sha256_bytes(value.encode()), "<image text>"
    if isinstance(value, (list, tuple)):
        value = "".join(str(part) for part in value)
    if isinstance(value, str):
        return sha256_bytes(value.encode()), _output_preview(value)
    return sha256_bytes(canonical_json_bytes(value)), _output_preview(
        json.dumps(value, ensure_ascii=False)
    )


def _output_signature(output: dict[str, Any]) -> dict[str, Any]:
    output_type = output.get("output_type")
    if output_type == "error":
        payload = {
            "ename": output.get("ename"),
            "evalue": output.get("evalue"),
            "traceback": "".join(output.get("traceback", [])),
        }
        return {
            "type": "error",
            "digest": sha256_bytes(canonical_json_bytes(payload)),
        }
    if output_type == "stream":
        text = (
            "".join(output.get("text", []))
            if isinstance(output.get("text"), list)
            else str(output.get("text", ""))
        )
        return {
            "type": "stream",
            "name": output.get("name"),
            "digest": sha256_bytes(text.encode()),
            "preview": _output_preview(text),
        }
    data = output.get("data", {})
    mimes = {}
    for mime in sorted(data):
        digest, preview = _mime_digest(mime, data[mime])
        mimes[mime] = {"digest": digest, "preview": preview}
    return {"type": output_type, "mimes": mimes}


def compare_notebooks(
    cold_nb: dict[str, Any], warm_nb: dict[str, Any]
) -> list[dict[str, Any]]:
    """Exact per-cell output comparison (text, figures, JSON, errors)."""
    mismatches: list[dict[str, Any]] = []
    cold_cells = [c for c in cold_nb.get("cells", []) if c.get("cell_type") == "code"]
    warm_cells = [c for c in warm_nb.get("cells", []) if c.get("cell_type") == "code"]
    if len(cold_cells) != len(warm_cells):
        mismatches.append(
            {
                "kind": "code-cell-count",
                "cold": len(cold_cells),
                "warm": len(warm_cells),
            }
        )
    for cell_index, (cold_cell, warm_cell) in enumerate(zip(cold_cells, warm_cells)):
        if join_source(cold_cell.get("source", "")) != join_source(
            warm_cell.get("source", "")
        ):
            mismatches.append({"kind": "cell-source", "cell": cell_index})
        cold_out = cold_cell.get("outputs", [])
        warm_out = warm_cell.get("outputs", [])
        if len(cold_out) != len(warm_out):
            mismatches.append(
                {
                    "kind": "output-count",
                    "cell": cell_index,
                    "cold": len(cold_out),
                    "warm": len(warm_out),
                }
            )
        for output_index, (cold_res, warm_res) in enumerate(zip(cold_out, warm_out)):
            cold_sig = _output_signature(cold_res)
            warm_sig = _output_signature(warm_res)
            if cold_sig == warm_sig:
                continue
            mismatches.append(
                {
                    "kind": "output",
                    "cell": cell_index,
                    "output": output_index,
                    "cold": cold_sig,
                    "warm": warm_sig,
                }
            )
    return mismatches


def outputs_sha256(notebook: dict[str, Any]) -> str:
    """Full SHA-256 over a notebook's per-cell output signatures.

    Equal outputs yield equal digests even when the raw executed-record
    file bytes differ in serialization (source form, cell ids), making
    this the per-book digest summary for equal-output books.
    """
    signatures = [
        [_output_signature(output) for output in cell.get("outputs", [])]
        for cell in notebook.get("cells", [])
        if cell.get("cell_type") == "code"
    ]
    return sha256_bytes(canonical_json_bytes(signatures))


# ---------------------------------------------------------------------------
# Build orchestration (mirrors the Docs PR job steps)
# ---------------------------------------------------------------------------


def _subprocess_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for build child processes, without GitHub tokens.

    The trial harness may hold ``GH_TOKEN`` for the seed fetch step; that
    credential must never leak into notebook/docs build subprocesses.
    """
    merged = dict(os.environ if env is None else env)
    for token_key in ("GH_TOKEN", "GITHUB_TOKEN"):
        merged.pop(token_key, None)
    return merged


def _timed_run(
    name: str,
    command: list[str],
    *,
    cwd: Path,
    log_path: Path,
    env: dict[str, str] | None = None,
    steps: dict[str, float],
) -> float:
    started = time.time()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(
            command,
            cwd=str(cwd),
            env=_subprocess_env(env),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    elapsed = time.time() - started
    steps[name] = round(elapsed, 3)
    if result.returncode != 0:
        tail = "\n".join(
            log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
        )
        raise SystemExit(f"step {name} failed ({result.returncode}); log tail:\n{tail}")
    return elapsed


def prepare_release_venv(
    *, study_root: Path, venv_dir: Path, out: Path
) -> dict[str, Any]:
    status = read_json(study_root / "docs_redesign" / "release_status.json")
    version = str(status["intro_examples_release"])
    venv_python = venv_dir / "bin" / "python"
    if not venv_python.is_file():
        subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
        subprocess.run(
            [str(venv_python), "-m", "pip", "install", f"gwexpy=={version}"], check=True
        )
    info = {"version": version, "venv_python": str(venv_python)}
    write_json(out, info)
    return info


def apply_code_change_control(study_root: Path) -> None:
    target = study_root / CONTROL_TARGET
    text = target.read_text(encoding="utf-8")
    if CONTROL_MARKER in text:
        raise SystemExit("code-change control already applied")
    target.write_text(text + f"\n{CONTROL_MARKER}\n", encoding="utf-8")
    print(f"applied synthetic fingerprint control comment to {CONTROL_TARGET}")


def run_build(args: argparse.Namespace) -> dict[str, Any]:
    study_root = Path(args.study_root).resolve()
    docs_src = Path(args.docs_src).resolve()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    if docs_src.exists():
        raise SystemExit(
            f"docs_src already exists (must be a fresh disposable copy): {docs_src}"
        )
    python = args.python
    steps: dict[str, float] = {}
    prepare_script = study_root / "scripts" / "prepare_public_docs.py"
    verify_script = study_root / "scripts" / "verify_public_examples.py"
    check_script = study_root / "scripts" / "check_public_docs.py"

    _timed_run(
        "prepare",
        [python, str(prepare_script), str(docs_src)],
        cwd=study_root,
        log_path=work_dir / "prepare.log",
        steps=steps,
    )
    _timed_run(
        "verify_examples_editable_1",
        [python, str(verify_script), str(docs_src)],
        cwd=study_root,
        log_path=work_dir / "verify1.log",
        steps=steps,
    )

    imported_info: dict[str, Any] = {"count": 0, "seconds": 0.0, "hashkeys": {}}
    cache_dir: Path | None = None
    if args.mode == "warm":
        cache_dir = discover_conf_cache_path(docs_src, python, study_root)
        plan = read_json(Path(args.plan))
        started = time.time()
        if int(plan.get("import_count", 0)) > 0:
            imported_info = import_seed_records(
                cache_dir=cache_dir,
                docs_src=docs_src,
                seed_dir=Path(args.seed_dir),
                plan=plan,
            )
        imported_info["seconds"] = round(time.time() - started, 3)
        imported_info["hashkeys"] = {
            path: row["hashkey"]
            for path, row in imported_info.get("imported", {}).items()
        }

    release_info = read_json(Path(args.release_info))
    env_without_pythonpath = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    _timed_run(
        "verify_examples_release",
        [
            release_info["venv_python"],
            str(verify_script),
            str(docs_src),
            "--expected-version",
            str(release_info["version"]),
        ],
        cwd=docs_src.parent,
        log_path=work_dir / "verify-release.log",
        env=env_without_pythonpath,
        steps=steps,
    )
    _timed_run(
        "verify_examples_editable_2",
        [python, str(verify_script), str(docs_src)],
        cwd=study_root,
        log_path=work_dir / "verify2.log",
        steps=steps,
    )

    build_start_ts = time.time()
    en_log = work_dir / "en.log"
    _timed_run(
        "en_build",
        [
            python,
            "-m",
            "sphinx",
            "-b",
            "html",
            "-d",
            str(docs_src / "_build" / "doctrees_en"),
            str(docs_src),
            str(docs_src / "_build" / "html"),
        ],
        cwd=study_root,
        log_path=en_log,
        steps=steps,
    )
    if cache_dir is None:
        cache_dir = discover_cache_dir(docs_src)
    classification = classify_books(
        docs_src=docs_src,
        cache_dir=cache_dir,
        docs_books=list_public_books(docs_src),
        imported_hashkeys=set(imported_info["hashkeys"].values()),
        build_start_ts=build_start_ts,
        en_log=en_log,
    )
    _timed_run(
        "ja_build",
        [
            python,
            "-m",
            "sphinx",
            "-b",
            "html",
            "-D",
            "language=ja",
            "-d",
            str(docs_src / "_build" / "doctrees_ja"),
            str(docs_src),
            str(docs_src / "_build" / "html" / "ja"),
        ],
        cwd=study_root,
        log_path=work_dir / "ja.log",
        steps=steps,
    )
    source_revision = git_head(study_root)
    _timed_run(
        "check_public_docs",
        [
            python,
            str(check_script),
            str(docs_src / "_build" / "html"),
            "--expected-revision",
            source_revision,
        ],
        cwd=study_root,
        log_path=work_dir / "check.log",
        steps=steps,
    )
    ja_log_text = (work_dir / "ja.log").read_text(encoding="utf-8", errors="replace")
    build_info = {
        "mode": args.mode,
        "source_revision": source_revision,
        "source_tree": git_tree(study_root),
        "working_tree": working_tree_info(study_root),
        "working_common_fingerprint_sha256": compute_common_fingerprint(study_root)[
            "sha256"
        ],
        "docs_src": str(docs_src),
        "cache_dir": str(cache_dir),
        "steps_seconds": steps,
        "build_total_seconds": round(sum(steps.values()), 3),
        "import": imported_info,
        "classification": classification,
        "ja_executed_lines": sum(
            1 for line in ja_log_text.splitlines() if "Executed notebook in" in line
        ),
        "ja_cached_lines": sum(
            1 for line in ja_log_text.splitlines() if "Using cached notebook" in line
        ),
    }
    write_json(work_dir / "build.json", build_info)
    print(
        f"{args.mode} build complete: {build_info['build_total_seconds']}s, "
        f"hits={sum(1 for b in classification['books'] if b['decision'] == 'hit')}, "
        f"misses={classification['miss_count']}, crosscheck_ok={classification['crosscheck_ok']}"
    )
    return build_info


# ---------------------------------------------------------------------------
# Compare and report
# ---------------------------------------------------------------------------


IMG_SRC_RE = re.compile(r'<img[^>]+src="([^"]+)"')


def html_figure_digests(html_root: Path, page_rel: str) -> dict[str, str] | None:
    """Map embedded analysis-figure basename -> SHA-256 for one rendered page.

    Returns ``None`` when the page itself is missing.  Missing figure
    files are recorded as the sentinel ``"missing"`` digest.
    """
    page = html_root / page_rel
    if not page.is_file():
        return None
    from urllib.parse import unquote, urlsplit

    figures: dict[str, str] = {}
    for src in IMG_SRC_RE.findall(page.read_text(encoding="utf-8", errors="replace")):
        path = unquote(urlsplit(src).path)
        if "_images" not in path:
            continue
        target = (
            (page.parent / path).resolve()
            if not path.startswith("/")
            else (html_root / path.lstrip("/")).resolve()
        )
        name = Path(path).name
        figures[name] = sha256_file(target) if target.is_file() else "missing"
    return figures


def compare_html_figures(
    cold_html_root: Path, warm_html_root: Path, book_rel: str
) -> dict[str, Any]:
    """Compare rendered EN and JA page figures between cold and warm builds."""
    docname = book_rel.removesuffix(".ipynb")
    languages: dict[str, Any] = {}
    mismatches: list[dict[str, Any]] = []
    for language, page_rel in (("en", f"{docname}.html"), ("ja", f"ja/{docname}.html")):
        cold = html_figure_digests(cold_html_root, page_rel)
        warm = html_figure_digests(warm_html_root, page_rel)
        languages[language] = {"cold": cold, "warm": warm, "page": page_rel}
        if cold is None or warm is None:
            mismatches.append(
                {
                    "kind": f"html-page-{language}-missing",
                    "cold": cold is not None,
                    "warm": warm is not None,
                }
            )
        elif cold != warm:
            mismatches.append(
                {
                    "kind": f"html-figures-{language}",
                    "cold_only": sorted(set(cold) - set(warm)),
                    "warm_only": sorted(set(warm) - set(cold)),
                    "changed": sorted(
                        name
                        for name in set(cold) & set(warm)
                        if cold[name] != warm[name]
                    ),
                }
            )
    return {"languages": languages, "mismatches": mismatches}


def compare_builds(
    *,
    cold_docs_src: Path,
    warm_docs_src: Path,
    cold_build: dict[str, Any],
    warm_build: dict[str, Any],
    mode: str,
    retain_dir: Path | None = None,
) -> dict[str, Any]:
    cold_cache = Path(cold_build["cache_dir"])
    warm_cache = Path(warm_build["cache_dir"])
    cold_map = executed_map(cold_cache, cold_docs_src)
    warm_map = executed_map(warm_cache, warm_docs_src)
    warm_decisions = {
        row["path"]: row["decision"] for row in warm_build["classification"]["books"]
    }
    books: list[dict[str, Any]] = []
    for rel in list_public_books(warm_docs_src):
        entry: dict[str, Any] = {
            "path": rel,
            "stem": Path(rel).stem,
            "excluded": Path(rel).stem in EXCLUDED_STEMS,
            "warm_decision": warm_decisions.get(rel),
        }
        cold_record = cold_map.get(rel)
        warm_record = warm_map.get(rel)
        entry["executed_sha256"] = {
            "cold": sha256_file(Path(cold_record["executed_path"]))
            if cold_record is not None
            else None,
            "warm": sha256_file(Path(warm_record["executed_path"]))
            if warm_record is not None
            else None,
        }
        if cold_record is None or warm_record is None:
            entry["status"] = "missing-executed-record"
            entry["mismatches"] = [
                {
                    "kind": "missing",
                    "cold": cold_record is not None,
                    "warm": warm_record is not None,
                }
            ]
        else:
            cold_nb = read_json(Path(cold_record["executed_path"]))
            warm_nb = read_json(Path(warm_record["executed_path"]))
            entry["outputs_sha256"] = {
                "cold": outputs_sha256(cold_nb),
                "warm": outputs_sha256(warm_nb),
            }
            mismatches = compare_notebooks(cold_nb, warm_nb)
            figures = compare_html_figures(
                Path(cold_docs_src) / "_build" / "html",
                Path(warm_docs_src) / "_build" / "html",
                rel,
            )
            entry["html_figures"] = {
                language: {
                    "cold": details["cold"],
                    "warm": details["warm"],
                }
                for language, details in figures["languages"].items()
            }
            mismatches = [*mismatches, *figures["mismatches"]]
            entry["status"] = "match" if not mismatches else "mismatch"
            entry["mismatches"] = mismatches
        if retain_dir is not None and entry["status"] != "match":
            # Retain differing executed records (including excluded
            # books) in the short-retention diagnostics artifact.
            retained: dict[str, str | None] = {}
            for label, record in (("cold", cold_record), ("warm", warm_record)):
                if record is None:
                    retained[label] = None
                    continue
                target = retain_dir / label / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(Path(record["executed_path"]), target)
                retained[label] = Path(label, rel).as_posix()
            entry["retained_records"] = retained
        books.append(entry)
    return {
        "mode": mode,
        "books": books,
        "mismatch_books": [row["path"] for row in books if row["status"] != "match"],
        "eligible_mismatch_books": [
            row["path"]
            for row in books
            if row["status"] != "match" and not row["excluded"]
        ],
        "excluded_mismatch_books": [
            row["path"] for row in books if row["status"] != "match" and row["excluded"]
        ],
    }


def parse_timings(text: str) -> dict[str, int]:
    marks: dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            marks[parts[0]] = int(parts[1])
    return marks


def build_report(
    *,
    timings: dict[str, int],
    cold_build: dict[str, Any],
    warm_build: dict[str, Any],
    provenance: dict[str, Any] | None,
    plan: dict[str, Any] | None,
    comparison: dict[str, Any],
    mode: str,
    snapshot: str,
    study_sha: str,
    seed_sha: str | None,
    seed_run_id: str | None,
    harness_sha: str | None = None,
) -> dict[str, Any]:
    failures: list[str] = []
    warnings: list[str] = []
    if plan and plan.get("failures"):
        failures.extend(f"plan: {item}" for item in plan["failures"])
    if comparison["eligible_mismatch_books"]:
        failures.append(
            "eligible notebook output mismatches: "
            + ", ".join(comparison["eligible_mismatch_books"])
        )
    if comparison["excluded_mismatch_books"]:
        warnings.append(
            "excluded notebook output mismatches (reported, non-failing): "
            + ", ".join(comparison["excluded_mismatch_books"])
        )
    warm_classification = warm_build["classification"]
    if not warm_classification["crosscheck_ok"]:
        failures.append(
            "warm EN classification crosscheck failed: "
            + "; ".join(warm_classification.get("problems", []))
        )
    hits = [row for row in warm_classification["books"] if row["decision"] == "hit"]
    if mode == "code-change-control" and hits:
        failures.append(
            f"code-change-control expected 0 warm hits, observed {len(hits)}"
        )
    if mode == "normal" and plan and plan.get("common_fingerprint_match") is False:
        failures.append("common fingerprint mismatch in normal mode")

    # Exact planned-vs-actual hit set (normal and control modes).  A
    # planned import that silently misses produces consistent-looking
    # logs (one more execution, no output discrepancy), so set equality
    # against the plan is required, not merely the absence of surprises.
    if plan is not None:
        planned_imports = {
            row["path"]
            for row in plan.get("books", [])
            if row.get("decision") == "import"
        }
        actual_hits = {row["path"] for row in hits}
        if actual_hits != planned_imports:
            failures.append(
                "warm actual hit set != planned import set "
                f"(planned-not-hit={sorted(planned_imports - actual_hits)}, "
                f"hit-not-planned={sorted(actual_hits - planned_imports)})"
            )
        expected_paths = {row["path"] for row in plan.get("books", [])}
        for label, build in (("cold", cold_build), ("warm", warm_build)):
            covered = {row["path"] for row in build["classification"].get("books", [])}
            if covered != expected_paths:
                failures.append(
                    f"{label} EN coverage != planned book set "
                    f"(missing={sorted(expected_paths - covered)}, "
                    f"extra={sorted(covered - expected_paths)})"
                )
    failures.extend(
        f"cold build: {item}" for item in cold_classification_problems(cold_build)
    )
    if warm_build.get("ja_executed_lines", 0) != 0:
        failures.append(
            f"warm JA re-executed {warm_build.get('ja_executed_lines')} books (expected 0)"
        )
    warm_ja_cached = warm_build.get("ja_cached_lines")
    if warm_ja_cached is not None and warm_ja_cached != len(
        warm_classification.get("books", [])
    ):
        failures.append(
            f"warm JA cached lines ({warm_ja_cached}) != book count "
            f"({len(warm_classification.get('books', []))})"
        )

    # In code-change-control mode the tested content is the dirty
    # working tree, not the committed tree: label both identities and
    # fingerprint the working content so controls are distinguishable.
    control_info: dict[str, Any] | None = None
    if mode == "code-change-control":
        control_info = {
            "label": (
                "code-change-control: tested working tree differs from "
                "committed tree by an explicit synthetic change"
            ),
            "committed_tree": warm_build.get("source_tree"),
            "committed_revision": warm_build.get("source_revision"),
            "working_tree_dirty": warm_build.get("working_tree", {}).get("dirty"),
            "changed_path_sha256": warm_build.get("working_tree", {}).get(
                "changed_sha256", {}
            ),
            "working_common_fingerprint_sha256": warm_build.get(
                "working_common_fingerprint_sha256"
            ),
            "control_target": CONTROL_TARGET,
        }

    cold_seconds = cold_build["build_total_seconds"]
    warm_seconds = warm_build["build_total_seconds"]
    transfer_seconds = (provenance or {}).get("timings_seconds", {}).get("fetch_total")
    import_seconds = warm_build.get("import", {}).get("seconds", 0.0)
    setup_seconds = None
    if "job_start" in timings and "setup_end" in timings:
        setup_seconds = timings["setup_end"] - timings["job_start"]
    job_wall_seconds = None
    plan_seconds = (
        timings["plan_end"] - timings["plan_start"]
        if "plan_end" in timings and "plan_start" in timings
        else 0
    )
    if "job_start" in timings and "report_ts" in timings:
        job_wall_seconds = timings["report_ts"] - timings["job_start"]

    def total_with_setup(build_seconds: float, extra: float = 0.0) -> float | None:
        if setup_seconds is None:
            return None
        return round(setup_seconds + extra + build_seconds, 3)

    return {
        "schema": "gwexpy-docs-notebook-shadow-report-v1",
        "mode": mode,
        "snapshot": snapshot,
        "study_sha": study_sha,
        "seed_sha": seed_sha,
        "seed_run_id": seed_run_id,
        "verdict": "pass" if not failures else "fail",
        "failures": failures,
        "warnings": warnings,
        "timings_seconds": {
            "setup": setup_seconds,
            "cold_build": cold_seconds,
            "warm_build": warm_seconds,
            "warm_import": import_seconds,
            "warm_plan": plan_seconds,
            "seed_transfer_fetch_total": transfer_seconds,
            "cold_total_including_shared_setup": total_with_setup(cold_seconds),
            "warm_total_including_setup_transfer_import": total_with_setup(
                warm_seconds, (transfer_seconds or 0.0) + import_seconds + plan_seconds
            ),
            "job_wall_harness_observed": job_wall_seconds,
            "reference_1039_docs_pr_job": REFERENCE_1039_SECONDS,
        },
        "planned_imports": (plan or {}).get("import_count"),
        "planned_hit_paths": sorted(
            row["path"]
            for row in (plan or {}).get("books", [])
            if row.get("decision") == "import"
        ),
        "actual_hit_paths": sorted(row["path"] for row in hits),
        "actual_warm_hits": len(hits),
        "actual_warm_misses": warm_classification["miss_count"],
        "excluded_books": sum(
            1 for row in warm_classification["books"] if row["excluded"]
        ),
        "comparison": {
            "mismatch_books": comparison["mismatch_books"],
            "eligible_mismatch_books": comparison["eligible_mismatch_books"],
            "excluded_mismatch_books": comparison["excluded_mismatch_books"],
        },
        "cold_source_revision": cold_build.get("source_revision"),
        "warm_source_revision": warm_build.get("source_revision"),
        "cold_source_tree": cold_build.get("source_tree"),
        "warm_source_tree": warm_build.get("source_tree"),
        "harness_sha": harness_sha,
        "figure_comparison_scope": (
            "per-book executed-notebook output payloads (including decoded "
            "embedded figure bytes) plus rendered EN/JA target-page "
            "_images figure file digests"
        ),
        "ja_executed_lines_warm": warm_build.get("ja_executed_lines"),
        "control": control_info,
    }


def render_report_markdown(report: dict[str, Any], comparison: dict[str, Any]) -> str:
    timings = report["timings_seconds"]
    snapshot = str(report["snapshot"])
    snapshot_label = (
        "dispatched main HEAD (same-SHA seed binding)"
        if snapshot == HEAD_SNAPSHOT
        else f"PR #{snapshot}"
    )
    lines = [
        "# Docs notebook shadow trial (Step 1)",
        "",
        f"- Verdict: **{report['verdict']}** (mode `{report['mode']}`, snapshot {snapshot_label})",
        f"- Study SHA: `{report['study_sha']}`; seed SHA: `{report['seed_sha']}`; seed run: `{report['seed_run_id']}`",
        f"- Harness SHA (dispatched main): `{report.get('harness_sha')}`",
        f"- Cold/warm source revisions: `{report['cold_source_revision']}` / `{report['warm_source_revision']}`; "
        f"source trees: `{report.get('cold_source_tree')}` / `{report.get('warm_source_tree')}`",
        f"- Planned imports: {report['planned_imports']}; actual warm hits: {report['actual_warm_hits']}; "
        f"actual warm misses: {report['actual_warm_misses']} (excluded books: {report['excluded_books']})",
        "",
        "## Timings (seconds)",
        "",
        "| phase | seconds |",
        "|---|---:|",
    ]
    if report.get("control"):
        control = report["control"]
        lines.append(
            f"- Code-change control: committed tree `{control['committed_tree']}` vs tested "
            f"working tree (fingerprint `{control['working_common_fingerprint_sha256']}`); "
            f"changed paths: {control['changed_path_sha256']}"
        )
    for key, value in timings.items():
        lines.append(f"| {key} | {value} |")
    lines += ["", "## Failures", ""]
    lines.extend(f"- {item}" for item in report["failures"] or ["(none)"])
    lines += ["", "## Warnings", ""]
    lines.extend(f"- {item}" for item in report["warnings"] or ["(none)"])
    lines += ["", "## Per-book cold/warm comparison", ""]
    for book in comparison["books"]:
        suffix = ""
        if book["mismatches"]:
            details = "; ".join(
                f"cell {m.get('cell', '?')} output {m.get('output', '?')} ({m.get('kind')})"
                for m in book["mismatches"][:5]
            )
            suffix = f" — {details}" + (" ..." if len(book["mismatches"]) > 5 else "")
        lines.append(
            f"- `{book['path']}` excluded={book['excluded']} warm={book['warm_decision']} "
            f"status={book['status']}{suffix}"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI subcommands
# ---------------------------------------------------------------------------


def cmd_resolve_snapshot(args: argparse.Namespace) -> None:
    allowed = [item.strip() for item in args.allowed.split(",") if item.strip()]
    if allowed and args.snapshot not in allowed:
        raise SystemExit(
            f"snapshot {args.snapshot} not allowed here (allowed: {allowed})"
        )
    if args.snapshot == HEAD_SNAPSHOT:
        # Only the dispatched protected-main HEAD (github.sha) is accepted;
        # the workflow passes it from the trusted context, never an input.
        head_sha = args.head_sha or ""
        if not FULL_SHA_RE.fullmatch(head_sha):
            raise SystemExit(
                f"snapshot 'head' requires --head-sha as a full 40-hex SHA, got {head_sha!r}"
            )
        print(f"sha={head_sha}")
        print(f"seed_binding={HEAD_BINDING}")
        return
    sha = SNAPSHOTS.get(args.snapshot)
    if sha is None:
        raise SystemExit(
            f"unknown snapshot {args.snapshot!r}; known: {sorted(SNAPSHOTS)}"
        )
    print(f"sha={sha}")
    print(f"seed_binding={FIXED_BINDING}")


def cmd_fingerprint(args: argparse.Namespace) -> None:
    fingerprint = compute_common_fingerprint(Path(args.study_root))
    write_json(Path(args.out), fingerprint)
    print(f"common_fingerprint_sha256={fingerprint['sha256']}")


def cmd_fetch_seed(args: argparse.Namespace) -> None:
    provenance = fetch_seed(
        repo=args.repo,
        run_id=int(args.run_id),
        out_dir=Path(args.out_dir),
        work_dir=Path(args.work_dir),
    )
    print(
        f"seed fetched: run={provenance['run']['id']} attempt={provenance['run']['run_attempt']} "
        f"sha={provenance['run']['head_sha']} fetch_seconds={provenance['timings_seconds']['fetch_total']}"
    )


def cmd_verify_seed(args: argparse.Namespace) -> None:
    study_root = Path(args.study_root).resolve()
    harness_root = Path(args.harness_root).resolve()
    seed_dir = Path(args.seed_dir)
    manifest = read_json(seed_dir / "manifest.json")
    provenance = read_json(seed_dir / "provenance.json")
    failures: list[str] = []
    failures.extend(verify_seed_files(seed_dir, manifest))

    study_sha = git_head(study_root)
    seed_sha = manifest.get("source", {}).get("revision")
    harness_head = git_head(harness_root)
    run_head_sha = provenance.get("run", {}).get("head_sha", "")
    failures.extend(
        verify_seed_bindings(
            manifest,
            provenance,
            study_sha=study_sha,
            harness_head=harness_head,
            seed_ancestor_of_study=bool(seed_sha)
            and is_ancestor(harness_root, str(seed_sha), study_sha),
            seed_ancestor_of_harness_head=bool(seed_sha)
            and is_ancestor(harness_root, str(seed_sha), harness_head),
            study_ancestor_of_harness_head=is_ancestor(
                harness_root, study_sha, harness_head
            ),
            run_head_ancestor_of_harness_head=bool(run_head_sha)
            and is_ancestor(harness_root, str(run_head_sha), harness_head),
            binding=args.binding,
        )
    )

    study_fingerprint = compute_common_fingerprint(study_root)
    seed_components = manifest.get("common_fingerprint", {}).get("components", {})
    study_components = study_fingerprint["components"]
    common_match = (
        manifest.get("common_fingerprint", {}).get("sha256")
        == study_fingerprint["sha256"]
    )
    component_diffs = (
        []
        if common_match
        else fingerprint_component_diffs(seed_components, study_components)
    )
    if not common_match and args.mode == "normal":
        failures.append("common fingerprint mismatch between seed and study")
    if common_match and args.mode == "code-change-control":
        failures.append("code-change-control requires a fingerprint mismatch")

    plan = build_plan(
        manifest=manifest,
        study_books=study_book_records(study_root, Path(args.prepared_docs)),
        common_match=common_match,
        mode=args.mode,
    )
    plan["failures"] = list(dict.fromkeys([*failures, *plan["failures"]]))
    plan["study_sha"] = study_sha
    plan["seed_sha"] = seed_sha
    plan["seed_common_fingerprint_sha256"] = manifest.get("common_fingerprint", {}).get(
        "sha256"
    )
    plan["study_common_fingerprint_sha256"] = study_fingerprint["sha256"]
    plan["component_diffs"] = component_diffs
    write_json(Path(args.plan_out), plan)
    print(
        f"plan: common_match={common_match} imports={plan['import_count']} "
        f"failures={plan['failures']}"
    )
    if plan["failures"]:
        raise SystemExit(1)


def cmd_extract_seed(args: argparse.Namespace) -> None:
    producer = {
        "run_id": args.run_id,
        "run_attempt": int(args.run_attempt),
        # Dispatched main HEAD (harness revision) of this producer run.
        # Deliberately distinct from manifest.source.revision, which
        # extract_seed_bundle records as the pinned study snapshot SHA.
        "head_sha": args.harness_sha,
        "ref_name": args.ref_name,
        "ref": args.ref,
        "event_name": args.event_name,
        "workflow_path": SEED_WORKFLOW_PATH,
    }
    manifest = extract_seed_bundle(
        study_root=Path(args.study_root).resolve(),
        docs_src=Path(args.docs_src).resolve(),
        seed_out=Path(args.seed_out).resolve(),
        producer=producer,
        build_json=Path(args.build_json) if args.build_json else None,
        source_kind=args.source_kind,
    )
    print(
        f"seed bundle: {len(manifest['books'])} books, fingerprint={manifest['common_fingerprint']['sha256']}"
    )


def cmd_verify_bundle(args: argparse.Namespace) -> None:
    seed_dir = Path(args.seed_dir)
    manifest = read_json(seed_dir / "manifest.json")
    errors = verify_seed_files(seed_dir, manifest)
    study_root = Path(args.study_root).resolve() if args.study_root else None
    for book in manifest.get("books", []):
        executed = read_json(seed_dir / book["record_file"])
        recomputed = jupyter_md5_hashkey(executed)
        if recomputed is not None and recomputed != book["md5_hashkey"]:
            errors.append(
                f"md5 mismatch for {book['path']}: manifest {book['md5_hashkey']}, recomputed {recomputed}"
            )
        if study_root is not None:
            expected = book_fingerprint(study_root / "docs_redesign", book["path"])
            if expected != book["book_fingerprint"]:
                errors.append(f"book fingerprint mismatch for {book['path']}")
    if errors:
        raise SystemExit("seed bundle verification failed: " + "; ".join(errors))
    print(f"seed bundle ok: {len(manifest.get('books', []))} records")


def cmd_compare(args: argparse.Namespace) -> None:
    comparison = compare_builds(
        cold_docs_src=Path(args.cold_docs_src),
        warm_docs_src=Path(args.warm_docs_src),
        cold_build=read_json(Path(args.cold_build)),
        warm_build=read_json(Path(args.warm_build)),
        mode=args.mode,
        retain_dir=Path(args.retain_dir) if args.retain_dir else None,
    )
    write_json(Path(args.out), comparison)
    print(
        f"compare: mismatches={comparison['mismatch_books']} "
        f"eligible={comparison['eligible_mismatch_books']} excluded={comparison['excluded_mismatch_books']}"
    )


def cmd_report(args: argparse.Namespace) -> None:
    timings = (
        parse_timings(Path(args.timings).read_text(encoding="utf-8"))
        if args.timings
        else {}
    )
    timings["report_ts"] = int(time.time())
    cold_build = read_json(Path(args.cold_build))
    warm_build = read_json(Path(args.warm_build))
    provenance = read_json(Path(args.provenance)) if args.provenance else None
    plan = read_json(Path(args.plan)) if args.plan else None
    comparison = read_json(Path(args.compare))
    report = build_report(
        timings=timings,
        cold_build=cold_build,
        warm_build=warm_build,
        provenance=provenance,
        plan=plan,
        comparison=comparison,
        mode=args.mode,
        snapshot=args.snapshot,
        study_sha=(plan or {}).get("study_sha")
        or warm_build.get("source_revision", ""),
        seed_sha=(plan or {}).get("seed_sha"),
        seed_run_id=args.seed_run_id,
        harness_sha=args.harness_sha,
    )
    out_dir = Path(args.out_dir)
    write_json(out_dir / "report.json", report)
    markdown = render_report_markdown(report, comparison)
    (out_dir / "report.md").write_text(markdown, encoding="utf-8")
    write_json(out_dir / "timings.json", timings)
    if args.summary_file:
        with Path(args.summary_file).open("a", encoding="utf-8") as handle:
            handle.write(markdown)
    print(f"report verdict={report['verdict']} failures={report['failures']}")
    if report["verdict"] != "pass":
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("resolve-snapshot")
    p.add_argument("--snapshot", required=True)
    p.add_argument("--allowed", default="")
    p.add_argument(
        "--head-sha",
        help="Dispatched main HEAD (github.sha); required for snapshot 'head'",
    )
    p.set_defaults(func=cmd_resolve_snapshot)

    p = sub.add_parser("fingerprint")
    p.add_argument("--study-root", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_fingerprint)

    p = sub.add_parser("fetch-seed")
    p.add_argument("--repo", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--work-dir", required=True)
    p.set_defaults(func=cmd_fetch_seed)

    p = sub.add_parser("verify-seed")
    p.add_argument("--prepared-docs", required=True)
    p.add_argument("--seed-dir", required=True)
    p.add_argument("--study-root", required=True)
    p.add_argument("--harness-root", required=True)
    p.add_argument(
        "--mode", choices=["normal", "code-change-control"], default="normal"
    )
    p.add_argument("--binding", choices=list(SEED_BINDINGS), default=FIXED_BINDING)
    p.add_argument("--plan-out", required=True)
    p.set_defaults(func=cmd_verify_seed)

    p = sub.add_parser("apply-code-change-control")
    p.add_argument("--study-root", required=True)
    p.set_defaults(func=lambda a: apply_code_change_control(Path(a.study_root)))

    p = sub.add_parser("prepare-release-venv")
    p.add_argument("--study-root", required=True)
    p.add_argument("--venv-dir", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(
        func=lambda a: prepare_release_venv(
            study_root=Path(a.study_root), venv_dir=Path(a.venv_dir), out=Path(a.out)
        )
    )

    p = sub.add_parser("run-build")
    p.add_argument("--mode", choices=["cold", "warm"], required=True)
    p.add_argument("--study-root", required=True)
    p.add_argument("--docs-src", required=True)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--release-info", required=True)
    p.add_argument("--plan")
    p.add_argument("--seed-dir")
    p.set_defaults(func=lambda a: run_build(a))

    p = sub.add_parser("extract-seed")
    p.add_argument("--study-root", required=True)
    p.add_argument("--docs-src", required=True)
    p.add_argument("--seed-out", required=True)
    p.add_argument("--build-json")
    p.add_argument("--run-id", required=True)
    p.add_argument("--run-attempt", required=True)
    p.add_argument(
        "--harness-sha",
        required=True,
        help="Dispatched main HEAD (github.sha) of the producer run",
    )
    p.add_argument("--ref-name", required=True)
    p.add_argument(
        "--ref", required=True, help="Full producer ref (must be refs/heads/main)"
    )
    p.add_argument("--event-name", required=True)
    p.add_argument("--source-kind", choices=list(SEED_BINDINGS), default=FIXED_BINDING)
    p.set_defaults(func=cmd_extract_seed)

    p = sub.add_parser("verify-bundle")
    p.add_argument("--seed-dir", required=True)
    p.add_argument("--study-root")
    p.set_defaults(func=cmd_verify_bundle)

    p = sub.add_parser("compare")
    p.add_argument("--cold-docs-src", required=True)
    p.add_argument("--warm-docs-src", required=True)
    p.add_argument("--cold-build", required=True)
    p.add_argument("--warm-build", required=True)
    p.add_argument(
        "--mode", choices=["normal", "code-change-control"], default="normal"
    )
    p.add_argument("--out", required=True)
    p.add_argument(
        "--retain-dir",
        help="Copy mismatched books' executed records here (diagnostics)",
    )
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("report")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--timings")
    p.add_argument("--cold-build", required=True)
    p.add_argument("--warm-build", required=True)
    p.add_argument("--provenance")
    p.add_argument("--plan")
    p.add_argument("--compare", required=True)
    p.add_argument(
        "--mode", choices=["normal", "code-change-control"], default="normal"
    )
    p.add_argument("--snapshot", required=True)
    p.add_argument("--seed-run-id")
    p.add_argument("--harness-sha")
    p.add_argument("--summary-file")
    p.set_defaults(func=cmd_report)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
