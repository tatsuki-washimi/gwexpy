"""Focused checks for the Step 1 docs notebook shadow-CI trial harness.

Covers digest/provenance verification, safe extraction, common and
per-book fingerprints, eligibility planning (including the 17-book
exclusion set), actual hit/miss classification evidence, and cold/warm
output comparison.  Heavy end-to-end builds are exercised only by the
manual shadow workflows themselves.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import sqlite3
import subprocess
import zipfile
from pathlib import Path

import pytest
import yaml

from scripts.ci import notebook_shadow_trial as shadow

ROOT = Path(__file__).resolve().parents[2]
SEED_WORKFLOW = ROOT / ".github" / "workflows" / "docs-notebook-seed-shadow.yml"
TRIAL_WORKFLOW = ROOT / ".github" / "workflows" / "docs-notebook-shadow-trial.yml"

EXPECTED_EXCLUDED_STEMS = {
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
}


def _load_workflow(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _zip_bytes(entries: dict[str, bytes], *, symlink: str | None = None) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
        if symlink is not None:
            info = zipfile.ZipInfo(symlink)
            info.external_attr = 0o120777 << 16
            archive.writestr(info, "/etc/passwd")
    return buffer.getvalue()


def _executed_notebook(outputs: list[dict], source: str = "x = 1\n") -> dict:
    return {
        "cells": [
            {
                "cell_type": "code",
                "source": [source],
                "metadata": {},
                "execution_count": 1,
                "outputs": outputs,
            }
        ],
        "metadata": {"kernelspec": {"name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 4,
    }


# ---------------------------------------------------------------------------
# Hardcoded snapshots and workflow shape
# ---------------------------------------------------------------------------


def test_hardcoded_snapshots_are_the_approved_merges() -> None:
    assert shadow.SNAPSHOTS == {
        "1037": "75f7f639f8210e644c155139e8bf667ea06a422d",
        "1038": "fa90eef2ebed4c49af906ceb6f2f4a82c1d5df85",
        "1039": "876d1c211d3eb75317160dd66df7095c76508083",
    }
    assert set(shadow.TRIAL_SNAPSHOTS) == {"1038", "1039"}


def test_snapshot_chain_ancestry_when_objects_present() -> None:
    def present(sha: str) -> bool:
        return (
            subprocess.run(
                ["git", "-C", str(ROOT), "cat-file", "-e", f"{sha}^{{commit}}"]
            ).returncode
            == 0
        )

    if not all(present(sha) for sha in shadow.SNAPSHOTS.values()):
        pytest.skip("snapshot objects not present in this checkout")
    assert shadow.is_ancestor(ROOT, shadow.SNAPSHOTS["1037"], shadow.SNAPSHOTS["1038"])
    assert shadow.is_ancestor(ROOT, shadow.SNAPSHOTS["1038"], shadow.SNAPSHOTS["1039"])


def test_excluded_stems_are_exactly_the_approved_seventeen() -> None:
    assert set(shadow.EXCLUDED_STEMS) == EXPECTED_EXCLUDED_STEMS
    assert len(shadow.EXCLUDED_STEMS) == 17


@pytest.mark.parametrize(
    "path,expected_permissions",
    [
        (SEED_WORKFLOW, {"contents": "read"}),
        (TRIAL_WORKFLOW, {"contents": "read", "actions": "read"}),
    ],
)
def test_shadow_workflows_are_manual_main_only_with_minimal_permissions(
    path: Path, expected_permissions: dict[str, str]
) -> None:
    workflow = _load_workflow(path)
    triggers = workflow[True]
    assert set(triggers) == {"workflow_dispatch"}
    assert workflow["permissions"] == expected_permissions
    for job in workflow["jobs"].values():
        assert "github.ref == 'refs/heads/main'" in job["if"]
        assert "write" not in str(job.get("permissions", {}).values())
        assert job["permissions"] == expected_permissions


def test_trial_workflow_inputs_and_seed_retention() -> None:
    seed = _load_workflow(SEED_WORKFLOW)
    # The only seed choice is the fixed #1037 baseline or the dispatched
    # protected-main HEAD itself; no input can supply an arbitrary SHA.
    seed_inputs = seed[True]["workflow_dispatch"]["inputs"]
    assert set(seed_inputs) == {"snapshot"}
    assert seed_inputs["snapshot"]["type"] == "choice"
    assert seed_inputs["snapshot"]["options"] == ["1037", "head"]
    assert seed_inputs["snapshot"]["default"] == "1037"
    upload_steps = [
        step
        for job in seed["jobs"].values()
        for step in job["steps"]
        if "upload-artifact" in str(step.get("uses", ""))
    ]
    assert upload_steps and upload_steps[0]["with"]["retention-days"] == 3

    trial = _load_workflow(TRIAL_WORKFLOW)
    trial_inputs = trial[True]["workflow_dispatch"]["inputs"]
    assert trial_inputs["snapshot"]["options"] == ["1038", "1039", "head"]
    assert trial_inputs["snapshot"]["default"] == "1038"
    assert trial_inputs["seed_run_id"]["required"] is True
    assert trial_inputs["mode"]["options"] == ["normal", "code-change-control"]
    trial_job = next(iter(trial["jobs"].values()))
    assert trial_job["timeout-minutes"] >= 90


def _steps_by_name(path: Path) -> dict[str, dict]:
    workflow = _load_workflow(path)
    job = next(iter(workflow["jobs"].values()))
    return {step["name"]: step for step in job["steps"]}


def test_head_snapshot_is_bound_to_dispatched_sha_in_both_workflows() -> None:
    seed = _steps_by_name(SEED_WORKFLOW)
    resolve = seed["Resolve snapshot SHA"]
    assert resolve["env"]["SNAPSHOT_INPUT"] == "${{ inputs.snapshot }}"
    assert resolve["env"]["DISPATCH_SHA"] == "${{ github.sha }}"
    assert '--allowed "1037,head"' in resolve["run"]
    assert '--head-sha "${DISPATCH_SHA}"' in resolve["run"]
    study = seed["Checkout study snapshot source"]
    assert study["with"]["ref"] == "${{ steps.resolve.outputs.sha }}"
    extract = seed["Extract seed bundle from cold cache"]
    assert extract["env"]["SEED_BINDING"] == "${{ steps.resolve.outputs.seed_binding }}"
    assert extract["env"]["HARNESS_SHA"] == "${{ github.sha }}"
    assert '--source-kind "${SEED_BINDING}"' in extract["run"]

    trial = _steps_by_name(TRIAL_WORKFLOW)
    resolve = trial["Resolve snapshot SHA"]
    assert resolve["env"]["DISPATCH_SHA"] == "${{ github.sha }}"
    assert '--allowed "1038,1039,head"' in resolve["run"]
    assert '--head-sha "${DISPATCH_SHA}"' in resolve["run"]
    verify = trial["Verify seed provenance and build eligibility plan"]
    assert verify["env"]["SEED_BINDING"] == "${{ steps.resolve.outputs.seed_binding }}"
    assert '--binding "${SEED_BINDING}"' in verify["run"]


def _resolve(snapshot: str, *, allowed: str = "", head_sha: str | None = None):
    import argparse

    return shadow.cmd_resolve_snapshot(
        argparse.Namespace(snapshot=snapshot, allowed=allowed, head_sha=head_sha)
    )


def test_resolve_snapshot_fixed_and_dispatch_head(
    capsys: pytest.CaptureFixture[str],
) -> None:
    _resolve("1037", allowed="1037,head", head_sha="c" * 40)
    assert capsys.readouterr().out.splitlines() == [
        f"sha={shadow.SNAPSHOTS['1037']}",
        "seed_binding=fixed-1037",
    ]
    _resolve("1039", allowed="1038,1039,head", head_sha="c" * 40)
    assert capsys.readouterr().out.splitlines() == [
        f"sha={shadow.SNAPSHOTS['1039']}",
        "seed_binding=fixed-1037",
    ]
    _resolve("head", allowed="1038,1039,head", head_sha="c" * 40)
    assert capsys.readouterr().out.splitlines() == [
        f"sha={'c' * 40}",
        "seed_binding=dispatch-head",
    ]


@pytest.mark.parametrize(
    "snapshot,allowed,head_sha,match",
    [
        ("head", "1037,head", None, "full 40-hex"),
        ("head", "1037,head", "c" * 39, "full 40-hex"),
        ("head", "1037,head", "C" * 40, "full 40-hex"),
        ("head", "1037,head", "main", "full 40-hex"),
        ("head", "1038,1039", "c" * 40, "not allowed"),
        ("1038", "1037,head", "c" * 40, "not allowed"),
        ("deadbeef", "", "c" * 40, "unknown snapshot"),
    ],
)
def test_resolve_snapshot_rejects_unsafe_selections(
    snapshot: str, allowed: str, head_sha: str | None, match: str
) -> None:
    with pytest.raises(SystemExit, match=match):
        _resolve(snapshot, allowed=allowed, head_sha=head_sha)


# ---------------------------------------------------------------------------
# Digest verification and safe extraction
# ---------------------------------------------------------------------------


def test_artifact_digest_parsing_and_mismatch_detection(tmp_path: Path) -> None:
    payload = _zip_bytes({"manifest.json": b"{}"})
    digest = hashlib.sha256(payload).hexdigest()
    assert shadow.parse_artifact_digest(f"sha256:{digest.upper()}") == digest
    assert shadow.sha256_bytes(payload) == digest
    tampered = _zip_bytes({"manifest.json": b'{"tampered": true}'})
    assert shadow.sha256_bytes(tampered) != digest
    with pytest.raises(ValueError):
        shadow.parse_artifact_digest("not-a-digest")
    with pytest.raises(ValueError):
        shadow.parse_artifact_digest(None)


def test_safe_extract_accepts_plain_tree_and_rejects_attacks(tmp_path: Path) -> None:
    good = tmp_path / "good.zip"
    good.write_bytes(_zip_bytes({"manifest.json": b"{}", "records/a/b.ipynb": b"{}"}))
    extracted = shadow.safe_extract_zip(good, tmp_path / "out")
    assert set(extracted) == {"manifest.json", "records/a/b.ipynb"}

    for entries, kwargs in (
        ({"../escape.txt": b"x"}, {}),
        ({"/absolute.txt": b"x"}, {}),
        ({"a/../../escape.txt": b"x"}, {}),
        ({"link.txt": b"x"}, {"symlink": "link.txt"}),
    ):
        nasty = tmp_path / "nasty.zip"
        nasty.write_bytes(_zip_bytes(entries, **kwargs))
        dest = tmp_path / "nasty-out"
        with pytest.raises(ValueError):
            shadow.safe_extract_zip(nasty, dest)
        assert not (tmp_path / "escape.txt").exists()


# ---------------------------------------------------------------------------
# Producer-run provenance and artifact selection
# ---------------------------------------------------------------------------


def _good_run() -> dict:
    return {
        "id": 123,
        "run_attempt": 2,
        "head_branch": "main",
        "event": "workflow_dispatch",
        "status": "completed",
        "conclusion": "success",
        "path": shadow.SEED_WORKFLOW_PATH,
        "workflow_id": 4242,
        "head_sha": shadow.SNAPSHOTS["1037"],
        "head_repository": {"full_name": "example-owner/example-repo"},
    }


def test_verify_run_provenance_accepts_trusted_seed_run() -> None:
    errors = shadow.verify_run_provenance(
        _good_run(),
        repo="example-owner/example-repo",
        workflow_id=4242,
        workflow_path=shadow.SEED_WORKFLOW_PATH,
    )
    assert errors == []


@pytest.mark.parametrize(
    "mutation",
    [
        {"head_branch": "maint/0.2"},
        {"event": "push"},
        {"conclusion": "failure"},
        {"path": ".github/workflows/docs-pages-isolated.yml"},
        {"workflow_id": 9999},
        {"head_sha": "deadbeef"},
        {"head_repository": {"full_name": "someone-else/other-repo"}},
    ],
)
def test_verify_run_provenance_rejects_untrusted_runs(mutation: dict) -> None:
    run = _good_run() | mutation
    errors = shadow.verify_run_provenance(
        run,
        repo="example-owner/example-repo",
        workflow_id=4242,
        workflow_path=shadow.SEED_WORKFLOW_PATH,
    )
    assert errors


def test_select_seed_artifact_requires_unique_live_match() -> None:
    artifacts = [
        {"name": "docs-notebook-seed-v1-123-1", "id": 1, "expired": False},
        {"name": "docs-notebook-seed-v1-123-2", "id": 2, "expired": False},
        {"name": "docs-notebook-seed-v1-123-2", "id": 3, "expired": True},
        {"name": "unrelated", "id": 4, "expired": False},
    ]
    selected = shadow.select_seed_artifact(artifacts, run_id=123, run_attempt=2)
    assert selected["id"] == 2
    with pytest.raises(ValueError):
        shadow.select_seed_artifact(artifacts, run_id=123, run_attempt=9)
    with pytest.raises(ValueError):
        shadow.select_seed_artifact(
            artifacts
            + [{"name": "docs-notebook-seed-v1-123-2", "id": 5, "expired": False}],
            run_id=123,
            run_attempt=2,
        )


# ---------------------------------------------------------------------------
# Fingerprints
# ---------------------------------------------------------------------------


def _fake_study(tmp_path: Path) -> Path:
    study = tmp_path / "study"
    files = {
        "gwexpy/__init__.py": "VALUE = 1\n",
        "gwexpy/py.typed": "",
        "gwexpy/README.md": "# notes\n",
        "scripts/prepare_public_docs.py": "# prepare\n",
        "scripts/verify_public_examples.py": "# verify\n",
        "scripts/check_public_docs.py": "# check\n",
        "docs_redesign/conf.py": "# conf\n",
        "tests/data/sample.bin": "data\n",
    }
    for rel, content in files.items():
        path = study / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return study


def test_common_fingerprint_is_stable_and_tracks_code_changes(tmp_path: Path) -> None:
    study = _fake_study(tmp_path)
    first = shadow.compute_common_fingerprint(study)
    second = shadow.compute_common_fingerprint(study)
    assert first["sha256"] == second["sha256"]

    init = study / "gwexpy" / "__init__.py"
    init.write_text(init.read_text() + "# synthetic comment\n", encoding="utf-8")
    changed = shadow.compute_common_fingerprint(study)
    assert changed["sha256"] != first["sha256"]
    diffs = shadow.fingerprint_component_diffs(
        first["components"], changed["components"]
    )
    tracked = [d for d in diffs if d["component"] == "gwexpy_tracked"]
    assert tracked and tracked[0]["changed"] == ["gwexpy/__init__.py"]

    # py.typed and execution code are fingerprint inputs too.
    (study / "gwexpy" / "py.typed").write_text("marker\n", encoding="utf-8")
    assert shadow.compute_common_fingerprint(study)["sha256"] != changed["sha256"]
    conf = study / "docs_redesign" / "conf.py"
    before = shadow.compute_common_fingerprint(study)
    conf.write_text("# conf changed\n", encoding="utf-8")
    after = shadow.compute_common_fingerprint(study)
    assert after["sha256"] != before["sha256"]
    exec_diffs = shadow.fingerprint_component_diffs(
        before["components"], after["components"]
    )
    assert any(
        d["component"] == "execution_code" and "docs_redesign/conf.py" in d["changed"]
        for d in exec_diffs
    )


def _write_book(
    docs_root: Path,
    rel: str,
    *,
    code: str,
    markdown: str = "text\n",
    sibling: str | None = None,
) -> None:
    path = docs_root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    notebook = {
        "cells": [
            {"cell_type": "markdown", "source": [markdown], "metadata": {}},
            {
                "cell_type": "code",
                "source": [code],
                "metadata": {},
                "execution_count": None,
                "outputs": [],
            },
        ],
        "metadata": {"kernelspec": {"name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    path.write_text(json.dumps(notebook), encoding="utf-8")
    if sibling is not None:
        (path.parent / "shared.txt").write_text(sibling, encoding="utf-8")


def test_book_fingerprint_ignores_markdown_but_tracks_code_and_siblings(
    tmp_path: Path,
) -> None:
    docs_root = tmp_path / "docs_redesign"
    _write_book(docs_root, "tutorials/book.ipynb", code="x = 1\n", sibling="v1\n")
    base = shadow.book_fingerprint(docs_root, "tutorials/book.ipynb")

    _write_book(
        docs_root,
        "tutorials/book.ipynb",
        code="x = 1\n",
        markdown="changed prose\n",
        sibling="v1\n",
    )
    assert shadow.book_fingerprint(docs_root, "tutorials/book.ipynb") == base

    _write_book(docs_root, "tutorials/book.ipynb", code="x = 2\n", sibling="v1\n")
    assert shadow.book_fingerprint(docs_root, "tutorials/book.ipynb") != base

    _write_book(docs_root, "tutorials/book.ipynb", code="x = 2\n", sibling="v2\n")
    code_changed = shadow.book_fingerprint(docs_root, "tutorials/book.ipynb")
    _write_book(docs_root, "tutorials/book.ipynb", code="x = 2\n", sibling="v3\n")
    assert shadow.book_fingerprint(docs_root, "tutorials/book.ipynb") != code_changed


# ---------------------------------------------------------------------------
# Eligibility planning
# ---------------------------------------------------------------------------


def _book(
    path: str, fingerprint: str, md5: str | None = None, excluded: bool = False
) -> dict:
    return {
        "path": path,
        "stem": Path(path).stem,
        "excluded": excluded or Path(path).stem in shadow.EXCLUDED_STEMS,
        "book_fingerprint": fingerprint,
        "md5_hashkey": md5 or hashlib.md5(path.encode()).hexdigest(),
    }


def test_build_plan_import_miss_and_exclusion_reasons() -> None:
    study_books = [
        _book("tutorials/eligible.ipynb", "fp-a"),
        _book("tutorials/changed.ipynb", "fp-new"),
        _book("tutorials/intro_noise.ipynb", "fp-excluded"),
        _book("tutorials/new_book.ipynb", "fp-new-book"),
    ]
    manifest = {
        "books": [
            _book("tutorials/eligible.ipynb", "fp-a"),
            _book("tutorials/changed.ipynb", "fp-old"),
            _book("tutorials/intro_noise.ipynb", "fp-excluded"),
        ]
    }
    plan = shadow.build_plan(
        manifest=manifest, study_books=study_books, common_match=True, mode="normal"
    )
    assert plan["failures"] == []
    decisions = {row["path"]: (row["decision"], row["reason"]) for row in plan["books"]}
    assert decisions["tutorials/eligible.ipynb"] == ("import", "eligible")
    assert decisions["tutorials/changed.ipynb"] == ("miss", "book-fingerprint-mismatch")
    assert decisions["tutorials/intro_noise.ipynb"] == ("miss", "excluded-stem")
    assert decisions["tutorials/new_book.ipynb"] == ("miss", "not-in-seed")
    assert plan["import_count"] == 1


def test_build_plan_common_mismatch_and_code_change_control() -> None:
    study_books = [_book("tutorials/eligible.ipynb", "fp-a")]
    manifest = {"books": [_book("tutorials/eligible.ipynb", "fp-a")]}

    plan = shadow.build_plan(
        manifest=manifest, study_books=study_books, common_match=False, mode="normal"
    )
    assert plan["books"][0]["decision"] == "miss"
    assert plan["books"][0]["reason"] == "common-fingerprint-mismatch"
    assert plan["import_count"] == 0

    control = shadow.build_plan(
        manifest=manifest,
        study_books=study_books,
        common_match=False,
        mode="code-change-control",
    )
    assert control["failures"] == []
    assert control["import_count"] == 0

    invalid_control = shadow.build_plan(
        manifest=manifest,
        study_books=study_books,
        common_match=True,
        mode="code-change-control",
    )
    assert invalid_control["failures"]


def test_study_records_use_prepared_md5_and_raw_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "docs_redesign"
    prepared = tmp_path / "prepared"
    rel = "lesson.ipynb"
    source.mkdir()
    prepared.mkdir()
    notebook = _executed_notebook([])
    metadata = notebook["cells"][0]["metadata"]
    metadata["execution"] = {"started": "yesterday"}
    (source / rel).write_text(json.dumps(notebook))
    del metadata["execution"]
    (prepared / rel).write_text(json.dumps(notebook))
    monkeypatch.setattr(shadow, "jupyter_md5_hashkey", shadow.canonical_json_bytes)
    (record,) = shadow.study_book_records(tmp_path, prepared)
    assert record["md5_hashkey"] == shadow.canonical_json_bytes(notebook)
    assert record["book_fingerprint"] == shadow.book_fingerprint(source, rel)
    assert record["book_fingerprint"] != shadow.book_fingerprint(prepared, rel)


def test_build_plan_rejects_md5_collisions_and_duplicate_seed_paths() -> None:
    colliding_study = [
        _book("tutorials/one.ipynb", "fp-one", md5="shared-md5"),
        _book("tutorials/two.ipynb", "fp-two", md5="shared-md5"),
    ]
    plan = shadow.build_plan(
        manifest={"books": []},
        study_books=colliding_study,
        common_match=True,
        mode="normal",
    )
    assert any("collides" in failure for failure in plan["failures"])

    duplicate_seed = {
        "books": [
            _book("tutorials/eligible.ipynb", "fp-a"),
            _book("tutorials/eligible.ipynb", "fp-a"),
        ]
    }
    plan = shadow.build_plan(
        manifest=duplicate_seed,
        study_books=[_book("tutorials/eligible.ipynb", "fp-a")],
        common_match=True,
        mode="normal",
    )
    assert any("duplicate seed record" in failure for failure in plan["failures"])


# ---------------------------------------------------------------------------
# Actual-eidence hit/miss classification
# ---------------------------------------------------------------------------


def test_classify_books_uses_record_timestamps_and_log_crosscheck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Deterministic stand-in for the jupyter-cache MD5: classification
    # only needs stable per-book hashkeys, and PR Fast environments may
    # have nbformat without the optional jupyter_cache package (in
    # which case the real helper returns None).  True jupyter-cache
    # integration remains covered by the seed-import test below.
    def fake_hashkey(notebook: dict) -> str:
        sources = [
            shadow.join_source(cell.get("source", ""))
            for cell in notebook.get("cells", [])
            if cell.get("cell_type") == "code"
        ]
        return hashlib.md5("\0".join(sources).encode()).hexdigest()

    monkeypatch.setattr(shadow, "jupyter_md5_hashkey", fake_hashkey)
    docs_src = tmp_path / "docs_src"
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)
    books = {}
    for rel, code in (
        ("tutorials/hit.ipynb", "a = 1\n"),
        ("tutorials/miss.ipynb", "b = 2\n"),
    ):
        path = docs_src / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        notebook = _executed_notebook([], source=code)
        path.write_text(json.dumps(notebook), encoding="utf-8")
        books[rel] = shadow.jupyter_md5_hashkey(notebook)

    db = sqlite3.connect(cache_dir / "global.db")
    db.execute("CREATE TABLE nbcache (uri TEXT, hashkey TEXT, created TEXT, data TEXT)")
    build_start = 1_700_000_000.0
    from datetime import datetime, timezone

    def stamp(ts: float) -> str:
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S.%f"
        )

    for rel, created in (
        ("tutorials/hit.ipynb", build_start - 60),
        ("tutorials/miss.ipynb", build_start + 60),
    ):
        db.execute(
            "INSERT INTO nbcache VALUES (?, ?, ?, ?)",
            (
                str(docs_src / rel),
                books[rel],
                stamp(created),
                json.dumps({"execution_seconds": 1.0}),
            ),
        )
    db.commit()
    db.close()

    en_log = tmp_path / "en.log"
    en_log.write_text(
        "Using cached notebook: ID=1\nExecuted notebook in 1.23 seconds\n",
        encoding="utf-8",
    )
    result = shadow.classify_books(
        docs_src=docs_src,
        cache_dir=cache_dir,
        docs_books=sorted(books),
        imported_hashkeys={books["tutorials/hit.ipynb"]},
        build_start_ts=build_start,
        en_log=en_log,
    )
    decisions = {row["path"]: row["decision"] for row in result["books"]}
    assert decisions == {"tutorials/hit.ipynb": "hit", "tutorials/miss.ipynb": "miss"}
    assert result["crosscheck_ok"] is True

    en_log.write_text(
        "Executed notebook in 1.0 seconds\nExecuted notebook in 2.0 seconds\n",
        encoding="utf-8",
    )
    result = shadow.classify_books(
        docs_src=docs_src,
        cache_dir=cache_dir,
        docs_books=sorted(books),
        imported_hashkeys={books["tutorials/hit.ipynb"]},
        build_start_ts=build_start,
        en_log=en_log,
    )
    assert result["crosscheck_ok"] is False

    # Unknown cache records and excluded-book hits must be rejected.
    excluded_path = docs_src / "tutorials" / "intro_noise.ipynb"
    excluded_nb = _executed_notebook([], source="n = 1\n")
    excluded_path.write_text(json.dumps(excluded_nb), encoding="utf-8")
    excluded_hash = shadow.jupyter_md5_hashkey(excluded_nb)
    db = sqlite3.connect(cache_dir / "global.db")
    db.execute(
        "INSERT INTO nbcache VALUES (?, ?, ?, ?)",
        (str(excluded_path), excluded_hash, stamp(build_start - 30), "{}"),
    )
    db.execute(
        "INSERT INTO nbcache VALUES (?, ?, ?, ?)",
        (
            str(docs_src / "tutorials" / "ghost.ipynb"),
            "0" * 32,
            stamp(build_start - 30),
            "{}",
        ),
    )
    db.commit()
    db.close()
    en_log.write_text(
        "Using cached notebook: ID=1\nExecuted notebook in 1.23 seconds\n",
        encoding="utf-8",
    )
    result = shadow.classify_books(
        docs_src=docs_src,
        cache_dir=cache_dir,
        docs_books=sorted([*books, "tutorials/intro_noise.ipynb"]),
        imported_hashkeys={books["tutorials/hit.ipynb"]},
        build_start_ts=build_start,
        en_log=en_log,
    )
    assert result["crosscheck_ok"] is False
    assert result["unknown_records"] == ["tutorials/ghost.ipynb"]
    assert result["excluded_hits"] == ["tutorials/intro_noise.ipynb"]
    assert any("unknown cache records" in problem for problem in result["problems"])
    assert any("excluded books" in problem for problem in result["problems"])


# ---------------------------------------------------------------------------
# Cold/warm output comparison
# ---------------------------------------------------------------------------


def test_compare_notebooks_matches_identical_outputs() -> None:
    cold = _executed_notebook(
        [
            {"output_type": "stream", "name": "stdout", "text": ["value 42 V\n"]},
            {
                "output_type": "execute_result",
                "execution_count": 1,
                "metadata": {},
                "data": {
                    "text/plain": ["42"],
                    "image/png": base64.b64encode(b"\x89PNGfake").decode(),
                },
            },
        ]
    )
    warm = json.loads(json.dumps(cold))
    assert shadow.compare_notebooks(cold, warm) == []


def test_compare_notebooks_reports_exact_text_and_figure_mismatches() -> None:
    cold = _executed_notebook(
        [
            {"output_type": "stream", "name": "stdout", "text": ["peak 40 Hz\n"]},
            {
                "output_type": "display_data",
                "metadata": {},
                "data": {
                    "image/png": base64.b64encode(b"png-cold").decode(),
                    "text/plain": ["<Figure>"],
                },
            },
        ]
    )
    warm = _executed_notebook(
        [
            {"output_type": "stream", "name": "stdout", "text": ["peak 41 Hz\n"]},
            {
                "output_type": "display_data",
                "metadata": {},
                "data": {
                    "image/png": base64.b64encode(b"png-warm").decode(),
                    "text/plain": ["<Figure>"],
                },
            },
        ]
    )
    mismatches = shadow.compare_notebooks(cold, warm)
    assert [m["kind"] for m in mismatches] == ["output", "output"]
    assert mismatches[0]["cell"] == 0 and mismatches[0]["output"] == 0
    assert mismatches[0]["cold"]["preview"] == "peak 40 Hz\n"
    assert (
        mismatches[1]["cold"]["mimes"]["image/png"]["digest"]
        != mismatches[1]["warm"]["mimes"]["image/png"]["digest"]
    )
    assert (
        mismatches[1]["cold"]["mimes"]["text/plain"]
        == mismatches[1]["warm"]["mimes"]["text/plain"]
    )


def test_compare_notebooks_reports_error_and_count_differences() -> None:
    cold = _executed_notebook(
        [
            {
                "output_type": "error",
                "ename": "ValueError",
                "evalue": "bad",
                "traceback": ["tb"],
            }
        ]
    )
    warm = _executed_notebook([])
    mismatches = shadow.compare_notebooks(cold, warm)
    kinds = [m["kind"] for m in mismatches]
    assert "output-count" in kinds

    warm_error = _executed_notebook(
        [
            {
                "output_type": "error",
                "ename": "ValueError",
                "evalue": "different",
                "traceback": ["tb"],
            }
        ]
    )
    mismatches = shadow.compare_notebooks(cold, warm_error)
    assert (
        mismatches
        and mismatches[0]["cold"]["digest"] != mismatches[0]["warm"]["digest"]
    )


# ---------------------------------------------------------------------------
# HTML figure comparison, token scrubbing, source tree, SHA bindings
# ---------------------------------------------------------------------------


def _write_page(root: Path, page_rel: str, figure_bytes: dict[str, bytes]) -> None:
    page = root / page_rel
    page.parent.mkdir(parents=True, exist_ok=True)
    images_root = page.parent / "_images"
    tags = []
    for name, data in figure_bytes.items():
        images_root.mkdir(parents=True, exist_ok=True)
        (images_root / name).write_bytes(data)
        tags.append(f'<img src="_images/{name}">')
    page.write_text("<html>" + "".join(tags) + "</html>", encoding="utf-8")


def test_compare_html_figures_covers_en_and_ja_pages(tmp_path: Path) -> None:
    cold, warm = tmp_path / "cold", tmp_path / "warm"
    for root in (cold, warm):
        _write_page(root, "tutorials/book.html", {"fig0.png": b"en-same"})
        _write_page(root, "ja/tutorials/book.html", {"fig0.png": b"ja-cold"})
    # JA figure differs in warm; EN matches.
    (warm / "ja" / "tutorials" / "_images" / "fig0.png").write_bytes(b"ja-warm")
    result = shadow.compare_html_figures(cold, warm, "tutorials/book.ipynb")
    kinds = [m["kind"] for m in result["mismatches"]]
    assert kinds == ["html-figures-ja"]
    assert result["mismatches"][0]["changed"] == ["fig0.png"]
    assert result["languages"]["en"]["cold"] == result["languages"]["en"]["warm"]

    same = shadow.compare_html_figures(cold, cold, "tutorials/book.ipynb")
    assert same["mismatches"] == []

    missing = shadow.compare_html_figures(cold, warm, "tutorials/absent.ipynb")
    assert {m["kind"] for m in missing["mismatches"]} == {
        "html-page-en-missing",
        "html-page-ja-missing",
    }


def test_subprocess_env_scrubs_github_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GH_TOKEN", "secret-token")
    monkeypatch.setenv("GITHUB_TOKEN", "secret-token-2")
    env = shadow._subprocess_env()
    assert "GH_TOKEN" not in env
    assert "GITHUB_TOKEN" not in env
    explicit = shadow._subprocess_env({"GH_TOKEN": "x", "KEEP": "1"})
    assert explicit == {"KEEP": "1"}


def test_git_tree_matches_head_tree(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(
        ["git", "config", "user.email", "t@example.invalid"], cwd=repo, check=True
    )
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo, check=True)
    (repo / "file.txt").write_text("payload\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)
    expected = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD^{tree}"], text=True
    ).strip()
    assert shadow.git_tree(repo) == expected


def test_verify_seed_bindings_distinguishes_producer_head_from_snapshot() -> None:
    newer_main_head = "a" * 40
    manifest = {
        "schema": shadow.SEED_SCHEMA,
        "producer": {
            "run_id": 123,
            "run_attempt": 2,
            "head_sha": newer_main_head,
            "ref_name": "main",
            "ref": "refs/heads/main",
            "event_name": "workflow_dispatch",
            "workflow_path": shadow.SEED_WORKFLOW_PATH,
        },
        "source": {"revision": shadow.SNAPSHOTS["1037"], "ref": "main"},
    }
    provenance = {"run": {"id": 123, "run_attempt": 2, "head_sha": newer_main_head}}
    errors = shadow.verify_seed_bindings(
        manifest,
        provenance,
        study_sha=shadow.SNAPSHOTS["1038"],
        harness_head=newer_main_head,
        seed_ancestor_of_study=True,
        seed_ancestor_of_harness_head=True,
        study_ancestor_of_harness_head=True,
        run_head_ancestor_of_harness_head=True,
    )
    assert errors == []

    conflated = json.loads(json.dumps(manifest))
    conflated["producer"]["head_sha"] = shadow.SNAPSHOTS["1037"]
    errors = shadow.verify_seed_bindings(
        conflated,
        provenance,
        study_sha=shadow.SNAPSHOTS["1038"],
        harness_head=newer_main_head,
        seed_ancestor_of_study=True,
        seed_ancestor_of_harness_head=True,
        study_ancestor_of_harness_head=True,
        run_head_ancestor_of_harness_head=True,
    )
    assert any("head_sha does not match" in error for error in errors)

    unknown_snapshot = json.loads(json.dumps(manifest))
    unknown_snapshot["source"]["revision"] = "b" * 40
    errors = shadow.verify_seed_bindings(
        unknown_snapshot,
        provenance,
        study_sha=shadow.SNAPSHOTS["1038"],
        harness_head=newer_main_head,
        seed_ancestor_of_study=True,
        seed_ancestor_of_harness_head=True,
        study_ancestor_of_harness_head=True,
        run_head_ancestor_of_harness_head=True,
    )
    assert any("fixed baseline #1037" in error for error in errors)

    # A dispatch-head seed must never satisfy the fixed #1037 binding,
    # even if it somehow carried the #1037 revision.
    claims_head = json.loads(json.dumps(manifest))
    claims_head["source"]["kind"] = "dispatch-head"
    errors = shadow.verify_seed_bindings(
        claims_head,
        provenance,
        study_sha=shadow.SNAPSHOTS["1038"],
        harness_head=newer_main_head,
        seed_ancestor_of_study=True,
        seed_ancestor_of_harness_head=True,
        study_ancestor_of_harness_head=True,
        run_head_ancestor_of_harness_head=True,
        binding="fixed-1037",
    )
    assert any("source kind" in error for error in errors)

    with pytest.raises(ValueError, match="unknown seed binding"):
        shadow.verify_seed_bindings(
            manifest,
            provenance,
            study_sha=shadow.SNAPSHOTS["1038"],
            harness_head=newer_main_head,
            seed_ancestor_of_study=True,
            seed_ancestor_of_harness_head=True,
            study_ancestor_of_harness_head=True,
            run_head_ancestor_of_harness_head=True,
            binding="anything",
        )


def _dispatch_head_inputs(sha: str) -> tuple[dict, dict]:
    manifest = {
        "schema": shadow.SEED_SCHEMA,
        "producer": {
            "run_id": 321,
            "run_attempt": 1,
            "head_sha": sha,
            "ref_name": "main",
            "ref": "refs/heads/main",
            "event_name": "workflow_dispatch",
            "workflow_path": shadow.SEED_WORKFLOW_PATH,
        },
        "source": {"revision": sha, "ref": "main", "kind": "dispatch-head"},
    }
    provenance = {"run": {"id": 321, "run_attempt": 1, "head_sha": sha}}
    return manifest, provenance


def _bind_head(manifest: dict, provenance: dict, *, study: str, harness: str):
    return shadow.verify_seed_bindings(
        manifest,
        provenance,
        study_sha=study,
        harness_head=harness,
        seed_ancestor_of_study=True,
        seed_ancestor_of_harness_head=True,
        study_ancestor_of_harness_head=True,
        run_head_ancestor_of_harness_head=True,
        binding="dispatch-head",
    )


def test_verify_seed_bindings_dispatch_head_requires_one_identical_sha() -> None:
    fixed_main = "d" * 40
    manifest, provenance = _dispatch_head_inputs(fixed_main)
    assert _bind_head(manifest, provenance, study=fixed_main, harness=fixed_main) == []

    # Consumer dispatched on a newer main: harness differs from the seed's.
    errors = _bind_head(manifest, provenance, study="e" * 40, harness="e" * 40)
    assert any("study SHA" in error for error in errors)
    assert any("consumer harness HEAD" in error for error in errors)

    # Study pinned to the seed but harness newer: still rejected.
    errors = _bind_head(manifest, provenance, study=fixed_main, harness="e" * 40)
    assert any("consumer harness HEAD" in error for error in errors)

    # Manifest source revision not equal to the REST-verified producer head.
    forged = json.loads(json.dumps(manifest))
    forged["source"]["revision"] = shadow.SNAPSHOTS["1037"]
    errors = _bind_head(forged, provenance, study=fixed_main, harness=fixed_main)
    assert any("producer run head_sha" in error for error in errors)

    # A fixed-#1037 seed (no kind) cannot satisfy dispatch-head.
    old_seed = json.loads(json.dumps(manifest))
    old_seed["source"].pop("kind")
    errors = _bind_head(old_seed, provenance, study=fixed_main, harness=fixed_main)
    assert any("source kind" in error for error in errors)

    # Existing producer/REST checks still apply in dispatch-head mode.
    other_run = json.loads(json.dumps(provenance))
    other_run["run"]["head_sha"] = "f" * 40
    errors = _bind_head(manifest, other_run, study=fixed_main, harness=fixed_main)
    assert any("head_sha does not match" in error for error in errors)
    assert any("producer run head_sha" in error for error in errors)


def test_extract_seed_dispatch_head_requires_study_at_producer_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study = _fake_study(tmp_path)
    monkeypatch.setattr(shadow, "git_head", lambda repo: "a" * 40)
    with pytest.raises(SystemExit, match="dispatch-head seed source"):
        shadow.extract_seed_bundle(
            study_root=study,
            docs_src=tmp_path / "docs_src",
            seed_out=tmp_path / "seed-out",
            producer={"run_id": 1, "head_sha": "b" * 40},
            build_json=None,
            source_kind="dispatch-head",
        )
    assert not (tmp_path / "seed-out").exists()

    # Matching producer head: manifest records the kind and the one SHA.
    monkeypatch.setattr(shadow, "discover_cache_dir", lambda docs_src: tmp_path)
    monkeypatch.setattr(shadow, "executed_map", lambda cache_dir, docs_src: {})
    monkeypatch.setattr(shadow, "list_public_books", lambda docs_src: [])
    manifest = shadow.extract_seed_bundle(
        study_root=study,
        docs_src=tmp_path / "docs_src",
        seed_out=tmp_path / "seed-ok",
        producer={"run_id": 1, "head_sha": "a" * 40},
        build_json=None,
        source_kind="dispatch-head",
    )
    assert manifest["source"] == {
        "revision": "a" * 40,
        "ref": "main",
        "kind": "dispatch-head",
    }
    fixed = shadow.extract_seed_bundle(
        study_root=study,
        docs_src=tmp_path / "docs_src",
        seed_out=tmp_path / "seed-fixed",
        producer={"run_id": 1, "head_sha": "b" * 40},
        build_json=None,
    )
    assert fixed["source"]["kind"] == "fixed-1037"

    with pytest.raises(ValueError, match="unknown seed source kind"):
        shadow.extract_seed_bundle(
            study_root=study,
            docs_src=tmp_path / "docs_src",
            seed_out=tmp_path / "seed-out",
            producer={"run_id": 1, "head_sha": "a" * 40},
            build_json=None,
            source_kind="other",
        )


def test_seed_import_normalizes_blank_cells_and_string_sources(tmp_path: Path) -> None:
    pytest.importorskip("nbformat")
    pytest.importorskip("jupyter_cache")
    kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
    executed = {
        "cells": [
            {
                "cell_type": "code",
                "source": "x = 1",
                "metadata": {},
                "execution_count": 1,
                "outputs": [],
            },
            {
                "cell_type": "code",
                "source": "",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
            },
            {
                "cell_type": "code",
                "source": "print(x)",
                "metadata": {},
                "execution_count": 2,
                "outputs": [
                    {"output_type": "stream", "name": "stdout", "text": ["1\n"]}
                ],
            },
        ],
        "metadata": {"kernelspec": kernelspec},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    seed_dir = tmp_path / "seed"
    record_rel = "records/tutorials/book.ipynb"
    record_path = seed_dir / record_rel
    record_path.parent.mkdir(parents=True)
    record_path.write_text(json.dumps(executed), encoding="utf-8")
    manifest = {
        "schema": shadow.SEED_SCHEMA,
        "producer": {"run_id": 7},
        "books": [
            {
                "path": "tutorials/book.ipynb",
                "stem": "book",
                "excluded": False,
                "book_fingerprint": "fp",
                "md5_hashkey": shadow.jupyter_md5_hashkey(executed),
                "execution_seconds": 0.5,
                "record_file": record_rel,
                "record_sha256": shadow.sha256_file(record_path),
            }
        ],
    }
    (seed_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    plan = {"books": [{"path": "tutorials/book.ipynb", "decision": "import"}]}
    docs_src = tmp_path / "docs_src"
    result = shadow.import_seed_records(
        cache_dir=tmp_path / "cache", docs_src=docs_src, seed_dir=seed_dir, plan=plan
    )
    assert result["count"] == 1

    import nbformat as nbf
    from jupyter_cache import get_cache

    # nbformat's reader yields joined-string sources; mirror that form.
    study_nb = nbf.from_dict(
        {
            "cells": [
                {
                    "cell_type": "code",
                    "source": "x = 1",
                    "metadata": {},
                    "execution_count": None,
                    "outputs": [],
                },
                {
                    "cell_type": "code",
                    "source": "",
                    "metadata": {},
                    "execution_count": None,
                    "outputs": [],
                },
                {
                    "cell_type": "code",
                    "source": "print(x)",
                    "metadata": {},
                    "execution_count": None,
                    "outputs": [],
                },
            ],
            "metadata": {"kernelspec": kernelspec},
            "nbformat": 4,
            "nbformat_minor": 5,
        }
    )
    cache = get_cache(str(tmp_path / "cache"))
    record = cache.match_cache_notebook(study_nb)
    assert record.pk == result["imported"]["tutorials/book.ipynb"]["pk"]


def test_workflows_pass_dispatch_inputs_through_env_only() -> None:
    for path in (SEED_WORKFLOW, TRIAL_WORKFLOW):
        workflow = _load_workflow(path)
        for job in workflow["jobs"].values():
            for step in job["steps"]:
                if "run" in step:
                    assert "${{ inputs." not in step["run"], (path, step["name"])
    trial = _load_workflow(TRIAL_WORKFLOW)
    steps = next(iter(trial["jobs"].values()))["steps"]
    names = [step["name"] for step in steps]
    # Setup timing ends before the seed transfer (no double counting).
    assert names.index("Record setup completion") < names.index(
        "Fetch and verify trusted seed artifact by run ID"
    )
    token_steps = [s["name"] for s in steps if "GH_TOKEN" in str(s.get("env", {}))]
    assert token_steps == ["Fetch and verify trusted seed artifact by run ID"]


def test_workflow_api_id_uses_basename() -> None:
    assert shadow.workflow_api_id(".github/workflows/docs-pr.yml") == "docs-pr.yml"
    assert (
        shadow.workflow_api_id(shadow.SEED_WORKFLOW_PATH)
        == "docs-notebook-seed-shadow.yml"
    )


# ---------------------------------------------------------------------------
# Report verdict: exact planned-hit set, cold/JA/coverage gates
# ---------------------------------------------------------------------------


def _report_build(
    mode_decisions: dict[str, str], *, ja_executed: int, ja_cached: int
) -> dict:
    books = [
        {
            "path": path,
            "stem": Path(path).stem,
            "excluded": Path(path).stem in shadow.EXCLUDED_STEMS,
            "decision": decision,
        }
        for path, decision in sorted(mode_decisions.items())
    ]
    misses = [b["path"] for b in books if b["decision"] == "miss"]
    hits = [b["path"] for b in books if b["decision"] == "hit"]
    return {
        "build_total_seconds": 10.0,
        "source_revision": "a" * 40,
        "source_tree": "b" * 40,
        "ja_executed_lines": ja_executed,
        "ja_cached_lines": ja_cached,
        "import": {"seconds": 0.0},
        "classification": {
            "books": books,
            "crosscheck_ok": True,
            "problems": [],
            "en_executed_lines": len(misses),
            "en_cached_lines": len(hits),
            "miss_count": len(misses),
        },
    }


def _report_inputs(warm_decisions: dict[str, str], plan_decisions: dict[str, str]):
    plan = {
        "failures": [],
        "common_fingerprint_match": True,
        "import_count": sum(1 for d in plan_decisions.values() if d == "import"),
        "study_sha": "a" * 40,
        "seed_sha": shadow.SNAPSHOTS["1037"],
        "books": [
            {"path": path, "decision": decision}
            for path, decision in sorted(plan_decisions.items())
        ],
    }
    comparison = {
        "mismatch_books": [],
        "eligible_mismatch_books": [],
        "excluded_mismatch_books": [],
        "books": [],
    }
    cold = _report_build(
        {path: "miss" for path in plan_decisions},
        ja_executed=0,
        ja_cached=len(plan_decisions),
    )
    warm = _report_build(warm_decisions, ja_executed=0, ja_cached=len(plan_decisions))
    return plan, comparison, cold, warm


def test_report_rejects_planned_hit_that_silently_missed() -> None:
    # Warm classification is internally consistent (logs match misses)
    # and outputs match, but the planned import never actually hit.
    plan, comparison, cold, warm = _report_inputs(
        {"tutorials/eligible.ipynb": "miss", "tutorials/intro_noise.ipynb": "miss"},
        {"tutorials/eligible.ipynb": "import", "tutorials/intro_noise.ipynb": "miss"},
    )
    report = shadow.build_report(
        timings={},
        cold_build=cold,
        warm_build=warm,
        provenance=None,
        plan=plan,
        comparison=comparison,
        mode="normal",
        snapshot="1038",
        study_sha="a" * 40,
        seed_sha=shadow.SNAPSHOTS["1037"],
        seed_run_id="1",
    )
    assert report["verdict"] == "fail"
    assert any(
        "planned-not-hit=['tutorials/eligible.ipynb']" in failure
        for failure in report["failures"]
    )

    # Exact planned/actual hit sets pass.
    plan, comparison, cold, warm = _report_inputs(
        {"tutorials/eligible.ipynb": "hit", "tutorials/intro_noise.ipynb": "miss"},
        {"tutorials/eligible.ipynb": "import", "tutorials/intro_noise.ipynb": "miss"},
    )
    report = shadow.build_report(
        timings={},
        cold_build=cold,
        warm_build=warm,
        provenance=None,
        plan=plan,
        comparison=comparison,
        mode="normal",
        snapshot="1038",
        study_sha="a" * 40,
        seed_sha=shadow.SNAPSHOTS["1037"],
        seed_run_id="1",
    )
    assert report["verdict"] == "pass", report["failures"]
    assert report["actual_hit_paths"] == ["tutorials/eligible.ipynb"]


def test_report_rejects_cold_and_ja_evidence_problems() -> None:
    plan, comparison, cold, warm = _report_inputs(
        {"tutorials/eligible.ipynb": "hit"},
        {"tutorials/eligible.ipynb": "import"},
    )
    cold["classification"]["books"][0]["decision"] = "hit"
    cold["ja_executed_lines"] = 1
    cold["ja_cached_lines"] = 0
    warm["ja_executed_lines"] = 1
    report = shadow.build_report(
        timings={},
        cold_build=cold,
        warm_build=warm,
        provenance=None,
        plan=plan,
        comparison=comparison,
        mode="normal",
        snapshot="1038",
        study_sha="a" * 40,
        seed_sha=shadow.SNAPSHOTS["1037"],
        seed_run_id="1",
    )
    assert report["verdict"] == "fail"
    joined = "\n".join(report["failures"])
    assert "cold books not all misses" in joined
    assert "JA re-executed 1" in joined


def test_cold_classification_problems_and_seed_extract_gate(tmp_path: Path) -> None:
    problems = shadow.cold_classification_problems(
        {
            "ja_executed_lines": 2,
            "ja_cached_lines": 1,
            "classification": {
                "crosscheck_ok": False,
                "problems": ["unknown cache records"],
                "books": [{"path": "tutorials/book.ipynb", "decision": "hit"}],
            },
        }
    )
    assert any("unknown cache records" in p for p in problems)
    assert any("not all misses" in p for p in problems)
    assert any("JA re-executed 2" in p for p in problems)
    assert any("JA cached lines (1) != book count (1)" not in p for p in problems)

    clean = shadow.cold_classification_problems(
        {
            "ja_executed_lines": 0,
            "ja_cached_lines": 1,
            "classification": {
                "crosscheck_ok": True,
                "problems": [],
                "books": [{"path": "tutorials/book.ipynb", "decision": "miss"}],
            },
        }
    )
    assert clean == []

    # extract_seed_bundle must refuse a failed cold classification
    # before any seed artifact content is produced.
    study = _fake_study(tmp_path)
    _write_book(study / "docs_redesign", "tutorials/book.ipynb", code="x = 1\n")
    docs_src = tmp_path / "docs_src"
    _write_book(docs_src, "tutorials/book.ipynb", code="x = 1\n")
    cache_dir = docs_src / "_build" / "jupyter-cache" / "fp"
    (cache_dir / "executed" / ("x" * 32)).mkdir(parents=True)
    (cache_dir / "executed" / ("x" * 32) / "base.ipynb").write_text(
        json.dumps(_executed_notebook([])), encoding="utf-8"
    )
    db = sqlite3.connect(cache_dir / "global.db")
    db.execute("CREATE TABLE nbcache (uri TEXT, hashkey TEXT, created TEXT, data TEXT)")
    db.execute(
        "INSERT INTO nbcache VALUES (?, ?, ?, ?)",
        (
            str(docs_src / "tutorials" / "book.ipynb"),
            "x" * 32,
            "2026-01-01 00:00:00.000000",
            "{}",
        ),
    )
    db.commit()
    db.close()
    build_json = tmp_path / "build.json"
    build_json.write_text(
        json.dumps(
            {
                "ja_executed_lines": 1,
                "ja_cached_lines": 0,
                "classification": {
                    "crosscheck_ok": False,
                    "problems": ["EN cached log lines (1) != unique hit books (0)"],
                    "books": [{"path": "tutorials/book.ipynb", "decision": "miss"}],
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="cold seed classification"):
        shadow.extract_seed_bundle(
            study_root=study,
            docs_src=docs_src,
            seed_out=tmp_path / "seed-out",
            producer={"run_id": 1},
            build_json=build_json,
        )
    assert not (tmp_path / "seed-out" / "manifest.json").exists()


def test_output_digests_are_full_sha256() -> None:
    cold = _executed_notebook(
        [
            {"output_type": "stream", "name": "stdout", "text": ["value\n"]},
            {
                "output_type": "display_data",
                "metadata": {},
                "data": {
                    "image/png": base64.b64encode(b"\x89PNGfake").decode(),
                    "text/plain": ["fig"],
                },
            },
        ]
    )
    digest = shadow.outputs_sha256(cold)
    assert len(digest) == 64
    warm = json.loads(json.dumps(cold))
    mismatches = shadow.compare_notebooks(cold, warm)
    assert mismatches == []
    warm["cells"][0]["outputs"][0]["text"] = ["other\n"]
    mismatch = shadow.compare_notebooks(cold, warm)
    stream_digest = mismatch[0]["cold"]["digest"]
    assert len(stream_digest) == 64
    assert shadow.outputs_sha256(cold) != shadow.outputs_sha256(warm)
    sig = shadow._output_signature(cold["cells"][0]["outputs"][1])
    assert len(sig["mimes"]["image/png"]["digest"]) == 64
    assert len(sig["mimes"]["text/plain"]["digest"]) == 64


def _fake_cache_with_records(
    docs_src: Path, cache_dir: Path, executed: dict[str, dict]
) -> dict:
    (cache_dir / "executed").mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(cache_dir / "global.db")
    db.execute("CREATE TABLE nbcache (uri TEXT, hashkey TEXT, created TEXT, data TEXT)")
    for rel, notebook in executed.items():
        hashkey = f"{abs(hash(rel)) % 10**31:032d}"
        folder = cache_dir / "executed" / hashkey
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "base.ipynb").write_text(json.dumps(notebook), encoding="utf-8")
        db.execute(
            "INSERT INTO nbcache VALUES (?, ?, ?, ?)",
            (str(docs_src / rel), hashkey, "2026-01-01 00:00:00.000000", "{}"),
        )
    db.commit()
    db.close()
    return {"cache_dir": str(cache_dir)}


def test_compare_builds_retains_mismatched_records_and_digests(tmp_path: Path) -> None:
    def stream(text: str) -> dict:
        return _executed_notebook(
            [{"output_type": "stream", "name": "stdout", "text": [text]}]
        )

    books = {
        "tutorials/match.ipynb": stream("same\n"),
        "tutorials/intro_noise.ipynb": stream("cold\n"),
    }
    warm_books = {
        "tutorials/match.ipynb": stream("same\n"),
        "tutorials/intro_noise.ipynb": stream("warm\n"),
    }
    cold_build = _fake_cache_with_records(
        tmp_path / "cold", tmp_path / "cold-cache", books
    )
    warm_build = _fake_cache_with_records(
        tmp_path / "warm", tmp_path / "warm-cache", warm_books
    )
    cold_build["classification"] = {"books": []}
    warm_build["classification"] = {
        "books": [{"path": rel, "decision": "miss"} for rel in sorted(books)]
    }
    for label, root in (("cold", tmp_path / "cold"), ("warm", tmp_path / "warm")):
        for rel in books:
            _write_book(root, rel, code="x = 1\n")
            _write_page(
                root / "_build" / "html", rel.removesuffix(".ipynb") + ".html", {}
            )
            _write_page(
                root / "_build" / "html",
                "ja/" + rel.removesuffix(".ipynb") + ".html",
                {},
            )
    retain_dir = tmp_path / "records-diff"
    result = shadow.compare_builds(
        cold_docs_src=tmp_path / "cold",
        warm_docs_src=tmp_path / "warm",
        cold_build=cold_build,
        warm_build=warm_build,
        mode="normal",
        retain_dir=retain_dir,
    )
    by_path = {row["path"]: row for row in result["books"]}
    match = by_path["tutorials/match.ipynb"]
    assert match["status"] == "match"
    assert match["outputs_sha256"]["cold"] == match["outputs_sha256"]["warm"]
    assert len(match["outputs_sha256"]["cold"]) == 64
    assert len(match["executed_sha256"]["cold"]) == 64
    assert "retained_records" not in match
    noise = by_path["tutorials/intro_noise.ipynb"]
    assert noise["status"] == "mismatch"
    assert noise["outputs_sha256"]["cold"] != noise["outputs_sha256"]["warm"]
    assert noise["retained_records"] == {
        "cold": "cold/tutorials/intro_noise.ipynb",
        "warm": "warm/tutorials/intro_noise.ipynb",
    }
    assert (retain_dir / "cold" / "tutorials" / "intro_noise.ipynb").is_file()
    assert (retain_dir / "warm" / "tutorials" / "intro_noise.ipynb").is_file()
    assert result["excluded_mismatch_books"] == ["tutorials/intro_noise.ipynb"]


def test_working_tree_info_and_control_report_block(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(
        ["git", "config", "user.email", "t@example.invalid"], cwd=repo, check=True
    )
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo, check=True)
    target = repo / "gwexpy" / "__init__.py"
    target.parent.mkdir()
    target.write_text("VALUE = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)
    assert shadow.working_tree_info(repo) == {"dirty": False, "changed_sha256": {}}
    target.write_text("VALUE = 1\n# synthetic\n", encoding="utf-8")
    info = shadow.working_tree_info(repo)
    assert info["dirty"] is True
    assert info["changed_sha256"] == {"gwexpy/__init__.py": shadow.sha256_file(target)}

    plan, comparison, cold, warm = _report_inputs(
        {"tutorials/eligible.ipynb": "miss"},
        {"tutorials/eligible.ipynb": "miss"},
    )
    warm["working_tree"] = info
    warm["working_common_fingerprint_sha256"] = "c" * 64
    report = shadow.build_report(
        timings={},
        cold_build=cold,
        warm_build=warm,
        provenance=None,
        plan=plan,
        comparison=comparison,
        mode="code-change-control",
        snapshot="1038",
        study_sha="a" * 40,
        seed_sha=shadow.SNAPSHOTS["1037"],
        seed_run_id="1",
    )
    assert report["control"]["committed_tree"] == "b" * 40
    assert report["control"]["changed_path_sha256"] == info["changed_sha256"]
    assert report["control"]["working_common_fingerprint_sha256"] == "c" * 64
    markdown = shadow.render_report_markdown(report, comparison)
    assert "Code-change control: committed tree" in markdown
