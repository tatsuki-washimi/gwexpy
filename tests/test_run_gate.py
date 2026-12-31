"""Selection contracts for normal PR checks and explicit history replay."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "tests/docs/test_v023_release_closure.py",
    "tests/docs/test_v024_publication_status.py",
    "tests/docs/test_docs_redesign_release_facts.py",
    "tests/test_v025_historical_gate.py",
]
NORMAL_SELECTOR = (
    "not network and not nds and not root and not historical_audit "
    "and not release_candidate_state"
)
RELEASE_CANDIDATE_STATE_FILE = "tests/test_release_review_evidence.py"


def _collect(marker: str | None, files: list[str] = FILES) -> set[str]:
    command = [sys.executable, "-m", "pytest", "--collect-only", "-q"]
    if marker is not None:
        command.extend(["-m", marker])
    command.extend(files)
    result = subprocess.run(
        command,
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return {
        line.strip()
        for line in result.stdout.splitlines()
        if "::" in line and not line.lstrip().startswith("<")
    }


def test_gate_commands_select_pr_fast_and_historical_replay(monkeypatch):
    import importlib.util

    script = ROOT / "scripts/ci/run_gate.py"
    spec = importlib.util.spec_from_file_location("run_gate", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    commands: list[list[str]] = []
    monkeypatch.setattr(
        module, "run_cmd", lambda command, **kwargs: commands.append(command)
    )

    module.run_gate("pr-fast", with_fixtures=False)
    fast_pytest = next(command for command in commands if command[0] == "pytest")
    assert fast_pytest[fast_pytest.index("-m") + 1] == NORMAL_SELECTOR

    commands.clear()
    module.run_gate("historical-audit-replay", with_fixtures=False)
    assert commands == [["pytest", "-q", "-m", "historical_audit", *FILES]]


def _load_run_gate():
    import importlib.util

    script = ROOT / "scripts/ci/run_gate.py"
    spec = importlib.util.spec_from_file_location("run_gate_parallel", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pr_fast_pytest_command(monkeypatch, env_value: str | None = None) -> list[str]:
    module = _load_run_gate()
    if env_value is None:
        monkeypatch.delenv("GWEXPY_PYTEST_WORKERS", raising=False)
    else:
        monkeypatch.setenv("GWEXPY_PYTEST_WORKERS", env_value)
    commands: list[list[str]] = []
    monkeypatch.setattr(
        module, "run_cmd", lambda command, **kwargs: commands.append(command)
    )
    module.run_gate("pr-fast", with_fixtures=False)
    return next(command for command in commands if command[0] == "pytest")


def test_pr_fast_pytest_runs_in_parallel_with_file_granularity(monkeypatch):
    command = _pr_fast_pytest_command(monkeypatch)

    assert command[command.index("-n") + 1] == "4"
    assert command[command.index("--dist") + 1] == "loadfile"


def test_pr_fast_worker_count_can_be_overridden_for_small_machines(monkeypatch):
    command = _pr_fast_pytest_command(monkeypatch, "2")

    assert command[command.index("-n") + 1] == "2"


@pytest.mark.parametrize("bad", ["0", "-1", "auto", "four", ""])
def test_pr_fast_rejects_invalid_worker_count(monkeypatch, bad):
    with pytest.raises(SystemExit, match="GWEXPY_PYTEST_WORKERS"):
        _pr_fast_pytest_command(monkeypatch, bad)


def test_pr_fast_parallelism_does_not_change_the_selected_tests(monkeypatch):
    command = _pr_fast_pytest_command(monkeypatch)
    stripped = list(command)
    for option in ("-n", "--dist"):
        index = stripped.index(option)
        del stripped[index : index + 2]

    assert stripped == [
        "pytest",
        "-q",
        "-m",
        NORMAL_SELECTOR,
        "--ignore=tests/docs/test_docs_notebooks.py",
        "--ignore=tests/io/",
        "--ignore=tests/io_conformance/",
        "--ignore=tests/segments/",
        "--ignore=tests/table/",
        "--ignore=tests/test_geomap.py",
        "--ignore=tests/time/test_time.py",
        "--ignore=tests/test_fitting_highlevel.py",
        "--ignore=tests/timeseries/test_matrix_analysis.py",
        "--ignore=tests/types/test_series_matrix_io.py",
        "tests/",
    ]


def test_only_pr_fast_uses_xdist(monkeypatch):
    module = _load_run_gate()
    commands: list[list[str]] = []
    monkeypatch.setattr(
        module, "run_cmd", lambda command, **kwargs: commands.append(command)
    )
    for gate in ("historical-audit-replay", "io-contract", "io-optional"):
        module.run_gate(gate, with_fixtures=False)
    assert commands
    assert all("-n" not in command for command in commands)


def test_historical_markers_are_confined_to_replay_files():
    marked_files = {
        str(path.relative_to(ROOT))
        for path in (ROOT / "tests").rglob("*.py")
        if any(
            line.strip() == "@pytest.mark.historical_audit"
            for line in path.read_text(encoding="utf-8").splitlines()
        )
    }
    assert marked_files == set(FILES)


def test_frozen_candidate_snapshot_is_not_a_normal_pr_requirement():
    all_items = _collect(None, [RELEASE_CANDIDATE_STATE_FILE])
    candidate_items = _collect(
        "release_candidate_state", [RELEASE_CANDIDATE_STATE_FILE]
    )
    normal_items = _collect(NORMAL_SELECTOR, [RELEASE_CANDIDATE_STATE_FILE])

    assert len(candidate_items) == 1
    assert next(iter(candidate_items)).endswith(
        "::test_v026_readiness_manifest_is_exact_source_placeholder_or_bound_candidate"
    )
    assert candidate_items.isdisjoint(normal_items)
    assert candidate_items | normal_items == all_items


def test_pytest_collection_partitions_only_immutable_audit_replays():
    all_items = _collect(None)
    replay_items = _collect("historical_audit")
    normal_items = _collect(NORMAL_SELECTOR)

    assert replay_items.isdisjoint(normal_items)
    assert replay_items | normal_items == all_items

    expected_replay_functions = {
        "test_v023_closure_manifest_binds_immutable_release_and_distributions",
        "test_v023_closure_manifest_records_issue_and_scope_boundary",
        "test_v023_closure_report_states_the_runtime_boundary",
        "test_v024_publication_status_binds_verified_source_and_channels",
        "test_v024_publication_record_preserves_example_and_docs_readback_state",
        "test_changelog_preserves_the_historical_v022_activity_snapshot",
        "test_published_v023_activity_snapshot_and_hash_are_immutable",
        "test_current_activity_matches_the_published_v024_tag",
        "test_v022_activity_snapshot_has_japanese_public_copy",
        "test_v022_release_closure_manifest_binds_distribution_channels",
        "test_aggregate_accounts_for_62_runtime_and_12_dispositions",
        "test_aggregate_rejects_incomplete_or_unbound_evidence",
        "test_junit_skip_error_identifies_testcase_and_reason",
        "test_failed_pytest_reports_skipped_junit_details",
        "test_failed_pytest_preserves_original_error_when_junit_passes",
    }
    assert {
        item.rsplit("::", 1)[-1].split("[", 1)[0] for item in replay_items
    } == expected_replay_functions

    assert any(
        item.endswith("::test_candidate_activity_uses_the_same_data_in_both_languages")
        for item in normal_items
    )
    for retained in (
        "test_public_release_sources_distinguish_published_and_pending_channels",
        "test_published_history_and_v0210_source_metadata_remain_distinct",
        "test_publish_workflow_requires_historical_gate_before_upload",
    ):
        assert any(item.endswith(f"::{retained}") for item in normal_items)
