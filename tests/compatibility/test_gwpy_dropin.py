"""``import gwpy`` replaced by ``import gwexpy`` must not change any result.

The operation table runs once with plain GWpy, in a process that never imports
GWexpy, and once with GWexpy.  Each test compares one operation bit for bit:
success or exception type, values and NaN positions, dtype, shape, unit, axes,
name, channel and epoch.  GWexpy subclasses, extra metadata and warnings do not
count.  When GWpy raises, GWexpy may succeed.

Differences that exist today are strict xfails, so that a fix is noticed.
"""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import gwexpy
from tests.compatibility._dropin_table import load_cases

REPOSITORY = Path(__file__).resolve().parents[2]
RUNNER = Path(__file__).with_name("_dropin_run.py")
CASES = load_cases()


def _run(library: str, workdir: Path, *extra: str) -> dict[str, Any]:
    environment = dict(os.environ)
    environment.update(
        MPLBACKEND="Agg",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    completed = subprocess.run(
        [sys.executable, str(RUNNER), library, str(workdir), str(REPOSITORY), *extra],
        cwd=workdir,
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if completed.returncode != 0:
        pytest.fail(
            f"{library} run exited with {completed.returncode}:\n"
            f"{completed.stderr[-4000:]}"
        )
    return pickle.loads((workdir / f"{library}.pkl").read_bytes())


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, Any]]:
    """Run the table with plain GWpy first, then with GWexpy."""
    workdir = tmp_path_factory.mktemp("dropin")
    package = Path(gwexpy.__file__).resolve()
    return {
        "gwpy": _run("gwpy", workdir),
        "gwexpy": _run("gwexpy", workdir, str(package.parents[1])),
    }


def test_each_library_ran_in_its_own_process(runs) -> None:
    assert runs["gwpy"]["gwexpy"] is None
    assert Path(runs["gwexpy"]["gwexpy"]).resolve() == Path(gwexpy.__file__).resolve()


def _differences(expected: Any, actual: Any, where: str = "result") -> list[str]:
    if type(expected) is not type(actual):
        return [f"{where}: {expected!r:.200} != {actual!r:.200}"]
    if isinstance(expected, dict) and expected.keys() == actual.keys():
        return [
            line
            for key in expected
            for line in _differences(expected[key], actual[key], f"{where}.{key}")
        ]
    if isinstance(expected, (list, tuple)) and len(expected) == len(actual):
        return [
            line
            for index, pair in enumerate(zip(expected, actual))
            for line in _differences(*pair, f"{where}[{index}]")
        ]
    if expected != actual:
        return [f"{where}: {expected!r:.200} != {actual!r:.200}"]
    return []


def _parameters() -> list[Any]:
    parameters = []
    for name, item in CASES.items():
        marks = []
        if item.known:
            marks.append(
                pytest.mark.xfail(strict=True, raises=AssertionError, reason=item.known)
            )
        parameters.append(pytest.param(name, id=name, marks=marks))
    return parameters


@pytest.mark.parametrize("name", _parameters())
def test_same_result_as_gwpy(runs, name: str) -> None:
    expected = runs["gwpy"]["results"][name]
    actual = runs["gwexpy"]["results"][name]
    if expected[0] == "skip":
        pytest.skip(expected[1])

    raised = expected[1][0] if expected[0] == "raise" else None
    if raised != CASES[name].gwpy_raises:
        # Not an AssertionError: a known difference must not hide this.
        pytest.fail(f"GWpy behaved unexpectedly: {expected!r:.600}")

    if expected[0] == "ok":
        assert actual[0] == "ok", f"only GWexpy raised: {actual[1][0]}: {actual[2]}"
        difference = _differences(expected[1], actual[1])
        assert not difference, "\n".join(difference[:10])
    elif actual[0] == "raise":
        # An ``except`` clause written for GWpy must still catch it.
        assert expected[1][0] in actual[1], f"{expected[1][0]} became {actual[1][0]}"
