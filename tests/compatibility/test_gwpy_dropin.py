"""``import gwpy`` replaced by ``import gwexpy`` must not change the results.

The operation table runs once with plain GWpy, in a process that never imports
GWexpy, and once with GWexpy.  Each test compares one operation: success or
exception class, and of a result the values, dtype, shape, unit, coordinates,
origin and spacing, name, channel and epoch.  Numbers are compared bit for bit,
except that of NaN only the positions count.  Warnings and most other metadata
are not compared, and a GWexpy subclass counts as its GWpy class.  When GWpy
raises, GWexpy must raise too, unless the table states the result it returns.

A difference that exists today is a strict xfail that states how GWexpy
differs: the exception class and part of its message, the set of fields that
differ, or the result GWexpy returns.  A difference of another form fails.  A
set of fields does not pin their values, so another wrong value in a field that
already differs stays an xfail.  The xfail turns into a failure (XPASS) when the
operation no longer differs at all.

The local check used GWpy 4.0.1 and 4.0.2; CI also runs GWpy 4.1.0.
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
from tests.compatibility._dropin_describe import describe
from tests.compatibility._dropin_table import Differs, Raises, Returns, load_cases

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
    plain = _run("gwpy", workdir)
    # Checked here so that it also guards a run of a single operation.
    assert not plain["gwexpy_modules"], "the plain GWpy run imported gwexpy"
    return {
        "gwpy": plain,
        "gwexpy": _run("gwexpy", workdir, str(package.parents[1])),
    }


def test_each_library_ran_in_its_own_process(runs) -> None:
    assert runs["gwpy"]["gwexpy"] is None
    assert Path(runs["gwexpy"]["gwexpy"]).resolve() == Path(gwexpy.__file__).resolve()


def _differences(
    expected: Any, actual: Any, field: str = "result"
) -> list[tuple[str, str]]:
    """Return ``(field name, message)`` for every place two descriptions differ."""
    if type(expected) is type(actual):
        if isinstance(expected, dict):
            found = []
            for key in {**expected, **actual}:
                if key in expected and key in actual:
                    found += _differences(expected[key], actual[key], key)
                else:
                    found.append((key, f"{key}: only on one side"))
            return found
        if isinstance(expected, (list, tuple)) and len(expected) == len(actual):
            tagged = isinstance(expected, tuple) and expected[:1] != actual[:1]
            if tagged and isinstance(expected[0], str):
                field = f"{expected[0]}->{actual[0]}"
            else:
                return [
                    line
                    for pair in zip(expected, actual)
                    for line in _differences(*pair, field)
                ]
        elif expected == actual:
            return []
    return [(field, f"{field}: {expected!r:.200} != {actual!r:.200}")]


def _mismatch(expected: tuple, actual: tuple) -> str:
    """Return how ``actual`` breaks the contract, or an empty string."""
    if expected[0] == "raise":
        if actual[0] != "raise":
            return f"GWpy raised {expected[1][0]}, GWexpy did not raise"
        # An ``except`` clause written for GWpy must still catch it.
        if expected[1][0] not in actual[1]:
            return f"{expected[1][0]} became {actual[1][0]}: {actual[2]:.300}"
        return ""
    if actual[0] == "raise":
        return f"only GWexpy raised {actual[1][0]}: {actual[2]:.300}"
    return "\n".join(line for _, line in _differences(expected[1], actual[1])[:10])


def _is_known_behavior(
    expect: Raises | Differs | Returns, expected: tuple, actual: tuple
) -> bool:
    if isinstance(expect, Raises):
        return (
            expected[0] == "ok"
            and actual[0] == "raise"
            and actual[1][0] == expect.name
            and expect.message in actual[2]
        )
    if actual[0] != "ok":
        return False
    if isinstance(expect, Returns):
        return not _differences(describe(expect.build()), actual[1])
    found = {field for field, _ in _differences(expected[1], actual[1])}
    return found == expect.fields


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
    item = CASES[name]
    expected = runs["gwpy"]["results"][name]
    actual = runs["gwexpy"]["results"][name]
    if expected[0] == "skip":
        pytest.skip(expected[1])

    raised = expected[1][0] if expected[0] == "raise" else None
    if raised != item.gwpy_raises:
        # Not an AssertionError: a known difference must not hide this.
        pytest.fail(f"GWpy behaved unexpectedly: {expected!r:.600}")

    reference = expected
    if isinstance(item.expect, Returns) and not item.known:
        reference = ("ok", describe(item.expect.build()))
    mismatch = _mismatch(reference, actual)
    if not item.known:
        assert not mismatch, mismatch
    elif mismatch:
        if not _is_known_behavior(item.expect, expected, actual):
            # Not an AssertionError either: this is not the known difference.
            pytest.fail(f"differs in another way than known:\n{mismatch}")
        raise AssertionError(mismatch)
