"""``import gwpy`` replaced by ``import gwexpy`` must not change the results.

The operation table runs once with plain GWpy and once with GWexpy, in separate
processes.  The plain GWpy process is checked at its end to have no GWexpy
module loaded.  Each test compares one operation: success or exception class,
and of a result the values, dtype, shape, unit, coordinates, origin and spacing,
name, channel and epoch.  Numbers are compared bit for bit, except that of NaN
only the positions count; so where GWpy returns NaN, a GWexpy that returns a
correct number instead also fails unless the table states that result.
Warnings and most other metadata are not compared, and a GWexpy subclass counts
as its GWpy class.  When GWpy raises, GWexpy must raise too, unless the table
states the result it returns.

A difference that exists today is a strict xfail that states how GWexpy
differs: the exception class and part of its message, the result GWexpy returns,
or every place in the compared description that differs, with what GWexpy has
there.  Another exception class, another message part, another place or another
value fails.  The xfail turns into a failure (XPASS) when the operation no
longer differs at all.

GWF operations are skipped when GWF cannot be used, unless
``GWEXPY_DROPIN_REQUIRE_GWF=1``.  The test was written against GWpy 4.0.1 and
4.0.2; GWpy 4.1.0 is in the CI step but had not been run at that time.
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
from tests.compatibility._dropin_table import (
    ABSENT,
    Differs,
    Raises,
    Returns,
    load_cases,
)

REPOSITORY = Path(__file__).resolve().parents[2]
RUNNER = Path(__file__).with_name("_dropin_run.py")
CASES = load_cases()
#: Set to "1" (as CI does) to fail, not skip, when GWF cannot be read and written.
REQUIRE_GWF = "GWEXPY_DROPIN_REQUIRE_GWF"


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
    # Checked here so that it also guards a run of a single operation.  Not an
    # assert: a known difference would take an AssertionError as its xfail.
    if plain["gwexpy_modules"]:
        pytest.fail(f"the plain GWpy run imported {plain['gwexpy_modules'][:5]}")
    return {
        "gwpy": plain,
        "gwexpy": _run("gwexpy", workdir, str(package.parents[1])),
    }


def test_each_library_ran_in_its_own_process(runs) -> None:
    assert runs["gwpy"]["gwexpy"] is None
    assert Path(runs["gwexpy"]["gwexpy"]).resolve() == Path(gwexpy.__file__).resolve()


def _children(value: Any, path: str) -> dict[str, Any] | None:
    """Return the places inside a container description, or None for a leaf."""
    if isinstance(value, dict):
        return {f"{path}.{key}": item for key, item in value.items()}
    if isinstance(value, list):
        return {f"{path}[{index}]": item for index, item in enumerate(value)}
    tag = value[0] if isinstance(value, tuple) and value else None
    if tag == "mapping":
        return {f"{path}[{key!r}]": item for key, item in value[2]}
    if tag == "sequence":
        return _children(value[2], path)
    if tag == "objects":
        return _children(value[2], path)
    if tag == "table":
        return {
            f"{path}[{name!r}].{part}": item
            for name, data, unit in value[2]
            for part, item in (("data", data), ("unit", unit))
        }
    if tag == "flag":
        parts = ("name", "label", "known", "active")
        return {f"{path}.{part}": item for part, item in zip(parts, value[2:])}
    return None


def _header(value: Any) -> Any:
    """Return what a container says besides its places, including their order."""
    if isinstance(value, dict):
        return ("dict",)
    if isinstance(value, list):
        return ("list",)
    if value[0] == "mapping":
        return (value[0], value[1], [key for key, _ in value[2]])
    if value[0] == "table":
        return (value[0], value[1], [name for name, _, _ in value[2]])
    return value[:2]


def _differences(
    expected: Any, actual: Any, path: str = "result"
) -> list[tuple[str, Any, Any]]:
    """Return ``(path, expected, actual)`` for every place two descriptions differ."""
    if type(expected) is not type(actual):
        return [(path, expected, actual)]
    inside = _children(expected, path)
    others = _children(actual, path)
    if inside is None or others is None:
        return [] if expected == actual else [(path, expected, actual)]
    found = []
    if _header(expected) != _header(actual):
        found.append((f"{path}<kind, keys or order>", expected, actual))
    for place in {**inside, **others}:
        found += _differences(
            inside.get(place, ABSENT), others.get(place, ABSENT), place
        )
    return found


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
    return "\n".join(
        f"{path}: {one!r:.200} != {two!r:.200}"
        for path, one, two in _differences(expected[1], actual[1])[:10]
    )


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
    found = _differences(expected[1], actual[1])
    if {path for path, _, _ in found} != set(expect.places):
        return False
    return all(
        not _differences(expect.places[path](gwpy), ours) for path, gwpy, ours in found
    )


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
        if item.needs == "gwf" and os.environ.get(REQUIRE_GWF) == "1":
            pytest.fail(f"{REQUIRE_GWF} is set, but {expected[1]}")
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
