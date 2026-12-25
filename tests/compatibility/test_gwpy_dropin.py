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
value fails.  Places are compared by position and typed key; where two places
have the same printed path, a difference stated for that path is not accepted.
The xfail turns into a failure (XPASS) when the operation no longer differs at
all.

The GWF reader (FrameCPP, FrameL or LALFrame) is the one that the plain GWpy run
really read with, and some expectations depend on it.  In each GWF operation
GWexpy must call the reader's read and write as plain GWpy does, unless the
table states that it raises before reaching them.  Only the calls are watched:
reading and then not using the result is not detected.  GWF operations are
skipped only when no reader can be used, or when plain GWpy read with several
readers or one that the table does not know; with
``GWEXPY_DROPIN_REQUIRE_GWF=1`` they fail instead.

GWpy passes some inputs on to NumPy, and only some NumPy versions accept them.
For those operations the table asks the installed NumPy, and GWpy must raise
with the same message or not raise at all.
"""

from __future__ import annotations

import datetime
import os
import pickle
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import gwexpy
from tests.compatibility._dropin_describe import describe
from tests.compatibility._dropin_table import (
    ABSENT,
    READERS,
    ByReader,
    Differs,
    Raises,
    Returns,
    differs,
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


def _inside(value: Any) -> list[tuple[Any, str, Any]] | None:
    """Return ``(key, printed suffix, item)`` of a container, or None for a leaf."""
    if isinstance(value, dict):
        return [(key, f".{key}", item) for key, item in value.items()]
    if isinstance(value, list):
        return [(index, f"[{index}]", item) for index, item in enumerate(value)]
    tag = value[0] if isinstance(value, tuple) and value else None
    if tag == "mapping":
        return [(key, f"[{key!r}]", item) for key, item in value[2]]
    if tag == "sequence":
        return _inside(value[2])
    if tag == "objects":
        return _inside(value[2])
    if tag == "table":
        return [
            ((name, part), f"[{name!r}].{part}", item)
            for name, data, unit in value[2]
            for part, item in (("data", data), ("unit", unit))
        ]
    if tag == "flag":
        parts = ("name", "label", "known", "active")
        return [
            (index, f".{parts[index]}" if index < len(parts) else f"[{index}]", item)
            for index, item in enumerate(value[2:])
        ]
    return None


def _children(value: Any) -> dict[tuple[str, int], tuple[str, Any]] | None:
    """Return the places inside ``value``, identified by typed key and position.

    Two keys that print alike, or that are repeated, stay two places.
    """
    inside = _inside(value)
    if inside is None:
        return None
    seen: Counter[str] = Counter()
    found = {}
    for key, suffix, item in inside:
        typed = repr(key)  # 1, True and "1" are three different keys
        found[typed, seen[typed]] = (suffix, item)
        seen[typed] += 1
    return found


def _paths(value: Any, path: str = "result") -> Iterator[str]:
    """Return the printed path of every place, with repetitions."""
    yield path
    for suffix, item in (_children(value) or {}).values():
        yield from _paths(item, path + suffix)


def _same(one: Any, two: Any) -> bool:
    """Return whether two plain values are equal, types included."""
    if type(one) is not type(two):
        return False
    if isinstance(one, (tuple, list)):
        return len(one) == len(two) and all(map(_same, one, two))
    return one == two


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
    inside = _children(expected)
    others = _children(actual)
    if inside is None or others is None:
        return [] if _same(expected, actual) else [(path, expected, actual)]
    found = []
    if not _same(_header(expected), _header(actual)):
        found.append((f"{path}<kind, keys or order>", expected, actual))
    for place in {**inside, **others}:
        suffix = (inside.get(place) or others[place])[0]
        found += _differences(
            inside.get(place, ("", ABSENT))[1],
            others.get(place, ("", ABSENT))[1],
            path + suffix,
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
    paths = [path for path, _, _ in found]
    if len(paths) != len(set(paths)) or set(paths) != set(expect.places):
        return False
    # A stated path must name one place only, on both sides.
    for description in (expected[1], actual[1]):
        counted = Counter(_paths(description))
        if any(counted[path] > 1 for path in expect.places):
            return False
    return all(
        not _differences(expect.places[path](gwpy), ours) for path, gwpy, ours in found
    )


def _gwpy_is_as_stated(stated: str | Raises | None, expected: tuple) -> bool:
    """Return whether GWpy succeeded, or raised, as the table states."""
    if expected[0] != "raise":
        return stated is None
    if isinstance(stated, Raises):
        return (expected[1][0], expected[2]) == (stated.name, stated.message)
    return expected[1][0] == stated


def _reader_problem(used: list[str]) -> str | None:
    """Return why the table has no expectations for the plain GWpy run, if so."""
    if len(used) == 1 and used[0] in READERS:
        return None
    return (
        f"plain GWpy read with the GWF reader(s) {used}; this test has expectations "
        f"for exactly one of {list(READERS)}"
    )


def _gwf_reader(
    runs: dict[str, dict[str, Any]], name: str, raised: bool, before_reader: bool
) -> str:
    """Return the reader of the plain GWpy run, after checking GWexpy's calls."""
    plain = runs["gwpy"]["gwf_readers"]
    # What the preparation reads ("<inputs>") only shows that GWF can be used.
    used = sorted(
        {
            reader
            for case_name, calls in plain.items()
            if case_name != "<inputs>"
            for reader in calls["read"]
        }
    )
    problem = _reader_problem(used)
    if problem:
        if os.environ.get(REQUIRE_GWF) == "1":
            pytest.fail(problem)
        pytest.skip(problem)
    ours = runs["gwexpy"]["gwf_readers"][name]
    reached = bool(ours["read"] or ours["write"])
    if before_reader:
        if reached or not raised:
            pytest.fail(
                "marked as raising before the GWF reader, but GWexpy "
                f"{'raised' if raised else 'succeeded'} with calls {ours}"
            )
    elif not reached or ours != plain[name]:
        pytest.fail(f"GWexpy made the GWF calls {ours}, plain GWpy {plain[name]}")
    return used[0]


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

    if not _gwpy_is_as_stated(item.gwpy_raises, expected):
        # Not an AssertionError: a known difference must not hide this.
        pytest.fail(f"GWpy behaved unexpectedly: {expected!r:.600}")

    expect = item.expect
    if item.needs == "gwf":
        reader = _gwf_reader(runs, name, actual[0] == "raise", item.before_reader)
        if isinstance(expect, ByReader):
            expect = expect.readers[reader]

    reference = expected
    if isinstance(item.expect, Returns) and not item.known:
        reference = ("ok", describe(item.expect.build()))
    mismatch = _mismatch(reference, actual)
    if not item.known:
        assert not mismatch, mismatch
    elif mismatch:
        if not _is_known_behavior(expect, expected, actual):
            # Not an AssertionError either: this is not the known difference.
            pytest.fail(f"differs in another way than known:\n{mismatch}")
        raise AssertionError(mismatch)


# -- the comparison itself, on small inputs ------------------------------------


@pytest.mark.parametrize(
    ("expected", "actual"),
    [
        pytest.param(
            {1: "old", "1": "kept"}, {1: "new", "1": "kept"}, id="int-and-str-key"
        ),
        pytest.param(
            {"a.b": 1, "a": {"b": 2}}, {"a.b": 9, "a": {"b": 2}}, id="dotted-key"
        ),
        pytest.param(
            ("table", "Table", [("x", "old", "m"), ("x", "kept", "m")]),
            ("table", "Table", [("x", "new", "m"), ("x", "kept", "m")]),
            id="repeated-column",
        ),
        pytest.param(
            ("flag", "DataQualityFlag", "n", "l", [], []),
            ("flag", "DataQualityFlag", "n", "l", [], [], "extra"),
            id="extra-flag-item",
        ),
        pytest.param(("int", 1), ("int", True), id="int-and-bool"),
    ],
)
def test_comparison_sees_the_difference(expected: Any, actual: Any) -> None:
    assert _differences(expected, actual)


def test_a_mapping_keeps_the_type_of_its_keys() -> None:
    old = describe({1: "old", "1": "kept"})
    new = describe({1: "new", "1": "kept"})
    assert [path for path, _, _ in _differences(old, new)] == ["result[('int', 1)]"]


def test_a_stated_path_that_names_two_places_is_not_accepted() -> None:
    expect = differs({"result.a.b": lambda _: 9})
    expected = ("ok", {"a.b": 1, "a": {"b": 2}})
    actual = ("ok", {"a.b": 9, "a": {"b": 2}})
    assert not _is_known_behavior(expect, expected, actual)


@pytest.mark.parametrize(
    ("stated", "as_stated"),
    [
        pytest.param("TypeError", True, id="class"),
        pytest.param("ValueError", False, id="other-class"),
        pytest.param(Raises("TypeError", "no arrays, please"), True, id="message"),
        pytest.param(Raises("TypeError", "no arrays"), False, id="part-of-message"),
        pytest.param(Raises("TypeError", ""), False, id="empty-message"),
        pytest.param(None, False, id="nothing-stated"),
    ],
)
def test_what_gwpy_raises_is_checked(
    stated: str | Raises | None, as_stated: bool
) -> None:
    raised = ("raise", ["TypeError", "Exception"], "no arrays, please")
    assert _gwpy_is_as_stated(stated, raised) is as_stated


@pytest.mark.parametrize("used", [[], ["otherlib"], ["framel", "lalframe"]])
def test_a_reader_without_expectations_is_reported(used: list[str]) -> None:
    assert "expectations" in str(_reader_problem(used))


_READ = {"read": ["framel"], "write": []}
_WRITE = {"read": [], "write": ["framel"]}
_NO_CALL: dict[str, list[str]] = {"read": [], "write": []}


@pytest.mark.parametrize(
    ("plain", "ours", "raised", "before_reader"),
    [
        pytest.param({"case": _WRITE}, _WRITE, False, False, id="writes-only"),
        pytest.param(
            {"<inputs>": _READ, "case": _NO_CALL},
            _NO_CALL,
            False,
            False,
            id="preparation-only",
        ),
        pytest.param({"case": _READ}, _NO_CALL, True, False, id="raised-without-calls"),
        pytest.param({"case": _READ}, _READ, True, True, id="reached-despite-mark"),
    ],
)
def test_gwf_calls_that_prove_nothing_fail(
    monkeypatch: pytest.MonkeyPatch,
    plain: dict[str, Any],
    ours: dict[str, list[str]],
    raised: bool,
    before_reader: bool,
) -> None:
    monkeypatch.setenv(REQUIRE_GWF, "1")
    runs = {
        "gwpy": {"gwf_readers": plain},
        "gwexpy": {"gwf_readers": {"case": ours}},
    }
    with pytest.raises(pytest.fail.Exception):
        _gwf_reader(runs, "case", raised, before_reader)


def test_a_date_key_is_described() -> None:
    day = datetime.date(2026, 1, 2)
    old, new = describe({day: 1}), describe({day: 2})
    assert [path for path, _, _ in _differences(old, new)] == [
        "result[('date', '2026-01-02')]"
    ]
