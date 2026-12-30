"""Operation table shared by the GWpy drop-in replacement tests.

Every operation receives ``ns`` (the public names of either ``gwpy`` or
``gwexpy``) and ``ctx`` (input and output folders), so the same code drives
both libraries.  This module must not import either of them.
"""

from __future__ import annotations

import importlib
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Raises:
    """An exception of this class, with ``message`` in its text.

    As ``gwpy_raises``, ``message`` is the whole text.
    """

    name: str
    message: str


@dataclass(frozen=True)
class Differs:
    """Both succeed and differ at exactly these places, with these values.

    A key is the path of a place in the description, such as ``result.name`` or
    ``result['X1:A'].value``.  Its function receives what GWpy has there and
    returns what GWexpy has there today.
    """

    places: Mapping[str, Callable[[Any], Any]]


@dataclass(frozen=True)
class Returns:
    """GWexpy succeeds and returns exactly what ``build()`` returns."""

    build: Callable[[], Any]


#: GWF readers that the table has expectations for, as GWpy's module names.
READERS = ("framecpp", "framel", "lalframe")


@dataclass(frozen=True)
class ByReader:
    """The expectation depends on the GWF reader that the libraries used."""

    readers: Mapping[str, Raises | Differs | Returns]


def differs(places: Mapping[str, Callable[[Any], Any]]) -> Differs:
    """Return the expectation that exactly ``places`` differ, with their values."""
    return Differs(places)


def always(value: Any) -> Callable[[Any], Any]:
    """Return a place function for a value that does not depend on GWpy's."""
    return lambda _: value


def numpy_rejects(call: Callable[[], Any]) -> Raises | None:
    """Return the ``TypeError`` that ``call`` gives with this NumPy, if any.

    For ``gwpy_raises`` of an operation that GWpy passes on to NumPy and that
    only some NumPy versions accept.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            call()
        except TypeError as error:
            return Raises("TypeError", str(error))
    return None


#: Description of a field that one of the two results does not have.
ABSENT = ("<absent from the description>",)


@dataclass(frozen=True)
class Case:
    """One operation of the table.

    Parameters
    ----------
    func
        ``func(ns, ctx)`` returning the value to compare.
    known
        Short description of a difference that exists today.  The test is then
        a strict xfail.
    expect
        How GWexpy behaves today, for a ``known`` difference.  Any other
        difference is an ordinary failure.  With ``Raises``, only GWexpy
        raises.  Without ``known``, a ``Returns`` is the accepted GWexpy result
        of an operation on which GWpy raises.  A ``ByReader`` states one
        expectation for each of ``READERS``.
    gwpy_raises
        Exception that plain GWpy is expected to raise: its class name, or a
        ``Raises`` with its whole message.  Guards against an operation that
        compares nothing because it is broken.
    needs
        Optional backend; the operation is skipped when it is missing.
    before_reader
        GWexpy raises before it reads or writes through a GWF reader.  Every
        other GWF operation must reach the reader as plain GWpy does.
    """

    func: Callable[[Any, Context], Any]
    known: str | None = None
    expect: Raises | Differs | Returns | ByReader | None = None
    gwpy_raises: str | Raises | None = None
    needs: str | None = None
    before_reader: bool = False


@dataclass(frozen=True)
class Context:
    """Folders of one operation: shared inputs and a private output folder."""

    inputs: Path
    out: Path


CASES: dict[str, Case] = {}


def case(
    name: str,
    *,
    known: str | None = None,
    expect: Raises | Differs | Returns | ByReader | None = None,
    gwpy_raises: str | Raises | None = None,
    needs: str | None = None,
    before_reader: bool = False,
) -> Callable[[Callable[[Any, Context], Any]], Callable[[Any, Context], Any]]:
    """Register an operation under ``name``."""
    if known and expect is None:
        raise ValueError(f"{name}: a known difference needs an expectation")
    if isinstance(expect, ByReader):
        if not known or needs != "gwf" or set(expect.readers) != set(READERS):
            raise ValueError(
                f"{name}: ByReader needs a known GWF difference and all of {READERS}"
            )

    def register(
        func: Callable[[Any, Context], Any],
    ) -> Callable[[Any, Context], Any]:
        if name in CASES:
            raise ValueError(f"duplicate case name: {name}")
        CASES[name] = Case(func, known, expect, gwpy_raises, needs, before_reader)
        return func

    return register


_NAMES = {
    "timeseries": (
        "TimeSeries",
        "TimeSeriesDict",
        "TimeSeriesList",
        "StateVector",
    ),
    "frequencyseries": ("FrequencySeries",),
    "spectrogram": ("Spectrogram",),
    "time": ("to_gps", "from_gps", "tconvert"),
    "segments": ("Segment", "SegmentList", "DataQualityFlag", "DataQualityDict"),
    "table": ("EventTable",),
}


class Namespace:
    """Public names of one library, imported on first use."""

    def __init__(self, library: str) -> None:
        self.library = library

    def __getattr__(self, name: str) -> Any:
        for module, names in _NAMES.items():
            if name in names:
                imported = importlib.import_module(f"{self.library}.{module}")
                return getattr(imported, name)
        raise AttributeError(name)


def load_cases() -> dict[str, Case]:
    """Import every operation module and return the filled table."""
    for module in ("io", "calc", "data"):
        importlib.import_module(f"tests.compatibility._dropin_ops_{module}")
    return CASES
