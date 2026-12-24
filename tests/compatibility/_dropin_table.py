"""Operation table shared by the GWpy drop-in replacement tests.

Every operation receives ``ns`` (the public names of either ``gwpy`` or
``gwexpy``) and ``ctx`` (input and output folders), so the same code drives
both libraries.  This module must not import either of them.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Case:
    """One operation of the table.

    Parameters
    ----------
    func
        ``func(ns, ctx)`` returning the value to compare.
    known
        Ticket number and short note for a difference that exists today.  The
        test is then a strict xfail.
    gwpy_raises
        Exception class name that plain GWpy is expected to raise.  Guards
        against an operation that compares nothing because it is broken.
    needs
        Optional backend; the operation is skipped when it is missing.
    """

    func: Callable[[Any, Context], Any]
    known: str | None = None
    gwpy_raises: str | None = None
    needs: str | None = None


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
    gwpy_raises: str | None = None,
    needs: str | None = None,
) -> Callable[[Callable[[Any, Context], Any]], Callable[[Any, Context], Any]]:
    """Register an operation under ``name``."""

    def register(
        func: Callable[[Any, Context], Any],
    ) -> Callable[[Any, Context], Any]:
        if name in CASES:
            raise ValueError(f"duplicate case name: {name}")
        CASES[name] = Case(func, known, gwpy_raises, needs)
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
