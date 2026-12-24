"""gwexpy.timeseries - Time series data containers and operations."""

from __future__ import annotations

from importlib import import_module as _import_module

from ._gwf_framel_write import _register_framel_safe_writers
from .collections import TimeSeriesDict, TimeSeriesList
from .matrix import TimeSeriesMatrix
from .pipeline import (
    ICATransform,
    ImputeTransform,
    PCATransform,
    Pipeline,
    StandardizeTransform,
    Transform,
    WhitenTransform,
)
from .timeseries import TimeSeries

# On import, so that ``default_registry.write`` is covered before any other I/O.
_register_framel_safe_writers(TimeSeries, TimeSeriesDict)

__all__ = [
    "TimeSeries",
    "TimeSeriesDict",
    "TimeSeriesList",
    "TimeSeriesMatrix",
    "Transform",
    "Pipeline",
    "ImputeTransform",
    "StandardizeTransform",
    "WhitenTransform",
    "PCATransform",
    "ICATransform",
]

# Register constructors for cross-module lookup (avoids circular imports)
from gwexpy.interop._registry import ConverterRegistry as _CR

_CR.register_constructor("TimeSeries", TimeSeries)
_CR.register_constructor("TimeSeriesDict", TimeSeriesDict)
_CR.register_constructor("TimeSeriesList", TimeSeriesList)
_CR.register_constructor("TimeSeriesMatrix", TimeSeriesMatrix)
del _CR

# Dynamic import from gwpy (PEP 562)
import gwpy.timeseries as _gwpy_timeseries


def __getattr__(name):
    if name == "core":
        return _import_module(f"{__name__}.core")
    try:
        return getattr(_gwpy_timeseries, name)
    except AttributeError:
        raise AttributeError(
            f"module 'gwexpy.timeseries' has no attribute {name!r}"
        ) from None


def __dir__():
    return sorted(set(__all__) | set(dir(_gwpy_timeseries)))
