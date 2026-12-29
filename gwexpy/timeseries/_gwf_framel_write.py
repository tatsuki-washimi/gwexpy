"""Give the FrameL GWF writer arrays that it stores correctly.

python-framel copies ``array.nbytes`` bytes starting at ``array.ctypes.data``
and picks the frame vector type from ``dtype.name``. It looks at neither the
strides nor the byte order, so an array that is not contiguous and native-endian
is stored with other values. The writers registered here for the GWexpy classes
pass it a plain array. The GWpy classes keep GWpy's writers.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from inspect import Parameter, signature
from typing import Any

from astropy.io.registry import IORegistryError
from gwpy.io.registry import default_registry

_FORMATS = ("gwf", "gwf.framecpp", "gwf.framel", "gwf.lalframe")

#: dtypes for which python-framel has a frame vector type
_FRAMEL_DTYPES = (
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float32",
    "float64",
    "complex64",
    "complex128",
)
#: channel kinds for which FrameL stores a vector
_FRAMEL_KINDS = ("PROC", "ADC", "SIM")
_CAST_HINTS = {
    "bool": "int16",
    "int8": "int16",
    "float16": "float32",
    "float96": "float64",
    "float128": "float64",
    "complex192": "complex128",
    "complex256": "complex128",
}


def _writer_options(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    """Name the positional writer arguments as the installed GWpy does."""
    from gwpy.timeseries.io.gwf import core

    parameters = signature(core.write_timeseriesdict).parameters.values()
    names = [p.name for p in parameters if p.kind is Parameter.POSITIONAL_OR_KEYWORD]
    # The first name is the data itself, which is not part of ``args``.
    return dict(zip(names[1:], args)) | kwargs


def _uses_framel(fmt: str, options: dict[str, Any]) -> bool:
    if "backend" not in options and fmt != "gwf":
        return fmt == "gwf.framel"

    from gwpy.io import gwf as io_gwf
    from gwpy.timeseries.io.gwf import core

    # The same lookup as GWpy's writer makes.
    write = io_gwf.get_backend_function(
        "write",
        backend=options.get("backend"),
        backends=core.BACKENDS,
        package=core.__package__,
    )
    return write.__module__.rsplit(".", 1)[-1] == "framel"


def _is_stored(series: Any, type_: Any) -> bool:
    """Whether GWpy's FrameL writer stores ``series`` as a channel at all."""
    # The same lookup as GWpy's writer makes. python-framel copies the array
    # before it looks at the kind, but attaches it only for these kinds;
    # otherwise nothing is written and no error is raised.
    kind = type_ or getattr(series.channel, "_ctype", "proc") or "proc"
    return isinstance(kind, str) and kind.upper() in _FRAMEL_KINDS


def _plain_series(label: str, series: Any, type_: Any) -> Any:
    """Return ``series`` itself, or a contiguous native-endian copy of it."""
    if not _is_stored(series, type_):
        return series
    dtype = series.dtype
    if dtype.name not in _FRAMEL_DTYPES:
        cast = _CAST_HINTS.get(dtype.name)
        hint = f" Convert it first, for example with .astype('{cast}')." if cast else ""
        raise TypeError(
            f"Cannot write {dtype.name} data ({label}) to GWF with the FrameL "
            f"backend, which stores {', '.join(_FRAMEL_DTYPES)}.{hint}"
        )
    if dtype.isnative and series.value.flags.c_contiguous:
        return series
    return series.astype(dtype.newbyteorder("="), order="C", copy=True)


def _plain_dict(data: Any, type_: Any) -> Any:
    """Return ``data`` itself, or a new dict that replaces the series to copy."""
    from gwpy.timeseries import TimeSeriesDict

    plain = {
        key: _plain_series(repr(key), series, type_) for key, series in data.items()
    }
    if all(plain[key] is data[key] for key in plain):
        return data
    # GWpy's dict class: the writer only reads it, and the caller's stays as is.
    result = TimeSeriesDict()
    result.update(plain)
    return result


def _safe_writer(
    writer: Callable[..., Any], fmt: str, *, is_dict: bool
) -> Callable[..., Any]:
    @wraps(writer)
    def write(data: Any, *args: Any, **kwargs: Any) -> Any:
        options = _writer_options(args, kwargs)
        if _uses_framel(fmt, options):
            type_ = options.get("type")
            if is_dict:
                data = _plain_dict(data, type_)
            else:
                data = _plain_series(repr(data.name or "TimeSeries"), data, type_)
        return writer(data, *args, **kwargs)

    return write


def _register_framel_safe_writers(
    series_class: type[Any], dict_class: type[Any]
) -> None:
    """Wrap the GWF writers that the GWexpy classes inherit from GWpy."""
    for fmt in _FORMATS:
        for cls, is_dict in ((series_class, False), (dict_class, True)):
            try:
                writer = default_registry.get_writer(fmt, cls)
            except IORegistryError:
                continue
            default_registry.register_writer(
                fmt, cls, _safe_writer(writer, fmt, is_dict=is_dict), force=True
            )
