"""Turn a result into plain data that can be compared bit for bit.

The description holds only builtins, so that the parent process can load it
without either library.  Subclasses defined by GWexpy are reported under the
name of their first non-GWexpy base class.
"""

from __future__ import annotations

import datetime
from collections.abc import Mapping
from typing import Any

import numpy as np
from astropy.table import Table
from astropy.units import Quantity, UnitBase


def public_kind(obj: Any) -> str:
    """Return the class name, ignoring subclasses added by GWexpy."""
    for base in type(obj).__mro__:
        if base.__module__.split(".")[0] not in ("gwexpy", "abc", "typing"):
            return base.__name__
    return type(obj).__name__


def _array(value: Any) -> tuple[Any, ...]:
    array = np.asarray(value)
    if array.dtype == object:
        return ("objects", array.shape, [describe(item) for item in array.flat])
    if array.dtype.kind in "fc":
        # One NaN bit pattern: only the positions of NaN are compared.
        array = array.copy()
        parts = [array.real, array.imag] if array.dtype.kind == "c" else [array]
        for part in parts:
            part[np.isnan(part)] = np.nan
    return ("array", array.dtype.str, array.shape, array.tobytes())


#: Description of the numbers of an array, as in the value field of a series.
describe_array = _array


def decode(described: tuple[Any, ...]) -> np.ndarray:
    """Return the array of an ``("array", dtype, shape, bytes)`` description."""
    _, dtype, shape, data = described
    return np.frombuffer(data, dtype=dtype).reshape(shape)


def _attribute(obj: Any, name: str) -> Any:
    try:
        value = getattr(obj, name)
    except AttributeError:
        return ("absent",)
    if value is None:
        return None
    if isinstance(value, (str, UnitBase)):
        return str(value)
    if name == "channel":
        return str(value)
    if name == "epoch":
        return ("epoch", _array(value.gps))
    return describe(value)


def _series(obj: Any) -> dict[str, Any]:
    found: dict[str, Any] = {
        "kind": public_kind(obj),
        "value": _array(obj.value),
        "unit": _attribute(obj, "unit"),
        "name": _attribute(obj, "name"),
        "channel": _attribute(obj, "channel"),
        "epoch": _attribute(obj, "epoch"),
    }
    # The spacing is read before the coordinates, which fill the index cache.
    axes = [axis for axis in ("x", "y") if hasattr(type(obj), f"{axis}index")]
    for axis in axes:
        for name in (f"{axis}0", f"d{axis}", f"{axis}unit", f"{axis}index"):
            found[name] = _attribute(obj, name)
    return found


def describe(obj: Any) -> Any:
    """Describe ``obj`` with builtins only."""
    if obj is None or isinstance(obj, (bool, str, bytes)):
        return obj
    if type(obj) is int:
        return ("int", obj)
    if type(obj) in (float, complex):
        return ("number", type(obj).__name__, _array(obj))
    if isinstance(obj, np.generic):
        return ("numpy", _array(obj))
    if isinstance(obj, UnitBase):
        return ("unit", str(obj))
    if isinstance(obj, datetime.datetime):
        return ("datetime", obj.isoformat())
    if isinstance(obj, datetime.date):
        return ("date", obj.isoformat())
    if type(obj).__name__ == "LIGOTimeGPS":
        return ("gps", int(obj.gpsSeconds), int(obj.gpsNanoSeconds))
    if type(obj).__name__ == "Time" and hasattr(obj, "jd1"):
        return ("time", obj.format, obj.scale, _array(obj.jd1), _array(obj.jd2))
    if isinstance(obj, Table):
        return (
            "table",
            public_kind(obj),
            [
                (name, describe(obj[name].data), str(obj[name].unit))
                for name in obj.colnames
            ],
        )
    if isinstance(obj, Quantity):
        if hasattr(obj, "epoch") or hasattr(type(obj), "xindex"):
            return _series(obj)
        return ("quantity", public_kind(obj), _array(obj.value), str(obj.unit))
    if isinstance(obj, np.ndarray):
        return ("ndarray", _array(obj))
    if hasattr(obj, "active") and hasattr(obj, "known"):
        return (
            "flag",
            public_kind(obj),
            obj.name,
            obj.label,
            describe(obj.known),
            describe(obj.active),
        )
    if isinstance(obj, Mapping):
        return (
            "mapping",
            public_kind(obj),
            # The key is described too, so that 1 and "1" stay different keys.
            [(describe(key), describe(value)) for key, value in obj.items()],
        )
    if isinstance(obj, (list, tuple)) or hasattr(obj, "__iter__"):
        return ("sequence", public_kind(obj), [describe(item) for item in obj])
    raise TypeError(f"no description for {type(obj)!r}")
