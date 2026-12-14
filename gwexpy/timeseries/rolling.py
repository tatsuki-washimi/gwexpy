from __future__ import annotations

from collections.abc import Callable

import numpy as np
from astropy import units as u

try:
    import bottleneck as bn  # type: ignore

    _BN_AVAILABLE = True
except ImportError:  # pragma: no cover - bottleneck is optional
    _BN_AVAILABLE = False

from gwexpy.time._reference import inherits_time_reference

from .collections import TimeSeriesDict, TimeSeriesList
from .matrix import TimeSeriesMatrix
from .timeseries import TimeSeries


def _resolve_window(window, dt):
    if isinstance(window, u.Quantity):
        if dt is None:
            raise ValueError("Cannot use time-like window without dt information.")
        dt_q = dt if isinstance(dt, u.Quantity) else u.Quantity(dt, "s")
        samples = window.to(dt_q.unit).value / dt_q.value
        win = int(np.round(samples))
    else:
        win = int(window)
    if win <= 0:
        raise ValueError("window must be a positive integer or time-like quantity.")
    return win


def _rolling_1d(
    arr, window: int, op: str, center: bool, min_count: int, nan_policy: str, ddof: int
):
    n = arr.shape[0]
    result = np.full(n, np.nan, dtype=np.result_type(arr, float))
    for i in range(n):
        if center:
            left = (window - 1) // 2
            right = window - left
            start = i - left
            end = i + right
        else:
            start = i - window + 1
            end = i + 1
        start = max(start, 0)
        end = min(end, n)
        window_vals = arr[start:end]
        if nan_policy == "propagate" and np.isnan(window_vals).any():
            continue
        valid = (
            window_vals
            if nan_policy == "propagate"
            else window_vals[~np.isnan(window_vals)]
        )
        if valid.size < min_count:
            continue
        if op == "mean":
            result[i] = np.mean(valid)
        elif op == "std":
            result[i] = np.std(valid, ddof=ddof)
        elif op == "median":
            result[i] = np.median(valid)
        elif op == "min":
            result[i] = np.min(valid)
        elif op == "max":
            result[i] = np.max(valid)
        else:  # pragma: no cover - guarded by caller
            raise ValueError(f"Unsupported op '{op}'")
    return result


def _rolling_numpy(
    data, window: int, op: str, center: bool, min_count: int, nan_policy: str, ddof: int
):
    flat = np.asarray(data)
    reshaped = flat.reshape(-1, flat.shape[-1])
    out = np.empty_like(reshaped, dtype=np.result_type(flat, float))
    for idx in range(reshaped.shape[0]):
        out[idx] = _rolling_1d(
            reshaped[idx], window, op, center, min_count, nan_policy, ddof
        )
    return out.reshape(flat.shape)


_EXACT_INT_TYPES = (
    int,
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
)


def _exact_int(value):
    """Return ``int(value)`` only for exact builtin/NumPy integer types.

    Subclasses are rejected *before* any ``int()`` conversion or
    truthiness test: an ``int`` subclass whose ``__int__`` disagrees
    with its stored value must keep the reference (NumPy) semantics,
    which compare the stored value, not ``int(value)``.
    """
    if type(value) in _EXACT_INT_TYPES:
        return int(value)
    return None


def _bottleneck_extrema_eligible(
    data, window: int, op: str, center: bool, min_count: int, nan_policy: str
):
    """Return the array to feed Bottleneck, or ``None`` to use the NumPy path.

    Only right-aligned ``min``/``max`` with ``nan_policy="omit"`` are
    dispatched.  For those operations Bottleneck selects an existing
    element (no arithmetic is performed), so finite values and NaNs
    keep their exact bits, and positive zeros are preserved; this was
    verified exhaustively against the NumPy reference for float64
    (see the regression tests).  Signed-zero *ties* are the exception:
    with a long window (e.g. 16 positive zeros followed by a negative
    zero, window 17) Bottleneck returns the negative zero where
    NumPy returns positive zero.  Any negative zero in the input
    therefore falls back to NumPy conservatively.
    ``mean``/``median``/``std`` are *not* dispatched: Bottleneck's
    running sums lose history-dependent rounding (and overflow state)
    and its ``std``/``median`` do not reproduce the NumPy warnings, so
    they stay on the reference implementation.

    Option types are validated exactly, before any truthiness test or
    ``int()`` conversion *inside the fast-path guard*, so nonstandard
    values (int subclasses, array-valued ``center``, ...) keep the
    reference behaviour -- including its warnings and exceptions --
    via the NumPy path.  The one exception is ``nan_policy`` equality,
    which ``_rolling_backend`` evaluates first, exactly as the
    reference dispatch did, to preserve its short-circuit truthiness
    side effects; the strict guard then still prevents acceleration
    for unusual values that survive that evaluation.

    Everything outside the proven envelope falls back to NumPy, which
    preserves the existing values, NaN masks, warnings and exceptions:
    centered windows, ``propagate``, +/-Inf, negative zeros, a window
    longer than the series (Bottleneck raises where NumPy truncates),
    ``min_count`` outside ``1..window`` (Bottleneck requires
    ``min_count >= 1`` and ``min_count <= window``), non-native or
    long-double dtypes, and non-floating dtypes.
    """
    if type(op) is not str or type(nan_policy) is not str:
        return None
    if type(center) not in (bool, np.bool_):
        return None
    win = _exact_int(window)
    count = _exact_int(min_count)
    if win is None or count is None:
        return None
    if op not in ("min", "max") or center or nan_policy != "omit":
        return None
    arr = np.asarray(data)
    if arr.ndim == 0 or arr.shape[-1] == 0:
        return None
    if not 1 <= win <= arr.shape[-1]:
        return None
    if not 1 <= count <= win:
        return None
    # Native float16/32/64 only: Bottleneck extrema are exact selections
    # there, and casting the result to the NumPy path's
    # ``result_type(arr, float)`` dtype is exact.  Long double and
    # non-native byte order are left to NumPy.
    if arr.dtype.kind != "f" or not arr.dtype.isnative:
        return None
    if arr.dtype.itemsize not in (2, 4, 8):
        return None
    if np.isinf(arr).any():
        return None
    if np.any((arr == 0) & np.signbit(arr)):
        return None
    return arr


def _rolling_backend(
    data,
    window: int,
    op: str,
    center: bool,
    min_count: int,
    nan_policy: str,
    ddof: int,
    backend: str,
):
    if backend not in ("auto", "bottleneck", "numpy"):
        raise ValueError("backend must be 'auto', 'bottleneck', or 'numpy'")

    # Preserve the reference dispatch evaluation exactly, including its
    # short-circuit and truthiness side effects (warnings/exceptions for
    # nonstandard ``nan_policy`` values, even on empty inputs), before
    # applying the strict fast-path eligibility guard.
    use_bn = (
        backend in ("auto", "bottleneck") and _BN_AVAILABLE and nan_policy == "omit"
    )
    if use_bn:
        arr = _bottleneck_extrema_eligible(
            data, window, op, center, min_count, nan_policy
        )
        if arr is not None:
            func = getattr(bn, f"move_{op}", None)
            if func is not None:
                try:
                    # Bottleneck 1.6.0 move_* has no ``center`` kwarg (it
                    # is always right-aligned); passing one raises TypeError.
                    result = func(
                        arr,
                        window=int(window),
                        min_count=int(min_count),
                    )
                except (TypeError, ValueError):
                    pass
                else:
                    # Match the NumPy path's dtype exactly: both use
                    # ``result_type(arr, float)`` (measured float64 for
                    # float32 input on both NumPy 1.26.4 and 2.4.6).
                    # The cast of an exact extremum is exact.
                    return result.astype(np.result_type(arr, float), copy=False)

    return _rolling_numpy(data, window, op, center, min_count, nan_policy, ddof)


def _apply_matrix_op(
    matrix: TimeSeriesMatrix,
    window,
    op: str,
    center: bool,
    min_count: int,
    nan_policy: str,
    ddof: int,
    backend: str,
):
    win = _resolve_window(window, matrix.dt)
    vals = _rolling_backend(
        matrix.value, win, op, center, min_count, nan_policy, ddof, backend
    )
    new_mat = matrix.copy()
    new_mat.value[:] = vals
    return new_mat


@inherits_time_reference
def _apply_timeseries_op(
    ts: TimeSeries,
    window,
    op: str,
    center: bool,
    min_count: int,
    nan_policy: str,
    ddof: int,
    backend: str,
):
    win = _resolve_window(window, ts.dt)
    vals = _rolling_backend(
        ts.value, win, op, center, min_count, nan_policy, ddof, backend
    )
    return ts.__class__(
        vals,
        x0=ts.x0,
        dt=ts.dt,
        unit=ts.unit,
        name=ts.name,
        channel=getattr(ts, "channel", None),
    )


def _map_collection(obj, func: Callable[[TimeSeries], TimeSeries]):
    if isinstance(obj, TimeSeriesDict):
        return obj.__class__({k: func(v) for k, v in obj.items()})
    if isinstance(obj, TimeSeriesList):
        return obj.__class__([func(v) for v in obj])
    raise TypeError(f"Unsupported collection type: {type(obj)}")


def rolling_mean(
    x,
    window,
    *,
    center: bool = False,
    min_count: int = 1,
    nan_policy: str = "omit",
    backend: str = "auto",
    ignore_nan: bool | None = None,
):
    """Compute a rolling mean over the time axis."""
    if ignore_nan is not None:
        nan_policy = "omit" if ignore_nan else "propagate"

    if isinstance(x, TimeSeries):
        return _apply_timeseries_op(
            x, window, "mean", center, min_count, nan_policy, 0, backend
        )
    if isinstance(x, TimeSeriesMatrix):
        return _apply_matrix_op(
            x, window, "mean", center, min_count, nan_policy, 0, backend
        )
    if isinstance(x, (TimeSeriesDict, TimeSeriesList)):
        return _map_collection(
            x,
            lambda ts: rolling_mean(
                ts,
                window,
                center=center,
                min_count=min_count,
                nan_policy=nan_policy,
                backend=backend,
                ignore_nan=ignore_nan,
            ),
        )
    raise TypeError(f"Unsupported type for rolling_mean: {type(x)}")


def rolling_std(
    x,
    window,
    *,
    center: bool = False,
    min_count: int = 1,
    nan_policy: str = "omit",
    backend: str = "auto",
    ddof: int = 0,
    ignore_nan: bool | None = None,
):
    """Compute a rolling standard deviation over the time axis."""
    if ignore_nan is not None:
        nan_policy = "omit" if ignore_nan else "propagate"

    if isinstance(x, TimeSeries):
        return _apply_timeseries_op(
            x, window, "std", center, min_count, nan_policy, ddof, backend
        )
    if isinstance(x, TimeSeriesMatrix):
        return _apply_matrix_op(
            x, window, "std", center, min_count, nan_policy, ddof, backend
        )
    if isinstance(x, (TimeSeriesDict, TimeSeriesList)):
        return _map_collection(
            x,
            lambda ts: rolling_std(
                ts,
                window,
                center=center,
                min_count=min_count,
                nan_policy=nan_policy,
                backend=backend,
                ddof=ddof,
                ignore_nan=ignore_nan,
            ),
        )
    raise TypeError(f"Unsupported type for rolling_std: {type(x)}")


def rolling_median(
    x,
    window,
    *,
    center: bool = False,
    min_count: int = 1,
    nan_policy: str = "omit",
    backend: str = "auto",
    ignore_nan: bool | None = None,
):
    """Compute a rolling median over the time axis."""
    if ignore_nan is not None:
        nan_policy = "omit" if ignore_nan else "propagate"

    if isinstance(x, TimeSeries):
        return _apply_timeseries_op(
            x, window, "median", center, min_count, nan_policy, 0, backend
        )
    if isinstance(x, TimeSeriesMatrix):
        return _apply_matrix_op(
            x, window, "median", center, min_count, nan_policy, 0, backend
        )
    if isinstance(x, (TimeSeriesDict, TimeSeriesList)):
        return _map_collection(
            x,
            lambda ts: rolling_median(
                ts,
                window,
                center=center,
                min_count=min_count,
                nan_policy=nan_policy,
                backend=backend,
                ignore_nan=ignore_nan,
            ),
        )
    raise TypeError(f"Unsupported type for rolling_median: {type(x)}")


def rolling_min(
    x,
    window,
    *,
    center: bool = False,
    min_count: int = 1,
    nan_policy: str = "omit",
    backend: str = "auto",
    ignore_nan: bool | None = None,
):
    """Compute a rolling minimum over the time axis."""
    if ignore_nan is not None:
        nan_policy = "omit" if ignore_nan else "propagate"

    if isinstance(x, TimeSeries):
        return _apply_timeseries_op(
            x, window, "min", center, min_count, nan_policy, 0, backend
        )
    if isinstance(x, TimeSeriesMatrix):
        return _apply_matrix_op(
            x, window, "min", center, min_count, nan_policy, 0, backend
        )
    if isinstance(x, (TimeSeriesDict, TimeSeriesList)):
        return _map_collection(
            x,
            lambda ts: rolling_min(
                ts,
                window,
                center=center,
                min_count=min_count,
                nan_policy=nan_policy,
                backend=backend,
                ignore_nan=ignore_nan,
            ),
        )
    raise TypeError(f"Unsupported type for rolling_min: {type(x)}")


def rolling_max(
    x,
    window,
    *,
    center: bool = False,
    min_count: int = 1,
    nan_policy: str = "omit",
    backend: str = "auto",
    ignore_nan: bool | None = None,
):
    """Compute a rolling maximum over the time axis."""
    if ignore_nan is not None:
        nan_policy = "omit" if ignore_nan else "propagate"

    if isinstance(x, TimeSeries):
        return _apply_timeseries_op(
            x, window, "max", center, min_count, nan_policy, 0, backend
        )
    if isinstance(x, TimeSeriesMatrix):
        return _apply_matrix_op(
            x, window, "max", center, min_count, nan_policy, 0, backend
        )
    if isinstance(x, (TimeSeriesDict, TimeSeriesList)):
        return _map_collection(
            x,
            lambda ts: rolling_max(
                ts,
                window,
                center=center,
                min_count=min_count,
                nan_policy=nan_policy,
                backend=backend,
                ignore_nan=ignore_nan,
            ),
        )
    raise TypeError(f"Unsupported type for rolling_max: {type(x)}")
