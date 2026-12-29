"""Place regularly sampled series on an alignment grid by sample number (private).

``TimeSeries.times`` is ``numpy.arange`` from the absolute start time, so its
step is ``dt`` rounded to the float resolution of the epoch and the stamps drift
away from ``t0 + k * dt``. Matching those stamps misses samples or takes another
one.

The rule: if ``t0`` and ``dt`` put every sample of every series on one grid, and
float rounding decides no row, each series is placed by sample number, in integer
arithmetic. Otherwise nothing changes and every series is matched by time stamp
with ``asfreq``. :func:`count_doubtful` then counts the rows to warn about.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt
from astropy import units as u

from ._resampling import _determine_output_dtype

if TYPE_CHECKING:
    from .timeseries import TimeSeries

_METHODS = (None, "pad", "ffill", "bfill", "backfill", "nearest")
# Rounding noise a part inherits from a longer series can exceed the float
# resolution of its own times. Used to count doubtful rows only, never to place.
_WARNING_RESOLUTION = 1e-10  # [s]


class Axis(NamedTuple):
    """``t0``, ``dt`` [s] and length of a regular series."""

    start: float
    dt: float
    size: int


class Placement(NamedTuple):
    """A series on the common grid, counted in ticks of the finest ``dt``."""

    start: int  # first sample, from the first output row
    step: int  # between samples
    row: int  # between output rows
    size: int  # number of samples
    limit: float | None  # ``tolerance``


def time_resolution(*times: float) -> float:
    """Separation [s] below which instants near ``times`` are one instant."""
    return 2 * float(np.spacing(max(abs(t) for t in times)))


def regular_axis(ts: Any, start: float) -> Axis | None:
    """Axis of ``ts`` starting at ``start`` [s], or None if it is not regular."""
    from .timeseries import TimeSeries

    if not isinstance(ts, TimeSeries) or len(ts) == 0 or not ts.is_regular:
        return None
    dt = ts.dt
    if dt.unit.physical_type != "dimensionless":
        dt = dt.to(u.s)
    return Axis(float(start), float(dt.value), len(ts))


def _seconds_per_axis_unit(ts: TimeSeries) -> float:
    unit = ts.times.unit
    if unit is None or unit.physical_type == "dimensionless":
        return 1.0
    return float(unit.to(u.s))


def _follows_axis(ts: TimeSeries, axis: Axis, resolution: float) -> bool:
    """Whether ``.times`` are ``t0 + k * dt``, exactly or as ``arange`` rounds it.

    This rejects a ``times=`` array with jitter too small for ``is_regular``.
    """
    offsets = np.asarray(ts.times.value, dtype=float) * _seconds_per_axis_unit(ts)
    offsets -= axis.start
    number = np.arange(axis.size)
    return any(
        bool(np.all(np.abs(offsets - number * step) <= resolution))
        for step in (axis.dt, (axis.start + axis.dt) - axis.start)
    )


def _a_start_is_a_drifted_stamp(
    series_list: Sequence[TimeSeries], axes: Sequence[Axis], resolution: float
) -> bool:
    """Whether the start of some series can be read as two different samples.

    True if it equals a ``.times`` value of a series whose time by ``t0`` and
    ``dt`` is something else, as for a slice of that series taken after
    ``.times`` was read.
    """
    starts: dict[Any, list[tuple[float, float]]] = {}
    for ts, axis in zip(series_list, axes):
        starts.setdefault(ts.times.unit, []).append((ts.times.value[0], axis.start))
    firsts = {unit: np.array(pairs).T for unit, pairs in starts.items()}

    seen = set()
    for ts, axis in zip(series_list, axes):
        stamps = ts.times.value
        key = (ts.times.unit, axis, stamps.tobytes())
        if key in seen:  # equal axes and stamps give the same answer
            continue
        seen.add(key)
        first, start = firsts[ts.times.unit]
        number = np.asarray(np.searchsorted(stamps, first))
        hit = number < len(stamps)
        hit[hit] = stamps[number[hit]] == first[hit]
        if np.any(
            np.abs(start[hit] - (axis.start + number[hit] * axis.dt)) > resolution
        ):
            return True
    return False


def _rows(
    place: Placement, n_rows: int, method: str | None
) -> tuple[slice, npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any]]:
    """Rows of one series as ``asfreq(align="floor")`` covers them.

    Returns their slice, whether ``method`` finds a sample for each, the number
    of that sample and its distance from the row in ticks.
    """
    start, step, row, size, _ = place
    lo = max(0, start // row)
    hi = max(lo, min(n_rows, -(-(start + step * size) // row)))
    since_start = np.arange(lo, hi) * row - start
    if method in ("pad", "ffill"):
        index = since_start // step
        found = index >= 0
    elif method in ("bfill", "backfill"):
        index = -(-since_start // step)
        found = index < size
    else:  # None and "nearest": a tie goes to the later sample
        index = (2 * since_start + step) // (2 * step)
        found = np.ones(since_start.size, dtype=bool)
    index = np.clip(index, 0, size - 1)
    return slice(lo, hi), found, index, np.abs(since_start - index * step)


def plan_placements(
    series_list: Sequence[TimeSeries],
    axes: Sequence[Axis | None],
    grid_t0: float,
    grid_dt: float,
    n_rows: int,
    method: str | None,
    tolerance: Any,
) -> list[Placement] | None:
    """Return the sample numbering of every series, or None to match time stamps.

    All of these must hold:

    1. every series is regular, its ``.times`` follow ``t0`` and ``dt``, and
       no ``dt`` was read from time stamps;
    2. each ``dt`` is a multiple of the finest and divides the output ``dt``;
    3. each ``t0`` is a whole number of finest ``dt`` from the first output row;
    4. no ``t0`` can also be read as another sample (drifted ``.times``);
    5. no row is left to float rounding in ``asfreq``: half way between two
       samples where it would choose one, or exactly ``tolerance`` from one.
    """
    regular = [axis for axis in axes if axis is not None]
    if method not in _METHODS or len(regular) != len(series_list):
        return None
    if tolerance is not None and not u.Quantity(tolerance).isscalar:
        return None
    if any_dt_read_from_stamps(regular):
        return None

    tick = min(axis.dt for axis in regular)
    row = round(grid_dt / tick)
    ends = [axis.start + axis.size * axis.dt for axis in regular]
    resolution = time_resolution(grid_t0, *ends, *(a.start for a in regular))
    rounding = 4 * np.spacing(grid_dt)
    if not resolution <= tick / 8 or abs(grid_dt - row * tick) > rounding:
        return None

    placements = []
    for ts, axis in zip(series_list, regular):
        step = round(axis.dt / tick)
        start = round((axis.start - grid_t0) / tick)
        if (
            abs(axis.dt - step * tick) > rounding
            or row % step
            or abs(axis.start - grid_t0 - start * tick) > resolution
            or not _follows_axis(ts, axis, resolution)
        ):
            return None
        chooses = method == "nearest" or (method is None and tolerance is not None)
        if chooses and 2 * (-start % step) == step:
            return None

        place = Placement(start, step, row, axis.size, None)
        if tolerance is not None:
            # As ``asfreq`` reads it: a plain number is in the axis unit.
            limit = u.Quantity(tolerance)
            seconds = (
                float(limit.value) * _seconds_per_axis_unit(ts)
                if limit.unit.physical_type == "dimensionless"
                else float(limit.to(u.s).value)
            )
            distance = _rows(place, n_rows, method)[3] * tick
            if not seconds >= resolution or np.any(
                np.abs(distance - seconds) <= 2 * resolution
            ):
                return None
            place = place._replace(limit=seconds / tick)
        placements.append(place)
    if _a_start_is_a_drifted_stamp(series_list, regular, resolution):
        return None
    return placements


def place_column(
    column: npt.NDArray[Any],
    ts: TimeSeries,
    place: Placement,
    method: str | None,
    fill_value: Any,
) -> None:
    """Write ``ts`` into ``column`` with the rules of ``asfreq``, on exact times."""
    out_dtype, fill_value = _determine_output_dtype(method, fill_value, ts.dtype)
    rows, found, index, distance = _rows(place, len(column), method)
    if place.limit is not None:
        found &= distance <= place.limit
    elif method is None:
        found &= distance == 0
    chunk = np.full(index.size, fill_value, dtype=out_dtype)
    chunk[found] = ts.value[index[found]]
    column[rows] = chunk


def _same(a: npt.NDArray[Any], b: Any) -> npt.NDArray[np.bool_]:
    return (a == b) | (np.isnan(a) & np.isnan(b))


def _dt_read_from_stamps(axis: Axis) -> bool:
    """Whether ``dt`` looks like a difference of two rounded ``.times`` values.

    Such a ``dt`` is a whole number of float steps at the start of the series,
    and no longer one sample of a whole number of Hz. It is what a part taken
    after ``.times`` was read, or a series made from ``times=``, carries.

    A multiple of 1/1024 s (2 s, 60 s, 1.5 s, ...) is not taken as one: such
    a ``dt`` is stored exactly, and ``.times`` does not round it.
    """
    step = np.spacing(abs(axis.start) or abs(axis.size * axis.dt))
    rate = 1 / axis.dt
    return bool(
        step > np.spacing(axis.dt)
        and not float(axis.dt * 1024).is_integer()
        and float(axis.dt / step).is_integer()
        and abs(rate - round(rate)) > 1e-9 * rate
    )


def any_dt_read_from_stamps(axes: Sequence[Axis | None]) -> bool:
    """Whether the ``dt`` of some series was read from ``.times``.

    Its ``t0`` is then rounded too, so neither a sample number nor the number of
    grid rows can be taken from it: the call is left to time-stamp matching.
    """
    return any(axis is not None and _dt_read_from_stamps(axis) for axis in axes)


def count_doubtful(
    values: npt.NDArray[Any],
    series_list: Sequence[TimeSeries],
    axes: Sequence[Axis | None],
    grid_t0: float,
    grid_dt: float,
    fill_value: Any,
) -> dict[str, int]:
    """Estimate, for each regular series, the values it is missing.

    Judged by the ``t0`` and ``dt`` each series stores. Returns ``{name: count}``
    for the series with a count above zero.
    """
    stamped = any_dt_read_from_stamps(axes)
    counts = {}
    for i, (ts, axis) in enumerate(zip(series_list, axes)):
        if axis is None:
            continue
        count = _count_column(
            values[:, i], ts, axis, grid_t0, grid_dt, fill_value, stamped
        )
        if count:
            counts[str(ts.name) if ts.name is not None else f"#{i}"] = count
    return counts


def _count_column(
    column: npt.NDArray[Any],
    ts: TimeSeries,
    axis: Axis,
    grid_t0: float,
    grid_dt: float,
    fill_value: Any,
    stamped: bool,
) -> int:
    """Count the rows of ``column`` that miss a sample or hold another one.

    A row at the time of a sample must hold that sample. If the output ``dt`` is
    a multiple of ``dt``, no row between the first and last sample may be empty
    either (the series is offset from the rows). Otherwise rows between samples
    are empty anyway; only if some series has a ``dt`` read from time stamps,
    so that rows can pass just beside the samples, a series filling less than
    half the rows its rate ratio gives is counted. A row is not counted as
    empty if a neighbouring sample is empty itself.
    """
    since_start = grid_t0 - axis.start + np.arange(len(column)) * grid_dt
    end = axis.start + axis.size * axis.dt
    resolution = max(_WARNING_RESOLUTION, time_resolution(grid_t0, axis.start, end))
    nearest = np.clip(np.rint(since_start / axis.dt), 0, axis.size - 1).astype(int)
    at_sample = np.abs(since_start - nearest * axis.dt) <= resolution
    last = (axis.size - 1) * axis.dt
    inside = (since_start >= -resolution) & (since_start <= last + resolution)

    # A ``dt`` read back from time stamps is a whole number of float steps at
    # the epoch and off by up to one step per sample; others are compared as is.
    ratio = grid_dt / axis.dt
    mismatch = abs(ratio - round(ratio)) * axis.dt
    float_step = np.spacing(max(abs(axis.start), abs(end)))
    read_back = any(float(dt / float_step).is_integer() for dt in (grid_dt, axis.dt))
    exact = mismatch <= 4 * np.spacing(grid_dt)
    divides = exact or (read_back and mismatch <= round(ratio) * float_step)

    fill = np.asarray(_determine_output_dtype(None, fill_value, ts.dtype)[1])
    position = np.where(at_sample, nearest, since_start / axis.dt)
    data = ts.value.astype(column.dtype)
    before, after = (
        data[np.clip(edge(position), 0, axis.size - 1).astype(int)]
        for edge in (np.floor, np.ceil)
    )
    lost = _same(column, fill) & ~_same(before, fill) & ~_same(after, fill)
    doubtful = lost & (inside if divides else at_sample)
    doubtful |= at_sample & ~_same(column, data[nearest])
    count = int(np.count_nonzero(doubtful))

    if stamped and not divides:
        rows = int(np.count_nonzero(inside))
        expected = rows // Fraction(ratio).limit_denominator(1000).denominator
        filled = rows - int(np.count_nonzero(lost & inside))
        if expected >= 2 and filled < expected / 2:
            count = max(count, expected - filled)
    return count
