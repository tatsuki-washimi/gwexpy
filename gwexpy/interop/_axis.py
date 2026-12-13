"""Coordinate checks before replacing explicit coordinates with affine metadata.

Two different questions arise when an interop converter meets a coordinate
array:

* A target that can carry explicit coordinates (a GWexpy series built from
  Control FRD, Polars, SimPEG or a ROOT ``TGraph``) should keep the original
  samples unless an origin and cadence rebuild every one of them exactly.
  :func:`exactly_affine_axis` answers this, using the same criterion as the
  HDF5 writers (``Index.define(x0, dx, n)`` compared with ``np.array_equal``).
* A target that can only carry an origin and cadence (LAL and PyCBC frequency
  series, fixed-width ROOT histogram binning) cannot hold any other axis.
  Floating-point round-off in how the source axis was generated (for example
  ``numpy.linspace``) must not make an ordinary uniform axis unexportable, but
  a genuinely non-uniform axis must not be silently linearized.
  :func:`affine_representable_axis` answers this with the least-squares
  regularity criterion for a float64 grid: only deviations within the dtype representation
  floor are accepted.
"""

from __future__ import annotations

import struct

import numpy as np
from gwpy.types import Index


def _increasing_finite_1d(values: np.ndarray) -> bool:
    return bool(
        values.ndim == 1
        and np.all(np.isfinite(values))
        and (values.size < 2 or np.all(np.diff(values) > 0))
    )


def exactly_affine_axis(
    coordinates: np.ndarray,
    *,
    start: float | None = None,
    step: float | None = None,
) -> bool:
    """Return whether GWpy ``Index.define`` reconstructs every coordinate.

    Tolerant interval comparisons are insufficient for converters that emit
    only an origin and cadence. Compare the actual reconstructed coordinates
    before selecting that representation.
    """
    values = np.asarray(coordinates, dtype=float)
    if not _increasing_finite_1d(values):
        return False
    if values.size < 2:
        return True
    origin = float(values[0]) if start is None else float(start)
    cadence = float(values[1] - values[0]) if step is None else float(step)
    if not np.isfinite(origin) or not np.isfinite(cadence) or cadence <= 0:
        return False
    try:
        rebuilt = Index.define(origin, cadence, values.size)
    except (TypeError, ValueError, OverflowError):
        return False
    return bool(np.array_equal(rebuilt.value, values))


def affine_representable_axis(coordinates: np.ndarray) -> bool:
    """Return whether an origin and cadence represent the axis up to round-off.

    The axis must be one-dimensional, finite and strictly increasing. Its
    deviation from the least-squares uniform grid must not exceed the float
    representation floor (four machine epsilons at the axis scale),
    so a non-uniform axis is rejected regardless of the unit it is expressed
    in.
    """
    values = np.asarray(coordinates, dtype=float)
    if not _increasing_finite_1d(values):
        return False
    if values.size < 3:
        return True
    # Fit a centred grid after removing the potentially large GPS offset.
    # Keep this private so stable AxisDescriptor retains its public contract.
    n = values.size
    offsets = values - values[0]
    if np.all(np.diff(values) == offsets[1]):
        return True
    ticks = np.arange(n, dtype=float) - 0.5 * (n - 1)
    denominator = n * (n * n - 1) / 12.0
    centered = offsets - offsets.mean()
    slope = np.sum(ticks * centered) / denominator
    residual = centered - slope * ticks
    residual -= residual.mean()
    correction = np.sum(ticks * residual) / denominator
    floor = 4 * np.finfo(float).eps * np.max(np.abs(values))
    return bool(
        floor < 0.25 * (slope + correction)
        and np.max(np.abs(residual - correction * ticks)) <= floor
    )


def _affine_origin_step(coordinates: np.ndarray) -> tuple[float, float] | None:
    """Return a verified ``(origin, step)`` fixed-origin representation.

    The origin is always ``values[0]``. The first interval is returned
    unchanged when ``origin + k * step`` reconstructs every coordinate
    within the float64 representation floor used by
    :func:`affine_representable_axis` (four epsilons at the axis scale).
    An exactly reconstructing cadence (``np.array_equal``) is accepted
    even when the cadence is at/below ``4 * floor``, as on a tight
    exact grid at a large origin; approximate reconstructions require
    ``step > 4 * floor`` in addition to lying within the floor. When
    the first interval fails that reconstruction -- for example a
    one-ULP perturbation of bin 1 at a large origin, whose error would
    otherwise accumulate over a long grid -- the feasible cadence
    interval is located by binary search over the ordered bit
    representations of nonnegative float64 cadences (the rebuilt upper
    and lower constraints are each monotonic in the cadence), then a
    cadence in that interval is returned only if the actual float64
    reconstruction verifies against the same criteria.
    ``None`` is returned for invalid axes and for axes no candidate
    cadence can represent within the floor.

    This is private to the affine-only interop converters (LAL, PyCBC);
    it does not change the public :func:`affine_representable_axis`
    criterion relied on by ROOT histogram binning.
    """
    values = np.asarray(coordinates, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        increasing = _increasing_finite_1d(values)
    if not increasing:
        return None
    if values.size == 0:
        return (0.0, 1.0)
    origin = float(values[0])
    if values.size == 1:
        return (origin, 1.0)
    with np.errstate(over="ignore", invalid="ignore"):
        first_step = float(values[1] - values[0])
    if values.size == 2:
        # A two-point axis is representable only when its cadence is a
        # finite positive float (e.g. not overflowed to inf).
        if not np.isfinite(first_step) or first_step <= 0:
            return None
        return (origin, first_step)

    n = values.size
    floor = 4 * np.finfo(float).eps * np.max(np.abs(values))
    ticks = np.arange(n, dtype=float)

    def _verified(step: float) -> bool:
        if not np.isfinite(step) or step <= 0:
            return False
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            rebuilt = origin + ticks * step
            if np.array_equal(rebuilt, values):
                return True
            return bool(step > 4 * floor and np.max(np.abs(rebuilt - values)) <= floor)

    if _verified(first_step):
        return (origin, first_step)

    # Robust fixed-origin fallback. For nonnegative ticks the rebuilt
    # coordinates are monotonic in the cadence, so each one-sided
    # constraint against the floor is monotonic over the ordered bit
    # representations of nonnegative float64 cadences: the upper
    # constraint holds below a threshold, the lower above one. Binary
    # search finds the greatest upper-passing and least lower-passing
    # cadences; a feasible cadence exists iff the latter does not
    # exceed the former. This searches actual float64 rebuilding, so
    # rounding of the rebuilt axis cannot move a midpoint candidate
    # outside the floor when a passing cadence exists. Overflow or
    # invalid results during the search are suppressed internally and
    # simply fail the relevant constraint.
    def _bits(step: float) -> int:
        return struct.unpack(">Q", struct.pack(">d", float(step)))[0]

    def _step(bits: int) -> float:
        return struct.unpack(">d", struct.pack(">Q", bits))[0]

    def _upper_ok(step: float) -> bool:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            rebuilt = origin + ticks * step
            return bool(np.all(rebuilt - values <= floor))

    def _lower_ok(step: float) -> bool:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            rebuilt = origin + ticks * step
            return bool(np.all(values - rebuilt <= floor))

    max_finite_bits = _bits(float(np.finfo(float).max))
    if _upper_ok(_step(max_finite_bits)):
        greatest_upper = max_finite_bits
    else:
        lo_bits, hi_bits = 0, max_finite_bits  # lo passes, hi fails
        while lo_bits + 1 < hi_bits:
            mid_bits = (lo_bits + hi_bits) // 2
            if _upper_ok(_step(mid_bits)):
                lo_bits = mid_bits
            else:
                hi_bits = mid_bits
        greatest_upper = lo_bits

    if _lower_ok(0.0):
        least_lower = 0
    else:
        lo_bits, hi_bits = 0, max_finite_bits  # lo fails; hi is the bound
        while lo_bits + 1 < hi_bits:
            mid_bits = (lo_bits + hi_bits) // 2
            if _lower_ok(_step(mid_bits)):
                hi_bits = mid_bits
            else:
                lo_bits = mid_bits
        least_lower = hi_bits

    if least_lower > greatest_upper:
        return None

    # Try the value midpoint of the feasible endpoints first (it
    # recovers the exact cadence on symmetric feasible intervals),
    # then the bit-order midpoint and the endpoints. Every candidate
    # must still pass _verified on the rebuilt float64 axis.
    lower_step = _step(least_lower)
    upper_step = _step(greatest_upper)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        value_midpoint = 0.5 * lower_step + 0.5 * upper_step
    seen: set[float] = set()
    for step in (
        float(value_midpoint),
        _step((least_lower + greatest_upper) // 2),
        upper_step,
        lower_step,
    ):
        if step in seen:
            continue
        seen.add(step)
        if _verified(step):
            return (origin, step)

    # Narrow exact gates: if the feasible bit interval is small, an
    # exactly reconstructing cadence (accepted regardless of the
    # 4*floor minimum above) may sit between the approximate
    # candidates. Search it exhaustively under a bounded work budget.
    width = greatest_upper - least_lower
    if width <= 4096 and width * n <= 4_000_000:
        for bits in range(least_lower, greatest_upper + 1):
            step = _step(bits)
            if step <= 0 or not np.isfinite(step):
                continue
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                if np.array_equal(origin + ticks * step, values):
                    return (origin, step)
    return None
