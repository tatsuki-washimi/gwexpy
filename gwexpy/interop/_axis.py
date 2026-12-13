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
    When the first interval fails that reconstruction -- for example a
    one-ULP perturbation of bin 1 at a large origin, whose error would
    otherwise accumulate over a long grid -- a least-squares or endpoint
    cadence is tried instead and returned only if it verifies against
    the same floor. ``None`` is returned for invalid axes and for axes
    no candidate cadence can represent within the floor.

    This is private to the affine-only interop converters (LAL, PyCBC);
    it does not change the public :func:`affine_representable_axis`
    criterion relied on by ROOT histogram binning.
    """
    values = np.asarray(coordinates, dtype=float)
    if not _increasing_finite_1d(values):
        return None
    if values.size == 0:
        return (0.0, 1.0)
    origin = float(values[0])
    if values.size == 1:
        return (origin, 1.0)
    first_step = float(values[1] - values[0])
    if values.size == 2:
        return (origin, first_step)

    n = values.size
    floor = 4 * np.finfo(float).eps * np.max(np.abs(values))
    ticks = np.arange(n, dtype=float)

    def _verified(step: float) -> bool:
        if not np.isfinite(step) or step <= 0 or not floor < 0.25 * step:
            return False
        rebuilt = origin + ticks * step
        return bool(np.max(np.abs(rebuilt - values)) <= floor)

    if _verified(first_step):
        return (origin, first_step)

    offsets = values - values[0]
    candidates: list[float] = []
    # Least-squares cadence with the origin held fixed at values[0].
    denominator_fixed = float(np.sum(ticks * ticks))
    if denominator_fixed > 0:
        candidates.append(float(np.sum(ticks * offsets) / denominator_fixed))
    # Centred least-squares cadence, as in affine_representable_axis.
    centred_ticks = ticks - 0.5 * (n - 1)
    denominator = n * (n * n - 1) / 12.0
    centred = offsets - offsets.mean()
    slope = np.sum(centred_ticks * centred) / denominator
    residual = centred - slope * centred_ticks
    residual -= residual.mean()
    correction = np.sum(centred_ticks * residual) / denominator
    candidates.append(float(slope + correction))
    # Endpoint cadence.
    candidates.append(float((values[-1] - values[0]) / (n - 1)))

    seen: set[float] = set()
    for step in candidates:
        if step in seen:
            continue
        seen.add(step)
        if _verified(step):
            return (origin, step)
    return None
