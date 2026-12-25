"""Stateful causal filtering for contiguous single-channel time-series chunks."""

from __future__ import annotations

from typing import Any, NamedTuple, TypeAlias

import numpy as np
import numpy.typing as npt
from gwpy.types import Index
from scipy.signal import lfilter, sosfilt

from gwexpy.time._reference import TIME_REFERENCE_RELATIVE, get_time_reference
from gwexpy.timeseries import TimeSeries
from gwexpy.timeseries._epoch import _integral_dt_gps_ns

_FilterArray: TypeAlias = npt.NDArray[Any]

# Float64 times are compared with a tolerance only if one sample spans at least
# this many ulps.  A 0.3-sample shift is then 9.6 ulps, well outside the
# tolerance even after the rounding of both compared values.
_MIN_ULPS_PER_SAMPLE = 32
_TOLERANCE_ULPS = 4
# Near the zero epoch an ulp is far smaller than the rounding that generating
# coordinates or whole-nanosecond epochs leaves behind (two roundings of up to
# 0.5 ns between two ``t0_ns``).  The tolerance is then 2 ns, but never more
# than 1/1000 of a sample.
_TOLERANCE_FLOOR_S = 2e-9
_TOLERANCE_FLOOR_SAMPLES = 1e-3
_DT_RTOL = 1e-9


class _StreamState(NamedTuple):
    """What the next chunk is checked against."""

    samples: int  # samples processed since the first chunk
    start: float  # t0 of the first chunk, in seconds
    dt: float  # sample interval of the first chunk, in seconds
    start_ns: int
    dt_ns: int | None  # None unless dt is a whole number of nanoseconds
    exact: bool  # the first chunk carried t0_ns
    tail: float  # last coordinate of the previous chunk
    metadata: tuple[Any, Any, Any]  # unit, channel, name
    cadence_ns: int | None  # of the first chunk, see _ChunkTime


class _ChunkTime(NamedTuple):
    """Verified time information of one chunk."""

    start: float
    dt: float
    start_ns: int
    dt_ns: int | None
    exact: bool
    tolerance: float | None  # None when float64 times must match exactly
    first: float  # first coordinate
    last: float  # last coordinate
    # Cadence in nanoseconds carried by a series built with ``t0_ns``; it stays
    # exact when reading ``times`` rounds the float64 ``dt``.
    cadence_ns: int | None


def _carried_cadence_ns(chunk: TimeSeries) -> int | None:
    """Return the integer cadence of a chunk that also carries an integer epoch."""
    dt_ns = getattr(chunk, "_gwex_dt_gps_ns", None)
    if getattr(chunk, "_gwex_t0_gps_ns", None) is None or dt_ns is None:
        return None
    return int(dt_ns)


def _rounding_floor(dt: float) -> float:
    """Return the time error that is rounding at any epoch."""
    return min(_TOLERANCE_FLOOR_S, _TOLERANCE_FLOOR_SAMPLES * dt)


def _read_chunk_time(chunk: TimeSeries, previous: _StreamState | None) -> _ChunkTime:
    """Verify the time axis of ``chunk`` without generating one on it."""
    n = len(chunk)
    try:
        start_ns = chunk.t0_gps_ns
        start = float(chunk.t0.to_value("s"))
        dt = float(chunk.dt.to_value("s"))
        stored = getattr(chunk, "_xindex", None)
        axis = None if stored is None else np.asarray(stored.to_value("s"), float)
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("chunk time axis cannot be verified") from exc
    if not (np.isfinite(start) and np.isfinite(dt) and dt > 0):
        raise ValueError("chunk time axis cannot be verified")
    try:
        dt_ns: int | None = _integral_dt_gps_ns(chunk.dt)
    except (TypeError, ValueError):
        dt_ns = None
    if dt_ns is not None and dt_ns <= 0:
        dt_ns = None

    ulp = float(np.spacing(max(abs(start), abs(start + n * dt), 1.0)))
    tolerance = None
    if dt >= _MIN_ULPS_PER_SAMPLE * ulp:
        tolerance = max(_TOLERANCE_ULPS * ulp, _rounding_floor(dt))
    if tolerance is None:
        if dt_ns is None:
            raise ValueError(
                "float64 time cannot resolve this sample interval, so it must be "
                "a positive integer number of nanoseconds"
            )
        if axis is None:
            # What ``chunk.times`` would return, without caching it on the chunk.
            generated = Index.define(chunk.x0, chunk.dx, n)
            axis = np.asarray(generated.to_value("s"), float)

    if axis is not None:
        if (
            axis.shape != (n,)
            or not np.all(np.isfinite(axis))
            or np.any(np.diff(axis) <= 0)
        ):
            raise ValueError("chunk has an irregular or inconsistent time axis")
        index = np.arange(n)
        if tolerance is None:
            assert dt_ns is not None
            expected = start_ns / 1_000_000_000 + index * (dt_ns / 1e9)
            limit = np.spacing(np.maximum(np.abs(expected), 1.0))
            regular = bool(np.all(np.abs(axis - expected) <= limit))
        else:
            if dt_ns is None and n > 1 and dt == float(axis[1] - axis[0]):
                # This ``dt`` was derived from the rounded first two coordinates;
                # the mean step is the same value, only finer.  A ``dt`` given to
                # the constructor is kept.
                mean_step = float(axis[-1] - axis[0]) / (n - 1)
                reference = dt if previous is None else previous.dt
                if abs(mean_step - reference) <= _DT_RTOL * reference:
                    dt = mean_step
            if previous is not None:
                step = previous.dt
            else:
                step = dt if dt_ns is None else dt_ns / 1e9
            regular = bool(np.all(np.abs(axis - (start + index * step)) <= tolerance))
            if not regular:
                # GWpy generates ``times`` with ``numpy.arange``, whose step is
                # ``(t0 + dt) - t0`` and therefore drifts away from ``index * dt``.
                generated = Index.define(chunk.x0, chunk.dx, n)
                difference = axis - np.asarray(generated.to_value("s"), float)
                regular = bool(np.all(np.abs(difference) <= tolerance))
        if not regular:
            raise ValueError("chunk has an irregular or inconsistent time axis")

    return _ChunkTime(
        start=start,
        dt=dt,
        start_ns=start_ns,
        dt_ns=dt_ns,
        exact=hasattr(chunk, "_gwex_t0_gps_ns"),
        tolerance=tolerance,
        first=start if axis is None else float(axis[0]),
        last=start + (n - 1) * dt if axis is None else float(axis[-1]),
        cadence_ns=_carried_cadence_ns(chunk),
    )


def _is_contiguous(previous: _StreamState, time: _ChunkTime) -> bool:
    """Whether a chunk starts where the processed samples end.

    The expected start is computed from the first chunk and the number of
    samples processed, never from the rounded coordinates of the previous chunk.
    """
    # Only the cadence: ``shift`` and the epoch setters rebuild the integer
    # epoch from a rounded float64, so the position is left to the checks below.
    if previous.cadence_ns is not None and time.cadence_ns is not None:
        if time.cadence_ns != previous.cadence_ns:
            return False

    if previous.exact and previous.dt_ns is not None:
        expected_ns = previous.start_ns + previous.samples * previous.dt_ns
        if time.exact and time.dt_ns is not None:
            return time.start_ns == expected_ns
        # A float chunk in a stream with integer epochs gets no ulp tolerance:
        # at GPS epochs it must be the float of the expected nanosecond.
        return bool(
            np.spacing(abs(time.start)) < previous.dt_ns / 1e9
            and abs(time.start - expected_ns / 1_000_000_000)
            <= _rounding_floor(previous.dt)
        )

    if time.tolerance is not None:
        expected = previous.start + previous.samples * previous.dt
        return abs(time.start - expected) <= time.tolerance

    # Float64 cannot tell close times apart here: require exact equality and
    # reject samples whose adjacent ticks collapse to one float.
    assert previous.dt_ns is not None
    sample_rate = 1_000_000_000 / previous.dt_ns
    expected = previous.start + previous.samples / sample_rate
    previous_time = previous.start + (previous.samples - 1) / sample_rate
    return bool(
        time.first > previous.tail
        and time.first > previous_time
        and time.start == expected
        and time.first == expected
    )


class StreamingFilter:
    """Apply a causal FIR or SOS filter to contiguous ``TimeSeries`` chunks.

    This class is not part of the public API and may change without notice.

    Coefficients must be real.  The filter state starts at zero; an initial
    state cannot be supplied.  The state advances only after a chunk has been
    validated and filtered.  Call :meth:`reset` to start a new stream.

    Chunks must have an absolute epoch and no uncertainty.  Every chunk must
    have the unit, channel, name and ``dt`` (relative tolerance 1e-9) of the
    first one and start where the processed samples end.  The time of a chunk
    is its ``t0`` and ``dt``; ``chunk.times`` is not generated on the input.

    * If float64 resolves a sample interval to at least 32 ulp (sample rates up
      to 131072 Hz for GPS times between 2**30 and 2**31 s), ``t0`` must be
      within 4 ulp (about 1 microsecond there) of
      ``first t0 + processed samples * dt``.  Near the zero epoch, where 4 ulp
      is less than 2 ns, the tolerance is 2 ns (at most 1/1000 of a sample).
      An already stored time axis must agree within the same tolerance with
      ``t0 + i * dt`` or with the axis that GWpy generates from ``t0`` and
      ``dt``.
    * Otherwise ``dt`` must be a whole number of nanoseconds and times must
      match exactly.
    * If the first chunk carries ``t0_ns`` and its ``dt`` is a whole number of
      nanoseconds, the stream follows integer epochs: a later ``t0_ns`` chunk
      whose ``dt`` is also a whole number of nanoseconds must match exactly,
      and the ``t0`` of any other chunk must be within 2 ns (at most 1/1000 of
      a sample) of the expected epoch (at GPS epochs this means its exact
      float64 value).  This goes by the ``dt`` a chunk has when it is
      processed; reading ``times`` can round it so that it is no longer a whole
      number of nanoseconds.
    * If the first chunk and a later one both carry an integer epoch and
      cadence (from a series built with ``t0_ns`` whose ``dt`` is a whole
      number of nanoseconds), the integer cadences must also be equal, even
      when reading ``times`` has rounded ``dt``.

    A slice taken from a series after its ``times`` were read carries a rounded
    ``dt``.  In a stream that starts with such a slice, the expected start
    drifts from the true time in proportion to the number of processed samples.
    The ``t0`` of GWpy's own slices drifts by the same amount (to float64
    rounding), so the starts of slices of the same series still agree, and the
    slices join if they pass the other checks.  A separate chunk at the true
    time (read from another file, for example) can then be rejected, and one at
    the drifted position accepted.  The drift can exceed one sample on long
    inputs: about 4.5 samples after 8192 samples at 16000 Hz and current GPS
    times.  To avoid it, slice the series before its ``times`` are read.

    Some contiguous input is still rejected:

    * chunks built with ``times=`` whose coordinates are too coarse to give
      ``dt`` to 1e-9, for example at GPS epochs when ``dt`` is not exact in
      float64 (100 or 1000 Hz);
    * with such coarse coordinates, a one-sample slice of a series whose
      ``times`` had been read, and a mixture of slices taken before and after
      reading ``times``;
    * slices on which ``times`` was read after slicing and which were then
      copied, for example at 100 or 1000 Hz and current GPS times, because
      the copy takes ``dt`` from the rounded coordinates;
    * start times accumulated by repeated floating-point addition, once their
      error exceeds the tolerance;
    * near the zero epoch, a stream of stored-axis slices that started with a
      very short chunk from the middle of a series;
    * very short stored-axis slices of a series that crosses a power of two
      seconds, for example at 16000 Hz a 2-sample chunk just after 2048 s that
      follows a first chunk of 16000 samples from ``t0`` 2047.50037;
    * after ``shift`` or an epoch assignment, chunks of a ``t0_ns`` series
      whose ``dt`` is a whole number of nanoseconds, because these operations
      rebuild ``t0_ns`` from a float64.

    A sample rate difference cannot always be detected.  Reading ``times``
    rounds ``dt`` to the float64 spacing of the epoch (about 0.24 microseconds
    at current GPS times), and a slice taken afterwards can then have the same
    ``t0``, ``dt`` and time axis for a slightly different rate, so it is
    accepted.  The integer cadence check tells the two apart only when both
    series carry one (``dt`` a whole number of nanoseconds; not the case at
    1024 or 16384 Hz).  At current GPS times this happens, for example, for
    1 ppm from 16 to 131072 Hz and for 0.1 % from about 8 kHz; high rates are
    affected at smaller epochs too.  Short chunks built with ``times=`` can
    also be accepted briefly.  A slice taken before ``times`` is read keeps the
    exact ``dt``.
    """

    def __init__(self, coefficients: Any, *, kind: str = "sos") -> None:
        if kind not in {"sos", "fir"}:
            raise ValueError("kind must be 'sos' or 'fir'")
        if np.iscomplexobj(coefficients):
            raise ValueError("coefficients must be real")
        coeff = np.asarray(coefficients, dtype=float)
        if kind == "sos":
            if coeff.ndim != 2 or coeff.shape[1] != 6:
                raise ValueError("SOS coefficients must have shape (n, 6)")
            self._zi: _FilterArray = np.zeros((len(coeff), 2), dtype=float)
        else:
            if coeff.ndim != 1 or not len(coeff):
                raise ValueError("FIR coefficients must be a nonempty vector")
            self._zi = np.zeros(max(0, len(coeff) - 1), dtype=float)
        self._coefficients = coeff.copy()
        if not self._coefficients.size or not np.all(np.isfinite(self._coefficients)):
            raise ValueError("coefficients must be nonempty and finite")
        self._kind = kind
        self.reset()

    def reset(self) -> None:
        """Clear filter state and the expected next chunk metadata."""
        self._zi = (
            np.zeros((len(self._coefficients), 2))
            if self._kind == "sos"
            else np.zeros(max(0, len(self._coefficients) - 1))
        )
        self._next: _StreamState | None = None

    def process(self, chunk: TimeSeries) -> TimeSeries:
        """Filter one contiguous chunk, preserving its physical coordinates."""
        if not isinstance(chunk, TimeSeries) or chunk.ndim != 1:
            raise TypeError("chunk must be a one-dimensional TimeSeries")
        if get_time_reference(chunk) == TIME_REFERENCE_RELATIVE:
            raise ValueError("chunk requires an absolute epoch")
        if chunk._has_uncertainty():
            raise ValueError("streaming filter does not propagate uncertainty")
        data = np.asarray(chunk.value)
        if not data.size or not np.all(np.isfinite(data)):
            raise ValueError("chunk must contain finite observed samples")

        previous = self._next
        time = _read_chunk_time(chunk, previous)
        metadata = (chunk.unit, chunk.channel, chunk.name)
        if previous is not None:
            if (
                metadata != previous.metadata
                or abs(time.dt - previous.dt) > _DT_RTOL * previous.dt
                or (time.tolerance is None and time.dt_ns != previous.dt_ns)
            ):
                raise ValueError(
                    "chunk sampling, unit, channel, or name metadata changed"
                )
            if not _is_contiguous(previous, time):
                raise ValueError("chunk is not contiguous with prior input")

        if self._kind == "sos":
            result, zi = sosfilt(self._coefficients, data, zi=self._zi)
        else:
            result, zi = lfilter(self._coefficients, [1.0], data, zi=self._zi)
        if not np.all(np.isfinite(result)) or not np.all(np.isfinite(zi)):
            raise ValueError("filter produced non-finite output or state")
        output = chunk.astype(result.dtype, copy=True)
        output.value[...] = result

        self._zi = zi
        if previous is None:
            step = time.dt if time.dt_ns is None else time.dt_ns / 1e9
            self._next = _StreamState(
                samples=len(chunk),
                start=time.start,
                dt=step,
                start_ns=time.start_ns,
                dt_ns=time.dt_ns,
                exact=time.exact,
                tail=time.last,
                metadata=metadata,
                cadence_ns=time.cadence_ns,
            )
        else:
            self._next = previous._replace(
                samples=previous.samples + len(chunk), tail=time.last
            )
        return output
