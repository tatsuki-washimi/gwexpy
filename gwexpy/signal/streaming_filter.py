"""Stateful causal filtering for contiguous single-channel time-series chunks."""

from __future__ import annotations

from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt
from scipy.signal import lfilter, sosfilt

from gwexpy.time._reference import TIME_REFERENCE_RELATIVE, get_time_reference
from gwexpy.timeseries import TimeSeries
from gwexpy.timeseries._epoch import _integral_dt_gps_ns

_FilterState: TypeAlias = tuple[
    int, int, bool, float | None, float | None, tuple[int, Any, Any]
]
_FilterArray: TypeAlias = npt.NDArray[Any]


class StreamingFilter:
    """Apply a causal FIR or SOS filter to contiguous ``TimeSeries`` chunks.

    Chunks must have absolute regular time and a whole-nanosecond cadence.
    Exact GPS nanosecond epochs are compared as integers. Float GPS epochs
    must match the rounded grid point and distinguish adjacent samples.
    Filter state advances only after validation and processing succeed.
    Call :meth:`reset` to start a new stream.
    """

    def __init__(self, coefficients: Any, *, kind: str = "sos") -> None:
        if kind not in {"sos", "fir"}:
            raise ValueError("kind must be 'sos' or 'fir'")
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
        self._next: _FilterState | None = None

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
        try:
            start_ns = chunk.t0_gps_ns
            dt = chunk.dt
            axis = np.asarray(chunk.times.to_value("s"), dtype=np.float64)
        except (AttributeError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("chunk time axis cannot be verified") from exc
        try:
            step = _integral_dt_gps_ns(dt)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "chunk cadence must be a positive integer number of nanoseconds"
            ) from exc
        if step <= 0:
            raise ValueError(
                "chunk cadence must be a positive integer number of nanoseconds"
            )
        origin = start_ns / 1_000_000_000
        expected = origin + np.arange(len(chunk)) * (step / 1e9)
        tolerance = np.spacing(np.maximum(np.abs(expected), 1.0))
        if (
            axis.shape != expected.shape
            or not np.all(np.isfinite(axis))
            or np.any(np.diff(axis) <= 0)
            or np.any(np.abs(axis - expected) > tolerance)
        ):
            raise ValueError("chunk has an irregular or inconsistent time axis")
        metadata = (step, chunk.unit, chunk.channel)
        is_exact = hasattr(chunk, "_gwex_t0_gps_ns")
        origin_ns, count, origin_exact = start_ns, 0, is_exact
        float_origin = None if is_exact else float(chunk.t0.to_value("s"))
        observed_tail = None if is_exact else float(axis[-1])
        if self._next is not None:
            (
                origin_ns,
                count,
                origin_exact,
                float_origin,
                observed_tail,
                previous_metadata,
            ) = self._next
            if metadata != previous_metadata:
                raise ValueError("chunk sampling, unit, or channel metadata changed")
            expected_ns = origin_ns + count * step
            if origin_exact and hasattr(chunk, "_gwex_t0_gps_ns"):
                consecutive = start_ns == expected_ns
            elif origin_exact:
                expected_gps = chunk.t0.to_value("s")
                consecutive = (
                    np.spacing(abs(expected_gps)) < step / 1e9
                    and expected_gps == expected_ns / 1_000_000_000
                )
            else:
                assert float_origin is not None
                sample_rate = 1_000_000_000 / step
                expected_gps = float_origin + count / sample_rate
                previous_gps = float_origin + (count - 1) / sample_rate
                consecutive = (
                    observed_tail is not None
                    and axis[0] > observed_tail
                    and axis[0] > previous_gps
                    and chunk.t0.to_value("s") == expected_gps
                    and axis[0] == expected_gps
                )
            if not consecutive:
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
        self._next = (
            origin_ns,
            count + len(chunk),
            origin_exact,
            float_origin,
            float(axis[-1]) if not origin_exact else None,
            metadata,
        )
        return output
