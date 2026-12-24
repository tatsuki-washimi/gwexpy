"""Bounded-memory streaming Welch PSD and CSD accumulation."""

from __future__ import annotations

import operator
from typing import Literal

import numpy as np
from scipy.signal import get_window


class StreamingWelch:
    """Accumulate two-channel Welch density estimates on a regular grid.

    Inputs must be plain, unmasked, real finite ``(n, 2)`` arrays on one
    synchronized integer sample grid, with both channels in identical units.
    Quantity and TimeSeries inputs are rejected rather than stripped of their
    units or time metadata. Calls must arrive contiguously and in order; gaps
    and replays are rejected, with no gap restart operation in this initial
    interface. Samples are consumed chronologically, emitting each complete
    window as soon as available, so any chunk partition of the same input
    dtype and coordinate-ordered samples produces the same windows and mean.
    Unfinished samples are retained
    in a bounded carry. ``detrend`` is exactly ``False`` or ``"constant"``;
    constant removal is per window. Density uses the periodic window power
    normalization and one-sided real FFT; CSD is ``conj(X) * Y`` as in SciPy.
    """

    def __init__(
        self,
        sample_rate: float,
        segment: int,
        hop: int,
        window: str = "hann",
        detrend: Literal[False, "constant"] = False,
    ):
        try:
            segment, hop = operator.index(segment), operator.index(hop)
        except TypeError as exc:
            raise ValueError("segment and hop must be integer sample counts") from exc
        if (
            not np.isfinite(sample_rate)
            or sample_rate <= 0
            or segment < 2
            or not 0 < hop <= segment
        ):
            raise ValueError("invalid sample rate, segment, or hop")
        self._segment, self._hop = segment, hop
        if detrend is not False and not (
            isinstance(detrend, str) and detrend == "constant"
        ):
            raise ValueError("detrend must be False or 'constant'")
        self._detrend: Literal[False, "constant"] = detrend
        self._window = get_window(window, segment, fftbins=True)
        self._scale = float(sample_rate) * float(np.sum(self._window**2))
        if not np.isfinite(self._scale) or self._scale <= 0:
            raise ValueError("invalid density normalization")
        self._carry = np.empty((0, 2), dtype=float)
        self._next: int | None = None
        self._sum: np.ndarray | None = None
        self._count = 0

    @property
    def count(self) -> int:
        """Number of complete segments accumulated."""
        return self._count

    def update(self, data, start: int):
        """Add contiguous two-column samples, rejecting gaps/replays atomically."""
        if np.ma.isMaskedArray(data) or hasattr(data, "unit") or hasattr(data, "t0"):
            raise ValueError("only plain synchronized arrays are supported")
        a = np.asarray(data)
        if a.ndim != 2 or a.shape[1] != 2 or a.dtype.kind not in "iuf":
            raise ValueError("data must be a real (n, 2) array")
        if not np.all(np.isfinite(a)):
            raise ValueError("observed non-finite sample")
        try:
            start = operator.index(start)
        except TypeError as exc:
            raise ValueError("start must be an integer sample index") from exc
        expected = self._next if self._next is not None else start
        if start != expected:
            raise ValueError("gap or replay in sample grid")
        buf = np.concatenate((self._carry, a), axis=0)
        pos = 0
        pending: np.ndarray | None = self._sum
        pending_count = self._count
        while pos + self._segment <= len(buf):
            frame = buf[pos : pos + self._segment]
            if self._detrend is True or self._detrend == "constant":
                frame = frame - frame.mean(axis=0)
            x = np.fft.rfft(frame * self._window[:, None], axis=0)
            if not np.all(np.isfinite(x)):
                raise ValueError("FFT overflow")
            spec = (
                np.stack(
                    (
                        np.abs(x[:, 0]) ** 2,
                        np.conj(x[:, 0]) * x[:, 1],
                        np.abs(x[:, 1]) ** 2,
                    ),
                    axis=0,
                )
                / self._scale
            )
            if self._segment % 2 == 0:
                spec[:, 1:-1] *= 2
            else:
                spec[:, 1:] *= 2
            if not np.all(np.isfinite(spec)):
                raise ValueError("spectral density overflow")
            pending = spec if pending is None else pending + spec
            pending_count += 1
            if not np.all(np.isfinite(pending)):
                raise ValueError("spectral sum overflow")
            pos += self._hop
        carry = buf[pos:].copy()
        self._carry = carry
        self._sum = pending
        self._count = pending_count
        self._next = start + len(a)

    def mean(self):
        """Return averaged (Pxx, Pxy, Pyy); error before a complete window."""
        if not self.count:
            raise ValueError("no complete segments")
        assert self._sum is not None
        return self._sum / self.count
