"""Private, finite-sample MUSIC and fixed-order ESPRIT prototypes.

These routines use a caller-specified model order and are intended for
coherent finite fixtures. They do not estimate rank or promise general
frequency resolution.
"""

from numbers import Integral

import numpy as np


def _snapshot_matrix(samples: np.ndarray, n_sources: int) -> np.ndarray:
    """Build a Hankel snapshot matrix from a finite uniform stream."""
    x = np.asarray(samples, dtype=complex)
    if x.ndim != 1 or x.size < 3 or not np.all(np.isfinite(x)):
        raise ValueError("samples must be a finite one-dimensional stream")
    if isinstance(n_sources, (bool, np.bool_)) or not isinstance(n_sources, Integral) or n_sources < 1:
        raise ValueError("n_sources must be a positive integer")
    rows = x.size // 2
    if n_sources >= rows or rows >= x.size:
        raise ValueError("model order must be smaller than snapshot rows")
    return np.column_stack([x[i:i + rows] for i in range(x.size - rows + 1)])


def _signal_subspace(h: np.ndarray, n_sources: int) -> np.ndarray:
    """Return leading left singular vectors, rejecting deficient requested rank."""
    u, singular_values, _ = np.linalg.svd(h, full_matrices=False)
    if singular_values.size == 0 or singular_values[0] == 0:
        raise ValueError("snapshot matrix has zero rank")
    threshold = np.finfo(singular_values.dtype).eps * max(h.shape) * singular_values[0]
    rank = int(np.count_nonzero(singular_values > threshold))
    if rank < n_sources:
        raise ValueError("snapshot matrix rank is smaller than n_sources")
    return u[:, :n_sources]


def music(samples: np.ndarray, n_sources: int, sample_spacing: float,
          frequencies: np.ndarray) -> np.ndarray:
    """Return MUSIC pseudospectrum on an explicit signed frequency grid.

    Complex samples are interpreted as analytic stream values, with steering
    convention ``exp(+2j*pi*f*t)``; frequencies are cycles per sample-spacing.
    The grid is bounded only by the caller (typically Nyquist). Exact
    signal-subspace poles are returned as positive infinity within roundoff.
    """
    if not np.isfinite(sample_spacing) or sample_spacing <= 0:
        raise ValueError("sample_spacing must be finite and positive")
    raw_f = np.asarray(frequencies)
    if np.iscomplexobj(raw_f):
        raise ValueError("frequencies must be real")
    f = np.asarray(raw_f, dtype=float)
    if f.ndim != 1 or not np.all(np.isfinite(f)):
        raise ValueError("frequencies must be a finite one-dimensional grid")
    h = _snapshot_matrix(samples, n_sources)
    signal = _signal_subspace(h, n_sources)
    with np.errstate(over="ignore", invalid="ignore"):
        phase = (2 * np.pi * (sample_spacing * f)) * np.arange(h.shape[0])[:, None]
    if not np.all(np.isfinite(phase)):
        raise ValueError("steering phase is not finite")
    steering = np.exp(1j * phase)
    residual = steering - signal @ (signal.conj().T @ steering)
    denom = np.sum(np.abs(residual) ** 2, axis=0)
    pole_tolerance = (100 * np.finfo(float).eps) ** 2 * h.shape[0]
    out = np.full(denom.shape, np.inf)
    np.divide(1.0, denom, out=out, where=denom > pole_tolerance)
    return out


def esprit(samples: np.ndarray, n_sources: int, sample_spacing: float) -> np.ndarray:
    """Return fixed-order ESPRIT frequencies in cycles per sample-spacing.

    Complex samples are interpreted as analytic values using the positive
    exponential convention. Returned frequencies are wrapped to the signed
    principal interval; no automatic rank or resolution is inferred.
    """
    if not np.isfinite(sample_spacing) or sample_spacing <= 0:
        raise ValueError("sample_spacing must be finite and positive")
    h = _snapshot_matrix(samples, n_sources)
    signal = _signal_subspace(h, n_sources)
    rotation = np.linalg.lstsq(signal[:-1], signal[1:], rcond=None)[0]
    poles = np.linalg.eigvals(rotation)
    if not np.all(np.isfinite(poles)) or np.any(poles == 0):
        raise ValueError("ESPRIT poles must be finite and nonzero")
    with np.errstate(over="ignore", invalid="ignore"):
        result = (np.angle(poles) / (2 * np.pi)) / sample_spacing
    if not np.all(np.isfinite(result)):
        raise ValueError("ESPRIT frequencies are not finite")
    return result
