"""Private, finite-sample MUSIC and fixed-order ESPRIT prototypes.

These routines use a caller-specified model order and are intended for
coherent finite fixtures. They do not estimate rank or promise general
frequency resolution.
"""

from fractions import Fraction
from numbers import Integral

import numpy as np


def _snapshot_matrix(samples: np.ndarray, n_sources: int) -> np.ndarray:
    """Build a Hankel snapshot matrix from a finite uniform stream."""
    x = np.asarray(samples, dtype=complex)
    if x.ndim != 1 or x.size < 3 or not np.all(np.isfinite(x)):
        raise ValueError("samples must be a finite one-dimensional stream")
    if (
        isinstance(n_sources, (bool, np.bool_))
        or not isinstance(n_sources, Integral)
        or n_sources < 1
    ):
        raise ValueError("n_sources must be a positive integer")
    rows = x.size // 2
    if n_sources >= rows or rows >= x.size:
        raise ValueError("model order must be smaller than snapshot rows")
    return np.column_stack([x[i : i + rows] for i in range(x.size - rows + 1)])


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


def music(
    samples: np.ndarray,
    n_sources: int,
    sample_spacing: float,
    frequencies: np.ndarray,
) -> np.ndarray:
    """Return MUSIC pseudospectrum on an explicit signed frequency grid.

    Complex samples are interpreted as analytic stream values, with steering
    convention ``exp(+2j*pi*f*t)``; frequencies are cycles per unit of
    ``sample_spacing`` (for example, Hz when spacing is in seconds). Grid
    frequencies are reduced modulo the sampling frequency before phase
    construction, preserving discrete-time aliases without large phases.
    Exact signal-subspace poles are returned as positive infinity within
    roundoff.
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
        products = sample_spacing * f
        cycles = np.remainder(products, 1.0)
    # Outside the principal band, a large exact-float product may lose its
    # fractional cycles before remainder. Reduce the exact binary64 operands
    # modulo one using rational arithmetic; keep the ordinary path unchanged.
    outside = np.abs(f * sample_spacing) > 0.5
    if np.any(outside):
        spacing_ratio = Fraction.from_float(float(sample_spacing))
        for index in np.flatnonzero(outside):
            cycles[index] = float(
                (spacing_ratio * Fraction.from_float(float(f[index]))) % 1
            )
    if not np.all(np.isfinite(cycles)):
        raise ValueError("steering phase is not finite")
    phase = (2 * np.pi * np.arange(h.shape[0])[:, None]) * cycles[None, :]
    steering = np.exp(1j * phase)
    residual = steering - signal @ (signal.conj().T @ steering)
    denom = np.sum(np.abs(residual) ** 2, axis=0)
    pole_tolerance = (100 * np.finfo(float).eps) ** 2 * h.shape[0]
    out = np.full(denom.shape, np.inf)
    np.divide(1.0, denom, out=out, where=denom > pole_tolerance)
    return out


def esprit(samples: np.ndarray, n_sources: int, sample_spacing: float) -> np.ndarray:
    """Return fixed-order ESPRIT frequencies in cycles per spacing unit.

    Complex samples are interpreted as analytic values using the positive
    exponential convention. For spacing in seconds, results are in Hz.
    ``numpy.angle`` supplies the signed principal phase, so the exact negative
    Nyquist pole is represented as positive ``0.5 / sample_spacing``. No
    automatic rank or resolution is inferred.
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
