"""Private fixed-rank matrix-pencil prototype for uniformly sampled data."""

from __future__ import annotations

import numpy as np


def _matrix_pencil_candidate(
    samples: np.ndarray, *, dt: float, rank: int, pencil_width: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate damped modes and reconstruct a finite 1-D sample vector.

    Returns continuous-time exponents, complex amplitudes at sample zero, and
    the direct reconstruction, in the eigensolver's unspecified pole order.
    The principal complex logarithm is used, so oscillation frequencies are
    represented on its principal branch (within the sampled Nyquist interval).
    Poles inside, on, or outside the unit circle represent damped, undamped,
    or growing modes respectively; all are retained without stability filtering.
    Amplitudes are obtained by least squares against all supplied samples, with
    NumPy's explicit ``rcond=None`` rank policy. No automatic model-rank choice
    or uncertainty estimate is made.
    """
    y = np.asarray(samples, dtype=np.complex128)
    if y.ndim != 1 or y.size < 3 or not np.all(np.isfinite(y)):
        raise ValueError("samples must be a finite one-dimensional vector")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    if not isinstance(rank, int) or rank < 1:
        raise ValueError("rank must be a positive integer")
    if not isinstance(pencil_width, int) or not rank <= pencil_width < y.size - rank:
        raise ValueError("pencil_width must satisfy rank <= width < n - rank")

    rows = y.size - pencil_width
    h0 = np.empty((rows, pencil_width), dtype=np.complex128)
    h1 = np.empty_like(h0)
    for j in range(pencil_width):
        h0[:, j] = y[j : j + rows]
        h1[:, j] = y[j + 1 : j + rows + 1]
    u, singular, vh = np.linalg.svd(h0, full_matrices=False)
    if singular.size < rank or singular[rank - 1] <= np.finfo(float).eps * singular[0]:
        raise ValueError("Hankel matrix is rank deficient for requested rank")
    ur, vr = u[:, :rank], vh[:rank].conj().T
    # Normalize the shifted Hankel matrix before projection. For very small
    # but representable records, dividing by tiny singular values after the
    # matrix products can overflow even though the reduced pencil is O(1).
    scale = np.max(np.abs(y))
    y_scaled = y.real / scale + 1j * (y.imag / scale)
    h1_scaled = np.empty_like(h1)
    for j in range(pencil_width):
        h1_scaled[:, j] = y_scaled[j + 1 : j + rows + 1]
    normalized_h1 = h1_scaled
    normalized_singular = singular / scale
    reduced = (ur.conj().T @ normalized_h1 @ vr) / normalized_singular[:rank][None, :]
    poles = np.linalg.eigvals(reduced)
    if not np.all(np.isfinite(poles)) or np.any(poles == 0):
        raise ValueError("pencil poles must be finite and nonzero")
    exponents = np.log(poles) / dt
    with np.errstate(over="ignore", invalid="ignore"):
        vandermonde = poles[None, :] ** np.arange(y.size)[:, None]
    if not np.all(np.isfinite(vandermonde)):
        raise ValueError("growing poles produce a non-finite amplitude matrix")
    amplitudes, *_ = np.linalg.lstsq(vandermonde, y, rcond=None)
    reconstruction = vandermonde @ amplitudes
    if not np.all(np.isfinite(exponents)) or not np.all(np.isfinite(amplitudes)):
        raise ValueError("estimated exponents and amplitudes must be finite")
    if not np.all(np.isfinite(reconstruction)):
        raise ValueError("reconstruction must be finite")
    return exponents, amplitudes, reconstruction
