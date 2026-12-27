"""Private experimental multichannel Wiener regression candidate."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _mean_psd_hermitian_gram(
    witnesses: ArrayLike,
    target: ArrayLike,
    *,
    ridge: float = 0.0,
    rcond: float = 1e-12,
) -> NDArray[np.complex128]:
    """Return coefficients fitted from common-window complex observations.

    Inputs have shapes (windows, samples, channels) and (windows, samples).
    The returned complex coefficient vector has shape ``(channels,)`` and
    maps witness values to target values as ``prediction = witnesses @ h``.
    Thus each coefficient carries target-unit / witness-unit scaling; inputs
    are not converted or normalized by physical units.
    This is pooled zero-lag regression: the objective is the mean across
    windows of each window's sample SSE, ``sum_w(sum_s |Xh-y|²)/n_windows``.
    Internally each window is scaled by ``1/sqrt(n_windows)``; ridge λ is the
    penalty in that SSE/window objective plus ``ridge*||h||²``. In unregularized
    mode only, SVD discards singular values at or below
    ``rcond * largest_singular_value`` and requires full column rank. Ridge
    retains all singular modes and permits underdetermined inputs. Non-finite numerical intermediates,
    outputs, or unsupported magnitudes raise ValueError/FloatingPointError.
    """
    x = np.asarray(witnesses, dtype=np.complex128)
    y = np.asarray(target, dtype=np.complex128)
    if x.ndim != 3 or y.ndim != 2 or x.shape[:2] != y.shape:
        raise ValueError(
            "expected witnesses (windows, samples, channels) and matching target"
        )
    if x.shape[0] == 0 or x.shape[1] == 0 or x.shape[2] == 0:
        raise ValueError("windows, samples, and channels must be non-empty")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("inputs must be finite")
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError("ridge must be finite and non-negative")
    if not np.isfinite(rcond) or rcond < 0:
        raise ValueError("rcond must be finite and non-negative")
    scale = np.sqrt(x.shape[0])
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        a = (x / scale).reshape(-1, x.shape[2])
        b = (y / scale).reshape(-1)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise FloatingPointError("scaled observations are not finite")
    u, singular, vh = np.linalg.svd(a, full_matrices=False)
    if not np.isfinite(singular).all():
        raise FloatingPointError("SVD returned non-finite singular values")
    if ridge:
        root_ridge = np.sqrt(ridge)
        hypot = np.hypot(singular, root_ridge)
        filt = (singular / hypot) / hypot
    else:
        cutoff = rcond * singular[0]
        if singular.size < x.shape[2] or np.any(singular <= cutoff):
            raise np.linalg.LinAlgError(
                "observation matrix is rank deficient under rcond"
            )
        filt = 1.0 / singular
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        result = vh.conj().T @ (filt * (u.conj().T @ b))
    if not np.isfinite(result).all():
        raise FloatingPointError("regression produced non-finite coefficients")
    return result
