"""Internal partial and multiple coherence calculations for CSD Gram blocks."""

from __future__ import annotations

import numpy as np


def _validate_gram(gram: np.ndarray) -> np.ndarray:
    """Validate a finite Hermitian positive definite CSD Gram matrix."""
    matrix = np.asarray(gram, dtype=np.complex128)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 2:
        raise ValueError("gram must be a square matrix with at least two channels")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("gram must contain only finite values")
    if not np.allclose(matrix, matrix.conj().T, rtol=1e-12, atol=1e-14):
        raise ValueError("gram must be Hermitian")
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError("gram must be positive definite; degenerate blocks unsupported") from exc
    return matrix


def partial_coherence(gram: np.ndarray, x: int, y: int, controls: tuple[int, ...]) -> float:
    """Squared partial coherence of x and y conditional on controls.

    ``gram[i,j]`` is mean(conj(channel_i) * channel_j) over common segments.
    The finite, positive definite Gram block is expected to have common units.
    """
    matrix = _validate_gram(gram)
    if x == y or len(set((x, y, *controls))) != 2 + len(controls):
        raise ValueError("x, y, and controls must be distinct channels")
    if min((x, y, *controls), default=0) < 0 or max((x, y, *controls), default=0) >= len(matrix):
        raise ValueError("channel index out of range")
    keep = [x, y, *controls]
    block = matrix[np.ix_(keep, keep)]
    precision = np.linalg.inv(block)
    return float(abs(precision[0, 1]) ** 2 / (precision[0, 0].real * precision[1, 1].real))


def multiple_coherence(gram: np.ndarray, target: int, predictors: tuple[int, ...]) -> float:
    """Squared multiple coherence of target explained by predictors."""
    matrix = _validate_gram(gram)
    if not predictors or target in predictors or len(set((target, *predictors))) != 1 + len(predictors):
        raise ValueError("target and nonempty predictors must be distinct channels")
    if min((target, *predictors)) < 0 or max((target, *predictors)) >= len(matrix):
        raise ValueError("channel index out of range")
    ids = [target, *predictors]
    block = matrix[np.ix_(ids, ids)]
    beta = np.linalg.solve(block[1:, 1:], block[1:, 0])
    return float(np.real(np.vdot(block[1:, 0], beta) / block[0, 0].real))
