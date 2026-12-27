"""Internal partial and multiple coherence calculations for CSD Gram blocks."""

from __future__ import annotations

import numpy as np


def _indices(size: int, values: tuple[int, ...]) -> None:
    if any(
        not isinstance(i, (int, np.integer)) or isinstance(i, (bool, np.bool_))
        for i in values
    ):
        raise ValueError("channel indices must be integers")
    if any(i < 0 or i >= size for i in values):
        raise ValueError("channel index out of range")


def _bounded(result: float, label: str) -> float:
    if not np.isfinite(result) or result < -1e-12 or result > 1 + 1e-12:
        raise ValueError(f"{label} is outside [0, 1]")
    return min(1.0, max(0.0, result))


def _validate_gram(gram: np.ndarray) -> np.ndarray:
    """Validate a finite Hermitian positive definite CSD Gram matrix."""
    matrix = np.asarray(gram, dtype=np.complex128)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 2:
        raise ValueError("gram must be a square matrix with at least two channels")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("gram must contain only finite values")
    scale = float(max(np.max(np.abs(matrix.real)), np.max(np.abs(matrix.imag))))
    if scale == 0:
        raise ValueError(
            "gram must be positive definite; degenerate blocks unsupported"
        )
    normalized = np.empty(matrix.shape, dtype=np.complex128)
    normalized.real = matrix.real / scale
    normalized.imag = matrix.imag / scale
    tol = 64 * np.finfo(float).eps * max(1, matrix.shape[0])
    if (
        max(
            np.max(np.abs((normalized - normalized.conj().T).real)),
            np.max(np.abs((normalized - normalized.conj().T).imag)),
        )
        > tol
    ):
        raise ValueError("gram must be Hermitian")
    matrix = np.asarray((normalized + normalized.conj().T) * 0.5, dtype=np.complex128)
    # Reject blocks whose smallest eigenvalue is indistinguishable from
    # roundoff after scale normalization; this is a numerical rank rule.
    try:
        eigenvalues = np.linalg.eigvalsh(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "gram must be positive definite; degenerate blocks unsupported"
        ) from exc
    if eigenvalues[0] <= tol * max(1.0, abs(eigenvalues[-1])):
        raise ValueError(
            "gram must be numerically positive definite; degenerate blocks unsupported"
        )
    return matrix


def partial_coherence(
    gram: np.ndarray, x: int, y: int, controls: tuple[int, ...]
) -> float:
    """Squared partial coherence conditional on ``controls``.

    ``gram[i,j]`` is mean(conj(channel_i) * channel_j) over common segments.
    The caller must form it with common segments and windows, and equivalent
    channel units. The full Gram must be numerically positive definite: its
    normalized smallest eigenvalue must exceed the roundoff rank cutoff.
    """
    matrix = _validate_gram(gram)
    ids = (x, y, *controls)
    _indices(len(matrix), ids)
    if x == y or len(set(ids)) != len(ids):
        raise ValueError("x, y, and controls must be distinct channels")
    keep = [x, y, *controls]
    block = matrix[np.ix_(keep, keep)]
    diagonal = np.sqrt(np.diag(block).real)
    block = block / diagonal[:, None] / diagonal[None, :]
    try:
        precision = np.linalg.solve(block, np.eye(len(block)))
    except np.linalg.LinAlgError as exc:
        raise ValueError("gram block is numerically singular") from exc
    result = (precision[0, 1].real ** 2 + precision[0, 1].imag ** 2) / (
        precision[0, 0].real * precision[1, 1].real
    )
    return _bounded(float(result), "partial coherence")


def multiple_coherence(
    gram: np.ndarray, target: int, predictors: tuple[int, ...]
) -> float:
    """Squared coherence of target explained by predictors.

    The conjugate-first Gram is ``mean(conj(channel_i) * channel_j)`` from
    common segments and windows with equivalent channel units. The full Gram
    must pass the normalized numerical positive-definiteness cutoff, which
    rejects rank deficiency and eigenvalues indistinguishable from roundoff.
    """
    matrix = _validate_gram(gram)
    ids = (target, *predictors)
    _indices(len(matrix), ids)
    if not predictors or target in predictors or len(set(ids)) != len(ids):
        raise ValueError("target and nonempty predictors must be distinct channels")
    block = matrix[np.ix_(ids, ids)]
    diagonal = np.sqrt(np.diag(block).real)
    block = block / diagonal[:, None] / diagonal[None, :]
    try:
        beta = np.linalg.solve(block[1:, 1:], block[1:, 0])
    except np.linalg.LinAlgError as exc:
        raise ValueError("gram block is numerically singular") from exc
    result = float(np.real(np.vdot(block[1:, 0], beta)))
    return _bounded(result, "multiple coherence")
