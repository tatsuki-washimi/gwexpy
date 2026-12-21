"""Private equal-weight multitaper PSD candidate for real sampled arrays."""

from __future__ import annotations

import operator

import numpy as np
from scipy.signal.windows import dpss


def multitaper_psd_candidate(
    data: np.ndarray,
    *,
    fs: float,
    NW: float,
    K: int,
    nfft: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate a one-sided density PSD using equally weighted DPSS tapers.

    Input is a finite, real, one-dimensional regularly sampled sequence. Each
    tapered periodogram is ``abs(rfft(x * taper))**2 / (fs * sum(taper**2))``;
    the K periodograms are averaged equally. Interior positive-frequency bins
    are doubled, while DC and (for even ``nfft``) Nyquist are not. Odd ``nfft``
    has no Nyquist bin. Zero padding changes frequency-grid spacing only.

    Memory is O(K*N + K*nfft) for SciPy's DPSS bank and the batched tapered
    FFT respectively; callers should account for both allocations.
    No adaptive or mixed weighting is applied.
    """
    x = np.asarray(data)
    if x.ndim != 1 or x.size < 2:
        raise ValueError("data must be a one-dimensional array with at least 2 samples")
    if np.iscomplexobj(x):
        raise ValueError("data must be real")
    if not np.all(np.isfinite(x)):
        raise ValueError("data must contain only finite values")
    fs = float(fs)
    NW = float(NW)
    try:
        K = operator.index(K)
    except TypeError as exc:
        raise ValueError("K must be an integer") from exc
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs must be finite and positive")
    if not np.isfinite(NW) or NW <= 0 or NW >= x.size / 2:
        raise ValueError("NW must satisfy 0 < NW < len(data)/2")
    if K < 1 or K > x.size:
        raise ValueError("K must be between 1 and len(data)")
    if nfft is None:
        nfft = x.size
    try:
        nfft = operator.index(nfft)
    except TypeError as exc:
        raise ValueError("nfft must be an integer") from exc
    if nfft < x.size:
        raise ValueError("nfft must be at least len(data)")

    tapers = dpss(x.size, NW, Kmax=K, sym=False)
    scale = fs * np.sum(tapers * tapers, axis=-1)
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError("taper normalization must be finite and positive")
    transforms = np.fft.rfft(tapers * x[np.newaxis, :], n=nfft, axis=-1)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        # Normalize before squaring to retain representable small densities.
        normalized = np.abs(transforms) / np.sqrt(scale[:, np.newaxis])
        if nfft % 2 == 0:
            normalized[:, 1:-1] *= np.sqrt(2.0)
        else:
            normalized[:, 1:] *= np.sqrt(2.0)
        # Scale each bin before summing so finite per-taper powers cannot
        # overflow merely because their sum is larger than float64.
        peak = np.max(normalized, axis=0)
        psd = np.zeros(peak.shape, dtype=float)
        nonzero = peak > 0
        relative = normalized[:, nonzero] / peak[nonzero]
        weighted_rms = np.sqrt(np.mean(relative**2, axis=0))
        # Apply the bounded taper average before squaring the magnitude. The
        # final mean can be finite even when peak**2 is not representable.
        psd[nonzero] = (peak[nonzero] * weighted_rms) ** 2
    if not np.all(np.isfinite(psd)):
        raise ValueError("multitaper PSD is not finite")
    frequencies = (np.arange(nfft // 2 + 1, dtype=float) / nfft) * fs
    if np.any(np.diff(frequencies) <= 0):
        raise ValueError("frequency grid is not representable at this sample rate")
    return frequencies, psd
