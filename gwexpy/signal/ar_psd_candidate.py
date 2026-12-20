"""Private PSD evaluation for explicit stationary real AR candidates."""

from __future__ import annotations

import numpy as np


def _ar_psd_candidate(ar_coefficients, innovation_variance, sample_rate, frequencies):
    """Evaluate the one-sided PSD of an explicit real AR model.

    The model is ``x[t] = sum(phi[k-1] * x[t-k]) + e[t]`` with
    white-noise variance ``innovation_variance``. Frequencies are in Hz;
    density uses the standard one-sided convention (interior frequencies
    doubled, DC and Nyquist not doubled). An empty coefficient array is the
    order-zero white-noise model.
    """
    raw_phi = np.asarray(ar_coefficients)
    raw_f = np.asarray(frequencies)
    if raw_phi.ndim != 1 or not np.isrealobj(raw_phi):
        raise ValueError("AR coefficients must be a finite real 1-D array")
    if raw_f.ndim != 1 or not np.isrealobj(raw_f):
        raise ValueError("frequencies must be a finite real 1-D array")
    phi = raw_phi.astype(float, copy=False)
    f = raw_f.astype(float, copy=False)
    if not np.all(np.isfinite(phi)):
        raise ValueError("AR coefficients must be a finite real 1-D array")
    if not np.isreal(innovation_variance) or not np.isfinite(innovation_variance) or innovation_variance <= 0:
        raise ValueError("innovation variance must be finite and positive")
    if not np.isreal(sample_rate) or not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample rate must be finite and positive")
    if not np.all(np.isfinite(f)):
        raise ValueError("frequencies must be a finite real 1-D array")
    if np.any(f < 0) or np.any(f > sample_rate / 2):
        raise ValueError("frequencies must lie between zero and Nyquist")
    if phi.size and np.any(np.abs(np.roots(np.r_[-phi[::-1], 1.0])) <= 1):
        raise ValueError("AR candidate must be stationary")
    if phi.size:
        lags = np.arange(1, phi.size + 1, dtype=float)
        response = np.exp(-2j * np.pi * (f[:, None] / sample_rate) * lags) @ phi
        denominator = np.abs(1 - response) ** 2
    else:
        denominator = np.ones(f.shape)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        density = innovation_variance / sample_rate / denominator
        density[(f > 0) & (f < sample_rate / 2)] *= 2
    if not np.all(np.isfinite(density)):
        raise ValueError("AR candidate PSD is not finite on the requested grid")
    return density
