"""Private PSD evaluation for explicit stationary real AR candidates."""

from __future__ import annotations

from fractions import Fraction

import numpy as np


def _ar_psd_candidate(
    ar_coefficients: np.ndarray | list[float],
    innovation_variance: float,
    sample_rate: float,
    frequencies: np.ndarray | list[float],
) -> np.ndarray:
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
    if (
        not np.isreal(innovation_variance)
        or not np.isfinite(innovation_variance)
        or innovation_variance <= 0
    ):
        raise ValueError("innovation variance must be finite and positive")
    if not np.isreal(sample_rate) or not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample rate must be finite and positive")
    if not np.all(np.isfinite(f)):
        raise ValueError("frequencies must be a finite real 1-D array")
    if np.any(f < 0):
        raise ValueError("frequencies must lie between zero and Nyquist")
    # Compare in original units: fs / 2 can round onto an adjacent
    # subnormal float, misclassifying both the band and Nyquist endpoint.
    above_nyquist = (f > 0) & (f > sample_rate - f)
    if np.any(above_nyquist):
        raise ValueError("frequencies must lie between zero and Nyquist")
    # Trailing zero predictor coefficients do not change the model order or
    # transfer function; remove them before selecting stability validation.
    effective_size = phi.size
    while effective_size and phi[effective_size - 1] == 0:
        effective_size -= 1
    phi = phi[:effective_size]
    if phi.size:
        # Scale the polynomial before finding roots. Root locations are
        # invariant under coefficient scaling, while the unscaled companion
        # matrix can overflow for valid finite coefficients near float limits.
        if phi.size == 2:
            # Jury's strict second-order conditions, evaluated exactly for
            # the supplied binary64 values to preserve tiny positive margins.
            p1, p2 = (Fraction.from_float(float(value)) for value in phi)
            stationary = abs(p2) < 1 and 1 - p1 - p2 > 0 and 1 + p1 - p2 > 0
        else:
            polynomial = np.r_[1.0, -phi]
            scale = np.max(np.abs(polynomial))
            inverse_roots = np.roots(polynomial / scale)
            stationary = bool(
                np.all(np.isfinite(inverse_roots)) and np.all(np.abs(inverse_roots) < 1)
            )
        if not stationary:
            raise ValueError("AR candidate must be stationary")
    if phi.size:
        lags = np.arange(1, phi.size + 1, dtype=float)
        normalized_frequency = f / sample_rate
        response = np.exp(-2j * np.pi * normalized_frequency[:, None] * lags) @ phi
    else:
        response = np.zeros(f.shape, dtype=complex)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        # Form the transfer magnitude in log space to avoid both squaring a
        # tiny denominator and prematurely underflowing variance / fs.
        transfer_magnitude = np.abs(1 - response)
        nyquist_mask = (f > 0) & (f == sample_rate - f)
        if phi.size == 2 and np.any((f == 0) | nyquist_mask):
            p1, p2 = (Fraction.from_float(float(value)) for value in phi)
            transfer_magnitude[f == 0] = float(1 - p1 - p2)
            transfer_magnitude[nyquist_mask] = float(1 + p1 - p2)
        log_density = (
            np.log(innovation_variance)
            - np.log(sample_rate)
            - 2 * np.log(transfer_magnitude)
        )
        interior_mask = (f > 0) & (f < sample_rate - f)
        log_density[interior_mask] += np.log(2.0)
        density = np.exp(log_density)
    if not np.all(np.isfinite(density)):
        raise ValueError("AR candidate PSD is not finite on the requested grid")
    return density
