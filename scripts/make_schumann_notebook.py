"""Generate Schumann resonance analysis tutorial notebooks (EN + JA).

Usage:
    python scripts/make_schumann_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def make_nb(cells: list[tuple[str, str]]) -> dict:
    """Build a minimal nbformat v4 notebook from a list of (cell_type, source) tuples."""
    nb_cells = []
    for i, (ctype, src) in enumerate(cells):
        src = src.strip("\n")
        if ctype == "markdown":
            nb_cells.append(
                {
                    "cell_type": "markdown",
                    "id": f"cell-{i}",
                    "metadata": {},
                    "source": src,
                }
            )
        else:
            nb_cells.append(
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "id": f"cell-{i}",
                    "metadata": {},
                    "outputs": [],
                    "source": src,
                }
            )
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11.0",
            },
        },
        "cells": nb_cells,
    }


# ---------------------------------------------------------------------------
# English cells
# ---------------------------------------------------------------------------

EN_CELLS: list[tuple[str, str]] = [
    # ── Title ──────────────────────────────────────────────────────────────
    (
        "markdown",
        """\
# Schumann Resonance Analysis in GW Detectors

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tatsuki-washimi/gwexpy/blob/main/docs/web/en/user_guide/tutorials/case_schumann_resonance.ipynb)

**Schumann resonances** are global electromagnetic resonances excited by lightning
discharges in the Earth–ionosphere cavity.  They appear as narrow spectral peaks at
approximately 7.83, 14.3, 20.8, and 26.4 Hz — squarely in the sensitive band of
second-generation gravitational-wave detectors such as KAGRA.

This notebook demonstrates an end-to-end characterisation workflow using gwexpy:

1. **Bootstrap PSD** (`bootstrap_spectrogram`) — robust spectral estimation with
   asymmetric confidence intervals
2. **Lorentzian Q-factor fit** (`fit_series` + `lorentzian_q`) — measure resonance
   frequency, quality factor, and amplitude of each mode
3. **Covariance structure** (`BifrequencyMap`) — visualise inter-bin correlations
   returned by the bootstrap; used automatically for GLS fitting
4. **Temporal tracking** — monitor mode amplitude over the observation window

> **Prerequisites**:
> - [Spectrogram basics](intro_spectrogram.ipynb)
> - [Advanced Fitting](advanced_fitting.ipynb)
> - [Bootstrap PSD & GLS Fitting](case_bootstrap_gls_fitting.ipynb)
""",
    ),
    # ── Setup ──────────────────────────────────────────────────────────────
    ("markdown", "## Setup"),
    (
        "code",
        """\
# ruff: noqa: I001
import matplotlib.pyplot as plt
import numpy as np
from astropy import units as u

from gwexpy.fitting import fit_series
from gwexpy.fitting.models import lorentzian_q
from gwexpy.frequencyseries import BifrequencyMap  # noqa: F401 (shown for clarity)
from gwexpy.spectral import bootstrap_spectrogram
from gwexpy.timeseries import TimeSeries
""",
    ),
    # ── Mock data ──────────────────────────────────────────────────────────
    (
        "markdown",
        """\
## 1. Mock Data: Magnetometer with Schumann Resonances

We simulate a single-axis magnetometer (ELF band) measuring Earth's background
electromagnetic field.  The four Schumann resonances are generated as **narrowband
noise with Lorentzian spectral shape** (characterised by frequency and Q-factor),
superimposed on a broadband noise floor.

| Mode | Frequency | Q | Peak ASD |
|------|-----------|---|----------|
| SR1  | 7.83 Hz   | 5.0 | 4.0 nT/√Hz |
| SR2  | 14.3 Hz   | 4.5 | 2.5 nT/√Hz |
| SR3  | 20.8 Hz   | 4.0 | 1.5 nT/√Hz |
| SR4  | 26.4 Hz   | 3.5 | 1.0 nT/√Hz |
""",
    ),
    (
        "code",
        """\
rng = np.random.default_rng(42)
fs = 512        # sample rate [Hz]
T  = 300.0      # duration [s]
n  = int(fs * T)

# Schumann resonance parameters (Earth-ionosphere cavity modes)
SR_FREQS = [7.83, 14.3, 20.8, 26.4]   # Hz — first 4 modes
SR_Q     = [5.0,  4.5,  4.0,  3.5]    # quality factors
SR_AMP   = [4.0,  2.5,  1.5,  1.0]    # peak ASD [nT/√Hz]
NOISE_FLOOR = 0.3                       # broadband floor [nT/√Hz]

# ── Frequency-domain synthesis ──────────────────────────────────────────────
f = np.fft.rfftfreq(n, d=1.0 / fs)   # one-sided frequency axis [Hz]

# Build target ASD [nT/√Hz] as sum of Lorentzians + floor
asd_target = np.full_like(f, NOISE_FLOOR)
for f0, q, A in zip(SR_FREQS, SR_Q, SR_AMP):
    gamma = f0 / (2.0 * q)            # half-width at half-maximum [Hz]
    asd_target += A * gamma / np.sqrt((f - f0) ** 2 + gamma ** 2)

# Convert ASD to rfft amplitudes so that Welch PSD ≈ asd_target²
# For one-sided PSD: S(f) = 2·|X[k]|² / (N·fs)  ⟹  |X[k]| = asd·√(N·fs/2)
amp = asd_target * np.sqrt(n * fs / 2.0)
amp[0] = 0.0  # zero DC component

Z = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) / np.sqrt(2)
x = np.fft.irfft(amp * Z, n=n)

mag = TimeSeries(x, dt=1.0 / fs, unit=u.nT,
                 name="K1:PEM-MAG_EXV_EAST_X_DQ", t0=0)
print(f"Duration: {T:.0f} s | fs: {fs} Hz | N: {n:,}")
""",
    ),
    # ── Time-domain waveform ───────────────────────────────────────────────
    (
        "markdown",
        """\
### Synthetic magnetometer waveform in the time domain (first 2 seconds)

The figure shows the first 2 s of the seeded synthetic series `mag`
generated above. It shows the waveform amplitude and short-time fluctuations
before spectral estimation. The following amplitude spectral density (ASD)
plot shows the resonance peaks in frequency.
""",
    ),
    (
        "code",
        """\
# Opening 2 s of the seeded synthetic series (before spectral estimation)
preview_seconds = 2.0
n_preview = int(round(preview_seconds * fs))
t_preview = np.arange(n_preview) / fs

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(t_preview, mag.value[:n_preview], lw=0.8, color='steelblue')
ax.set_xlim(0, preview_seconds)
ax.set_xlabel('Relative time [s]')
ax.set_ylabel('Magnetic field [nT]')
ax.set_title('Synthetic magnetometer waveform (first 2 s)')
plt.tight_layout()
plt.show()
""",
    ),
    # ── Quick-look ASD ─────────────────────────────────────────────────────
    (
        "code",
        """\
# Quick-look ASD — verify Schumann peaks are present
fig, ax = plt.subplots(figsize=(10, 4))
asd_raw = mag.asd(fftlength=16.0, overlap=8.0)
ax.semilogy(asd_raw.frequencies.value, asd_raw.value, lw=0.8,
            color='steelblue', label='Single ASD estimate (16 s FFT)')

for f0, lab in zip(SR_FREQS, ['SR1', 'SR2', 'SR3', 'SR4']):
    ax.axvline(f0, color='red', ls='--', lw=0.8, alpha=0.7)
    ax.text(f0 + 0.15, 0.35, lab, color='red', fontsize=8)

ax.set_xlim(4, 35)
ax.set_xlabel('Frequency [Hz]')
ax.set_ylabel('ASD [nT/√Hz]')
ax.set_title('Magnetometer ASD — four Schumann resonance peaks visible')
ax.legend()
plt.tight_layout()
plt.show()
""",
    ),
    # ── Bootstrap PSD ──────────────────────────────────────────────────────
    (
        "markdown",
        """\
## 2. Bootstrap PSD Estimation

`bootstrap_spectrogram` resamples the spectrogram's time columns to produce a
**robust PSD estimate** (median or mean) together with asymmetric confidence
intervals.  When `return_map=True` it also returns the **covariance `BifrequencyMap`**
`cov_map(f1, f2)` — a 2-D matrix quantifying correlations between frequency bins,
which is used in the GLS fitting step.
""",
    ),
    (
        "code",
        """\
# Compute spectrogram: 16 s FFT segments, 50 % Hann-window overlap
spec = mag.spectrogram2(fftlength=16.0, overlap=8.0, window='hann')
print(f"Spectrogram shape: {spec.shape}  (n_times × n_freqs)")

# Bootstrap resampling — returns (PSD, covariance BifrequencyMap)
# bootstrap_spectrogram draws its resampling indices from NumPy's global RNG
# (the local `rng` above does not reach it), so seed it for a reproducible result.
np.random.seed(42)
psd_boot, cov_map = bootstrap_spectrogram(
    spec,
    n_boot=500,
    method='median',
    ci=0.68,
    fftlength=16.0,
    overlap=8.0,
    return_map=True,
    ignore_nan=True,
)
print(f"Bootstrap PSD shape : {psd_boot.shape}")
print(f"Covariance map shape: {cov_map.shape}  ← BifrequencyMap(f1, f2)")
""",
    ),
    (
        "code",
        """\
# Plot bootstrap PSD with 1-σ confidence band derived from cov_map diagonal
fig, ax = plt.subplots(figsize=(10, 4))

f_psd = psd_boot.frequencies.value
y_psd = psd_boot.value

# Diagonal of covariance = variance per frequency bin
diag = cov_map.diagonal(method='mean')
y_var = np.interp(f_psd, diag.frequencies.value, np.abs(diag.value))
y_lo = np.sqrt(np.maximum(y_psd - np.sqrt(y_var), 1e-12))
y_hi = np.sqrt(y_psd + np.sqrt(y_var))

ax.semilogy(f_psd, np.sqrt(y_psd), lw=1.5, color='steelblue',
            label='Bootstrap median ASD')
ax.fill_between(f_psd, y_lo, y_hi, alpha=0.25, color='steelblue', label='±1σ')

for f0 in SR_FREQS:
    ax.axvline(f0, color='red', ls='--', lw=0.7, alpha=0.6)

ax.set_xlim(4, 35)
ax.set_xlabel('Frequency [Hz]')
ax.set_ylabel('ASD [nT/√Hz]')
ax.set_title('Bootstrap PSD — median ± 1σ confidence band')
ax.legend()
plt.tight_layout()
plt.show()
""",
    ),
    # ── Lorentzian fitting ─────────────────────────────────────────────────
    (
        "markdown",
        """\
## 3. Lorentzian Q-Factor Fitting

Each Schumann mode is modelled as a **Lorentzian peak** parameterised by Q-factor:

$$S(f) = \\frac{A\\,\\gamma^2}{(f - f_0)^2 + \\gamma^2}, \\quad \\gamma = \\frac{f_0}{2Q}$$

`fit_series` minimises a **Generalised Least Squares** (GLS) cost by passing the
covariance BifrequencyMap directly via `cov=cov_map`.  This accounts for
correlations between overlapping FFT segments and gives correct parameter
uncertainties.
""",
    ),
    (
        "code",
        """\
# Fit each Schumann mode independently in a dedicated frequency window
fit_ranges = [(6.0, 10.5), (11.5, 17.5), (17.5, 24.5), (23.0, 30.5)]

fit_results = []
for i, (f0, q0, A0, (flo, fhi)) in enumerate(
        zip(SR_FREQS, SR_Q, SR_AMP, fit_ranges)):
    result = fit_series(
        psd_boot,
        lorentzian_q,
        x_range=(flo, fhi),
        cov=cov_map,
        p0={'A': A0 ** 2, 'x0': f0, 'Q': q0},
        limits={'A': (0, 500), 'x0': (flo, fhi), 'Q': (1.0, 100.0)},
    )
    fit_results.append(result)
    p, e = result.params, result.errors
    print(
        f"SR{i + 1}: f0 = {p['x0']:.3f} ± {e['x0']:.3f} Hz  |"
        f"  Q = {p['Q']:.2f} ± {e['Q']:.2f}  |"
        f"  A = {p['A']:.4f} ± {e['A']:.4f} nT²/Hz"
    )
""",
    ),
    (
        "code",
        """\
# Plot fitted Lorentzians over the bootstrap PSD
fig, axes = plt.subplots(1, 4, figsize=(15, 4))
colors = ['steelblue', 'darkorange', 'seagreen', 'crimson']
plot_ranges = [(5.5, 11.0), (11.5, 17.5), (17.5, 24.5), (22.5, 30.5)]
labels = ['SR1 (7.83 Hz)', 'SR2 (14.3 Hz)', 'SR3 (20.8 Hz)', 'SR4 (26.4 Hz)']

for ax, result, fr, color, label in zip(axes, fit_results, plot_ranges, colors, labels):
    psd_crop = psd_boot.crop(*fr)
    f_crop = psd_crop.frequencies.value
    y_crop = psd_crop.value

    ax.semilogy(f_crop, y_crop, '.', color=color, ms=2.5, label='Bootstrap PSD')

    f_fine = np.linspace(*fr, 300)
    ax.semilogy(f_fine, lorentzian_q(f_fine, **result.params),
                'k-', lw=1.5, label='Lorentzian fit')

    p = result.params
    ax.set_title(f"{label}\\nf₀={p['x0']:.3f} Hz, Q={p['Q']:.2f}", fontsize=9)
    ax.set_xlabel('Frequency [Hz]')
    ax.legend(fontsize=7)

axes[0].set_ylabel('PSD [nT²/Hz]')
plt.suptitle('GLS Lorentzian fits to Schumann resonance modes (cov_map used)', y=1.01)
plt.tight_layout()
plt.show()
""",
    ),
    # ── BifrequencyMap ─────────────────────────────────────────────────────
    (
        "markdown",
        """\
## 4. Covariance Structure via BifrequencyMap

The bootstrap covariance map `cov_map(f1, f2)` returned by `bootstrap_spectrogram`
encodes **how strongly spectral estimates at different frequencies are correlated**.
For magnetometer data with narrow resonances, we expect:

- **High covariance along the diagonal** (`f1 ≈ f2`) at each resonance frequency
  → adjacent bins share correlated noise from overlapping FFT windows.
- **Off-diagonal structure** near resonances → the peak broadens beyond one bin.

`BifrequencyMap` methods used here:
- `.diagonal(method='mean')` — returns the variance profile (diagonal of the matrix)
- `.get_slice(at=f0, axis='f1')` — returns a 1-D covariance slice at fixed f1
""",
    ),
    (
        "code",
        """\
from matplotlib.colors import LogNorm

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# ── Left: 2-D covariance map (4–35 Hz sub-region) ─────────────────────────
f_lo, f_hi = 4.0, 35.0
f_vals = cov_map.frequency1.value
mask = (f_vals >= f_lo) & (f_vals <= f_hi)
cov_sub = np.abs(cov_map.value[np.ix_(mask, mask)])
f_sub   = f_vals[mask]

im = axes[0].pcolormesh(f_sub, f_sub, cov_sub,
                         norm=LogNorm(vmin=cov_sub[cov_sub > 0].min(), vmax=cov_sub.max()),
                         cmap='inferno', shading='auto')
fig.colorbar(im, ax=axes[0], label='|Covariance| [nT⁴/Hz²]')

for f0 in SR_FREQS:
    axes[0].axvline(f0, color='cyan', lw=0.6, ls='--')
    axes[0].axhline(f0, color='cyan', lw=0.6, ls='--')

axes[0].set_xlabel('f₁ [Hz]')
axes[0].set_ylabel('f₂ [Hz]')
axes[0].set_title('Bootstrap Covariance Map (4–35 Hz)')

# ── Right: diagonal = variance per bin ────────────────────────────────────
diag = cov_map.diagonal(method='mean')
f_d = diag.frequencies.value
m_d = (f_d >= f_lo) & (f_d <= f_hi)
axes[1].semilogy(f_d[m_d], np.abs(diag.value[m_d]), lw=1.2, color='steelblue')

for f0 in SR_FREQS:
    axes[1].axvline(f0, color='red', ls='--', lw=0.7)

axes[1].set_xlim(f_lo, f_hi)
axes[1].set_xlabel('Frequency [Hz]')
axes[1].set_ylabel('Diagonal variance [nT⁴/Hz²]')
axes[1].set_title('Diagonal of Covariance Map (≈ PSD² / N_bootstrap)')

plt.tight_layout()
plt.show()
""",
    ),
    (
        "code",
        """\
# Covariance slice at SR1 (7.83 Hz) — shows spectral width of the resonance
cov_slice = cov_map.get_slice(at=7.83, axis='f1')
f_sl = cov_slice.frequencies.value
m_sl = (f_sl >= f_lo) & (f_sl <= f_hi)

fig, ax = plt.subplots(figsize=(10, 4))
ax.semilogy(f_sl[m_sl], np.abs(cov_slice.value[m_sl]), lw=1.2, color='darkorange')
ax.axvline(7.83, color='red', ls='--', lw=1, label='SR1 (7.83 Hz)')
for f0 in SR_FREQS[1:]:
    ax.axvline(f0, color='gray', ls=':', lw=0.7)

ax.set_xlim(f_lo, f_hi)
ax.set_xlabel('Frequency f₂ [Hz]')
ax.set_ylabel('|Cov(f₁=7.83 Hz, f₂)| [nT⁴/Hz²]')
ax.set_title('Covariance slice at SR1 — peak width reflects resonance bandwidth')
ax.legend()
plt.tight_layout()
plt.show()
""",
    ),
    # ── Temporal tracking ──────────────────────────────────────────────────
    (
        "markdown",
        """\
## 5. Temporal Amplitude Tracking

Schumann resonance amplitude varies with global lightning activity (diurnal cycle,
seasonal effects).  We extract the band-averaged power around each mode from the
spectrogram and convert to an **ASD time series** to monitor evolution.
""",
    ),
    (
        "code",
        """\
fig, ax = plt.subplots(figsize=(10, 4))
times_s = spec.times.value
colors_t = ['steelblue', 'darkorange', 'seagreen', 'crimson']

for f0, color, label in zip(SR_FREQS, colors_t,
                             ['SR1 7.83 Hz', 'SR2 14.3 Hz',
                              'SR3 20.8 Hz', 'SR4 26.4 Hz']):
    # Narrow-band power (±0.5 Hz window around each mode)
    spec_band = spec.crop_frequencies(f0 - 0.5, f0 + 0.5)
    amp_t = np.sqrt(spec_band.value.mean(axis=1))
    ax.plot(times_s, amp_t, lw=0.8, color=color, label=label)

ax.set_xlabel('Time [s]')
ax.set_ylabel('Mean ASD in ±0.5 Hz band [nT/√Hz]')
ax.set_title('Schumann resonance amplitude evolution (300 s mock observation)')
ax.legend(ncol=2, fontsize=9)
plt.tight_layout()
plt.show()
""",
    ),
    # ── Matched Hann vs DPSS ───────────────────────────────────────────────
    (
        "markdown",
        """\
## 6. Matched Hann and DPSS Spectral Estimates

The preceding sections used a single Hann taper.
Here the segmentation and FFT are held fixed and only the taper changes.

The series `mag` is split into 36 complete windows of 16 s at an 8 s hop,
so the last window ends at 296 s of the 300 s record.
Each window is demeaned and has 8192 samples.
The one-sided density from a taper `w` is `2|X[k]|² / (fs * sum(w^2))` in nT²/Hz,
with the DC and Nyquist bins not doubled.
Its square root is the ASD in nT/√Hz.

We compare one periodic Hann taper with four periodic DPSS tapers
(`NW = 2.5`, `K = 4`) averaged with equal weights.
The bin spacing is 0.0625 Hz.
The nominal DPSS half-bandwidth is 0.15625 Hz (2.5 / 16 s).

The black dashed curve squares the sum of the mode ASDs and the floor
from Section 1.

The output of the next cell integrates both estimates over four fixed bands.
For this single seeded fixture the band powers agree closely.
The DPSS maximum in the fourth band is 23.625 Hz.
The band starts at 23.60 Hz and the synthetic mode is centred at 26.4 Hz.
Read that maximum as a feature of this realization's broad structure,
not as mode identification.

This comparison is bounded to this fixture and to identical segmentation.
It does not by itself establish variance reduction, frequency-resolution
gain, or mode recovery.
""",
    ),
    (
        "code",
        """\
from scipy import signal

# Same segments and FFT grid for both tapering schemes:
# 36 complete 16 s windows at an 8 s hop (last ends at 296 s)
seg_len = int(16 * fs)
hop = int(8 * fs)
starts = np.arange(0, n - seg_len + 1, hop)
segments = np.array([
    mag.value[s:s + seg_len] - np.mean(mag.value[s:s + seg_len])
    for s in starts
])
freqs_w = np.fft.rfftfreq(seg_len, d=1.0 / fs)
df_w = freqs_w[1] - freqs_w[0]
assert segments.shape == (36, seg_len)
assert (starts[-1] + seg_len) / fs == 296.0
assert df_w == 0.0625

tapers = {
    "Hann": [signal.windows.hann(seg_len, sym=False)],
    "DPSS (NW=2.5, K=4)": list(signal.windows.dpss(seg_len, 2.5, Kmax=4, sym=False, norm=2)),
}


def _taper_psd(segment, w):
    X = np.fft.rfft(segment * w)
    psd = 2.0 * np.abs(X) ** 2 / (fs * np.sum(w ** 2))
    psd[0] /= 2.0
    psd[-1] /= 2.0
    return psd


psd_by_taper = {}
for name, ws in tapers.items():
    per_taper = np.array([[_taper_psd(seg, w) for w in ws] for seg in segments])
    # Independent oracles for every window and taper
    for i, seg in enumerate(segments):
        for j, w in enumerate(ws):
            f_oracle, p_oracle = signal.periodogram(
                seg, fs=fs, window=w, detrend=False, scaling="density")
            assert np.array_equal(freqs_w, f_oracle)
            assert np.allclose(per_taper[i, j], p_oracle, rtol=1e-10, atol=1e-12)
            parseval_lhs = per_taper[i, j].sum() * df_w
            parseval_rhs = np.sum((seg * w) ** 2) / np.sum(w ** 2)
            assert np.allclose(parseval_lhs, parseval_rhs, rtol=1e-12, atol=0.0)
    psd_by_taper[name] = per_taper.mean(axis=(0, 1))

# Hann control: GWexpy Welch and plain SciPy Welch on the same segmentation
hann_welch = mag.psd(method="welch", fftlength=16.0, overlap=8.0, window="hann")
assert np.array_equal(freqs_w, hann_welch.frequencies.to_value(u.Hz))
assert hann_welch.unit == u.nT ** 2 / u.Hz
assert np.allclose(psd_by_taper["Hann"], hann_welch.value, rtol=1e-10, atol=1e-12)
freqs_scipy, hann_scipy = signal.welch(
    mag.value, fs=fs, window="hann", nperseg=seg_len, noverlap=hop,
    detrend="constant")
assert np.array_equal(freqs_w, freqs_scipy)
assert np.allclose(psd_by_taper["Hann"], hann_scipy, rtol=1e-10, atol=1e-12)

bands = [(4.0, 11.065), (11.065, 17.55), (17.55, 23.60), (23.60, 35.0)]
band4 = (freqs_w >= 23.60) & (freqs_w < 35.0)
dpss4 = psd_by_taper["DPSS (NW=2.5, K=4)"][band4]
assert freqs_w[band4][np.argmax(dpss4)] == 23.625
print(f"Windows: {len(starts)} x 16 s (8 s hop), df = {df_w} Hz")
for lo, hi in bands:
    m = (freqs_w >= lo) & (freqs_w < hi)
    area_h = psd_by_taper["Hann"][m].sum() * df_w
    area_d = psd_by_taper["DPSS (NW=2.5, K=4)"][m].sum() * df_w
    print(f"[{lo:.3f}, {hi:.3f}) Hz: Hann {area_h:.4f} nT² | "
          f"DPSS {area_d:.4f} nT² | ratio {area_d / area_h:.4f}")

# Matched Hann vs DPSS PSD on identical segmentation
from matplotlib.legend_handler import HandlerLine2D
from matplotlib.lines import Line2D

target_psd = np.interp(freqs_w, f, asd_target ** 2)
plot_mask = (freqs_w >= 4.0) & (freqs_w <= 35.0)
f_plot = freqs_w[plot_mask]

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.semilogy(f_plot, psd_by_taper["Hann"][plot_mask],
            lw=1.2, color="steelblue", label="Hann (1 taper)")
ax.semilogy(f_plot, psd_by_taper["DPSS (NW=2.5, K=4)"][plot_mask],
            lw=1.2, color="darkorange",
            label="DPSS NW=2.5, K=4 (equal weights)")
ax.semilogy(f_plot, target_psd[plot_mask],
            "k--", lw=1.0, label="Synthetic target PSD (ASD squared)")
for edge in [4.0, 11.065, 17.55, 23.60, 35.0]:
    ax.axvline(edge, color="gray", lw=0.7, alpha=0.6)
ax.set_xlim(4, 35)
ax.set_xlabel("Frequency [Hz]")
ax.set_ylabel("PSD [nT²/Hz]")
ax.set_title("Matched Hann vs DPSS PSD (36 x 16 s windows, 8 s hop)")
ax.grid(alpha=0.3, which="both")
ax.legend(handlelength=3.0, fontsize=9,
          handler_map={Line2D: HandlerLine2D(marker_pad=0.0)})
plt.tight_layout()
plt.show()
""",
    ),
    # ── Summary ────────────────────────────────────────────────────────────
    (
        "markdown",
        """\
## Summary

| Step | Tool | Output |
|------|------|--------|
| Robust PSD | `bootstrap_spectrogram(return_map=True)` | Median PSD + 1σ band |
| Uncertainty model | `BifrequencyMap` (from bootstrap) | Inter-bin covariance matrix |
| Peak characterisation | `fit_series(lorentzian_q, cov=cov_map)` | f₀, Q, amplitude per mode |
| Temporal monitoring | `Spectrogram.crop_frequencies()` | Amplitude time series |

### Key takeaways

- **Bootstrap resampling** gives reliable uncertainty estimates for narrow spectral
  peaks where single-segment estimates are noisy.
- **BifrequencyMap covariance** is essential for proper GLS fitting: passing `cov=cov_map`
  to `fit_series` automatically accounts for inter-bin correlations.
- The `lorentzian_q` parameterisation directly gives the physically meaningful **Q-factor**
  of each Schumann mode.
- The full pipeline applies unchanged to real KAGRA PEM magnetometer data.

### Next steps

- Load real data: `TimeSeries.read('K1:PEM-MAG_EXV_EAST_X_DQ', start, end)`.
- Compute multi-channel Schumann coherence with `BifrequencyMap.propagate()` to
  estimate the magnetic coupling contribution to DARM noise.
- Track daily/seasonal variations by looping over GPS time segments.
""",
    ),
]


# ---------------------------------------------------------------------------
# Japanese cells
# ---------------------------------------------------------------------------

JA_CELLS: list[tuple[str, str]] = [
    (
        "markdown",
        """\
# GW 検出器におけるシューマン共鳴解析

[![Colab で開く](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tatsuki-washimi/gwexpy/blob/main/docs/web/ja/user_guide/tutorials/case_schumann_resonance.ipynb)

**シューマン共鳴**は、地球と電離層のキャビティ内で落雷によって励起されるグローバルな電磁共鳴です。
約 7.83、14.3、20.8、26.4 Hz に鋭いスペクトルピークとして現れ、KAGRA などの第 2 世代重力波検出器の
感度帯域に直接重なります。

このノートブックでは gwexpy を用いたエンドツーエンドの特性評価ワークフローを示します:

1. **ブートストラップ PSD** (`bootstrap_spectrogram`) — 非対称信頼区間付きのロバストなスペクトル推定
2. **ローレンツ Q ファクターフィット** (`fit_series` + `lorentzian_q`) — 各モードの共鳴周波数・Q 値・振幅を計測
3. **共分散構造** (`BifrequencyMap`) — ブートストラップが返す周波数ビン間相関を可視化し、GLS フィットに利用
4. **時間追跡** — 観測ウィンドウ内でのモード振幅の時間変化を監視

> **前提知識**:
> - [スペクトログラム基礎](intro_spectrogram.ipynb)
> - [フィッティング上級編](advanced_fitting.ipynb)
> - [ブートストラップ PSD & GLS フィット](case_bootstrap_gls_fitting.ipynb)
""",
    ),
    ("markdown", "## セットアップ"),
    (
        "code",
        """\
# ruff: noqa: I001
import matplotlib.pyplot as plt
import numpy as np
from astropy import units as u

from gwexpy.fitting import fit_series
from gwexpy.fitting.models import lorentzian_q
from gwexpy.frequencyseries import BifrequencyMap  # noqa: F401 (参照用)
from gwexpy.spectral import bootstrap_spectrogram
from gwexpy.timeseries import TimeSeries
""",
    ),
    (
        "markdown",
        """\
## 1. モックデータ: シューマン共鳴を含む磁力計データ

地球の背景電磁場を測定する 1 軸磁力計 (ELF 帯) をシミュレートします。
4 つのシューマン共鳴を **ローレンツ型スペクトル形状の狭帯域ノイズ** として生成し、
広帯域ノイズフロアに重ね合わせます。

| モード | 周波数 | Q 値 | ピーク ASD |
|--------|--------|------|-----------|
| SR1    | 7.83 Hz | 5.0 | 4.0 nT/√Hz |
| SR2    | 14.3 Hz | 4.5 | 2.5 nT/√Hz |
| SR3    | 20.8 Hz | 4.0 | 1.5 nT/√Hz |
| SR4    | 26.4 Hz | 3.5 | 1.0 nT/√Hz |
""",
    ),
    (
        "code",
        """\
rng = np.random.default_rng(42)
fs = 512        # サンプリングレート [Hz]
T  = 300.0      # 継続時間 [s]
n  = int(fs * T)

# シューマン共鳴パラメータ (地球-電離層キャビティモード)
SR_FREQS = [7.83, 14.3, 20.8, 26.4]   # Hz — 第 1〜4 モード
SR_Q     = [5.0,  4.5,  4.0,  3.5]    # Q 値
SR_AMP   = [4.0,  2.5,  1.5,  1.0]    # ピーク ASD [nT/√Hz]
NOISE_FLOOR = 0.3                       # 広帯域フロア [nT/√Hz]

# ── 周波数領域合成 ───────────────────────────────────────────────────────────
f = np.fft.rfftfreq(n, d=1.0 / fs)   # 片側周波数軸 [Hz]

# 目標 ASD をローレンツ和 + フロアで構築
asd_target = np.full_like(f, NOISE_FLOOR)
for f0, q, A in zip(SR_FREQS, SR_Q, SR_AMP):
    gamma = f0 / (2.0 * q)            # 半値半幅 [Hz]
    asd_target += A * gamma / np.sqrt((f - f0) ** 2 + gamma ** 2)

# rfft 振幅に変換: Welch PSD ≈ asd_target² となるよう正規化
amp = asd_target * np.sqrt(n * fs / 2.0)
amp[0] = 0.0  # DC 成分をゼロに

Z = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) / np.sqrt(2)
x = np.fft.irfft(amp * Z, n=n)

mag = TimeSeries(x, dt=1.0 / fs, unit=u.nT,
                 name="K1:PEM-MAG_EXV_EAST_X_DQ", t0=0)
print(f"継続時間: {T:.0f} s | fs: {fs} Hz | N: {n:,}")
""",
    ),
    (
        "markdown",
        """\
### 時間領域の合成磁力計波形 (最初の2秒)

図は、上のセルで生成した合成時系列 `mag` の冒頭2秒です。
乱数シードを固定しており、スペクトル推定前の振幅と短時間の揺らぎが見えます。
次の振幅スペクトル密度（ASD）の図では、周波数ごとの共鳴ピークを確認できます。
""",
    ),
    (
        "code",
        """\
# シード付き合成時系列の冒頭2秒 (スペクトル推定の前)
preview_seconds = 2.0
n_preview = int(round(preview_seconds * fs))
t_preview = np.arange(n_preview) / fs

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(t_preview, mag.value[:n_preview], lw=0.8, color='steelblue')
ax.set_xlim(0, preview_seconds)
ax.set_xlabel('Relative time [s]')
ax.set_ylabel('Magnetic field [nT]')
ax.set_title('Synthetic magnetometer waveform (first 2 s)')
plt.tight_layout()
plt.show()
""",
    ),
    (
        "code",
        """\
# クイック確認: ASD でシューマン共鳴ピークを確認
fig, ax = plt.subplots(figsize=(10, 4))
asd_raw = mag.asd(fftlength=16.0, overlap=8.0)
ax.semilogy(asd_raw.frequencies.value, asd_raw.value, lw=0.8,
            color='steelblue', label='単一 ASD 推定 (16 s FFT)')

for f0, lab in zip(SR_FREQS, ['SR1', 'SR2', 'SR3', 'SR4']):
    ax.axvline(f0, color='red', ls='--', lw=0.8, alpha=0.7)
    ax.text(f0 + 0.15, 0.35, lab, color='red', fontsize=8)

ax.set_xlim(4, 35)
ax.set_xlabel('周波数 [Hz]')
ax.set_ylabel('ASD [nT/√Hz]')
ax.set_title('磁力計 ASD — シューマン共鳴の 4 ピークが確認できる')
ax.legend()
plt.tight_layout()
plt.show()
""",
    ),
    (
        "markdown",
        """\
## 2. ブートストラップ PSD 推定

`bootstrap_spectrogram` はスペクトログラムの時間カラムをリサンプリングし、
**ロバストな PSD 推定値** (中央値または平均値) と非対称信頼区間を提供します。
`return_map=True` にすると、周波数ビン間の相関を定量化する **共分散 `BifrequencyMap`**
`cov_map(f1, f2)` も返します。これは次のステップの GLS フィットに使用されます。
""",
    ),
    (
        "code",
        """\
# スペクトログラム計算: 16 s FFT、50 % ハン窓オーバーラップ
spec = mag.spectrogram2(fftlength=16.0, overlap=8.0, window='hann')
print(f"スペクトログラム shape: {spec.shape}  (n_times × n_freqs)")

# ブートストラップ — (PSD, 共分散 BifrequencyMap) を返す
# bootstrap_spectrogram は NumPy の大域乱数でリサンプリング番号を引く
# (上の局所 `rng` は届かない) ため、再現できるよう seed を固定する。
np.random.seed(42)
psd_boot, cov_map = bootstrap_spectrogram(
    spec,
    n_boot=500,
    method='median',
    ci=0.68,
    fftlength=16.0,
    overlap=8.0,
    return_map=True,
    ignore_nan=True,
)
print(f"ブートストラップ PSD shape : {psd_boot.shape}")
print(f"共分散マップ shape: {cov_map.shape}  ← BifrequencyMap(f1, f2)")
""",
    ),
    (
        "code",
        """\
# ブートストラップ PSD と ±1σ 信頼区間をプロット
fig, ax = plt.subplots(figsize=(10, 4))

f_psd = psd_boot.frequencies.value
y_psd = psd_boot.value

diag = cov_map.diagonal(method='mean')
y_var = np.interp(f_psd, diag.frequencies.value, np.abs(diag.value))
y_lo = np.sqrt(np.maximum(y_psd - np.sqrt(y_var), 1e-12))
y_hi = np.sqrt(y_psd + np.sqrt(y_var))

ax.semilogy(f_psd, np.sqrt(y_psd), lw=1.5, color='steelblue',
            label='ブートストラップ中央値 ASD')
ax.fill_between(f_psd, y_lo, y_hi, alpha=0.25, color='steelblue', label='±1σ')

for f0 in SR_FREQS:
    ax.axvline(f0, color='red', ls='--', lw=0.7, alpha=0.6)

ax.set_xlim(4, 35)
ax.set_xlabel('周波数 [Hz]')
ax.set_ylabel('ASD [nT/√Hz]')
ax.set_title('ブートストラップ PSD — 中央値 ± 1σ 信頼区間')
ax.legend()
plt.tight_layout()
plt.show()
""",
    ),
    (
        "markdown",
        """\
## 3. ローレンツ Q ファクターフィット

各シューマンモードを **Q ファクター型ローレンツ分布** でモデル化します:

$$S(f) = \\frac{A\\,\\gamma^2}{(f - f_0)^2 + \\gamma^2}, \\quad \\gamma = \\frac{f_0}{2Q}$$

`fit_series` に `cov=cov_map` を渡すことで、オーバーラップ FFT セグメント間の
相関を考慮した **一般化最小二乗法 (GLS)** でフィットを行い、正しいパラメータ誤差が得られます。
""",
    ),
    (
        "code",
        """\
# 各シューマンモードを専用の周波数ウィンドウで個別にフィット
fit_ranges = [(6.0, 10.5), (11.5, 17.5), (17.5, 24.5), (23.0, 30.5)]

fit_results = []
for i, (f0, q0, A0, (flo, fhi)) in enumerate(
        zip(SR_FREQS, SR_Q, SR_AMP, fit_ranges)):
    result = fit_series(
        psd_boot,
        lorentzian_q,
        x_range=(flo, fhi),
        cov=cov_map,
        p0={'A': A0 ** 2, 'x0': f0, 'Q': q0},
        limits={'A': (0, 500), 'x0': (flo, fhi), 'Q': (1.0, 100.0)},
    )
    fit_results.append(result)
    p, e = result.params, result.errors
    print(
        f"SR{i + 1}: f0 = {p['x0']:.3f} ± {e['x0']:.3f} Hz  |"
        f"  Q = {p['Q']:.2f} ± {e['Q']:.2f}  |"
        f"  A = {p['A']:.4f} ± {e['A']:.4f} nT²/Hz"
    )
""",
    ),
    (
        "code",
        """\
# フィット済みローレンツ曲線をブートストラップ PSD に重ねてプロット
fig, axes = plt.subplots(1, 4, figsize=(15, 4))
colors = ['steelblue', 'darkorange', 'seagreen', 'crimson']
plot_ranges = [(5.5, 11.0), (11.5, 17.5), (17.5, 24.5), (22.5, 30.5)]
labels = ['SR1 (7.83 Hz)', 'SR2 (14.3 Hz)', 'SR3 (20.8 Hz)', 'SR4 (26.4 Hz)']

for ax, result, fr, color, label in zip(axes, fit_results, plot_ranges, colors, labels):
    psd_crop = psd_boot.crop(*fr)
    f_crop = psd_crop.frequencies.value
    y_crop = psd_crop.value

    ax.semilogy(f_crop, y_crop, '.', color=color, ms=2.5, label='ブートストラップ PSD')

    f_fine = np.linspace(*fr, 300)
    ax.semilogy(f_fine, lorentzian_q(f_fine, **result.params),
                'k-', lw=1.5, label='ローレンツフィット')

    p = result.params
    ax.set_title(f"{label}\\nf₀={p['x0']:.3f} Hz, Q={p['Q']:.2f}", fontsize=9)
    ax.set_xlabel('周波数 [Hz]')
    ax.legend(fontsize=7)

axes[0].set_ylabel('PSD [nT²/Hz]')
plt.suptitle('シューマン共鳴モードへの GLS ローレンツフィット (cov_map 使用)', y=1.01)
plt.tight_layout()
plt.show()
""",
    ),
    (
        "markdown",
        """\
## 4. BifrequencyMap による共分散構造の解析

`bootstrap_spectrogram` が返す共分散マップ `cov_map(f1, f2)` は、
**異なる周波数のスペクトル推定値がどの程度相関しているか** を表します。
狭帯域共鳴を持つ磁力計データでは以下が期待されます:

- **共鳴周波数における対角線沿いの高共分散** (`f1 ≈ f2`) — オーバーラップ FFT ウィンドウから生じる隣接ビン間の相関
- **共鳴付近のオフ対角構造** — ピークが 1 ビンを超えて広がることを反映

ここで使用する `BifrequencyMap` メソッド:
- `.diagonal(method='mean')` — 分散プロファイルを返す (行列の対角線)
- `.get_slice(at=f0, axis='f1')` — f1 固定での 1 次元共分散スライスを返す
""",
    ),
    (
        "code",
        """\
from matplotlib.colors import LogNorm

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# ── 左: 2-D 共分散マップ (4〜35 Hz) ──────────────────────────────────────
f_lo, f_hi = 4.0, 35.0
f_vals = cov_map.frequency1.value
mask = (f_vals >= f_lo) & (f_vals <= f_hi)
cov_sub = np.abs(cov_map.value[np.ix_(mask, mask)])
f_sub   = f_vals[mask]

im = axes[0].pcolormesh(f_sub, f_sub, cov_sub,
                         norm=LogNorm(vmin=cov_sub[cov_sub > 0].min(), vmax=cov_sub.max()),
                         cmap='inferno', shading='auto')
fig.colorbar(im, ax=axes[0], label='|共分散| [nT⁴/Hz²]')

for f0 in SR_FREQS:
    axes[0].axvline(f0, color='cyan', lw=0.6, ls='--')
    axes[0].axhline(f0, color='cyan', lw=0.6, ls='--')

axes[0].set_xlabel('f₁ [Hz]')
axes[0].set_ylabel('f₂ [Hz]')
axes[0].set_title('ブートストラップ共分散マップ (4〜35 Hz)')

# ── 右: 対角線 = ビン毎の分散 ────────────────────────────────────────────
diag = cov_map.diagonal(method='mean')
f_d = diag.frequencies.value
m_d = (f_d >= f_lo) & (f_d <= f_hi)
axes[1].semilogy(f_d[m_d], np.abs(diag.value[m_d]), lw=1.2, color='steelblue')

for f0 in SR_FREQS:
    axes[1].axvline(f0, color='red', ls='--', lw=0.7)

axes[1].set_xlim(f_lo, f_hi)
axes[1].set_xlabel('周波数 [Hz]')
axes[1].set_ylabel('対角分散 [nT⁴/Hz²]')
axes[1].set_title('共分散マップの対角線 (≈ PSD² / N_bootstrap)')

plt.tight_layout()
plt.show()
""",
    ),
    (
        "code",
        """\
# SR1 (7.83 Hz) における共分散スライス — 共鳴の周波数幅を反映
cov_slice = cov_map.get_slice(at=7.83, axis='f1')
f_sl = cov_slice.frequencies.value
m_sl = (f_sl >= f_lo) & (f_sl <= f_hi)

fig, ax = plt.subplots(figsize=(10, 4))
ax.semilogy(f_sl[m_sl], np.abs(cov_slice.value[m_sl]), lw=1.2, color='darkorange')
ax.axvline(7.83, color='red', ls='--', lw=1, label='SR1 (7.83 Hz)')
for f0 in SR_FREQS[1:]:
    ax.axvline(f0, color='gray', ls=':', lw=0.7)

ax.set_xlim(f_lo, f_hi)
ax.set_xlabel('周波数 f₂ [Hz]')
ax.set_ylabel('|Cov(f₁=7.83 Hz, f₂)| [nT⁴/Hz²]')
ax.set_title('SR1 における共分散スライス — ピーク幅が共鳴の帯域幅を反映')
ax.legend()
plt.tight_layout()
plt.show()
""",
    ),
    (
        "markdown",
        """\
## 5. 振幅の時間追跡

シューマン共鳴の振幅は世界的な落雷活動に応じて変動します (日変化・季節変化)。
スペクトログラムから各モード周辺の帯域内平均パワーを抽出し、
**ASD 時系列**に変換して時間変化を監視します。
""",
    ),
    (
        "code",
        """\
fig, ax = plt.subplots(figsize=(10, 4))
times_s = spec.times.value
colors_t = ['steelblue', 'darkorange', 'seagreen', 'crimson']

for f0, color, label in zip(SR_FREQS, colors_t,
                             ['SR1 7.83 Hz', 'SR2 14.3 Hz',
                              'SR3 20.8 Hz', 'SR4 26.4 Hz']):
    # ±0.5 Hz 帯域内の狭帯域パワー
    spec_band = spec.crop_frequencies(f0 - 0.5, f0 + 0.5)
    amp_t = np.sqrt(spec_band.value.mean(axis=1))
    ax.plot(times_s, amp_t, lw=0.8, color=color, label=label)

ax.set_xlabel('時間 [s]')
ax.set_ylabel('帯域内平均 ASD [nT/√Hz]')
ax.set_title('シューマン共鳴振幅の時間変化 (300 s モック観測)')
ax.legend(ncol=2, fontsize=9)
plt.tight_layout()
plt.show()
""",
    ),
    (
        "markdown",
        """\
## 6. マッチさせた Hann と DPSS のスペクトル推定

前節までの推定では単一の Hann テーパーを使用した。
ここでは区切りと FFT を固定し、テーパーだけを変更する。

時系列 `mag` は 8 s 刻みの 16 s ウィンドウ 36 個に分割され、
最後のウィンドウは 300 s の記録のうち 296 s で終わる。
各ウィンドウは平均を取り除き、8192 サンプルを持つ。
テーパー `w` による片側密度は nT²/Hz 単位の `2|X[k]|² / (fs * sum(w^2))` で、
DC と Nyquist のビンは倍にしない。
その平方根が nT/√Hz 単位の ASD である。

1 本の周期的 Hann テーパーと、等しい重みで平均した
4 本の周期的 DPSS テーパー (`NW = 2.5`、`K = 4`) を比較する。
ビン間隔は 0.0625 Hz である。
DPSS の公称半帯域幅は 0.15625 Hz (2.5 / 16 s) である。

黒の破線は、第 1 節のモード ASD の和とフロアを二乗したものである。

次のセルの出力は、両推定値を 4 つの固定帯域で積分したものである。
この単一のシード付きフィクスチャでは帯域パワーはよく一致する。
第 4 帯域における DPSS の最大は 23.625 Hz である。
この帯域は 23.60 Hz から始まり、合成モードの中心は 26.4 Hz である。
この最大値はモードの同定ではなく、この実現の広い構造の特徴として読み取る。

この比較はこのフィクスチャと同一の区切り設定に限られる。
それ自体では、分散の低減、周波数分解能の向上、モードの回復を示すものではない。
""",
    ),
    (
        "code",
        """\
from scipy import signal

# 同一セグメントと FFT グリッドでテーパー方式を比較する:
# 8 s 刻みの 16 s ウィンドウ 36 個 (最後は 296 s で終了)
seg_len = int(16 * fs)
hop = int(8 * fs)
starts = np.arange(0, n - seg_len + 1, hop)
segments = np.array([
    mag.value[s:s + seg_len] - np.mean(mag.value[s:s + seg_len])
    for s in starts
])
freqs_w = np.fft.rfftfreq(seg_len, d=1.0 / fs)
df_w = freqs_w[1] - freqs_w[0]
assert segments.shape == (36, seg_len)
assert (starts[-1] + seg_len) / fs == 296.0
assert df_w == 0.0625

tapers = {
    "Hann": [signal.windows.hann(seg_len, sym=False)],
    "DPSS (NW=2.5, K=4)": list(signal.windows.dpss(seg_len, 2.5, Kmax=4, sym=False, norm=2)),
}


def _taper_psd(segment, w):
    X = np.fft.rfft(segment * w)
    psd = 2.0 * np.abs(X) ** 2 / (fs * np.sum(w ** 2))
    psd[0] /= 2.0
    psd[-1] /= 2.0
    return psd


psd_by_taper = {}
for name, ws in tapers.items():
    per_taper = np.array([[_taper_psd(seg, w) for w in ws] for seg in segments])
    # すべてのウィンドウとテーパーに対する独立オラクル
    for i, seg in enumerate(segments):
        for j, w in enumerate(ws):
            f_oracle, p_oracle = signal.periodogram(
                seg, fs=fs, window=w, detrend=False, scaling="density")
            assert np.array_equal(freqs_w, f_oracle)
            assert np.allclose(per_taper[i, j], p_oracle, rtol=1e-10, atol=1e-12)
            parseval_lhs = per_taper[i, j].sum() * df_w
            parseval_rhs = np.sum((seg * w) ** 2) / np.sum(w ** 2)
            assert np.allclose(parseval_lhs, parseval_rhs, rtol=1e-12, atol=0.0)
    psd_by_taper[name] = per_taper.mean(axis=(0, 1))

# Hann 対照: 同一区切りでの GWexpy Welch と素の SciPy Welch
hann_welch = mag.psd(method="welch", fftlength=16.0, overlap=8.0, window="hann")
assert np.array_equal(freqs_w, hann_welch.frequencies.to_value(u.Hz))
assert hann_welch.unit == u.nT ** 2 / u.Hz
assert np.allclose(psd_by_taper["Hann"], hann_welch.value, rtol=1e-10, atol=1e-12)
freqs_scipy, hann_scipy = signal.welch(
    mag.value, fs=fs, window="hann", nperseg=seg_len, noverlap=hop,
    detrend="constant")
assert np.array_equal(freqs_w, freqs_scipy)
assert np.allclose(psd_by_taper["Hann"], hann_scipy, rtol=1e-10, atol=1e-12)

bands = [(4.0, 11.065), (11.065, 17.55), (17.55, 23.60), (23.60, 35.0)]
band4 = (freqs_w >= 23.60) & (freqs_w < 35.0)
dpss4 = psd_by_taper["DPSS (NW=2.5, K=4)"][band4]
assert freqs_w[band4][np.argmax(dpss4)] == 23.625
print(f"ウィンドウ: {len(starts)} × 16 s (8 s 刻み)、df = {df_w} Hz")
for lo, hi in bands:
    m = (freqs_w >= lo) & (freqs_w < hi)
    area_h = psd_by_taper["Hann"][m].sum() * df_w
    area_d = psd_by_taper["DPSS (NW=2.5, K=4)"][m].sum() * df_w
    print(f"[{lo:.3f}, {hi:.3f}) Hz: Hann {area_h:.4f} nT² | "
          f"DPSS {area_d:.4f} nT² | 比 {area_d / area_h:.4f}")

# マッチさせた Hann と DPSS の PSD、同一区切り
from matplotlib.legend_handler import HandlerLine2D
from matplotlib.lines import Line2D

target_psd = np.interp(freqs_w, f, asd_target ** 2)
plot_mask = (freqs_w >= 4.0) & (freqs_w <= 35.0)
f_plot = freqs_w[plot_mask]

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.semilogy(f_plot, psd_by_taper["Hann"][plot_mask],
            lw=1.2, color="steelblue", label="Hann (1 テーパー)")
ax.semilogy(f_plot, psd_by_taper["DPSS (NW=2.5, K=4)"][plot_mask],
            lw=1.2, color="darkorange", label="DPSS NW=2.5, K=4 (等重み)")
ax.semilogy(f_plot, target_psd[plot_mask],
            "k--", lw=1.0, label="合成ターゲット PSD (ASD の二乗)")
for edge in [4.0, 11.065, 17.55, 23.60, 35.0]:
    ax.axvline(edge, color="gray", lw=0.7, alpha=0.6)
ax.set_xlim(4, 35)
ax.set_xlabel("周波数 [Hz]")
ax.set_ylabel("PSD [nT²/Hz]")
ax.set_title("マッチさせた Hann と DPSS の PSD (36 × 16 s ウィンドウ、8 s 刻み)")
ax.grid(alpha=0.3, which="both")
ax.legend(handlelength=3.0, fontsize=9,
          handler_map={Line2D: HandlerLine2D(marker_pad=0.0)})
plt.tight_layout()
plt.show()
""",
    ),
    (
        "markdown",
        """\
## まとめ

| ステップ | ツール | 出力 |
|---------|--------|------|
| ロバスト PSD | `bootstrap_spectrogram(return_map=True)` | 中央値 PSD + 1σ 帯 |
| 不確かさモデル | `BifrequencyMap` (ブートストラップから) | 周波数ビン間共分散行列 |
| ピーク特性評価 | `fit_series(lorentzian_q, cov=cov_map)` | 各モードの f₀、Q、振幅 |
| 時間監視 | `Spectrogram.crop_frequencies()` | 振幅時系列 |

### ポイント

- **ブートストラップリサンプリング**は、単一セグメント推定がノイジーな狭帯域ピークに対して
  信頼できる不確かさ推定を与えます。
- **BifrequencyMap 共分散**は GLS フィットに不可欠です。`fit_series` に `cov=cov_map` を
  渡すことで、周波数ビン間の相関が自動的に考慮されます。
- `lorentzian_q` パラメタライゼーションにより、各シューマンモードの物理的に意味のある
  **Q ファクター**が直接得られます。
- このワークフローは実際の KAGRA PEM 磁力計データにそのまま適用できます。

### 次のステップ

- 実データの読み込み: `TimeSeries.read('K1:PEM-MAG_EXV_EAST_X_DQ', start, end)`.
- `BifrequencyMap.propagate()` と組み合わせて、DARM ノイズへの磁気結合寄与を推定する。
- GPS 時間セグメントをループして、シューマン共鳴パラメータの日変化・季節変化を追跡する。
""",
    ),
]


# ---------------------------------------------------------------------------
# Generate notebooks
# ---------------------------------------------------------------------------


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent

    out_en = (
        repo_root / "docs/web/en/user_guide/tutorials/case_schumann_resonance.ipynb"
    )
    out_ja = (
        repo_root / "docs/web/ja/user_guide/tutorials/case_schumann_resonance.ipynb"
    )

    for path, cells in [(out_en, EN_CELLS), (out_ja, JA_CELLS)]:
        path.parent.mkdir(parents=True, exist_ok=True)
        nb = make_nb(cells)
        path.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
        print(f"Written: {path.relative_to(repo_root)}")


if __name__ == "__main__":
    main()
