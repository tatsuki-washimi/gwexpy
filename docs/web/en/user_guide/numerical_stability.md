---
myst:
  html_meta:
    description: "Understand GWexpy numerical stability behavior, including whitening eps handling, safe log plotting, NaN and Inf failure modes, and when users should tune parameters."
---

# Numerical Stability and Precision

**Page role:** Guide

:::{note}
**Who should read this page?**
Refer to this detailed guide if:
- You see "holes" or "unusual colors" in your plots caused by `NaN` or `Inf`.
- You are working with extremely small signals (below $10^{-23}$) or huge signals (above 1) simultaneously.
- You want to deeply understand the numerical behavior of algorithms and tune parameters like `eps` or `tol`.
:::

`gwexpy` includes stabilization for operations such as whitening, safe log conversion, and ICA so that very small or very large amplitudes can be processed. This does not hold for every method: ARIMA fitting depends on the data amplitude and can return wrong results without a warning ({ref}`known limitation <timeseries-arima-amplitude-en>`), and nonlinear `fit_series()` models need data-scaled input ({ref}`scale conditions <validated-algorithms-validation-criteria>`).

**Search hints:** `numerical stability`, `NaN`, `Inf`, `whiten`, `eps`, `safe log`, `tol`

## At a Glance

| Item | Details |
| --- | --- |
| **Page Role** | Guide |
| **Audience** | Users seeing `NaN` / `Inf` issues, or users working with extremely small and large amplitudes in the same workflow |
| **Prerequisites** | Basic familiarity with FFTs, ASD/PSD plots, and whitening |
| **Use Cases** | Diagnose broken plots, understand when to tune `eps` or `tol`, or review GWexpy's stabilization design |
| **Search Keywords** | numerical stability, `NaN`, `Inf`, `whiten`, `eps`, safe log, `tol` |

## On This Page

- [TL;DR](#tldr)
- [Impact of Stabilization (Before & After)](#impact-of-stabilization-before--after)
- [Core Stabilization Methods and APIs](#core-stabilization-methods-and-apis)
- [Detailed Explanations and Examples](#detailed-explanations-and-examples)
- [Recommendations for Users](#recommendations-for-users)

(numerical-stability-en-tldr)=
## TL;DR

- For normal analysis, start by trusting the default `gwexpy` settings.
- Do not add manual offsets such as `+ 1e-20` before plotting unless you have a concrete reason.
- Tune parameters only when you actually observe `NaN` / `Inf`, work with extreme amplitudes, or need algorithm-level validation.

(numerical-stability-en-impact)=
## Impact of Stabilization (Before & After)

A comparison between standard methods (simple `log10` or fixed `eps`) and `gwexpy`'s robust numerical stabilization algorithms.

![Numerical stabilization comparison: Noisy visualization with NaN/Inf artifacts (Left) vs. Clean gravitational-wave signal (Right)](../../../_static/images/numerical_stability_comparison.png)

| Item | Standard path | GWexpy path |
| :--- | :--- | :--- |
| **Zero Values** | `log10(0)` produces `-inf`, causing blank holes in plots | `safe_log_scale()` applies a data-dependent floor before converting to dB |
| **Micro-signals** | Rounded to zero by fixed `eps=1e-12`, causing signal loss | **Adaptive channel whitening** (`eps="auto"`) follows the input variance; standardize first if channel amplitudes differ widely |
| **Failures** | `NaN` propagates, making the entire dataset uncomputable | Pre/Post-computation validation protects data integrity |

---

(numerical-stability-en-methods)=
## Core Stabilization Methods and APIs

| Method | Target API | Issues Resolved | Configuration Hint |
| :--- | :--- | :--- | :--- |
| **Adaptive Whitening** | `TimeSeriesMatrix.whiten_channels()`, `whiten_matrix()`, `gwexpy.signal.preprocessing.whiten()` | Zero-division / Signal loss | `eps="auto"` is recommended |
| **Safe Log** | `gwexpy.numerics.safe_log_scale()` | `-inf` from zero values during dB conversion | Adjustable via `dynamic_range_db` |
| **Internal Standardization** | `ica_fit()` | Non-convergence | Works regardless of input amplitude |
| **Relative Tolerance** | `ica_fit()` | Early termination | `tol="auto"` is applied to internally standardized data |

### Epsilon contract

`eps="auto"` and `eps=None` select data-relative regularization in the channel-whitening APIs.
`TimeSeries.whiten()` has no `eps` parameter (see below).
For partial correlation, `eps=None` preserves the legacy behavior of no added
ridge, while `eps="auto"` selects the covariance-relative ridge.
Explicit values must be finite and non-negative.
For covariance-based operations, `eps=0` disables only the added ridge term;
shrinkage and pseudo-inverse behavior remain independent.
For per-sigma Laplace normalization, automatic mode preserves each finite
nonzero denominator; zero-magnitude slices remain zero.

---

(numerical-stability-en-examples)=
## Detailed Explanations and Examples

### 1. Adaptive Whitening

**Goal:** Avoid signal loss caused by a fixed `eps`.
**Input:** A `TimeSeriesMatrix` containing very small amplitudes.
**Output:** A whitened matrix with automatic scaling.

Standard whitening often uses a fixed normalization parameter (`eps`) to prevent division by zero. If this value is too large, micro-signals are lost.

#### ❌ Bad Example: Fixed eps causing signal loss
```python
# A fixed eps of 1e-12 rounds a 1e-21 signal to zero
whitened = data / (asd + 1e-12) 
```

#### ✅ Good Example: GWexpy's `eps="auto"`
`gwexpy` scales `eps` relative to the input variance and uses a `SAFE_FLOOR` (1e-50) for singularities. The adaptive `eps` is available on `TimeSeriesMatrix.whiten_channels()`, `whiten_matrix()`, `gwexpy.signal.preprocessing.whiten()`.

```python
from gwexpy.timeseries import TimeSeriesMatrix
import numpy as np

tsm = TimeSeriesMatrix(np.random.randn(3, 1, 1000) * 1e-21, sample_rate=1024)
whitened, model = tsm.whiten_channels(eps="auto")
```

`eps="auto"` is a single value for all channels, set from the variance of the whole matrix. When channel amplitudes differ by orders of magnitude, the small channels are not whitened. Standardize each channel first:

```python
x = np.random.randn(2, 1, 4096)
x[0] *= 1e-18
x[1] *= 1e-24
mixed = TimeSeriesMatrix(x, sample_rate=1024)
whitened_mixed, _ = mixed.standardize(axis="time").whiten_channels(eps="auto")
```

#### `TimeSeries.whiten()` has no `eps`

`TimeSeries.whiten()` is the ASD-based filter inherited from GWpy. It is a different method from the channel-whitening APIs above and has no `eps` parameter. Extra keyword arguments are only passed to the ASD estimation.

| Call | ASD used | Effect of `eps="auto"` |
| :--- | :--- | :--- |
| Without `asd` | Estimated from the data using `fftlength`, `overlap`, `method`, and `window` | Raises `TypeError` |
| With `asd=...` | The supplied ASD; `fftlength`, `overlap`, and `method` have no effect | No effect (silently ignored) |

Neither call guards against a zero ASD. A zero bin in a supplied ASD, or all-zero input when the ASD is estimated, gives non-finite output with a `RuntimeWarning` (bins below `highpass` may leave the output finite). Check the result with `np.isfinite()`.

```python
from gwexpy.timeseries import TimeSeries
import numpy as np

data = TimeSeries(np.random.randn(4096) * 1e-21, sample_rate=256)

# ASD estimated from the data
whitened = data.whiten(fftlength=1.0, overlap=0.5, fduration=0.5)

# ASD supplied by the caller
asd = data.asd(fftlength=1.0, overlap=0.5, method="median")
whitened_with_asd = data.whiten(asd=asd, fduration=0.5)
```

### 2. Safe Logarithmic Scaling (Safe Log)

**Goal:** Prevent `-inf` values and broken plots when zeros are present.
**Input:** ASD/PSD-like data with zeros or very quiet regions.
**Output:** An array of decibel values with a dynamic floor. `plot()` does not apply this conversion automatically.

Prevents `-inf` values when visualizing spectrograms or PSDs containing zeros or quiet regions.

#### ❌ Bad Example: Numerical errors via manual conversion
```python
psd_db = 10 * np.log10(psd)  # Zeros become -inf, breaking the plot
```

#### ✅ Good Example: Explicit safe-log conversion
`safe_log_scale()` returns `10 * log10`, so pass a power quantity such as a PSD. An ASD has to be squared first.

Values are floored at `max(SAFE_FLOOR, maximum * 10**(-dynamic_range_db / 10))`, where `SAFE_FLOOR` is 1e-50. Divide data near that value, such as a strain PSD, by a reference first.

```python
from gwexpy.numerics import safe_log_scale
from gwexpy.timeseries import TimeSeries
import numpy as np

data = TimeSeries(np.random.randn(4096) * 1e-21, sample_rate=256)
psd = data.psd(fftlength=1.0)
psd_db = safe_log_scale(psd.value / psd.value.max(), dynamic_range_db=120.0)  # dB re max
```

---

(numerical-stability-en-recommendations)=
## Recommendations for Users

- **Avoid Manual Offsets**: Do not add arbitrary small values like `data + 1e-20`. Use `safe_log_scale()` when converting data that may contain zeros.
- **Trust the Defaults**: Default parameters for `whiten_channels()` and `ica_fit()` are tuned for numerical safety.
- **Check the Output**: `TimeSeries.whiten()` does not guard against a zero ASD, so check that the result is finite.

## Next to Read

- [Signal Processing API Reference](../reference/api/signal.rst)
- [Validated Algorithms](validated_algorithms.md)
- [Glossary](glossary.rst) — Definitions for `NaN/Inf propagation` and more
- [Prerequisites and Conventions](prerequisites_and_conventions.md) — Shared FFT and numerical assumptions across the docs
