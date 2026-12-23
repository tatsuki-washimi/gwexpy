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

`gwexpy` provides stabilization for selected operations such as whitening, `safe_log_scale()`, and ICA. It is not a property of every method: ARIMA fitting depends on the data amplitude and can return wrong results without a warning ({ref}`known limitation <timeseries-arima-amplitude-en>`), and nonlinear `fit_series()` models need data-scaled input ({ref}`scale conditions <validated-algorithms-validation-criteria>`).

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
| **Zero Values** | `log10(0)` produces `-inf`, which a caller must handle | `safe_log_scale()` applies a data-dependent floor before converting to dB |
| **Small denominators** | A fixed `eps` can be unsuitable for the data scale | The channel-whitening entry points accept `eps="auto"` |
| **Non-finite input** | A numerical operation can be undefined | Individual APIs validate or reject input according to their documented contract |

---

(numerical-stability-en-methods)=
## Core Stabilization Methods and APIs

| Method | Target API | Issues Resolved | Configuration Hint |
| :--- | :--- | :--- | :--- |
| **Adaptive Whitening** | `TimeSeriesMatrix.whiten_channels()`, `whiten_matrix()`, `gwexpy.signal.preprocessing.whiten()` | Small denominators | Use `eps="auto"` |
| **Safe Log** | `gwexpy.numerics.safe_log_scale()` | `-inf` from zero values during dB conversion | Set `dynamic_range_db` |
| **Internal Standardization** | `ica_fit()` | Non-convergence | Consistent with inputs multiplied by 1000, 1e-3, and 1e-21 |
| **Relative Tolerance** | `ica_fit()` | Early termination | `tol="auto"` is applied to internally standardized data |

### Epsilon contract

`eps="auto"` and `eps=None` select data-relative regularization for whitening.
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
**Input:** A `TimeSeries` containing very small amplitudes.
**Output:** A whitened series with automatic scaling.

Standard whitening often uses a fixed normalization parameter (`eps`) to prevent division by zero. If this value is too large, micro-signals are lost.

#### ❌ Bad Example: Fixed eps causing signal loss
```python
# A fixed eps of 1e-12 rounds a 1e-21 signal to zero
whitened = data / (asd + 1e-12) 
```

#### ✅ Good Example: GWexpy's `eps="auto"`
`gwexpy` dynamically scales `eps` relative to the data range and uses a `SAFE_FLOOR` (1e-50) for singularities. The adaptive `eps` is available on the channel-whitening entry points: `TimeSeriesMatrix.whiten_channels()`, the functional `whiten_matrix()`, and `gwexpy.signal.preprocessing.whiten()`. `TimeSeries.whiten()` does not accept `eps`.

```python
from gwexpy.timeseries import TimeSeriesMatrix
import numpy as np

tsm = TimeSeriesMatrix(np.random.randn(3, 1, 1000) * 1e-21, sample_rate=1024)
whitened, model = tsm.whiten_channels(eps="auto")  # adaptive eps (returns matrix + model)
```

### 2. Safe Logarithmic Scaling (Safe Log)

**Goal:** Prevent `-inf` values and broken plots when zeros are present.
**Input:** ASD/PSD-like data with zeros or very quiet regions.
**Output:** A stable visualization with a dynamic floor.

Prevents `-inf` values when visualizing spectrograms or PSDs containing zeros or quiet regions.

#### ❌ Bad Example: Numerical errors via manual conversion
```python
asd_db = 10 * np.log10(asd.value)  # Zeros become -inf, breaking the plot
```

#### ✅ Good Example: Explicit safe-log conversion
`safe_log_scale()` calculates a floor from the finite data maximum and the requested dynamic range, then returns decibels. `plot()` does not apply it for you.

```python
import numpy as np
from gwexpy.numerics import safe_log_scale
from gwexpy.timeseries import TimeSeries

data = TimeSeries(np.random.randn(4096) * 1e-21, sample_rate=1024)
asd = data.asd(fftlength=1)
asd_db = safe_log_scale(asd.value, dynamic_range_db=120.0)
```

The floor is never lower than `SAFE_FLOOR` (1e-50). When the data maximum is very small, the range can therefore be narrower than requested: with the default 200 dB, data whose maximum is 1e-46 keeps only 40 dB.

---

(numerical-stability-en-recommendations)=
## Recommendations for Users

- **Avoid Manual Offsets**: Do not add arbitrary small values like `data + 1e-20`. For dB conversion, use `safe_log_scale()`.
- **Start from the Defaults**: With their default parameters, `TimeSeries.whiten()` and `ica_fit()` gave consistent results for inputs multiplied by 1000, 1e-3, and 1e-21.
- **Check Results**: Not every unstable operation raises a warning from `gwexpy`. Check that the output is finite and plausible.

## Next to Read

- [Signal Processing API Reference](../reference/api/signal.rst)
- [Validated Algorithms](validated_algorithms.md)
- [Glossary](glossary.rst) — Definitions for `NaN/Inf propagation` and more
- [Prerequisites and Conventions](prerequisites_and_conventions.md) — Shared FFT and numerical assumptions across the docs
