---
myst:
  html_meta:
    description: "Review GWexpy validated algorithms, numerical tolerances, assumptions, audit evidence, and bridges to theory, API, and tutorials."
---

# Validated Algorithms

**Page role:** Advanced guide / theory companion
**Badges:** `Advanced` `Theory companion`

:::{note}
**Who should read this page?**
- Researchers who want to verify the mathematical and physical validity of the methods.
- Developers who need to know the numerical tolerances between GWexpy and external libraries (SciPy, LALSuite, etc.).
- Users who need to check the data characteristics (stationarity, Gaussianity, etc.) assumed by each algorithm.
:::

:::{important}
**Advanced validation/theory companion**

This page intentionally stays under the user guide so readers can discover it from feature docs, but it is not an onboarding page. Treat it as the advanced/theory landing for audit-oriented reading across the API reference, theory notes, and targeted tutorials. For first-use guidance, start with [Getting Started](getting_started.md), [Prerequisites and Conventions](prerequisites_and_conventions.md), or the linked tutorials for each method.
:::

The numerical algorithms implemented in `gwexpy` have undergone a rigorous validation process to ensure scientific accuracy and reliability.

**Search hints:** `validated algorithms`, `tolerance`, `FFT conventions`, `whitening`, `GLS`, `MCMC`, `VIF`

## On This Page

- [Validation Criteria and Numerical Precision](#validation-criteria-and-numerical-precision)
- [Objective Evidence](#objective-evidence)
- [Source References](#source-references)
- [Validated Algorithms Summary Table](#validated-algorithms-summary-table)
- [How to Read This Page](#how-to-read-this-page)
- [Detailed Algorithm Basis and Assumptions](#detailed-algorithm-basis-and-assumptions)
- [Audit Trail](#audit-trail)
- [Related Documents](#validated-algorithms-related-documents)

(validated-algorithms-validation-criteria)=
## Validation Criteria and Numerical Precision

Algorithms labeled as "Validated" meet the following standards and achieve specific precision (tolerance) benchmarks:

- **Tolerance**: We generally use $10^{-12}$ (relative error) as the passing criterion. This indicates no significant logic differences beyond standard double-precision rounding errors.
- **Invariance**: Scale behavior is checked per algorithm; it is not a package-wide guarantee. With the input multiplied by one common factor (1000, 1e-3, or 1e-21), results stayed consistent for the k-space FFT, the transient FFT, the direct GLS solver, and whitening (PCA/ZCA, `whiten_channels()`, `TimeSeries.whiten()`). The VIF factor does not depend on the data. The following have conditions or exceptions:
  - `fit_series()`: see {ref}`the conditions below <validated-en-fit-series>`.
  - MCMC (`run_mcmc()`): for the straight-line, Gaussian, and exponential models with `p0` on the data scale, medians and widths agreed within sampling noise at factors of 1e-3 and 1e-21.
  - ARIMA: forecast values and intervals depend on the amplitude of the input ({ref}`known limitation <timeseries-arima-amplitude-en>`).

(validated-en-fit-series)=
### Conditions for `fit_series()`

In the following cases the fit can be wrong without an exception or a warning, and `minuit.valid` can still be `True`. With the x axis measured from `t0`, a straight-line model fitted with `cov` was consistent with or without `p0` at factors of 1000, 1e-3, and 1e-21.

- **Nonlinear model without `p0`**: the fit can be wrong. Give `p0` on the same scale as the data. Gaussian and exponential models with such `p0` gave consistent best-fit values at factors of 1000, 1e-3, and 1e-21.
- **Very small data such as strain**: the `errors` of nonlinear models can be wrong even with `p0`. In checks with Gaussian and exponential models and data of order 1 multiplied by a factor, they agreed with the unscaled fit within 0.3% down to 1e-11. Across the nonlinear models checked, differences of about 3% appeared at 1e-12, some were already 70% off at 1e-13, and some more than ten times off at 1e-14. Where this starts depends on the model and data. Divide the data before fitting (see below).
- **PSD-sized data (1e-35 or smaller)**: the best-fit values can be wrong too. Divide the data in the same way.
- **`limits` much wider than the value** (seen for a Gaussian amplitude of 1e-6 with limits of 0 to 100): values and errors can be wrong even when `p0` and `sigma` are on the data scale. Set `limits` to the scale of the data.
- **Neither `sigma` nor `cov`, with small noise**: the minimization can stop before it converges (seen for a Gaussian of amplitude 1 with noise of 1e-3 and below). Pass the standard deviation of the noise as `sigma=`.
- **GPS time on the x axis**, straight lines included: values and errors can be wrong even at amplitude 1 and with `cov` (at `t0` = 1.4e9, the error of a Gaussian center was about 500 times too large). Fit against the time from `t0`. For a peak, add `t0` to the center; the intercept of a straight line is the value at `t0`.

To divide the data, divide the data and `sigma` by the data scale (`cov` by its square), and also the `p0` and `limits` entries of the parameters proportional to the data (amplitudes, offsets, straight-line slopes and intercepts, polynomial coefficients, and so on). After fitting, multiply the values and errors of the same parameters by the data scale. Leave parameters that are not proportional to the data, such as centers, widths, and time constants, as they are.

```python
import numpy as np
from gwexpy.fitting import fit_series
from gwexpy.timeseries import TimeSeries


def gauss(t, A, mu, sigma):
    return A * np.exp(-0.5 * ((t - mu) / sigma) ** 2)


rng = np.random.default_rng(0)
elapsed = np.arange(100) * 0.1
values = gauss(elapsed, 1.0, 5.0, 1.0) + 0.05 * rng.standard_normal(100)
data = TimeSeries(values, t0=1_400_000_000, dt=0.1)

# Fit against the time from the start of the data, then add t0 back to the center
shifted = TimeSeries(data.value, t0=0, dt=data.dt)
result = fit_series(shifted, gauss, sigma=0.05, p0={"A": 0.8, "mu": 4.8, "sigma": 1.2})

center = data.t0.value + result.params["mu"]  # GPS time
center_error = result.errors["mu"]  # unchanged by the shift

assert abs(center - 1_400_000_005.0) < 5 * center_error
assert 0.001 < center_error < 0.1
```

(validated-en-objective-evidence)=
## Objective Evidence

The summaries on this page are backed by the public evidence trail collected here.

The evidence table is intentionally column-dense so the audit trail stays on one page. On mobile, horizontal scrolling is expected and should align with the shared table CSS used across the docs.

| Evidence type | Public source | What it shows |
| :--- | :--- | :--- |
| Audit scope | {ref}`Validation summary <validated-algorithms-summary-table>` | Which algorithms were reviewed and which numerical questions were checked |
| Consolidated findings | {ref}`Per-algorithm sections <validated-algorithms-detail-sections>` | Cross-reviewed findings, severity, and agreement across independent audits |
| Fix history | {ref}`Audit Trail <validated-algorithms-audit-trail>` | What changed after the review findings were merged and addressed |
| Field-specific physics review | {ref}`k-space calculation <validated-en-k-space>` | Physics and axis-consistency review for `ScalarField` FFT behavior |

(validated-en-source-references)=
## Source References

Use the source keys below in the per-algorithm sections so the bibliography and source trail stay centralized on this page.

| Key | Source | Used for |
| :--- | :--- | :--- |
| `S1` | Press et al., *Numerical Recipes* (3rd ed., 2007), §12.3.2 | k-space calculation and FFT-axis interpretation |
| `S2` | Percival, D.B. & Walden, A.T., *Spectral Analysis for Physical Applications* (1993), Eq.(56) | Welch overlap / VIF correction |
| `S3` | [Prerequisites and Conventions](prerequisites_and_conventions.md) | Time-system assumptions and FFT-related conventions referenced by validation notes |
| `S4` | [Numerical Stability](numerical_stability.md) | Adaptive stabilization guidance for whitening and related preprocessing paths |
| `S5` | {ref}`Objective Evidence <validated-en-objective-evidence>` and the Audit Trail below | Repository-backed implementation evidence for transient FFT behavior and complex GLS / MCMC handling |

(validated-algorithms-summary-table)=
## Validated Algorithms Summary Table

| Algorithm | Primary API | API page | Evidence | Related tutorial |
| :--- | :--- | :--- | :--- | :--- |
| **k-space calculation** | `ScalarField.fft_space()` | [Fields API](../reference/api/fields.rst) / [ScalarField](../reference/ScalarField.md) | {ref}`Objective Evidence <validated-en-objective-evidence>` | [Field Intro](tutorials/field_scalar_intro.ipynb) |
| **Transient FFT** | `TimeSeries.fft(mode="transient")` / `TimeSeries._fft_transient` | [Time Series API](../reference/api/timeseries.rst) / [TimeSeries](../reference/TimeSeries.md) | {ref}`Objective Evidence <validated-en-objective-evidence>` | [Signal Extraction](tutorials/case_signal_extraction.ipynb) |
| **VIF correction** | `calculate_correlation_factor()` | [Spectral API](../reference/api/spectral.rst) / [Spectral Estimation](../reference/Spectral.md) | {ref}`Objective Evidence <validated-en-objective-evidence>` | [Bootstrap Guide](tutorials/case_bootstrap_gls_fitting.ipynb) |
| **Forecast timing** | `ArimaResult.forecast()` | [Time Series API](../reference/api/timeseries.rst) / [TimeSeries](../reference/TimeSeries.md) | {ref}`Objective Evidence <validated-en-objective-evidence>` | [Advanced ARIMA](tutorials/advanced_arima.ipynb) |
| **MCMC / GLS likelihood** | `fit_series()` / `GeneralizedLeastSquares` | [Fitting API](../reference/api/fitting.rst) / [gwexpy.fitting](../reference/fitting.md) | {ref}`Objective Evidence <validated-en-objective-evidence>` | [Bootstrap Guide](tutorials/case_bootstrap_gls_fitting.ipynb) |
| **Adaptive whitening** | `TimeSeriesMatrix.whiten_channels()`, `whiten_matrix()`, `gwexpy.signal.preprocessing.whiten()`, `WhiteningModel` | [Preprocessing API](../reference/api/preprocessing.rst) | {ref}`Objective Evidence <validated-en-objective-evidence>` | [ML Preprocessing Case Study](tutorials/case_ml_preprocessing.ipynb) |

---

(validated-algorithms-how-to-read)=
## How to Read This Page

- If you want the shared prerequisites, time-system assumptions, and FFT conventions first, start with [Prerequisites and Conventions](prerequisites_and_conventions.md).
- If you want hands-on usage before reading the audit notes, use the exact tutorial linked in the summary table rather than the general tutorial index.
- If you want the implementation-facing APIs first, start with [Fields API](../reference/api/fields.rst), [Time Series API](../reference/api/timeseries.rst), [Spectral API](../reference/api/spectral.rst), [Fitting API](../reference/api/fitting.rst), and [Preprocessing API](../reference/api/preprocessing.rst).
- If you want the repository-backed evidence behind the summaries, continue to the {ref}`Objective Evidence <validated-en-objective-evidence>`, {ref}`Source References <validated-en-source-references>`, and Audit Trail sections below.

(validated-algorithms-detail-sections)=
## Detailed Algorithm Basis and Assumptions

(validated-en-k-space)=
### 1. k-space Calculation
**Target**: {meth}`gwexpy.fields.ScalarField.fft_space`

Angular wavenumber calculation follows the standard physics definition $k = 2\pi / \lambda$.

**Assumptions**:
- Spatial coordinates ($x, y$) must be **Uniformly Spaced**.
- For non-uniform grids, a correct wavenumber axis cannot be obtained without prior interpolation.

**Source reference**: {ref}`S1 <validated-en-source-references>`

**Related tutorial**
- [Field Intro](tutorials/field_scalar_intro.ipynb)

**Related API**
- [Fields API](../reference/api/fields.rst)
- [ScalarField](../reference/ScalarField.md)

**Related theory**
- [Prerequisites and Conventions](prerequisites_and_conventions.md)
- [Architecture and Data Flow](architecture.md)

---

(validated-en-transient-fft)=
### 2. Transient FFT (Amplitude Spectrum)
**Target**: `TimeSeries._fft_transient`

Uses an amplitude-preserving convention rather than density, allowing direct reading of time-domain peak amplitudes.

**Assumptions**:
- No window function is applied to the input signal (assumes Rectangular window).
- For data with windows already applied, separate correction for coherent gain is required.

**Source reference**: {ref}`S5 <validated-en-source-references>`

**Related tutorial**
- [Signal Extraction tutorial](tutorials/case_signal_extraction.ipynb)

**Related API**
- [Time Series API](../reference/api/timeseries.rst)
- [TimeSeries](../reference/TimeSeries.md)

**Related theory**
- [Prerequisites and Conventions](prerequisites_and_conventions.md)
- [Numerical Stability](numerical_stability.md)

---

(validated-en-vif)=
### 3. VIF (Variance Inflation Factor)
**Target**: {func}`gwexpy.spectral.estimation.calculate_correlation_factor`

Corrects for the reduction in effective sample size caused by overlapping segments in spectral estimation methods like Welch's.

Here, VIF is not meant as the regression-style Variance Inflation Factor used in multicollinearity diagnostics. In the codebase it is exposed as `calculate_correlation_factor()` because the API is describing the concrete operation: computing the overlap-induced correlation correction factor.

**Assumptions**:
- The data must be **Weakly Stationary**.
- VIF may under- or over-estimate variance if non-stationary glitches or step responses are present.

**Source reference**: {ref}`S2 <validated-en-source-references>`

**Related tutorial**
- [Bootstrap GLS fitting case study](tutorials/case_bootstrap_gls_fitting.ipynb)

**Related API**
- [Spectral API](../reference/api/spectral.rst)
- [Spectral Estimation](../reference/Spectral.md)

**Related theory**
- [Prerequisites and Conventions](prerequisites_and_conventions.md)

---

(validated-en-arima-forecast)=
### 4. Forecast Timestamp (ARIMA)
**Target**: {meth}`gwexpy.timeseries.arima.ArimaResult.forecast`

Maintains GPS continuity according to LIGO conventions for future timestamp prediction.

A representative update rule is `forecast_t0 = t0 + n_obs * dt`, where

- `t0`: start GPS time of the original series
- `n_obs`: number of observed samples used for the fit
- `dt`: sampling interval in seconds

This is the quantity mapping assumed when forecast timestamps are extended forward.

**Assumptions**:
- The time system must be **GPS Time (no leap seconds)**.
- Using this in time systems with leap seconds (like UTC) will result in a 1-second offset in future predictions.
- Only the timestamps are covered here. Forecast values and intervals depend on the amplitude of the input data ({ref}`known limitation <timeseries-arima-amplitude-en>`).

**Source reference**: {ref}`S3 <validated-en-source-references>`

**Related tutorial**
- [Advanced ARIMA tutorial](tutorials/advanced_arima.ipynb)

**Related API**
- [Time Series API](../reference/api/timeseries.rst)
- [TimeSeries](../reference/TimeSeries.md)

**Related theory**
- [Prerequisites and Conventions](prerequisites_and_conventions.md)

(validated-en-mcmc-gls)=
### 5. MCMC / GLS Likelihood
**Target**: `run_mcmc`, `GLS`

For complex-valued residuals, the MCMC likelihood path assumes a Hermitian quadratic form `r.conj() @ cov_inv @ r` and then takes the real part. In practice, this means the API can accept complex residual vectors without silently dropping the imaginary component.

**Assumptions**:
- `cov_inv` should be close to Hermitian positive-definite.
- The implementation is intended for a circular-complex-Gaussian-style treatment of residuals rather than a naive "real-part only" model.

**Source reference**: {ref}`S5 <validated-en-source-references>`

**Related tutorial**
- [Bootstrap GLS fitting case study](tutorials/case_bootstrap_gls_fitting.ipynb)

**Related API**
- [Time Series API](../reference/api/timeseries.rst)
- [Fitting API](../reference/api/fitting.rst)
- [gwexpy.fitting](../reference/fitting.md)

**Related theory**
- [Prerequisites and Conventions](prerequisites_and_conventions.md)
- [Numerical Stability](numerical_stability.md)

---

(validated-en-adaptive-whitening)=
### 6. Adaptive Whitening
**Target**: `TimeSeriesMatrix.whiten_channels(eps="auto")`, `whiten_matrix()`, `gwexpy.signal.preprocessing.whiten()`, `WhiteningModel`

Adaptive whitening chooses `eps` relative to the input variance so that PCA/ZCA channel whitening remains well behaved when the covariance has very small eigenvalues. `TimeSeries.whiten()` is a separate ASD-based method without `eps`.

**Assumptions**:
- One covariance is estimated from the whole input, so the data are treated as stationary over that span.
- The adaptive `eps` is intended to stabilize small eigenvalues, not to compensate for clearly non-stationary bursts.

**Source reference**: {ref}`S4 <validated-en-source-references>`

**Related tutorial**
- [ML Preprocessing Case Study](tutorials/case_ml_preprocessing.ipynb)

**Related API**
- [Preprocessing API](../reference/api/preprocessing.rst)

**Related theory**
- [Numerical Stability](numerical_stability.md)
- [Prerequisites and Conventions](prerequisites_and_conventions.md)

---

(validated-algorithms-audit-trail)=
## Audit Trail

The public audit trail is summarized on this page so readers do not need to follow
developer-only or historical review artifacts. The validation summary table above
records the reviewed algorithm families, while each per-algorithm section records
the public-facing assumptions, implementation status, and related theory links.

(validated-algorithms-related-documents)=
## Related Documents for Validation

- [Numerical Stability](numerical_stability.md) - Precision management
- [Prerequisites and Conventions](prerequisites_and_conventions.md) - Shared assumptions for time systems and FFT conventions
- [Verification and Quality Signals](verification_and_quality.md) - Public notebook, I/O, and coverage evidence map
- [Glossary](glossary.rst) - Glossary of algorithms
- [Fields API](../reference/api/fields.rst)
- [Time Series API](../reference/api/timeseries.rst)
- [Spectral API](../reference/api/spectral.rst)
- [Fitting API](../reference/api/fitting.rst)
- [Preprocessing API](../reference/api/preprocessing.rst)

(validated-algorithms-next-to-read)=
## Next to Read

- [Prerequisites and Conventions](prerequisites_and_conventions.md) - Shared assumptions behind the validation notes
- [Numerical Stability](numerical_stability.md) - Stabilization behavior referenced by adaptive whitening
- [Architecture and Data Flow](architecture.md) - Container and API design context behind the validated methods
- [Tutorial Index](tutorials/index.rst) - Task-oriented notebooks that show the methods in use
