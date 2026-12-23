# TimeSeries

<!-- reference-summary:start -->

**Stability:** Stable

## What it is

Use `TimeSeries` for a single regularly sampled time-domain channel with GWexpy signal-processing, modeling, and interoperability extensions.

## Forecast uncertainty and HDF5

`forecast(..., percentiles=[10, 50, 90])` is equivalent to `quantiles=[0.1, 0.5, 0.9]`; supply only one of these arguments. The result exposes `result.percentiles[90]` and `result.quantiles[0.9]` as the same series.

HDF5 stores the central series and its uncertainty as separate datasets, with a root sidecar describing their statistical roles. GWexpy restores these relationships on read, including for a selected time window. A missing or invalid referenced dataset raises an error. Files without the sidecar retain their ordinary read behavior. External modifications can invalidate the relationships; automatic repair is not supported.

Update the primary series to replace its uncertainty. Directly overwriting an attached dataset through GWexpy raises an error so that the stored relationship does not become stale.

For a file with one primary and its companions, GWexpy can select the primary automatically. GWpy's `TimeSeries.read` requires `path=` when the file contains multiple datasets; its `TimeSeriesDict.read` exposes the datasets as flat keys.

## Representative Signatures

```python
TimeSeries(data, unit=None, t0=None, dt=None, sample_rate=None, times=None, ...)
TimeSeries.fft(fftlength=None, overlap=0, window="hann", ...)
```

## Minimal Example

```python
from gwexpy.timeseries import TimeSeries
import numpy as np

ts = TimeSeries(np.random.randn(1024), sample_rate=1024, unit="strain")
psd = ts.psd(fftlength=1.0)
```

## Related Theory

- [Physics Models](../user_guide/physics_models.md)
- {ref}`Transient FFT validation <validated-en-transient-fft>` - Amplitude-spectrum assumptions for transient FFT mode
- {ref}`ARIMA forecast timing validation <validated-en-arima-forecast>` - GPS timestamp assumptions for forecast extension
- {ref}`MCMC / GLS likelihood validation <validated-en-mcmc-gls>` - Likelihood assumptions when fitting time-series data
- [FFT_Conventions](FFT_Conventions.md)
- [Prerequisites and Conventions](../user_guide/prerequisites_and_conventions.md)

## Related Tutorials

- [GWpy Migration Guide](../user_guide/gwexpy_for_gwpy_users_en.md)
- [Signal Extraction](../user_guide/tutorials/case_signal_extraction.ipynb)
- [Advanced ARIMA](../user_guide/tutorials/advanced_arima.ipynb)

## API Reference

The detailed generated API continues below on this page.

<!-- reference-summary:end -->


**Inherits from:** [`gwpy.timeseries.TimeSeries`](https://gwpy.readthedocs.io/en/latest/reference/gwpy.timeseries.TimeSeries/)

Extended TimeSeries with full gwexpy functionality.

## Physical Context

`TimeSeries` represents a **single-channel time-domain signal**. Use it when each sample corresponds to one physical instant of a measured or simulated quantity such as gravitational-wave strain, ground velocity, voltage, control error, or microphone output.

- **Time-axis semantics**: `t0`, `dt`, `sample_rate`, and `times` define the physical timing of the segment. In particular, `fetch()` and `fetch_open_data()` results are usually passed downstream with GPS timing intact for segment-based or event-synchronized analysis.
- **Unit semantics**: `unit` is not decorative metadata. It affects how filtering, differentiation/integration, fitting, and frequency-domain interpretation are understood. Explicit units such as `strain`, `m/s`, or `V` make later `1/Hz`-style spectra easier to interpret consistently.
- **Regular sampling assumption**: `TimeSeries` assumes regularly sampled data. For irregular events or interval tables, use `SegmentTable`/table objects instead. For multi-channel workflows, prefer `TimeSeriesMatrix` or `TimeSeriesDict`.

## Analysis Notes

### Before FFT or PSD

`fft()`, `psd()`, `asd()`, and `spectrogram()` map a time-domain signal into frequency-domain summaries. The critical assumptions are not just the samples themselves, but also the **window length, overlap, window function, and averaging convention**.

- use `psd()` or `asd()` when you want a representative stationary-noise summary
- use `spectrogram()` or `q_transform()` when transient bursts or chirps matter
- check [FFT_Conventions](FFT_Conventions.md) and the validation pages before comparing amplitudes across methods

`TimeSeries.spectrogram2(fftlength, overlap=..., window=...)` builds a
**non-averaged** spectrogram from periodograms. Unlike `spectrogram()`, it
does not accept an FFT-averaging `method` option: additional keyword arguments
are passed to `scipy.signal.periodogram`. That function has no `method`
parameter, so a `method` keyword such as `method='mean'` raises a `TypeError`.
With GWpy 4.0.1, `nproc` values above 1 raise an `AttributeError`; use the
default `nproc=1`.
To choose an averaging method, use `spectrogram(stride=..., method='welch')`
(or `'median'`) instead.

### Meaning of preprocessing

`detrend()`, `highpass()`, `whiten()`, `standardize()`, and `impute()` are not only cosmetic transformations. They decide **which physical components are preserved and which systematic effects are suppressed**.

- `detrend()` / `highpass()` remove low-frequency drift or offsets
- `whiten()` is useful before detection-oriented visualization, correlation analysis, or broad-band comparison
- `impute()` fills gaps, but the filled region should not be interpreted as direct physical measurement

### Common misreadings

1. comparing samples without checking `sample_rate` or `t0`
2. treating a preprocessed series as if it were the original raw physical quantity
3. comparing FFT-based outputs without checking units or amplitude conventions
4. expecting a single-channel series to encode multi-channel causality or spatial structure by itself

(timeseries-arima-amplitude-en)=
### Known limitation: ARIMA results depend on the data amplitude

`fit_arima()`, `arima()`, `ar()`, `ma()`, and `arma()` are not scale invariant. When the standard deviation of the noise that drives the series (roughly, the residual standard deviation) is far from 1, coefficients, forecasts, confidence intervals, standard errors, likelihood, and AIC can be wrong. No warning is raised.

- Agreement with the unit-scale result has been checked for residual standard deviations from about 0.1 to 100. MA and ARMA forecasts already differ slightly at 0.01, and at strain amplitudes (1e-21) intervals and `sigma2` are wrong by many orders of magnitude.
- A large offset can do the same when the noise is of order 1: with `d=1`, an offset of 1e9 added to unit noise gave a wrong AR coefficient.
- `model.res.mle_retvals["converged"]` does not separate wrong fits from correct ones.
- `method="burg"` does not avoid it. In an AR(1) check the coefficient stayed correct, but its standard error was already wrong at a noise level of 1e-4, the forecast interval at 9e-7, and the forecasts and residuals at 1e-7.
- `auto=True` can select a different order.

Normalize the data before fitting, then restore the amplitude and unit of the results:

```python
import numpy as np
from gwexpy.timeseries import TimeSeries


def forecast_normalized(series, steps, order=(1, 0, 0), **arima_options):
    offset = series.value.mean()
    scale = np.std(np.diff(series.value))  # rough size of the driving noise
    normalized = TimeSeries(
        (series.value - offset) / scale, t0=series.t0, dt=series.dt
    )
    model = normalized.arima(order=order, **arima_options)

    residual_std = np.std(model.residuals().value[order[1] :])
    if not 0.1 < residual_std < 100:
        raise ValueError(f"adjust scale: residual std is {residual_std:g}")

    def restore(part):
        values = part.value * scale + offset
        return TimeSeries(values, t0=part.t0, dt=part.dt, unit=series.unit)

    forecast, interval = model.forecast(steps=steps)
    return restore(forecast), restore(interval["lower"]), restore(interval["upper"])


rng = np.random.default_rng(0)
values = np.zeros(2000)
for i in range(1, values.size):
    values[i] = 0.7 * values[i - 1] + rng.standard_normal()

unit_amplitude = TimeSeries(values, t0=0, sample_rate=256, unit="strain")
strain = TimeSeries(1e-21 * values, t0=0, sample_rate=256, unit="strain")

reference = forecast_normalized(unit_amplitude, steps=5)
result = forecast_normalized(strain, steps=5)

# forecast, lower and upper bounds are proportional to the input amplitude
for expected, got in zip(reference, result):
    np.testing.assert_allclose(got.value / 1e-21, expected.value, rtol=1e-4)
```

For `d > 0`, pass `trend="n"`, or `trend="t"` for a drift when `d=1` (the default constant term is rejected there).

The other results of the model fitted to the normalized data convert as follows (checked without seasonal terms):

| Result | Value in the original units |
| --- | --- |
| Forecast, interval, `predict()` | `value * scale + offset` |
| Residuals | `value * scale` (do not add `offset`) |
| AR and MA coefficients | unchanged |
| `sigma2` | `sigma2 * scale**2` |
| Constant term (`d=0`) | `offset + scale * const` |
| Linear trend (`trend="ct"`, `d=0`) or drift (`trend="t"`, `d=1`) | `scale * slope` (no `offset`) |

Likelihood and AIC refer to the normalized data.

## Where to go next

- conventions for moving from time to frequency: [FFT_Conventions](FFT_Conventions.md)
- detector data access and direct I/O: [I/O Formats](../user_guide/io_formats.md)
- migration context from GWpy: [GWpy Migration Guide](../user_guide/gwexpy_for_gwpy_users_en.md)
- time-frequency method trade-offs: [Time-Frequency Comparison Guide](../user_guide/tutorials/time_frequency_comparison.md)
- forecasting workflows: [Advanced ARIMA](../user_guide/tutorials/advanced_arima.ipynb)

## Key Extensions

### Statistics and Correlation

- **`correlation(other, method="pearson", ...)`**
  Compute correlation with another TimeSeries.
  Methods: `"pearson"`, `"kendall"`, `"mic"`, `"distance"`.
- **`partial_correlation(other, controls=None, ...)`**
  Compute partial correlation controlling for third-party variables.
- **`fastmi(other, grid_size=128)`**
  Compute mutual information using the FastMI (FFT-based) estimator.
- **`granger_causality(other, maxlag=5)`**
  Test for Granger causality between series.

### Signal Processing

- **`hilbert()` / `envelope()`**
  Compute the analytic signal and its amplitude envelope.
- **`mix_down(f0)`**
  Demodulate the signal at a specific carrier frequency.
- **`fft(mode="steady"|"transient", ...)`**
  Enhanced FFT with zero-padding and window management options.

### Modeling and Preprocessing

- **`arima(order=(p,d,q))`**
  Fit an ARIMA time-series model. Results depend on the data amplitude: see the {ref}`known limitation <timeseries-arima-amplitude-en>`.
- **`forecast(backend="chronos", horizon=..., quantiles=(0.1, 0.5, 0.9))`**
  Run zero-shot forecasting with an optional pretrained backend (`backend="chronos"` via `pip install "gwexpy[chronos]"` or `backend="timesfm"` via `pip install "gwexpy[timesfm]"`). `horizon` is a time span in seconds (numeric or Astropy time `Quantity`, with `N_pred = floor(horizon / dt)`). Returns a `TimeSeries` directly whose values are the 0.5 quantile (median, `.center_kind == "median"`, `.estimate_mean is None`), with uncertainty metadata (`.lower`, `.upper`, `.quantiles`, `.uncertainty_kind == "predictive"`, `.interval_levels`) attached; use `.to_timeseriesdict()` to expand into independent `TimeSeries` entries. For `backend="timesfm"`, `quantiles` must be a subset of `(0.1, 0.2, ..., 0.9)` and `N_pred <= 1024`.

  `backend="chronos-bolt"` uses the Chronos extra. For `backend="timestral"`, Python 3.10 or newer is required; install the upstream package with `pip install git+https://github.com/mistralai/timestral.git`. The Timestral code is Apache-2.0, but the model weights use a separate "Modified MIT" license with usage restrictions; consult the [pinned model license](https://huggingface.co/mistralai/Timestral-209M/blob/9874d252ab0aae16f7f7c999f98f98d6ad7d8365/LICENSE) before use. When every input sample is non-negative, Timestral forecasts are clipped at zero in physical units; this is a heuristic based on the observed input, not a statement that the physical quantity is non-negative.
- **`impute(method="interpolate")`**
  Handle missing values (NaNs) in the data.
- **`standardize(method="zscore")`**
  Rescale data to zero mean and unit variance.

## Examples

```python
from gwexpy.timeseries import TimeSeries
ts = TimeSeries.fetch_open_data('H1', 1126259446, 1126259478)

# Compute nonlinear correlation
mic_score = ts.correlation(other_ts, method="mic")

# Standardize and compute envelope
env = ts.standardize().envelope()
```

## Pickle / shelve portability

:::{warning}
Never unpickle data from untrusted sources. ``pickle``/``shelve`` can execute
arbitrary code on load.

:::
gwexpy pickling prioritizes portability: unpickling returns **GWpy types**
so that loading does not require gwexpy to be installed.
