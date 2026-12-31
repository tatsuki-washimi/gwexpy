# Noise

<!-- reference-summary:start -->

**Stability:** Stable

## What it is

Use the noise helpers to generate detector-noise models, synthetic ASD curves, and time-domain noise or waveform surrogates.

## Representative Signatures

```python
from_pygwinc(model, frequencies=None, quantity="strain", **kwargs)
gaussian(duration, sample_rate, std=1.0, mean=0.0, ...)
```

## Minimal Example

```python
from gwexpy.noise.wave import gaussian

noise = gaussian(duration=1.0, sample_rate=1024, std=0.1)
```

## Related Theory

- [Validated Algorithms](../user_guide/validated_algorithms.md)

## Related Tutorials

- [Tutorial Index](../user_guide/tutorials/index.rst)
- [Getting Started](../user_guide/getting_started.md)

## API Reference

The detailed generated API continues below on this page.

<!-- reference-summary:end -->


Utilities for detector and environmental noise models, including ASD helpers
and time-domain synthesis.
The `gwexpy.noise` module is organized into two submodules:

- `gwexpy.noise.asd`: Functions that return Amplitude Spectral Density (`FrequencySeries`)
- `gwexpy.noise.wave`: Functions that return time-series waveforms (`TimeSeries`)

## gwexpy.noise.asd

Functions for generating Amplitude Spectral Density. All functions return `FrequencySeries`.

### Detector Noise Models

| Function | Description |
|----------|-------------|
| `from_pygwinc(model, frequencies=None, quantity='strain', **kwargs)` | Generate ASD from pyGWINC detector noise models (aLIGO, AdV, etc.). Without `frequencies`, the keyword arguments `fmin` (default 10.0), `fmax` (4000.0) and `df` (1.0) set the frequency array |
| `from_obspy(model, frequencies=None, quantity='acceleration')` | Generate ASD from ObsPy seismic noise models (NLNM, NHNM) |

### Colored Noise ASD

| Function | Description |
|----------|-------------|
| `power_law(exponent, amplitude=1.0, f_ref=1.0, frequencies=...)` | Generate power-law ASD (f^-exponent) |
| `white_noise(amplitude, frequencies=...)` | White noise ASD (flat spectrum) |
| `pink_noise(amplitude, f_ref=1.0, frequencies=...)` | Pink noise ASD (1/f^0.5) |
| `red_noise(amplitude, f_ref=1.0, frequencies=...)` | Red/Brownian noise ASD (1/f) |

### Geomagnetic Noise Models

| Function | Description |
|----------|-------------|
| `schumann_resonance(frequencies=None, modes=None, amplitude_scale=1.0, **kwargs)` | Schumann resonance model (~7.83 Hz and higher modes). `frequencies` is required |
| `geomagnetic_background(frequencies=...)` | Background geomagnetic noise model |

For `geomagnetic_background`, the default output is pT/Hz^(1/2). Without `unit`, an `amplitude_1hz` below 1e-9 is read as Tesla and multiplied by 1e12, so the default `10e-12` gives 10 pT/Hz^(1/2). Passing `unit` disables this conversion. To avoid ambiguity, pass `amplitude_1hz` and `unit` together, for example `amplitude_1hz=10.0, unit="pT / Hz^(1/2)"`. With `unit="pT / Hz^(1/2)"` alone, the default `10e-12` is used as is and gives 1e-11 pT/Hz^(1/2).

### Spectral Line Shapes

| Function | Description |
|----------|-------------|
| `lorentzian_line(f0, amplitude, Q=None, gamma=None, frequencies=...)` | Lorentzian line shape (ASD). Give `Q` or `gamma`. `gamma` is the half-width at half power: `amplitude/√2` at `f0 ± gamma` |
| `gaussian_line(f0, amplitude, sigma, frequencies=...)` | Gaussian line shape |
| `voigt_line(f0, amplitude, sigma, gamma, frequencies=...)` | Voigt profile (convolution of Gaussian and Lorentzian) |

The two `gamma` definitions differ. In `voigt_line`, `gamma` is the half-width at half maximum of the Lorentzian component of the ASD: as `sigma` goes to 0, the ASD is `amplitude/2` at `f0 ± gamma`. In `lorentzian_line`, the ASD there is `amplitude/√2`.

## gwexpy.noise.wave

Functions for generating time-series waveforms. All functions return `TimeSeries`.

### Noise Generators

| Function | Description |
|----------|-------------|
| `gaussian(duration, sample_rate, std=1.0, mean=0.0, ...)` | Gaussian (normal) white noise |
| `uniform(duration, sample_rate, low=-1.0, high=1.0, ...)` | Uniform white noise |
| `colored(duration, sample_rate, exponent, amplitude=1.0, ...)` | Power-law colored noise |
| `white_noise(duration, sample_rate, amplitude=1.0, ...)` | White noise (exponent=0) |
| `pink_noise(duration, sample_rate, amplitude=1.0, ...)` | Pink noise (1/f^0.5 spectrum) |
| `red_noise(duration, sample_rate, amplitude=1.0, ...)` | Red/Brownian noise (1/f spectrum) |
| `from_asd(asd, duration, sample_rate, ...)` | Generate colored noise from ASD |

### Periodic Waveforms

| Function | Description |
|----------|-------------|
| `sine(duration, sample_rate, frequency, ...)` | Sine wave |
| `square(duration, sample_rate, frequency, amplitude=1.0, phase=0.0, duty=0.5, ...)` | Square wave |
| `sawtooth(duration, sample_rate, frequency, amplitude=1.0, phase=0.0, width=1.0, ...)` | Sawtooth wave |
| `triangle(duration, sample_rate, frequency, ...)` | Triangle wave |
| `chirp(duration, sample_rate, f0, f1, t1=None, method='linear', ...)` | Swept-frequency cosine (chirp) |

### Transient Signals

| Function | Description |
|----------|-------------|
| `step(duration, sample_rate, t_step=0.0, amplitude=1.0, ...)` | Step (Heaviside) function |
| `impulse(duration, sample_rate, t_impulse=0.0, amplitude=1.0, ...)` | Impulse signal |
| `exponential(duration, sample_rate, tau, amplitude=1.0, t_start=0.0, decay=True, ...)` | Exponential (decay/growth) |

## Examples

```python
import numpy as np

from gwexpy.noise.wave import sine, gaussian, chirp, from_asd
from gwexpy.noise.asd import from_pygwinc, schumann_resonance

# Sine wave
wave = sine(duration=1.0, sample_rate=1024, frequency=10.0)

# Gaussian noise
noise = gaussian(duration=1.0, sample_rate=1024, std=0.1)

# Chirp (swept sine)
sweep = chirp(duration=1.0, sample_rate=1024, f0=10, f1=100)

# Detector strain ASD from pyGWINC
asd = from_pygwinc('aLIGO', quantity='strain', fmin=4.0, fmax=1024.0, df=0.01)
noise = from_asd(asd, duration=128, sample_rate=2048, t0=0)

# Schumann resonance model
sch_asd = schumann_resonance(frequencies=np.arange(1.0, 50.0, 0.1))
```

