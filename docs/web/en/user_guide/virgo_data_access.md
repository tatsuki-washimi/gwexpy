# Virgo data access

GWexpy is an analysis layer for GWpy-compatible data, not a replacement for dataDisplay or a DAQ or real-time control system. Frame files are the primary route for channel data; dataDisplay remains useful for channel discovery, inspection and operational plotting.

## Frame data

Use a single `.gwf` file or a list of frames. Lists can be merged chronologically with gap and overlap controls. For commissioning, read multiple channels with `TimeSeriesDict`; use `TimeSeries` for a single channel.

```python
from gwexpy.timeseries import TimeSeriesDict

channels = ["V1:ENV_CEB_MIC", "V1:Hrec_hoft_20000Hz"]
data = TimeSeriesDict.read(["frame1.gwf", "frame2.gwf"], channels, format="gwf")
```

These channel names are examples from Virgo training material; availability depends on GPS time, data type and site environment. Check each result's `t0`, `dt`, `unit`, `channel`, name and span before analysis. Raw, trend and reduced data contain different products and sampling, so choose the appropriate frame source.

A Virgo `.ffl` is a frame list. Direct reads failed in a synthetic test with GWpy 4.0.2 and GWexpy 0.2.10; expand an ordinary list first:

```python
from gwpy.io.cache import read_cache
frames = read_cache("frames.ffl")
data = TimeSeriesDict.read(frames, channels, format="gwf")
```

Nested `.ffl` expansion has not been verified. Site paths and channel availability depend on the local installation.

## dataDisplay plot products

**ROOT files contain processed plot products, not necessarily raw channel data.** Filters, resampling, windows and averaging may have already been applied.

Install `pip install 'gwexpy[root]'` and pass `format="root.datadisplay"` explicitly. TIME maps to `TimeSeries` or `TimeSeriesDict`, FFT to `FrequencySeries` or `FrequencySeriesDict`, and FFTTIME to `Spectrogram` or `SpectrogramDict`. Other plot types are not supported. Canvas layouts were tested with real ROOT 5/6 samples; plain histogram files have only synthetic coverage.

```python
from gwexpy.timeseries import TimeSeriesDict
plots = TimeSeriesDict.read("plots.root", format="root.datadisplay")
```

FFT labels ending in `/Hz` are rejected by default because normalization is unverified. `allow_unverified_normalization=True` retains values and label with a warning; alternatively `assume_bin_rms_amplitude=True` divides by `sqrt(df)` under an unverified bin-RMS assumption. These options are mutually exclusive. FFTTIME always warns that normalization is unverified and preserves stored values. dB and median-normalized plots are rejected. Plain histogram timestamps lose fractional seconds; duplicate channel keys require `key="name"`.

See [I/O formats](io_formats.md), [interop](interop.md), and [Fourier Transform and Spectral Conventions](https://github.com/tatsuki-washimi/gwexpy/blob/main/docs_redesign/explanation/spectral_conventions.md) for background. GWexpy does not automate dataDisplay, connect to its shared memory or dataSender, or intervene in real-time control. Script-generated Virgo HDF5 has no verified profile here.
