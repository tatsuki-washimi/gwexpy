---
myst:
  html_meta:
    description: "Choose the right direct file or network I/O path in GWexpy, including supported formats, read/write limits, fetch routes, and when to set format= explicitly."
---

<a id="io-formats-en-top"></a>

# File I/O Supported Formats Guide

For Virgo frames and dataDisplay products, see the [Virgo data access guide](virgo_data_access.md).

> **Page Role:** Guide

This is the end-user I/O guide for `gwexpy`.
This page only covers the public `.read()` / `.write()` / `fetch()` style APIs that users call directly to read, write, or fetch data.

It does **not** cover `to_*()` / `from_*()` conversions or object bridges to xarray, ROOT objects, or Zarr arrays. If the question is "how do I convert this object into another library or container?", that belongs to interop instead. For those topics, see the [interop tutorial](tutorials/intro_interop.ipynb) and the [interop API reference](../reference/api/interop).

## At a Glance

| Item | Details |
| --- | --- |
| **Audience** | Users choosing a direct file or network I/O path for `gwexpy` objects |
| **Prerequisites** | Basic familiarity with `TimeSeries` / `TimeSeriesDict`, file extensions, and the difference between direct I/O and interop conversion |
| **Use Cases** | Pick a supported format, decide when to set `format=`, identify read/write limits, and avoid confusing direct I/O with object conversion |
| **Search Hints** | file I/O, direct I/O, `read`, `write`, `fetch`, HDF5, GWF, MiniSEED, Zarr, NDS2, GWOSC |

**Search hints:** file I/O, direct I/O, `read`, `write`, `fetch`, HDF5, GWF, MiniSEED, Zarr, NDS2, GWOSC

:::{warning}
**Security Warning: Pickle Files**

**Pickle** (:term:`Pickle`) is convenient, but reading Pickle files from untrusted sources is dangerous. A malicious Pickle file can execute arbitrary code on your system.

For data sharing and long-term storage, prefer structured formats such as **HDF5**, **GWF**, or **Zarr**.
:::

:::{warning}
**Data Warning: GWF Files That Earlier Releases Wrote with FrameL**

FrameL is the backend used by default when frameCPP is not installed. With it, earlier releases stored other values, without an error, for these arrays:

- reversed arrays: the output of `filter()`, `bandpass()`, `lowpass()`, `highpass()`, `notch()`, and `zpk()` with their default settings, and of `resample(..., ftype="iir")`
- strided arrays, such as `ts[::2]` and `.real` / `.imag` of complex series
- non-native-endian arrays, for example data from FITS files, or from HDF5 or netCDF files that store big-endian values

**A file written from a reversed array has only its first sample in place; the rest was read from memory outside the array, so the file can contain unrelated data from the memory of the process that wrote it. Write such files again from the source data, and do not share the old ones.** This was observed with synthetic data; we know of no case where information was exposed through an actual file.

Compare files written from the other arrays with the source data. `StateVector.write()`, `StateVectorDict.write()`, and writes of GWpy's own classes still behave as earlier releases did.

`StateVector.write()`, `StateVectorDict.write()`, and writes of GWpy's own classes can still put unrelated memory into a file when the array is reversed; convert it first with `.astype(sv.dtype.newbyteorder("="))`.
:::

## First: Decision Rules

- If you need a **default GW storage format**, start with **HDF5**. For existing seismic or geophysical assets, start with **MiniSEED / SAC / WIN / ATS**. For general interchange, start with **CSV / NetCDF4 / Zarr**. For logger- or device-specific data, start with **GBD / TDMS / SDB / WAV / Audio**. For **MTH5**, the current public direct-I/O story is only the single **`ats.mth5`** path. A generic standalone **`format="mth5"`** route is not published yet.
- **Auto-detect is fine** when the extension uniquely selects one reader.
- GWpy-backed **`TimeSeries`** and **`TimeSeriesDict`** auto-identify native HDF5 for `.h5` / `.hdf5`; structurally identified NDScope files take precedence. Set **`format="hdf5"` explicitly** for other ambiguous or GWexpy-only HDF5 class families.
- **Set `format=` explicitly** for ambiguous extensions such as `.xml`, for custom lab extensions, or whenever auto-detection is unclear.
- **Pass `timezone` explicitly** for GBD and WIN/WIN32, whose local calendar fields do not encode a timezone.
- **Read-only / write-only matters**: `○ / ×` means a format can be read but not written.
- For richer direct-I/O objects beyond plain Series, start with **HDF5** for `Spectrogram`, `Histogram`, and `EventTable`. For terrain fields, see [Terrain Field I/O](#terrain-field-io); the broader Field I/O contract remains under audit.

## Jump Links

- <a href="#io-formats-en-quick">Quick Selection Table</a>
- <a href="#io-formats-en-basic">Basic `.read()` / `.write()` / `fetch()` Usage</a>
- <a href="#io-formats-en-a">A. GW Standards</a>
- <a href="#io-formats-en-b">B. Seismic and Geophysical Observation</a>
- <a href="#io-formats-en-c">C. General Analysis and Exchange</a>
- <a href="#io-formats-en-d">D. Loggers and Instrument Formats</a>
- <a href="#io-formats-en-dev">Developer Notes</a>

<a id="io-formats-en-quick"></a>

## Quick Selection Table

| Group | Start here when... | First format | Formats covered here |
|---|---|---|---|
| **A. GW Standards** | You want standard GW storage, exchange, or acquisition paths | **HDF5** | GWF, HDF5, hdf.ndscope, xml.diaggui, NDS2, GWOSC |
| **B. Seismic and Geophysical Observation** | You need to read existing seismic or EM observation data | **mseed** | mseed, SAC, GSE2, K-NET, WIN / WIN32, ATS, ATS.MTH5 (MTH5 standalone is status-only here) |
| **C. General Analysis and Exchange** | You need general-purpose storage or external analysis exchange | **CSV / TXT** or **Zarr** | CSV / TXT, NetCDF4, Zarr, ROOT |
| **D. Loggers and Instrument Formats** | You are working with device- or logger-specific time series | **GBD** or **TDMS** | GBD, TDMS, SDB, WAV, MP3, FLAC, OGG, M4A |

> **Note**: `NDS2` and `GWOSC` are not file formats. They are included in **A. GW Standards** because they are common GW data entry points. In the tables below, they are labeled as `network path`.

<a id="io-formats-en-basic"></a>

## Basic `.read()` / `.write()` / `fetch()` Usage

- Purpose: show the baseline direct-I/O entry points before format-specific details
- Input: file paths, an explicit `format=` when needed, or a detector/network query
- Output: `TimeSeries`, `TimeSeriesDict`, or other direct-I/O return objects

```python
from gwexpy.timeseries.collections import TimeSeriesDict
from gwexpy.timeseries import TimeSeries

# Auto-detect from extension
tsd = TimeSeriesDict.read("path/to/data.mseed")

# Explicit format
tsd = TimeSeriesDict.read("path/to/data.dat", format="mseed")

# Write out
tsd.write("output.h5", format="hdf5")

# Network path
ts = TimeSeries.fetch_open_data("H1", 1126259446, 1126259478)
```

- `.read()` / `.write()` uses the gwpy-style I/O registry.
- `.xml` is ambiguous, so **use `format="xml.diaggui"` explicitly** for DiagGUI XML data.
- `NDS2` and `GWOSC` are network paths, so data is obtained with `fetch()` / `fetch_open_data()` instead of `.read()`. A local GWOSC HDF5 strain file can be read with `TimeSeries.read(path, format="hdf5.gwosc")` (GWpy's reader); the format must be given explicitly.

(io-formats-en-supported-classes)=
## Supported Classes at a Glance

If the main question is whether a format is for a single channel or multiple channels, use this table first.

| Format / Family | Single | Multi | Other classes |
|---|---|---|---|
| **GWF / mseed / SAC / GSE2 / K-NET / WIN / WIN32 / ATS / SDB / WAV / Audio** | `TimeSeries` | `TimeSeriesDict` | Baseline end-user direct I/O pattern |
| **CSV** | `TimeSeries` | `TimeSeriesDict` | `TimeSeriesDict` also supports manifest-backed collection directories |
| **TXT** | `TimeSeries` | `TimeSeriesDict` | Multi-channel direct I/O uses collection directories |
| **nc / Zarr / GBD / TDMS** | `TimeSeries` | `TimeSeriesDict`, `TimeSeriesMatrix` | Includes matrix-style direct I/O |
| **HDF5** | `TimeSeries`, `FrequencySeries`, and related classes | `TimeSeriesDict` and related collections | Also covers `Spectrogram`, `Histogram`, and `EventTable` |
| **hdf.ndscope** | - | `TimeSeriesDict` | ndscope-compatible schema; aliases: `ndscope-hdf5`, `ndscope_hdf5`, `ndscopehdf5`, `hdf5.ndscope` |
| **hdf.gwdama** | - | `TimeSeriesDict` | GWDama hierarchical HDF5; aliases: `gwdama`, `gwdama-hdf5`; uses base `h5py` |
| **xml.diaggui** | - | `TimeSeriesDict` | Requires `products`; legacy alias: `dttxml` |
| **root.datadisplay** | - | `TimeSeriesDict`, `FrequencySeriesDict`, `SpectrogramDict` | Read-only Virgo dataDisplay plots; requires `uproot` |
| **NDS2 / GWOSC** | `TimeSeries` | - | Use `fetch()` / `fetch_open_data()` |
| **ATS.MTH5** | `TimeSeries` | - | Partial single-path support |
| **ROOT** | `EventTable` | - | Direct I/O is limited to EventTable |

- If you are unsure, start by thinking in terms of `TimeSeries` and `TimeSeriesDict`.
- `TimeSeriesMatrix` mainly matters for `NetCDF4`, `Zarr`, `GBD`, and `TDMS`.
- If you need to preserve richer objects beyond Series classes, start with **HDF5**.

## Optional Dependency Matrix

Most direct-I/O routes work in a base GWexpy install. The formats below depend
on optional packages or optional metadata helpers.

| Format / family | Optional dependency | GWexpy extra | Missing-dependency behavior |
|---|---|---|---|
| **WAV metadata** | `tinytag` | `audio` | `.read(..., extract_metadata=True)` warns and skips metadata when `tinytag` is missing; install with the `audio` or `all` extra from the [Installation Guide](installation.md). Basic WAV read/write remains available. |
| **MP3 / FLAC / OGG / M4A** | `pydub`, `tinytag` | `audio` | Audio read/write raises `ImportError`; some codecs also need an external `ffmpeg`/`libav` binary. |
| **TDMS** | `nptdms` | `io` | Reader raises `ImportError` with the required `io` extra in its install guidance. |
| **mseed / SAC / GSE2 / K-NET** | `obspy` | `seismic` | Registered reader/writer raises `ImportError` with the required `seismic` extra in its install guidance. |
| **WIN / WIN32** | `obspy` | `seismic` | Uses conditional registration: when ObsPy is unavailable, the `win` / `win32` registry entries may be absent. |
| **ATS.MTH5** | `mth5` (>=0.6.8) | `seismic` | Reader raises `ImportError` with the required `seismic` extra in its install guidance. |
| **nc / NetCDF4** | `xarray`, `netCDF4` | `netcdf4` | Reader/writer raises `ImportError` with the required `netcdf4` extra in its install guidance. |
| **Zarr** | `zarr` | `zarr` | Reader/writer raises `ImportError` with the required `zarr` extra in its install guidance. |
| **root.datadisplay** | `uproot` | `root` | Reader raises `ImportError` with the required `root` extra in its install guidance. |
| **GeoTIFF** | `rasterio` (`pyproj` for projection) | `geospatial` | `ScalarField.read()` and `.write()` require the geospatial extra. |

## Saving Fields to HDF5

> **Warning:** `.write(path, format="hdf5")` on `ScalarField`, `VectorField`, `TensorField`, and `FieldDict` **replaces an existing file without asking**, and everything in it is lost. `append=True`, `mode="a"`, `path=`, `compression=`, and other unrecognized keywords are silently ignored. Do not write to a file that holds other data. `overwrite=False` raises `FileExistsError` for an existing file instead.

To store several Fields in one file, put them in a `FieldDict` and write it once. `FieldDict.read()` requires the names of the Fields to load.

```python
import numpy as np
from astropy import units as u
from gwexpy.fields import FieldDict, ScalarField

pressure = ScalarField(np.ones((8, 2, 2, 2)), unit=u.Pa)
temperature = ScalarField(np.ones((8, 2, 2, 2)), unit=u.K)

FieldDict({"pressure": pressure, "temperature": temperature}).write(
    "fields.h5", format="hdf5", overwrite=False
)
restored = FieldDict.read("fields.h5", ["pressure", "temperature"], format="hdf5")
```

## Terrain Field I/O

`ScalarField.read(source, name, format="gsi-dem")` reads GSI FGD DEM GML tiles or a ZIP archive. Pass a sequence of tile paths to mosaic them. Missing elevations remain `NaN`. The result has shape `(1, nx, ny, 1)` with longitude and latitude pixel centers in degrees; native north-to-south latitude order is preserved. Use `axis_order="ascending"` to reverse the latitude axis and values together.

`ScalarField.read(source, name, format="geotiff", unit="m")` reads a GeoTIFF elevation band. Install `gwexpy[geospatial]` first. For a multiband file, pass a band name or `band=`. An unrecognized unit tag requires `unit=`. A band without a unit tag defaults to a dimensionless value unit. `ScalarField.write(path, format="geotiff")` writes a two-dimensional field with active georeferencing and singleton time and vertical axes.

Use `field.fill_missing()` to fill missing pixels explicitly, then `field.to_local_cartesian()` or `field.to_projected("EPSG:...")` before distance-based spatial operations. The source CRS and processing history are available in `field.geo`.

<a id="io-formats-en-a"></a>

## A. GW Standards

These are the standard GW storage, exchange, and acquisition paths.
If you are unsure, start with **HDF5**. Use **GWF** when you need external standard compatibility, and **DTTXML** for diagnostic tool output.

| Format / Path | R / W | Main entry | Best for | Notes |
|---|:---:|---|---|---|
| **GWF** (`.gwf`) | ○ / ○ | `TimeSeries.read()`, `TimeSeriesDict.read()`, `StateVector.read()`, `StateVectorDict.read()`, `.write()` | Standard LIGO/KAGRA frame exchange | Standard format, via gwpy |
| **HDF5** (`.h5`, `.hdf5`) | ○ / ○ | `TimeSeries.read()` / `.write()`, `TimeSeriesDict.read()` / `.write()`; other classes use `format="hdf5"` | Long-term storage with metadata | Native time-series HDF5 auto-identifies; prefer explicit format for other families |
| **hdf.ndscope** (`.h5`, `.hdf5`) | ○ / ○ | `TimeSeriesDict.read(..., format="hdf.ndscope")`, `.write(..., format="hdf.ndscope")` | ndscope-compatible HDF5 | The supported route is `TimeSeriesDict`. `TimeSeries.read` and `TimeSeriesMatrix.read` also load these files, outside the supported contract. `channels=` takes a list, for example `channels=["K1:B"]`; without it `TimeSeries.read` returns the first channel by name. `TimeSeriesMatrix.read` loses units and, without warning, puts channels with different sample rates, start times or lengths on one grid at the lowest rate: faster channels are decimated (no anti-aliasing), the span is cut to the common overlap, and grid points with no matching sample become NaN. Writers use `rate_hz`; readers also accept external `sample_rate`. A group holding data but neither attribute raises `ValueError` naming the group, rather than being silently skipped. Aliases: `ndscope-hdf5`, `ndscope_hdf5`, `ndscopehdf5`, `hdf5.ndscope` |
| **hdf.gwdama** (`.h5`, `.hdf5`) | ○ / ○ | `TimeSeriesDict.read(..., format="hdf.gwdama", group="run1")`, `.write(..., format="hdf.gwdama")` | GWDama hierarchical HDF5 | Specify `format` because HDF5 suffixes are shared. Nested groups are supported. Missing `sample_rate` and `dt` raises `ValueError`; missing `t0` warns and uses 0.0. Unknown HDF5 attributes round-trip. Requires only `h5py`, not `gwdama`. |
| **xml.diaggui** (`.xml`, `.xml.gz`) | ○ / × | `TimeSeriesDict.read(..., format="xml.diaggui", products="...")` | DiagGUI / DTT outputs | `products` is required; legacy alias: `dttxml` |
| **root.datadisplay** (`.root`) | ○ / × | `TimeSeriesDict.read(..., format="root.datadisplay")`, `FrequencySeriesDict.read(...)`, `SpectrogramDict().read(...)` | Virgo dataDisplay plots (TIME / FFT / FFTTIME) | Requires `uproot` (`root` extra); never auto-identified |
| **NDS2** | ○ / × | `TimeSeries.fetch()` | Detector data server access | Network path |
| **GWOSC** | ○ / × | `TimeSeries.fetch_open_data()` | Open data access | Network path |

- Purpose: compare the main GW-oriented direct-I/O and network entry points
- Input: HDF5, GWF, DTTXML, or detector/open-data access parameters
- Output: `TimeSeries`, `TimeSeriesDict`, or fetched open data

```python
from gwexpy.timeseries.collections import TimeSeriesDict
from gwexpy.timeseries import TimeSeries

tsd = TimeSeriesDict.read("data.h5")  # native HDF5 auto-identification
frame = TimeSeriesDict.read("data.gwf", format="gwf")
merged = TimeSeriesDict.read(["part0.gwf", "part1.gwf"], "H1:STRAIN", pad=float("nan"))
dtt = TimeSeriesDict.read("diag.xml", format="xml.diaggui", products="TS")
open_data = TimeSeries.fetch_open_data("H1", 1126259446, 1126259478)
```

- **HDF5** is the safest general recommendation for structured GW data.
- **`EventTable` HDF5:** pass `serialize_meta=True` to `write()` to keep column units, descriptions and masks, as in `events.write("events.h5", format="hdf5", path="events", serialize_meta=True)`. Without it, Astropy warns, units and descriptions are dropped, and masked entries come back as ordinary values (the mask is stored in a separate `<column>.mask` column). Pass the output file name as a `str`: with `format="hdf5"`, a `Path` without a directory part, such as `Path("events.h5")`, raises `TypeError` on write.
- **GWF** reads accept a list or tuple of `.gwf` files for `TimeSeries`, `TimeSeriesDict`, `StateVector`, and `StateVectorDict`. Files are merged by each decoded payload's actual time span (not filename order); equal decoded spans retain input order. Contiguous spans join normally, gaps raise by default, `pad=<value>` or `gap="pad"` fills gaps, and `gap="ignore"` concatenates without filling. Overlapping spans are rejected by default or with `gap="raise"`, while `gap="ignore"` concatenates files in decoded-span order and permits overlap concatenation. If `start` or `end` extends beyond available data, the default `gap="raise"` behavior rejects the request; use `pad=<value>` or `gap="pad"` to fill the outer interval. When `gap="pad"` is used without an explicit `pad=`, gaps and outer intervals are filled with `NaN` (matching `SeriesMatrix.append`); reading a non-floating-point channel this way raises a `ValueError`, so pass an explicit `pad=` for integer channels. `gap="ignore"` never pads missing samples, including outer `start`/`end` ranges. `TimeSeries` and `TimeSeriesDict` may auto-discover channels from the first multi-file source; multi-worker `StateVector` and `StateVectorDict` reads require an explicit channel selector.
- **GWF writes with FrameL:** `TimeSeries.write()` and `TimeSeriesDict.write()` store the values of strided, reversed, and non-native-endian arrays by handing FrameL a contiguous, native-endian copy; the data in memory is not changed. Dtypes that FrameL cannot store, such as `bool`, `int8`, or `float16`, raise `TypeError` before the file is opened; convert them with `.astype()` first. `StateVector.write()`, `StateVectorDict.write()`, and writes of GWpy's own classes are not covered: pass them `sv.astype(sv.dtype.newbyteorder("="))`, which is contiguous and native-endian. A series whose time axis is reversed (`ts[::-1]`, negative `dt`) is written but cannot be read back, as before. As in GWpy, a channel whose kind (the `type=` argument or, without it, the channel's `_ctype`) is not `proc`, `adc`, or `sim` (in any letter case) is not written, and no error is raised. For files that earlier releases wrote, see the warning at the top of this page.
- **GWF parallel reads:** all four readers accept `parallel=` and the compatible `nproc=` alias. `None`, `False`, and `1` keep serial behavior; `True` selects `min(CPU count, source count, 8)` workers; explicit worker counts must be integers from 2 through 8. Supplying both aliases raises `TypeError` before file/backend I/O. Actual multi-worker reads require a list or tuple of individual local `.gwf` frame paths (`str`, `bytes`, or `os.PathLike`). At the public parallel boundary, each `PathLike` is converted with `os.fspath` exactly once into an immutable `str`/`bytes` snapshot; that same snapshot is validated, scheduled, and passed to the spawned worker. `os.fspath` errors therefore propagate before I/O, and a `PathLike` cannot change its later resolver or worker source. Only an exact original `os.fspath` spelling that is a local regular file (including a symlink) is accepted by existence; a percent-decoded counterpart is never substituted for the resolver or worker source. Unresolved spellings are first tokenized raw: LAL cache-shaped three-to-five-token records with a GWF/path/URI-like final token are rejected even when the header fields contain arbitrary slash, backslash, drive, or UNC-like text. Bounded percent decoding then checks every stage for cache, token-boundary URI (including `file:`/`http:` forms without `//`), and composite hazards before span/backend I/O. Query/composite sources, globs, and file-like objects are also rejected. In parallel mode, expressions that join two `.gwf` names with `+`, `|`, `;`, `@`, or whitespace (including percent-encoded spellings) are intentionally rejected. The check is path-component-aware: these characters remain valid inside an ordinary filename or directory component. Windows drive and UNC single-path spellings are accepted structurally. When a filename has no encoded time segment, preflight queries the selected local backend only for scheduling validation; decoded payload spans still determine merge order. Spawn-safe workers propagate backend exceptions—including `ImportError`—unchanged; daemon processes are rejected during preflight. This is a GWF-specific extension of the existing gwpy-style unified reader interface.
- **DTTXML** changes behavior depending on `products`. Keep public direct reads on `TimeSeriesDict.read(..., format="xml.diaggui", products=...)`.
- **root.datadisplay** reads ROOT files saved by Virgo dataDisplay without PyROOT (install the `root` extra). It accepts both the canvas layout (`VDyPlot` / `VDyPlot2` inside `gDDCanvas`) and plain `TH1F` / `TH2F` copies named `<plot>_<UTC second>`. Titles `<channel>__TIME`, `__FFT` and `__FFTTIME` map to `TimeSeriesDict`, `FrequencySeriesDict` and `SpectrogramDict().read(...)`.
  - Stored axes and values are kept as written: no sample-rate rounding, no added DC bin, no spectral renormalization.
  - The `FrequencySeries` epoch is the **end** of the latest data dataDisplay used, not the start.
  - Spectra labelled `<unit>/Hz` come from dataDisplay's `hertz` mode. They are refused by default; two explicit, mutually exclusive options read them:
    - `allow_unverified_normalization=True` keeps the stored values and the stored label, with a warning.
    - `assume_bin_rms_amplitude=True` divides the stored values by `sqrt(df)` (`df` is the stored bin width) and labels the result `<unit>/sqrt(Hz)`. It assumes the stored values are RMS amplitudes per frequency bin (ASD × √df). That was confirmed numerically on one sample (see below) but not from the dataDisplay or Frv source, so a warning is issued. The original label, the assumption and the factor are kept in the provenance (`_gwexpy_io["conversion"]`). Plots not labelled `/Hz` are read unchanged.
  - No PSD conversion is ever applied. dB and median-normalized plots are refused.
  - The `FFTTIME` value label is always `<unit>/sqrt(Hz)` in dataDisplay, even when its `hertz` option changes the computation, and the file does not record that option. The normalization of `FFTTIME` values therefore cannot be confirmed from the file: every `FFTTIME` read issues a `UserWarning` and marks the provenance `label_only_hertz_option_unrecorded`. The stored values are returned unchanged.
  - Plots sharing a channel raise `ValueError`; use `key="name"` to key by histogram name.
  - Plain-histogram copies keep only the integer UTC second of the origin, and the reader warns about it.
  - What was checked on the two sample files (spectra recomputed from the `TIME` plot of the same file; one sample each from ROOT 6 and ROOT 5):
    - `Pa/sqrt(Hz)` spectra (ROOT 6 sample) are Hann-window one-sided ASDs: the `FFTTIME` columns match the recomputed ASD (median ratio 1.01–1.04, log-spectrum correlation 0.99, for a Hann window and two averaged segments), and the `FFT` and `FFTTIME` agree within about 1 % at different resolutions.
    - The ROOT 5 sample's `nT/Hz` `FFT` equals the ASD recomputed from `TIME` at the same resolution multiplied by √df (ratio 0.123–0.128 on the 50 and 100 Hz lines, √df = 0.125). This is the basis of `assume_bin_rms_amplitude`; it is one sample only.
    - The ROOT 5 sample's `FFTTIME` is not reproduced. Its frequency axis (df = 0.1 Hz, 0.1–128.2 Hz, top bin at the Nyquist frequency of `TIME`) and (time, frequency) layout are consistent, but the columns overlapping `TIME` agree with the recomputed ASD only band by band (median ratio about 0.4 at 1–10 Hz, 1.2 at 10–45 Hz, 0.4 at 55–120 Hz), the 50 Hz line (steady across `TIME`) is about 450 times lower than recomputed, and the last column is an exact copy of the previous one. The cause is unresolved, which is why `FFTTIME` is returned as stored with a warning.
    - In that sample the `FFT` epoch lies exactly at the middle of the 64 s `TIME` window, so the file does not record how the data ranges of the three plots relate.

```python
from gwexpy.frequencyseries import FrequencySeriesDict
from gwexpy.spectrogram import SpectrogramDict
from gwexpy.timeseries import TimeSeriesDict

time = TimeSeriesDict.read("gDDCanvas.root", format="root.datadisplay")
spectra = FrequencySeriesDict.read("gDDCanvas.root", format="root.datadisplay")
specgram = SpectrogramDict().read("gDDCanvas.root", format="root.datadisplay")
```
- Frequency-domain DTTXML direct shims and registry adapters are implementation-only, not part of the public direct-I/O contract. Advanced internal users handling complex transfer functions can prefer `native=True` there.
- **NDS2 / GWOSC** are shown inside group A, but explicitly marked as `network path` rather than file formats.

<a id="io-formats-en-b"></a>

## B. Seismic and Geophysical Observation

This group is for existing seismic and electromagnetic observation formats.
In practice, **MiniSEED** is the easiest starting point when you need to place a format in context.

| Format | R / W | Main entry | Best for | Notes |
|---|:---:|---|---|---|
| **mseed** (`.mseed`) | ○ / ○ | `TimeSeriesDict.read(..., format="mseed")`, `.write(..., format="mseed")` | Standard seismic waveform exchange | `gap` controls gap handling; legacy alias: `miniseed` |
| **SAC** (`.sac`) | ○ / ○ | `TimeSeriesDict.read(..., format="sac")`, `.write(..., format="sac")` | Seismic waveform analysis | Via ObsPy |
| **GSE2** (`.gse2`) | ○ / ○ | `TimeSeriesDict.read(..., format="gse2")`, `.write(..., format="gse2")` | Seismic waveform exchange | Via ObsPy |
| **K-NET** (`.knet`) | ○ / × | `TimeSeriesDict.read(..., format="knet")` | Strong-motion records | Read-only |
| **WIN / WIN32** (`.win`, `.cnt`) | ○ / × | `TimeSeriesDict.read(..., format="win", timezone="Asia/Tokyo")` | Japanese WIN datasets | Explicit timezone required, read-only |
| **ATS** (`.ats`) | ○ / × | `TimeSeries.read(..., format="ats")`, `TimeSeriesDict.read(..., format="ats")` | Metronix observation data | Native binary reader |
| **ATS.MTH5** (`format="ats.mth5"`) | ○ / × | `TimeSeries.read(..., format="ats.mth5")` | Single MTH5-backed path | Supported narrow route; `mth5>=0.6.8` |
| **MTH5 standalone** (`.h5`) | In progress | Dedicated `format="mth5"` not yet exposed | Future general MTH5 direct I/O | **Not currently a public direct-I/O format**. The only direct path today is `ats.mth5` |

- Purpose: compare common seismic and geophysical readers without overstating MTH5 support
- Input: existing waveform files such as MiniSEED, WIN/WIN32, or the limited `ats.mth5` path
- Output: `TimeSeries` or `TimeSeriesDict` objects depending on the reader

```python
from gwexpy.timeseries.collections import TimeSeriesDict
from gwexpy.timeseries import TimeSeries

tsd = TimeSeriesDict.read("data.mseed", format="mseed", gap="pad")
win = TimeSeriesDict.read("data.cnt", format="win32", timezone="Asia/Tokyo")
ats = TimeSeries.read("data.atss", format="ats.mth5")
```

- **MiniSEED** pads gaps with `NaN` by default. Use `gap="raise"` if you want failures instead.
- **K-NET** and **WIN / WIN32** are intentionally read-only. ObsPy already
  normalizes K-NET's JST header time to UTC and applies the logger correction,
  so gwexpy's `t0` is 15 seconds earlier than the K-NET header Record Time.
  At the gwexpy boundary, K-NET timestamps are absolute UTC.
- **WIN header time requires an explicit timezone** because the format header
  is timezone-naive.
- **WIN packet times must advance by exactly one second.** Duplicate or
  backward packet times and global packet gaps raise `ValueError`.
- **WIN channels may start late or end early.** Each channel keeps the `t0` of
  its first packet, but an internal gap followed by reappearance, a duplicate
  block in one packet, or a sample-rate change raises `ValueError`.
- **Malformed WIN payloads fail closed.** Packet and channel lengths and
  decoded sample counts are bounded, so truncated or overlong payloads do not
  trigger oversized reads. Cumulative deltas do not wrap at int32 bounds, and
  only a BCD year transition from `99` to `00` advances the century.
- **ATS (`format="ats"`) does not decompress.** A `.gz`, `.bz2` or `.xz`
  file, given as a path or as a `gzip`, `bz2` or `lzma` file object, gives an
  error or wrong samples, sometimes without any warning. Decompress it to an
  `.ats` file first.
- **ATS.MTH5** is the supported narrow direct path. It calls
  `mth5.read_file(..., file_type="metronix")`, requires one-dimensional
  non-empty channel data plus start/rate/component/unit metadata, preserves raw
  values, and maps Ex/Ey to mV/km and Hx/Hy/Hz to nT. Use `TimeSeries.read`;
  the `TimeSeriesDict` route is rejected explicitly. Source timing and units
  are authoritative, so reader overrides are rejected rather than ignored.
- **MTH5 standalone** is still in design/publication cleanup. Read this as **"`ats.mth5` has partial support"**, not as **"MTH5 direct I/O is generally complete."**

<a id="io-formats-en-c"></a>

## C. General Analysis and Exchange

These formats are useful for analysis notebooks, interchange, and general storage.
The key rule here is not to mix up “format choice” with “library conversion.”

| Format | R / W | Main entry | Best for | Notes |
|---|:---:|---|---|---|
| **CSV** (`.csv`) | ○ / ○ | `TimeSeries.read("data.csv")`, `TimeSeriesDict.read("data.csv")`, `TimeSeriesDict.write(..., format="csv")` | Lightweight exchange and inspection | Auto-identifies `.csv`; simple CSV exchange is metadata-light |
| **TXT** (`.txt`) | ○ / ○ | `TimeSeries.read(..., format="txt")`, `TimeSeriesDict.read(dir, format="txt")`, `TimeSeriesDict.write(dir, format="txt")` | Plain-text exchange | Multi-channel direct I/O uses collection directories |
| **nc** (`.nc`) | ○ / ○ | `TimeSeries.read(..., format="nc")`, `TimeSeriesDict.read(..., format="nc")`, `TimeSeriesMatrix.read(..., format="nc")`, `.write(..., format="nc")` | Scientific storage for time-series-oriented data | Direct I/O here is centered on TimeSeries classes; legacy format alias: `netcdf4` |
| **Zarr** (`.zarr`) | ○ / ○ | `TimeSeries.read(..., format="zarr")`, `TimeSeriesDict.read(..., format="zarr")`, `TimeSeriesMatrix.read(..., format="zarr")`, `.write(..., format="zarr")` | Chunked storage and parallel workflows | Direct I/O here is centered on TimeSeries classes |
| **ROOT** (`.root`) | ○ / ○ | `EventTable.read("events.root")`, `EventTable.write(..., format="root")` | EventTable I/O | Auto-identifies `.root`; direct I/O here is EventTable only and requires `uproot` |

- Purpose: show the general-purpose direct-I/O routes without mixing them with interop-only bridges
- Input: CSV, Zarr, ROOT, or other general exchange formats
- Output: `TimeSeriesDict`, `TimeSeriesMatrix`, or `EventTable`

```python
from gwexpy.timeseries.collections import TimeSeriesDict
from gwexpy.table import EventTable

ascii_data = TimeSeriesDict.read("data.csv")
chunked = TimeSeriesDict.read("data.zarr", format="zarr")
events = EventTable.read("events.root")
```

- **CSV** remains useful for lightweight exchange and inspection. Treat simple CSV files as metadata-light: use HDF5, GWF, Zarr, NetCDF, or a manifest-backed collection directory when name, channel, and unit metadata must be preserved.
- CSV component columns are naive civil time and use the configured
  `timezone`. Ambiguous daylight-saving folds and nonexistent gaps raise a
  line-numbered `ValueError`; the reader never chooses an offset silently.
  The numeric and generated sample-index routes ignore `timezone` with one
  warning per top-level read; numeric timestamps are absolute while generated
  indices remain relative.
- CSV validates numeric and configured component-column source cadence before
  any requested resampling. Duplicate, backward, missing, or overlarge gaps
  raise `ValueError`, and malformed source rows include their physical line
  number. Component instants are compared on the continuous GPS timeline, so a
  one-second UTC component stream that crosses a leap second without a
  representable `second=60` row fails closed as a missing sample. A finite
  positive `sample_rate` declares source cadence and is used for single-row
  input; without it, the legacy one-second fallback remains.
  `resample=` must also be finite and positive and declares only the target
  cadence. Resampled values are evaluated on that exact grid instead of
  relabelling source samples with a different `dt`. UTC component cadence uses
  continuous GPS instants so leap-second gaps fail closed. Absolute float64
  axes are accepted only when rounding error and spacing are each strictly
  below half the cadence. The 10,000,000-value cap counts requested-channel
  resampled output across the complete top-level single- or multi-file read
  before allocation.
- Numeric CSV timestamps accept `time_scale="gps"`, `"unix"`, or `"relative"`
  and an explicit `time_unit` such as `"ms"`. Relative timestamps remain relative
  without `epoch` and become absolute when an `epoch` is supplied. Configured numeric columns require a scale; unconfigured
  auto-detection retains legacy GPS seconds with a deprecation warning.
- WIN/WIN32 calendar headers have no timezone. Pass `timezone="UTC"`,
  `"Asia/Tokyo"`, or an explicit offset on every read.
- **TXT** direct I/O is more limited: single-series paths are explicit `format="txt"`, and multi-channel paths use collection directories.
- **Pickle** portability notes still exist in class references, but Pickle is not a published direct `.read()` / `.write()` format on this page.
- **NetCDF4 / Zarr** are treated here only as **direct TimeSeries-style I/O**. Field/xarray bridges belong to interop. For NetCDF, `netcdf4` is a legacy format token alias for `nc`; `.netcdf4` is not a documented auto-identified extension alias.
- **Zarr** direct I/O now expects per-array timing metadata explicitly. `sample_rate` is the primary key, `dt` is accepted as a fallback, and reads raise `ValueError` if neither is present unless you intentionally recover a legacy store with `sample_rate_override=...` or `dt_override=...`.
- **Zarr** writes a time axis that `t0`/`dt` cannot reproduce exactly (an irregular axis, or one GWpy treats as regular but that is not affine) as explicit `xindex`/`xunit` attributes, without `sample_rate`, `dt` or `t0`, and reads it back unchanged. Regular axes keep the `sample_rate`/`t0`/`dt` layout. Reading channels with explicit axes as a `TimeSeriesMatrix` requires identical coordinates in every channel; otherwise read them as a `TimeSeriesDict`.
- Zarr and direct HDF5 collection reads accept `gap="raise"`, `"ignore"`, or `"pad"` and `pad=` for a requested `start`/`end` window. The same fill value is applied to retained uncertainty series when a collection is padded; it is a fill value, not a new uncertainty estimate.
- **ROOT** object-level export/import belongs to interop. This page only covers EventTable direct I/O, which requires `uproot`.

<a id="io-formats-en-d"></a>

## D. Loggers and Instrument Formats

This group is for logger and instrument-specific time-series formats.
Time handling, units, and audio `t0` semantics are the main points to watch.

| Format | R / W | Main entry | Best for | Notes |
|---|:---:|---|---|---|
| **GBD** (`.gbd`) | ○ / × | `TimeSeries.read(..., format="gbd", timezone=...)`, `TimeSeriesDict.read(..., format="gbd", timezone=...)`, `TimeSeriesMatrix.read(..., format="gbd", timezone=...)` | GRAPHTEC loggers | `timezone` is required for published reads |
| **TDMS** (`.tdms`) | ○ / × | `TimeSeries.read(..., format="tdms")`, `TimeSeriesDict.read(..., format="tdms")`, `TimeSeriesMatrix.read(..., format="tdms")` | National Instruments data | Read-only; requires `nptdms` |
| **SDB** (`.sdb`) | ○ / × | `TimeSeries.read(..., format="sdb")`, `TimeSeriesDict.read(..., format="sdb")` | WeeWX and similar archives | Read-only; if present, every `usUnits` value must be integer `1` |
| **WAV** (`.wav`) | ○ / ○ | `TimeSeries.read(..., format="wav")`, `TimeSeriesDict.read(..., format="wav")`, `TimeSeries.write(..., format="wav")` | Uncompressed audio | Public write is single-series only; does not preserve absolute time |
| **MP3 / FLAC / OGG / M4A** | ○ / ○ | `TimeSeries.read(..., format="mp3" / "flac" / "ogg" / "m4a")`, `TimeSeriesDict.read(..., format=...)`, `.write(...)` | Compressed audio | Uses `pydub`; some formats also need `ffmpeg` |

- Purpose: highlight logger-specific and audio-specific direct-I/O requirements
- Input: logger data, SDB archives, or audio files
- Output: `TimeSeries`, `TimeSeriesDict`, or `TimeSeriesMatrix`

```python
from gwexpy.timeseries.collections import TimeSeriesDict

logger = TimeSeriesDict.read("data.gbd", timezone="Asia/Tokyo")
weather = TimeSeriesDict.read("archive.sdb", format="sdb")
audio = TimeSeriesDict.read("sound.flac", format="flac")
```

- **GBD** requires `timezone`.
- **TDMS** requires the optional `nptdms` dependency.
  With no channel timestamp, the current reader uses a custom root `DateTime`
  as an assumed UTC start or returns relative `t0=0` if no timestamp exists.
  Use `epoch=` when the acquisition epoch must be authoritative. Channel
  `unit_string` is not imported automatically; pass `unit=` when known.
  The legacy `unit_source=tdms` provenance marker does not certify unit import.
- For **HDF5 histogram collections**, `layout="dataset"` currently creates
  physical entry groups despite a `dataset-per-entry` manifest label. Treat
  this as a known layout mismatch; the physical dataset-per-entry histogram
  schema is not qualified in v0.2.5.
- **MP3 / FLAC / OGG / M4A** require the optional `pydub` dependency. MP3/M4A commonly also need `ffmpeg`.
- **SDB** accepts only `format="sdb"` and `.sdb` auto-identification. If its `usUnits` column exists, every row must be integer `1`; archives without that column retain the legacy US customary unit assumption. Its integer Unix-second `dateTime` values must have regular cadence in database storage order; duplicate, backward, missing, or overlarge gaps raise `ValueError`.
- **WAV / compressed-audio formats** do not preserve absolute timestamps. Reading with `t0=0.0` is a convenience convention, not a claim that the source had an absolute epoch.

<a id="io-formats-en-dev"></a>

## Developer Notes

Most users can skip this section.
It exists mainly to collect not-yet-prominent implementations and placeholders in one place.

### Managed in design, but not prominent in the public page

| Format | Status | Notes |
|---|---|---|
| `hdf.ndscope` | Implemented, not yet prominent | HDF5 schema; the supported class is `TimeSeriesDict`. Aliases: `ndscope-hdf5`, `ndscope_hdf5`, `ndscopehdf5`, `hdf5.ndscope` |
| `hdf.gwdama` | Implemented, explicit format | `TimeSeriesDict` GWDama HDF5 read/write with nested groups and `group=` selection. Aliases: `gwdama`, `gwdama-hdf5` |
| `ATS.MTH5` | Implemented with partial scope | Current public direct path backed by MTH5 |
| `MTH5 standalone` | In progress | Dedicated `format="mth5"` is not exposed yet; not published as public direct I/O |

### Unimplemented Formats (Stubs)

These entries exist as placeholders only. Calling `.read()` on them is expected to fail because they are not ready for end users yet.

#### TimeSeries stubs

| Format | Status |
|---|---|
| `orf` | Planned |
| `mem` | Planned |
| `wvf` | Planned |
| `wdf` | Planned |
| `taffmat` | Planned |
| `lsf` | Planned |
| `li` | Planned |

#### FrequencySeries stubs

| Format | Status |
|---|---|
| `win` | Planned |
| `win32` | Planned |
| `sdb` | Planned |
| `orf` | Planned |
| `mem` | Planned |
| `wvf` | Planned |
| `wdf` | Planned |
| `taffmat` | Planned |
| `lsf` | Planned |
| `li` | Planned |

## Related Pages

- [Interop tutorial](tutorials/intro_interop.ipynb)
- [Interop API reference](../reference/api/interop)
- [Verification and Quality Signals](verification_and_quality.md)
- [Installation guide](installation)

## Next to Read

- [Interop / Conversion Guide](interop) for `to_*()` / `from_*()` bridges and object-level conversion
- [GPS Time Utility Functions](time_utilities) if your I/O workflow needs timezone or GPS-time handling
- [Installation guide](installation) if you need optional dependencies before using a format backend

## Page-End Navigation

- <a href="#io-formats-en-quick">Back to Quick Selection Table</a>
- <a href="#io-formats-en-basic">Back to Basic Usage</a>
- <a href="#io-formats-en-top">Back to Top</a>
