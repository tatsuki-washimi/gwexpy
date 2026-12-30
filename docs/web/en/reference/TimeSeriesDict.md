# TimeSeriesDict

<!-- reference-summary:start -->

**Stability:** Stable

## What it is

Use `TimeSeriesDict` to organize multiple `TimeSeries` objects while preserving per-channel metadata and enabling batch operations.

## Forecast uncertainty and HDF5

`forecast` accepts either quantiles in `(0, 1)` or percentiles in `(0, 100)`. For HDF5 files written with uncertainty, a restored primary and its flat companion keys share series objects immediately after reading. For example, `result["DARM.P90"] is result["DARM"].percentiles[90]`. Selecting a primary with `names=` also restores its uncertainty. Replacing a flat companion breaks its statistical association with the primary while retaining the replacement as a dictionary entry.

GWpy reads the numeric datasets as flat keys and does not restore the GWexpy uncertainty relationships. Companion names such as `DARM.lower` and `DARM.P90` may receive a suffix when names collide.

## Representative Signatures

```python
TimeSeriesDict(data: dict[str, TimeSeries])
TimeSeriesDict.to_matrix(align="intersection")
```

## Minimal Example

```python
from gwexpy.timeseries import TimeSeries, TimeSeriesDict
import numpy as np

ts0 = TimeSeries(np.random.randn(128), sample_rate=128)
ts1 = TimeSeries(np.random.randn(128), sample_rate=128)
dct = TimeSeriesDict({"A": ts0, "B": ts1})
mat = dct.to_matrix()
```

## Related Theory

- [Validated Algorithms](../user_guide/validated_algorithms.md)
- [FFT_Conventions](FFT_Conventions.md)

## Related Tutorials

- [GWpy Migration Guide](../user_guide/gwexpy_for_gwpy_users_en.md)
- [Tutorial Index](../user_guide/tutorials/index.rst)
- [Getting Started](../user_guide/getting_started.md)

## API Reference

The detailed generated API continues below on this page.

<!-- reference-summary:end -->


**Inherits from:** PhaseMethodsMixin, TimeSeriesDict

Dictionary of TimeSeries objects.

## Methods

### `forecast(backend="chronos", horizon=..., quantiles=..., targets=None)`

With `targets=None`, forecast each member independently. For `backend="chronos"`, `targets` selects the series to forecast jointly; remaining series are past covariates, and all inputs must have identical time axes and time references. Other backends reject `targets`. `horizon` is a time span in seconds (or an Astropy time `Quantity`, with `N_pred = floor(horizon / dt)`). The returned `TimeSeriesDict` contains uncertainty-bearing median forecasts in target order. Install Chronos and Chronos-Bolt with `pip install "gwexpy[chronos]"`, or TimesFM with `pip install "gwexpy[timesfm]"`. Timestral requires its separately installed upstream package.

### `EntryClass`

```python
EntryClass(data, unit=None, t0=None, dt=None, sample_rate=None, times=None, channel=None, name=None, **kwargs)
```

A time-domain data array.

Parameters
----------
value : array-like
    input data array

unit : `~astropy.units.Unit`, optional
    physical unit of these data

t0 : `~gwpy.time.LIGOTimeGPS`, `float`, `str`, optional
    GPS epoch associated with these data,
    any input parsable by `~gwpy.time.to_gps` is fine

dt : `float`, `~astropy.units.Quantity`, optional
    time between successive samples (seconds), can also be given inversely
    via `sample_rate`

sample_rate : `float`, `~astropy.units.Quantity`, optional
    the rate of samples per second (Hertz), can also be given inversely
    via `dt`

times : `array-like`
    the complete array of GPS times accompanying the data for this series.
    This argument takes precedence over `t0` and `dt` so should be given
    in place of these if relevant, not alongside

name : `str`, optional
    descriptive title for this array

channel : `~gwpy.detector.Channel`, `str`, optional
    source data stream for these data

dtype : `~numpy.dtype`, optional
    input data type

copy : `bool`, optional
    choose to copy the input data to new memory

subok : `bool`, optional
    allow passing of sub-classes by the array generator

Notes
-----
The necessary metadata to reconstruct timing information are recorded
in the `epoch` and `sample_rate` attributes. This time-stamps can be
returned via the :attr:`~TimeSeries.times` property.

All comparison operations performed on a `TimeSeries` will return a
`~gwpy.timeseries.StateTimeSeries` - a boolean array
with metadata copied from the starting `TimeSeries`.

Examples
--------
>>> from gwpy.timeseries import TimeSeries

To create an array of random numbers, sampled at 100 Hz, in units of
'metres':

>>> from numpy import random
>>> series = TimeSeries(random.random(1000), sample_rate=100, unit='m')

which can then be simply visualised via

>>> plot = series.plot()
>>> plot.show()


### `analytic_signal`

```python
analytic_signal(self, *args, **kwargs)
```

Apply analytic_signal to each item.

### `angle`

```python
angle(self, unwrap: bool = False, deg: bool = False, **kwargs: Any) -> Any
```

Alias for `phase(unwrap=unwrap, deg=deg)`.

### `append`

```python
append(self, other, copy=True, **kwargs) -> 'TimeSeriesDict'
```


Append another mapping of TimeSeries or a single TimeSeries **in place**;
returns `self`. For a mapping, existing keys are extended and new keys
are inserted; `copy=True` copies only newly inserted series, not the
dictionary.

`inplace=False` does not produce a new collection (same as GWpy): `self` is
returned, the data appended to existing keys is discarded, and keys found only
in `other` are still inserted into `self`. To keep the original unchanged,
call `copy()` first:

```python
joined = data.copy()
joined.append(new)  # data is unchanged
```

`copy()` does not carry over the provenance recorded on read (such as GWDama
HDF5 root and dataset attributes), so a later write drops those attributes
without a warning.


### `asd`

```python
asd(self, *args, **kwargs)
```

Compute Amplitude Spectral Density for each TimeSeries in the dict.
Returns a FrequencySeriesDict.


### `asfreq`

```python
asfreq(self, rule, **kwargs)
```


Apply asfreq to each TimeSeries in the dict.
Returns a new TimeSeriesDict.


### `average_fft`

```python
average_fft(self, *args, **kwargs)
```


Apply averge_fft to each TimeSeries in the dict.
Returns a FrequencySeriesDict.


### `baseband`

```python
baseband(self, *args, **kwargs)
```

Apply baseband to each item.

### `coherence`

```python
coherence(self, other=None, *args, fftlength=None, overlap=None, window='hann', symmetric=True, include_diagonal=True, diagonal_value=1.0, **kwargs)
```


Compute coherence for each element or as a matrix depending on `other`.


### `coherence_matrix`

```python
coherence_matrix(self, other=None, *args, fftlength=None, overlap=None, window='hann', symmetric=True, include_diagonal=True, diagonal_value=1.0, **kwargs)
```

Compute coherence matrix for all pairs.

Parameters
----------
other : TimeSeriesDict or TimeSeriesList, optional
    Another collection for cross-coherence.
fftlength : float, optional
    FFT length in seconds.
overlap : float, optional
    Overlap between segments in seconds.
window : str, optional
    Window function name (default 'hann').
symmetric : bool, optional
    If True, exploit symmetry (default True).
include_diagonal : bool, optional
    Whether to include diagonal elements (default True).
diagonal_value : float, optional
    Value for diagonal elements (default 1.0).

Returns
-------
FrequencySeriesMatrix
    The coherence matrix.


### `copy`

```python
copy(self)
```

Return a copy of this dict with each value copied to new memory
        

### `crop`

```python
crop(self, start=None, end=None, *, copy=False) -> 'TimeSeriesDict'
```


Crop each TimeSeries in this dict **in place** and return `self`.
Accepts any time format supported by gwexpy.time.to_gps (str, datetime, pandas, obspy, etc).
Each entry is replaced by its cropped series; series objects you held before are
not modified. `copy` applies to sample buffers only: with `copy=False` the new
series share data with the originals. Dictionary-level read provenance is kept,
but per-entry read provenance is not carried over to the cropped series.


### `csd`

```python
csd(self, other=None, *args, fftlength=None, overlap=None, window='hann', hermitian=True, include_diagonal=True, **kwargs)
```


Compute CSD for each element or as a matrix depending on `other`.


### `csd_matrix`

```python
csd_matrix(self, other=None, *args, fftlength=None, overlap=None, window='hann', hermitian=True, include_diagonal=True, **kwargs)
```

Compute Cross-Spectral Density matrix for all pairs.

Parameters
----------
other : TimeSeriesDict or TimeSeriesList, optional
    Another collection for cross-CSD. If None, compute self-CSD matrix.
fftlength : float, optional
    FFT length in seconds.
overlap : float, optional
    Overlap between segments in seconds.
window : str, optional
    Window function name (default 'hann').
hermitian : bool, optional
    If True, exploit Hermitian symmetry (default True).
include_diagonal : bool, optional
    Whether to include diagonal elements (default True).

Returns
-------
FrequencySeriesMatrix
    The CSD matrix.


### `decimate`

```python
decimate(self, *args, **kwargs) -> 'TimeSeriesDict'
```


Decimate each TimeSeries in the dict.
Returns a new TimeSeriesDict.


### `degree`

```python
degree(self, *args, **kwargs) -> 'TimeSeriesDict'
```

Compute instantaneous phase (in degrees) of each item.

### `detrend`

```python
detrend(self, *args, **kwargs) -> 'TimeSeriesDict'
```


Detrend each TimeSeries in the dict.
Returns a new TimeSeriesDict.


### `envelope`

```python
envelope(self, *args, **kwargs)
```

Apply envelope to each item.

### `fetch`

```python
fetch(channels, start, end, host=None, port=None, verify=False, verbose=False, connection=None, pad=None, scaled=None, allow_tape=None, type=None, dtype=None)
```

Fetch data from NDS for a number of channels.

Parameters
----------
channels : `list`
    required data channels.

start : `~gwpy.time.LIGOTimeGPS`, `float`, `str`
    GPS start time of required data,
    any input parseable by `~gwpy.time.to_gps` is fine

end : `~gwpy.time.LIGOTimeGPS`, `float`, `str`, optional
    GPS end time of required data, defaults to end of data found;
    any input parseable by `~gwpy.time.to_gps` is fine

host : `str`, optional
    URL of NDS server to use, if blank will try any server
    (in a relatively sensible order) to get the data

port : `int`, optional
    port number for NDS server query, must be given with `host`.

verify : `bool`, optional, default: `True`
    check channels exist in database before asking for data

verbose : `bool`, optional
    print verbose output about NDS download progress, if ``verbose``
    is specified as a string, this defines the prefix for the
    progress meter

connection : `nds2.connection`, optional
    open NDS connection to use.

scaled : `bool`, optional
    apply slope and bias calibration to ADC data, for non-ADC data
    this option has no effect.

allow_tape : `bool`, optional
    allow data access from slow tapes. If `host` or `connection` is
    given, the default is to do whatever the server default is,
    otherwise servers will be searched in logical order allowing tape
    access if necessary to retrieve the data

type : `int`, `str`, optional
    NDS2 channel type integer or string name to match.

dtype : `numpy.dtype`, `str`, `type`, or `dict`
    NDS2 data type to match

Returns
-------
data : :class:`~gwpy.timeseries.TimeSeriesBaseDict`
    a new `TimeSeriesBaseDict` of (`str`, `TimeSeries`) pairs fetched
    from NDS.


### `fft`

```python
fft(self, *args, **kwargs)
```


Apply FFT to each TimeSeries in the dict.
Returns a FrequencySeriesDict.


### `filter`

```python
filter(self, *args, **kwargs) -> 'TimeSeriesDict'
```


Filter each TimeSeries in the dict.
Returns a new TimeSeriesDict.


### `find`

```python
find(channels, start, end, frametype=None, frametype_match=None, pad=None, scaled=None, nproc=1, verbose=False, allow_tape=True, observatory=None, **readargs)
```

Find and read data from frames for a number of channels.

This method uses :mod:`gwdatafind` to discover the (`file://`) URLs
that provide the requested data, then reads those files using
:meth:`TimeSeriesDict.read()`.

Parameters
----------
channels : `list`
    Required data channels.

start : `~gwpy.time.LIGOTimeGPS`, `float`, `str`
    GPS start time of required data,
    any input parseable by `~gwpy.time.to_gps` is fine

end : `~gwpy.time.LIGOTimeGPS`, `float`, `str`
    GPS end time of required data, defaults to end of data found;
    any input parseable by `~gwpy.time.to_gps` is fine

frametype : `str`
    Name of frametype in which this channel is stored; if not given
    all frametypes discoverable via GWDataFind will be searched for
    the required channels.

frametype_match : `str`
    Regular expression to use for frametype matching.

pad : `float`
    Value with which to fill gaps in the source data,
    by default gaps will result in a `ValueError`.

scaled : `bool`
    Apply slope and bias calibration to ADC data, for non-ADC data
    this option has no effect.

nproc : `int`
    Number of parallel processes to use.

allow_tape : `bool`
    Allow reading from frame files on (slow) magnetic tape.

verbose : `bool`, optional
    Print verbose output about read progress, if ``verbose``
    is specified as a string, this defines the prefix for the
    progress meter.

readargs
    Any other keyword arguments to be passed to `.read()`.

Raises
------
requests.exceptions.HTTPError
    If the GWDataFind query fails for any reason.

RuntimeError
    If no files are found to read, or if the read operation
    fails.


### `from_control`

```python
from_control(response: Any, **kwargs) -> 'TimeSeriesDict'
```


Create TimeSeriesDict from python-control TimeResponseData.

Parameters
----------
response : control.TimeResponseData
    The simulation result from python-control.
**kwargs : dict
    Additional arguments passed to the TimeSeries constructor.

Returns
-------
TimeSeriesDict
    The converted time-domain data.


### `from_mne`

```python
from_mne(raw, *, unit_map=None)
```

Create from mne.io.Raw.

### `from_nds2_buffers`

```python
from_nds2_buffers(buffers, scaled=None, copy=True, **metadata)
```

Construct a new dict from a list of `nds2.buffer` objects

**Requires:** |nds2|_

Parameters
----------
buffers : `list` of `nds2.buffer`
    the input NDS2-client buffers to read

scaled : `bool`, optional
    apply slope and bias calibration to ADC data, for non-ADC data
    this option has no effect.

copy : `bool`, optional
    if `True`, copy the contained data array to new  to a new array

**metadata
    any other metadata keyword arguments to pass to the `TimeSeries`
    constructor

Returns
-------
dict : `TimeSeriesDict`
    a new `TimeSeriesDict` containing the data from the given buffers


### `from_pandas`

```python
from_pandas(df, *, unit_map=None, t0=None, dt=None)
```

Create TimeSeriesDict from pandas.DataFrame.

### `from_polars`

```python
from_polars(df, *, time_column='time', unit_map=None)
```

Create TimeSeriesDict from polars.DataFrame.

### `gate`

```python
gate(self, *args, **kwargs) -> 'TimeSeriesDict'
```


Gate each TimeSeries in the dict.
Returns a new TimeSeriesDict.


### `get`

```python
get(channels, start, end, pad=None, scaled=None, dtype=None, verbose=False, allow_tape=None, **kwargs)
```

Retrieve data for multiple channels from frames or NDS

This method dynamically accesses either frames on disk, or a
remote NDS2 server to find and return data for the given interval

Parameters
----------
channels : `list`
    required data channels.

start : `~gwpy.time.LIGOTimeGPS`, `float`, `str`
    GPS start time of required data,
    any input parseable by `~gwpy.time.to_gps` is fine

end : `~gwpy.time.LIGOTimeGPS`, `float`, `str`, optional
    GPS end time of required data, defaults to end of data found;
    any input parseable by `~gwpy.time.to_gps` is fine

frametype : `str`, optional
    name of frametype in which this channel is stored, by default
    will search for all required frame types

pad : `float`, optional
    value with which to fill gaps in the source data,
    by default gaps will result in a `ValueError`.

scaled : `bool`, optional
    apply slope and bias calibration to ADC data, for non-ADC data
    this option has no effect.

nproc : `int`, optional, default: `1`
    number of parallel processes to use, serial process by
    default.

allow_tape : `bool`, optional, default: `None`
    allow the use of frames that are held on tape, default is `None`
    to attempt to allow the `TimeSeries.fetch` method to
    intelligently select a server that doesn't use tapes for
    data storage (doesn't always work), but to eventually allow
    retrieving data from tape if required

verbose : `bool`, optional
    print verbose output about data access progress, if ``verbose``
    is specified as a string, this defines the prefix for the
    progress meter

**kwargs
    other keyword arguments to pass to either
    `TimeSeriesBaseDict.find` (for direct GWF file access) or
    `TimeSeriesBaseDict.fetch` for remote NDS2 access


### `heterodyne`

```python
heterodyne(self, *args, **kwargs)
```

Apply heterodyne to each item.

### `hht`

```python
hht(self, *args, **kwargs)
```


Apply hht (Hilbert-Huang Transform) to each item.
Returns a dict of results (either dicts or Spectrograms).


### `hilbert`

```python
hilbert(self, *args, **kwargs)
```

Alias for analytic_signal.

### `ica`

```python
ica(self, *args, **kwargs)
```

Perform ICA decomposition across channels.

### `impute`

```python
impute(self, *, method='interpolate', limit=None, axis='time', max_gap=None, **kwargs)
```

Apply impute to each item.

### `instantaneous_frequency`

```python
instantaneous_frequency(self, *args, **kwargs)
```

Apply instantaneous_frequency to each item.

### `instantaneous_phase`

```python
instantaneous_phase(self, *args, **kwargs)
```

Apply instantaneous_phase to each item.

### `is_contiguous`

```python
is_contiguous(self, *args, **kwargs)
```

Check contiguity with another object for each TimeSeries.

### `lock_in`

```python
lock_in(self, *args, **kwargs)
```


Apply lock_in to each item.
Returns TimeSeriesDict (if output='complex') or tuple of TimeSeriesDicts.


### `mask`

```python
mask(self, *args, **kwargs) -> 'TimeSeriesDict'
```


Mask each TimeSeries in the dict.
Returns a new TimeSeriesDict.


### `max`

```python
max(self, *args, **kwargs)
```

Compute the maximum of each entry. The return layout and time alignment are the
same as for [`mean`](#mean).

### `mean`

```python
mean(self, *args, **kwargs)
```

Compute the mean of each entry. Returns an ndarray of shape `(n, 1)` with one
row per key in insertion order. The result has no units; take them from the
entries.

The entries are aligned as by `to_matrix()` first: only the common time range is
used, sampled at the coarsest sample interval, without interpolation, so a
grid time with no matching sample gives NaN. Integer and float input is
computed as float64.

Samples are placed by sample number when `t0` and `dt` put every entry on one
sample grid: every `dt` is a multiple of the smallest one and divides the
coarsest one, and every `t0` is a whole number of that smallest `dt` from the
first grid time. This is judged from the stored float64 start times: a remainder
up to the float resolution (2 ULP: about 0.5 µs at current GPS times, about 1 µs
for 2^31 ≤ |t| < 2^32 s, from 2048) counts as zero. Nominal times, before they
were rounded to float64, can differ by more (0.71 µs has been measured at GPS
1.3e9); a sample can then fill a cell that time-stamp matching leaves empty,
without a warning. A coarser entry whose samples fall between the grid times is
still NaN there. The docstring of `align_timeseries_collection` lists further
conditions.

The grid stops before the end time of the range. A last row added only by
floating-point round-off is left out if all entries are regular, no `dt` looks
read from `.times` (see below) and the float resolution is at most 1/8 of the
output `dt`; otherwise it can remain (at MHz rates at GPS times, for example).
What is judged is the time of that row: it counts as the end time, which is
excluded, if it is at most the float resolution (here 2 ULP of the start or end
time of the range, whichever is larger in absolute value) before it. A sample in
that row is left out with it: the result is then one row shorter, and no value
moves to another row.

Otherwise (entries not on one sample grid, or a float resolution above 1/8 of
the smallest `dt`, as above about 260 kHz at current GPS times), every entry
is matched by time stamp, as by `TimeSeries.asfreq`; with sample intervals that
are not exact in binary (10, 100 or 1000 Hz, for example), especially at GPS
times, a sample can then be missed or another sample used. A `UserWarning` then
estimates how many values are missing or taken from another sample, and names the
entries. It does not check the values that `method` or `tolerance` fill in
between samples, and it does not catch every case (see below).

**Known limitation:** reading `.times` (plotting and aligning do it too) stores
time stamps rounded to float precision, and a series built from it afterwards (a
slice, `crop`, `copy()`, `impute()`, `standardize()`) takes its `t0` and `dt`
from them; so can a series made from a `times=` array. At GPS times such a series
no longer lies on the sample grid, and a `crop` can start one sample off. If the
`dt` of an entry looks read from `.times` (some rates whose sample interval is
exact in binary, such as 2048/3 Hz with 3/2048 s, look so too), every entry is
matched by time stamp.
Values can then be NaN or come from another sample. This is not always warned, in
particular with `method=` or `tolerance=`, or when the sample rates are not
integer multiples of each other. Cut the part from the original series `ts` by
sample number instead (`rate` is its sample rate in Hz, `n` the number of
samples):

```python
i = round((start - ts.t0.value) * rate)
part = TimeSeries(
    ts.value[i : i + n],
    t0=ts.t0.value + i / rate,
    sample_rate=rate,
    unit=ts.unit,
    name=ts.name,
)
```

If the warning remains, the new start equals a rounded time stamp of another
entry. Count every `t0` from a common reference time then, for example
`t0=i / rate` for this part and `t0=ts.t0.value - reference` for the others.

Series read from CSV or TXT at GPS times also carry a rounded `dt`: files that
start at different times can leave a column all NaN. If a file is evenly sampled
and you know its rate from elsewhere, rebuild it with
`TimeSeries(x.value, t0=x.t0.value, sample_rate=rate, name=x.name, unit=x.unit)`.
Pass `channel=x.channel` and any other metadata you have set yourself.

`ignore_nan=True` does not repair a warned result: it silently drops the missed
samples and can return wrong values. `to_matrix(fill_value=...)` fills them with
that value, which can make statistics badly wrong. Statistics of each entry over
its own time range need no alignment:

```python
means = {key: ts.value.mean() for key, ts in tsd.items()}
```

For `std` or `rms` of small-amplitude float32 data, use `ts.value.astype(float)`
in this example.

### `min`

```python
min(self, *args, **kwargs)
```

Compute the minimum of each entry. The return layout and time alignment are the
same as for [`mean`](#mean).

### `mix_down`

```python
mix_down(self, *args, **kwargs)
```

Apply mix_down to each item.

### `notch`

```python
notch(self, *args, **kwargs) -> 'TimeSeriesDict'
```


Notch filter each TimeSeries in the dict.
Returns a new TimeSeriesDict.


### `pca`

```python
pca(self, *args, **kwargs)
```

Perform PCA decomposition across channels.

### `phase`

```python
phase(self, unwrap: bool = False, deg: bool = False, **kwargs: Any) -> Any
```


Calculate the phase of the data.

Parameters
----------
unwrap : `bool`, optional
    If `True`, unwrap the phase to remove discontinuities.
    Default is `False`.
deg : `bool`, optional
    If `True`, return the phase in degrees.
    Default is `False` (radians).
**kwargs
    Additional arguments passed to the underlying calculation.

Returns
-------
`Series` or `Matrix` or `Collection`
    The phase of the data.


### `plot`

```python
plot(self, **kwargs: Any)
```

Plot all series. Delegates to gwexpy.plot.Plot.

### `plot_all`

```python
plot_all(self, *args: Any, **kwargs: Any)
```

Alias for plot(). Plots all series.

### `prepend`

```python
prepend(self, other, **kwargs) -> 'TimeSeriesDict'
```


Prepend another mapping of TimeSeries key by key **in place**; returns `self`.
Existing keys are extended at the start. A key found only in `other` is inserted
as the same object, not a copy, so a later in-place `append` to it also changes
`other`.

`inplace=False` does not produce a new collection (same as GWpy): `self` is
returned, the data prepended to existing keys is discarded, and keys found only
in `other` are still inserted into `self`. To keep the original unchanged,
call `copy()` first:

```python
joined = later.copy()
joined.prepend(earlier)  # later is unchanged
```

`copy()` does not carry over the provenance recorded on read (such as GWDama
HDF5 root and dataset attributes), so a later write drops those attributes
without a warning.


### `psd`

```python
psd(self, *args, **kwargs)
```

Compute Power Spectral Density for each TimeSeries in the dict.
Returns a FrequencySeriesDict.


### `q_transform`

```python
q_transform(self, *args, **kwargs)
```


Compute Q-transform for each TimeSeries in the dict.
Returns a SpectrogramDict.


### `radian`

```python
radian(self, *args, **kwargs) -> 'TimeSeriesDict'
```

Compute instantaneous phase (in radians) of each item.

### `read`

```python
read(source, *args, **kwargs)
```

Read data for multiple channels into a `TimeSeriesDict`

Parameters
----------
source : `str`, `list`
    Source of data, any of the following:

    - `str` path of single data file,
    - `str` path of LAL-format cache file,
    - `list` of paths.

channels : `~gwpy.detector.channel.ChannelList`, `list`
    a list of channels to read from the source.

start : `~gwpy.time.LIGOTimeGPS`, `float`, `str` optional
    GPS start time of required data, anything parseable by
    :func:`~gwpy.time.to_gps` is fine

end : `~gwpy.time.LIGOTimeGPS`, `float`, `str`, optional
    GPS end time of required data, anything parseable by
    :func:`~gwpy.time.to_gps` is fine

format : `str`, optional
    source format identifier. If not given, the format will be
    detected if possible. See below for list of acceptable
    formats.

nproc : `int`, optional
    number of parallel processes to use, serial process by
    default.

pad : `float`, optional
    value with which to fill gaps in the source data,
    by default gaps will result in a `ValueError`.

Returns
-------
tsdict : `TimeSeriesDict`
    a `TimeSeriesDict` of (`channel`, `TimeSeries`) pairs. The keys
    are guaranteed to be the ordered list `channels` as given.

Notes
-----
The available built-in formats are:

======== ==== ===== =============
 Format  Read Write Auto-identify
======== ==== ===== =============
     ats  Yes    No           Yes
  dttxml  Yes    No           Yes
 hdf.ndscope  Yes   Yes          Yes
     gbd  Yes    No           Yes
    gse2  Yes   Yes            No
    knet  Yes    No            No
      li  Yes    No            No
     lsf  Yes    No            No
     mem  Yes    No            No
miniseed  Yes   Yes            No
     orf  Yes    No            No
     sac  Yes   Yes            No
     sdb  Yes    No           Yes
  sqlite  Yes    No           Yes
 sqlite3  Yes    No           Yes
 taffmat  Yes    No            No
    tdms  Yes    No           Yes
     wav  Yes    No           Yes
     wdf  Yes    No            No
     win  Yes    No           Yes
   win32  Yes    No           Yes
     wvf  Yes    No            No
======== ==== ===== =============

### `resample`

```python
resample(self, rate, **kwargs)
```


Resample items in the TimeSeriesDict.
In-place operation (updates the dict contents).

If rate is time-like, performs time-bin resampling.
Otherwise performs signal processing resampling (gwpy's native behavior).


### `rms`

```python
rms(self, *args, **kwargs)
```

Compute the RMS of each entry. The return layout and time alignment are the
same as for [`mean`](#mean).

### `rolling_max`

```python
rolling_max(self, window, *, center=False, min_count=1, nan_policy='omit', backend='auto', ignore_nan=None)
```

Apply rolling max to each item.

### `rolling_mean`

```python
rolling_mean(self, window, *, center=False, min_count=1, nan_policy='omit', backend='auto', ignore_nan=None)
```

Apply rolling mean to each item.

### `rolling_median`

```python
rolling_median(self, window, *, center=False, min_count=1, nan_policy='omit', backend='auto', ignore_nan=None)
```

Apply rolling median to each item.

### `rolling_min`

```python
rolling_min(self, window, *, center=False, min_count=1, nan_policy='omit', backend='auto', ignore_nan=None)
```

Apply rolling min to each item.

### `rolling_std`

```python
rolling_std(self, window, *, center=False, min_count=1, nan_policy='omit', backend='auto', ddof=0, ignore_nan=None)
```

Apply rolling std to each item.

### `shift`

```python
shift(self, *args, **kwargs) -> 'TimeSeriesDict'
```


Shift each TimeSeries in the dict.
Returns a new TimeSeriesDict.


### `span`

The GPS ``[start, stop)`` extent of data in this `dict`

:type: `~gwpy.segments.Segment`


### `spectrogram`

```python
spectrogram(self, *args, **kwargs)
```


Compute spectrogram for each TimeSeries in the dict.
Returns a SpectrogramDict.


### `spectrogram2`

```python
spectrogram2(self, *args, **kwargs)
```


Compute spectrogram2 for each TimeSeries in the dict.
Returns a SpectrogramDict.


### `state_segments`

```python
state_segments(self, *args, **kwargs)
```

Run state_segments on each item (returns Series of SegmentLists).

### `std`

```python
std(self, *args, **kwargs)
```

Compute the standard deviation of each entry (`ddof=0` by default). The return
layout and time alignment are the same as for [`mean`](#mean).

### `step`

```python
step(self, label='key', where='post', figsize=(12, 4), xscale='auto-gps', **kwargs)
```

Create a step plot of this dict.

Parameters
----------
label : `str`, optional
    labelling system to use, or fixed label for all elements
    Special values include

    - ``'key'``: use the key of the `TimeSeriesBaseDict`,
    - ``'name'``: use the :attr:`~TimeSeries.name` of each element

    If anything else, that fixed label will be used for all lines.

**kwargs
    all other keyword arguments are passed to the plotter as
    appropriate


### `stlt`

```python
stlt(self, *args, **kwargs)
```

Apply stlt to each item. Returns a dict of TimePlaneTransforms.

Notes
-----
All arguments are forwarded to `TimeSeries.stlt()`. In particular, you can pass
`frequencies` (Hz) to evaluate STLT at arbitrary frequency points instead of the
FFT grid.

### `taper`

```python
taper(self, *args, **kwargs) -> 'TimeSeriesDict'
```


Taper each TimeSeries in the dict.
Returns a new TimeSeriesDict.


### `to_matrix`

```python
to_matrix(self, *, align='intersection', **kwargs)
```

Series on one sample grid are aligned by sample number. Otherwise a value can be
missing or come from another sample; see the warning and the known limitation
under [`mean`](#mean).


Convert dictionary to TimeSeriesMatrix with alignment.


### `to_mne`

```python
to_mne(self, info=None, picks=None)
```

Convert to mne.io.RawArray.

### `to_pandas`

```python
to_pandas(self, index='datetime', *, copy=False)
```

Convert to pandas.DataFrame.

### `to_polars`

```python
to_polars(self, time_column='time', time_unit='datetime')
```

Convert to polars.DataFrame.

### `to_tmultigraph`

```python
to_tmultigraph(self, name: Optional[str] = None) -> Any
```

Convert to ROOT TMultiGraph.

### `unwrap_phase`

```python
unwrap_phase(self, *args, **kwargs)
```

Apply unwrap_phase to each item.

### `value_at`

```python
value_at(self, *args, **kwargs)
```

Get value at a specific time for each TimeSeries.

### `whiten`

```python
whiten(self, *args, **kwargs) -> 'TimeSeriesDict'
```


Whiten each TimeSeries in the dict.
Returns a new TimeSeriesDict.


### `write`

```python
write(self, target: str, *args: Any, **kwargs: Any) -> Any
```

Write this `TimeSeriesDict` to a file

Arguments and keywords depend on the output format, see the
online documentation for full details for each format.

CSV/TXT output for multi-channel data uses a directory layout (one file per entry).

```python
tsd.write("out_dir", format="csv")  # writes per-channel CSVs under out_dir/
```

For HDF5 output you can choose a layout (default is GWpy-compatible dataset-per-entry).

```python
tsd.write("out.h5", format="hdf5")               # GWpy-compatible (default)
tsd.write("out.h5", format="hdf5", layout="group")  # legacy group-per-entry
```

HDF5 dataset names (for GWpy `path=`):
- Keys are sanitized to be HDF5-friendly (e.g. `H1:TEST` -> `H1_TEST`).
- If multiple keys sanitize to the same name, a suffix like `__1` is added.
- The original keys are stored in file attributes, and `gwexpy` restores them on read.

:::{warning}
Never unpickle data from untrusted sources. ``pickle``/``shelve`` can execute
arbitrary code on load.

:::
Pickle portability note: pickled gwexpy `TimeSeriesDict` unpickles as a **GWpy**
`TimeSeriesDict` (gwexpy not required on the loading side).

Parameters
----------
target : `str`
    output filename

format : `str`, optional
    output format identifier. If not given, the format will be
    detected if possible. See below for list of acceptable
    formats.

Notes
-----
The available built-in formats are:

============ ==== ===== =============
   Format    Read Write Auto-identify
============ ==== ===== =============
         gwf  Yes   Yes           Yes
gwf.framecpp  Yes   Yes            No
  gwf.framel  Yes   Yes            No
gwf.lalframe  Yes   Yes            No
        hdf5  Yes   Yes            No
============ ==== ===== =============

*(Inherited from `TimeSeriesDict`)*

### `zpk`

```python
zpk(self, *args, **kwargs) -> 'TimeSeriesDict'
```


Apply ZPK filter to each TimeSeries in the dict.
Returns a new TimeSeriesDict.
