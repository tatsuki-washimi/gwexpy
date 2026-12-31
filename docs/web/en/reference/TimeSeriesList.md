# TimeSeriesList

<!-- reference-summary:start -->

**Stability:** Stable

## What it is

Use `TimeSeriesList` to organize multiple `TimeSeries` objects while preserving per-channel metadata and enabling batch operations.

## Representative Signatures

```python
TimeSeriesList(data: list[TimeSeries])
TimeSeriesList.to_matrix(align="intersection")
```

## Minimal Example

```python
from gwexpy.timeseries import TimeSeries, TimeSeriesList
import numpy as np

lst = TimeSeriesList([
    TimeSeries(np.random.randn(128), sample_rate=128),
    TimeSeries(np.random.randn(128), sample_rate=128),
])
mat = lst.to_matrix()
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


**Inherits from:** PhaseMethodsMixin, TimeSeriesList

List of TimeSeries objects.

## Methods

### `__init__`

```python
__init__(self, *items)
```

Initialise a new list
        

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
append(self, item)
```

Append object to the end of the list.

### `asd`

```python
asd(self, *args, **kwargs)
```


Compute ASD for each TimeSeries in the list.
Returns a FrequencySeriesList.


### `average_fft`

```python
average_fft(self, *args, **kwargs)
```


Apply average_fft to each TimeSeries in the list.
Returns a FrequencySeriesList.


### `baseband`

```python
baseband(self, *args, **kwargs)
```

Apply baseband to each item.

### `coalesce`

```python
coalesce(self)
```

Merge contiguous elements of this list into single objects

This method implicitly sorts and potentially shortens this list.


### `coherence`

```python
coherence(self, other=None, *args, fftlength=None, overlap=None, window='hann', symmetric=True, include_diagonal=True, diagonal_value=1.0, **kwargs)
```


Compute coherence for each element or as a matrix depending on `other`.


### `coherence_matrix`

```python
coherence_matrix(self, other=None, *args, fftlength=None, overlap=None, window='hann', symmetric=True, include_diagonal=True, diagonal_value=1.0, **kwargs)
```


Compute Coherence Matrix.

Parameters
----------
other : TimeSeriesDict or TimeSeriesList, optional
    Other collection.
fftlength, overlap, window :
    See TimeSeries.coherence().
symmetric : bool, default=True
    If True and other is None, compute only upper triangle and copy to lower.
include_diagonal : bool, default=True
    Include diagonal.
diagonal_value : float or None, default=1.0
    Value to fill diagonal if include_diagonal is True. If None, compute diagonal coherence.

Returns
-------
FrequencySeriesMatrix


### `copy`

```python
copy(self)
```

Return a copy of this list with each element copied to new memory
        

### `crop`

```python
crop(self, start=None, end=None, copy=False) -> 'TimeSeriesList'
```


Crop each TimeSeries in the list.
Accepts any time format supported by gwexpy.time.to_gps (str, datetime, pandas, obspy, etc).
Returns a new TimeSeriesList.


### `csd`

```python
csd(self, other=None, *args, fftlength=None, overlap=None, window='hann', hermitian=True, include_diagonal=True, **kwargs)
```


Compute CSD for each element or as a matrix depending on `other`.


### `csd_matrix`

```python
csd_matrix(self, other=None, *args, fftlength=None, overlap=None, window='hann', hermitian=True, include_diagonal=True, **kwargs)
```


Compute Cross Spectral Density Matrix.

Parameters
----------
other : TimeSeriesDict or TimeSeriesList, optional
    Other collection for cross-CSD.
fftlength, overlap, window :
    See TimeSeries.csd() arguments.
hermitian : bool, default=True
    If True and other is None, compute only upper triangle and conjugate fill lower.
include_diagonal : bool, default=True
    Whether to compute diagonal elements.

Returns
-------
FrequencySeriesMatrix


### `decimate`

```python
decimate(self, *args, **kwargs) -> 'TimeSeriesList'
```


Decimate each TimeSeries in the list.
Returns a new TimeSeriesList.


### `degree`

```python
degree(self, *args, **kwargs) -> 'TimeSeriesList'
```

Compute instantaneous phase (in degrees) of each item.

### `detrend`

```python
detrend(self, *args, **kwargs) -> 'TimeSeriesList'
```


Detrend each TimeSeries in the list.
Returns a new TimeSeriesList.


### `envelope`

```python
envelope(self, *args, **kwargs)
```

Apply envelope to each item.

### `extend`

```python
extend(self, item)
```

Extend list by appending elements from the iterable.

### `fft`

```python
fft(self, *args, **kwargs)
```


Apply FFT to each TimeSeries in the list.
Returns a FrequencySeriesList.


### `filter`

```python
filter(self, *args, **kwargs) -> 'TimeSeriesList'
```


Filter each TimeSeries in the list.
Returns a new TimeSeriesList.


### `gate`

```python
gate(self, *args, **kwargs) -> 'TimeSeriesList'
```


Gate each TimeSeries in the list.
Returns a new TimeSeriesList.


### `heterodyne`

```python
heterodyne(self, *args, **kwargs)
```

Apply heterodyne to each item.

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

Impute missing data (NaNs) in each TimeSeries.

Parameters
----------
method : str, optional
    Imputation method ('interpolate', 'fill', etc.).
limit : int, optional
    Maximum number of consecutive NaNs to fill.
axis : str, optional
    Axis to impute along.
max_gap : float, optional
    Maximum gap size to fill (in seconds).
**kwargs
    Passed to TimeSeries.impute().

Returns
-------
TimeSeriesList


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

### `join`

```python
join(self, pad=None, gap=None)
```

Concatenate all of the elements of this list into a single object

Parameters
----------
pad : `float`, optional
    value with which to fill gaps in the source data,
    by default gaps will result in a `ValueError`.

gap : `str`, optional, default: `'raise'`
    what to do if there are gaps in the data, one of

    - ``'raise'`` - raise a `ValueError`
    - ``'ignore'`` - remove gap and join data
    - ``'pad'`` - pad gap with zeros

    If `pad` is given and is not `None`, the default is ``'pad'``,
    otherwise ``'raise'``.

Returns
-------
series : `gwpy.types.TimeSeriesBase` subclass
     a single series containing all data from each entry in this list

See also
--------
TimeSeries.append
    for details on how the individual series are concatenated together


### `lock_in`

```python
lock_in(self, *args, **kwargs)
```

Apply lock_in to each item.

### `mask`

```python
mask(self, *args, **kwargs) -> 'TimeSeriesList'
```


Mask each TimeSeries in the list.
Returns a new TimeSeriesList.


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
row per entry in list order. The result has no units; take them from the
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
means = [ts.value.mean() for ts in tsl]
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
notch(self, *args, **kwargs) -> 'TimeSeriesList'
```


Notch filter each TimeSeries in the list.
Returns a new TimeSeriesList.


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

### `psd`

```python
psd(self, *args, **kwargs)
```


Compute PSD for each TimeSeries in the list.
Returns a FrequencySeriesList.


### `q_transform`

```python
q_transform(self, *args, **kwargs)
```


Compute Q-transform for each TimeSeries in the list.
Returns a SpectrogramList.


### `radian`

```python
radian(self, *args, **kwargs) -> 'TimeSeriesList'
```

Compute instantaneous phase (in radians) of each item.

### `resample`

```python
resample(self, *args, **kwargs) -> 'TimeSeriesList'
```


Resample each TimeSeries in the list.
Returns a new TimeSeriesList.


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

Apply rolling max to each element.

### `rolling_mean`

```python
rolling_mean(self, window, *, center=False, min_count=1, nan_policy='omit', backend='auto', ignore_nan=None)
```

Apply rolling mean to each element.

### `rolling_median`

```python
rolling_median(self, window, *, center=False, min_count=1, nan_policy='omit', backend='auto', ignore_nan=None)
```

Apply rolling median to each element.

### `rolling_min`

```python
rolling_min(self, window, *, center=False, min_count=1, nan_policy='omit', backend='auto', ignore_nan=None)
```

Apply rolling min to each element.

### `rolling_std`

```python
rolling_std(self, window, *, center=False, min_count=1, nan_policy='omit', backend='auto', ddof=0, ignore_nan=None)
```

Apply rolling std to each element.

### `segments`

The `span` of each series in this list
        

### `shift`

```python
shift(self, *args, **kwargs) -> 'TimeSeriesList'
```


Shift each TimeSeries in the list.
Returns a new TimeSeriesList.


### `spectrogram`

```python
spectrogram(self, *args, **kwargs)
```


Compute spectrogram for each TimeSeries in the list.
Returns a SpectrogramList.


### `spectrogram2`

```python
spectrogram2(self, *args, **kwargs)
```


Compute spectrogram2 for each TimeSeries in the list.
Returns a SpectrogramList.


### `state_segments`

```python
state_segments(self, *args, **kwargs)
```

Run state_segments on each element (returns list of SegmentLists).

### `std`

```python
std(self, *args, **kwargs)
```

Compute the standard deviation of each entry (`ddof=0` by default). The return
layout and time alignment are the same as for [`mean`](#mean).

### `stlt`

```python
stlt(self, *args, **kwargs)
```

Apply stlt to each item. Returns a list of TimePlaneTransforms.

Notes
-----
All arguments are forwarded to `TimeSeries.stlt()`. In particular, you can pass
`frequencies` (Hz) to evaluate STLT at arbitrary frequency points instead of the
FFT grid.

### `taper`

```python
taper(self, *args, **kwargs) -> 'TimeSeriesList'
```


Taper each TimeSeries in the list.
Returns a new TimeSeriesList.


### `to_matrix`

```python
to_matrix(self, *, align='intersection', **kwargs)
```

Series on one sample grid are aligned by sample number. Otherwise a value can be
missing or come from another sample; see the warning and the known limitation
under [`mean`](#mean).

Convert list to TimeSeriesMatrix with alignment.

Parameters
----------
align : str, optional
    Alignment strategy ('intersection', 'union', etc.). Default 'intersection'.
**kwargs
    Additional arguments passed to alignment function.

Returns
-------
TimeSeriesMatrix
    Matrix with all series aligned to common time axis.


### `to_pandas`

```python
to_pandas(self, **kwargs)
```


Convert TimeSeriesList to pandas DataFrame.
Each element becomes a column.
ASSUMES common time axis.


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
whiten(self, *args, **kwargs) -> 'TimeSeriesList'
```


Whiten each TimeSeries in the list.
Returns a new TimeSeriesList.


### `write`

```python
write(self, target: str, *args: Any, **kwargs: Any) -> Any
```

Write TimeSeriesList to file (HDF5, ROOT, etc.).

CSV/TXT output for multi-channel data uses a directory layout (one file per entry).

```python
tsl.write("out_dir", format="txt")  # writes per-series TXT under out_dir/
```

For HDF5 output you can choose a layout (default is GWpy-compatible dataset-per-entry).

```python
tsl.write("out.h5", format="hdf5")               # GWpy-compatible (default)
tsl.write("out.h5", format="hdf5", layout="group")  # legacy group-per-entry
```

:::{warning}
Never unpickle data from untrusted sources. ``pickle``/``shelve`` can execute
arbitrary code on load.

:::
Pickle portability note: pickled gwexpy `TimeSeriesList` unpickles as a **GWpy**
`TimeSeriesList` (gwexpy not required on the loading side).

### `zpk`

```python
zpk(self, *args, **kwargs) -> 'TimeSeriesList'
```


ZPK filter each TimeSeries in the list.
Returns a new TimeSeriesList.
