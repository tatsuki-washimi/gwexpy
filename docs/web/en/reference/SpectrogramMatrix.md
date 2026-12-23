# SpectrogramMatrix

<!-- reference-summary:start -->

**Stability:** Stable

## What it is

Use `SpectrogramMatrix` for aligned multi-channel spectrogram analysis and summary statistics across a grid of spectrograms.

## Representative Signatures

```python
SpectrogramMatrix(data, times=None, frequencies=None, ...)
SpectrogramMatrix.to_dict()
```

## Minimal Example

```python
from gwexpy.spectrogram import SpectrogramMatrix
import numpy as np

mat = SpectrogramMatrix(np.ones((2, 8, 16)), times=np.arange(8), frequencies=np.arange(16))
out = mat.to_dict()
```

## Related Theory

- [FFT_Conventions](FFT_Conventions.md)
- [Spectrogram](Spectrogram.md)
- [SeriesMatrix](SeriesMatrix.md)

## Related Tutorials

- [GWpy Migration Guide](../user_guide/gwexpy_for_gwpy_users_en.md)
- [Spectrogram Matrix Tutorial](../user_guide/tutorials/matrix_spectrogram.ipynb)
- [Time-Frequency Comparison Guide](../user_guide/tutorials/time_frequency_comparison.md)
- [HHT Analysis](../user_guide/tutorials/advanced_hht.ipynb)

## API Reference

The detailed generated API continues below on this page.

<!-- reference-summary:end -->


**Inherits from:** PhaseMethodsMixin, SpectrogramMatrixCoreMixin, SpectrogramMatrixAnalysisMixin, SeriesMatrix


Evaluation Matrix for Spectrograms (Time-Frequency maps).

This class represents a collection of Spectrograms, structured as either:
- 3D: (Batch, Time, Frequency)
- 4D: (Row, Col, Time, Frequency)

It inherits from SeriesMatrix, providing powerful indexing, metadata management,
and analysis capabilities (slicing, interpolation, statistics).

## Physical Context

Use `SpectrogramMatrix` when multiple time-frequency maps share one binning scheme and their relationships matter: detector arrays, parameter sweeps, before/after processing grids, or channel-by-channel summary studies.

- matrix statistics are meaningful only when time and frequency axes are aligned
- this container is for comparing structure across maps, not just storing many unrelated plots

## Common Misreadings

1. treating any stack of spectrograms as comparable without matching transform settings
2. interpreting matrix summaries as physical averages when the input maps use different scales or normalization
3. forgetting that row/column structure is analytical metadata, not automatically spatial geometry

## Where to go next

- per-map interpretation: [Spectrogram](Spectrogram.md)
- container conversions: [SpectrogramList](SpectrogramList.md), [SpectrogramDict](SpectrogramDict.md)
- aligned workflow: [Spectrogram Matrix Tutorial](../user_guide/tutorials/matrix_spectrogram.ipynb)


## Methods

### `MetaDataMatrix`

Metadata matrix containing per-element metadata.

### `N_samples`

Number of samples along the x-axis.

### `T`

Transpose of the matrix (rows and columns swapped).

### `angle`

```python
angle(self, unwrap: bool = False, deg: bool = False, **kwargs: Any) -> Any
```

Alias for `phase(unwrap=unwrap, deg=deg)`.

### `append`

```python
append(self, other, inplace=True, pad=None, gap=None, resize=True)
```

Append another matrix along the sample axis.

### `append_exact`

```python
append_exact(self, other, inplace=False, pad=None, gap=None, tol=3.814697265625e-06)
```

Append another matrix with strict contiguity checking.

### `astype`

```python
astype(self, dtype, copy=True)
```

Cast matrix data to a specified type.

### `channel_names`

Flattened list of all element names.

### `channels`

2D array of channel identifiers for each matrix element.

### `col_index`

```python
col_index(self, key)
```

Get the integer index for a column key.

*(Inherited from `SeriesMatrix`)*

### `col_keys`

```python
col_keys(self)
```

Get the keys (labels) for all columns.

*(Inherited from `SeriesMatrix`)*

### `conj`

```python
conj(self)
```

Complex conjugate of the matrix.

### `copy`

```python
copy(self, order='C')
```

Create a deep copy of this matrix.

### `crop`

```python
crop(self, start=None, end=None, copy=False)
```

Crop the matrix to a specified range along the sample axis.

### `degree`

```python
degree(self, unwrap: 'bool' = False) -> 'Any'
```


Calculate the phase of the matrix in degrees.


### `det`

```python
det(self)
```

Compute the determinant of the matrix at each sample point.

### `df`

_No documentation available._

### `diagonal`

```python
diagonal(self, output: 'str' = 'list')
```

Extract diagonal elements from the matrix.

### `dict_class`

```python
dict_class(dict=None, **kwargs)
```


Dictionary of Spectrogram objects.

:::{note}
Spectrogram objects can be very large in memory.
Use `inplace=True` where possible to update container in-place.


:::
### `diff`

```python
diff(self, n=1, axis=None)
```

Calculate the n-th discrete difference along the sample axis.

### `dt`

Time spacing (dx).

### `duration`

Duration covered by the samples.

### `dx`

Step size between samples on the x-axis.

### `f0`

_No documentation available._

### `frequencies`

Frequency array (yindex).

### `get_index`

```python
get_index(self, key_row: 'Any', key_col: 'Any') -> 'tuple[int, int]'
```

Get the (row, col) integer indices for given keys.

### `imag`

```python
imag(self)
```

Imaginary part of the matrix.

### `interpolate`

```python
interpolate(self, xindex, **kwargs)
```

Interpolate the matrix to a new sample axis.

### `inv`

```python
inv(self, swap_rowcol: 'bool' = True)
```

Compute the matrix inverse at each sample point.

### `is_compatible`

```python
is_compatible(self, other: 'Any') -> 'bool'
```


Check compatibility with another SpectrogramMatrix/object.
Overrides SeriesMatrix.is_compatible to avoid loop range issues due to 
mismatch between data shape (Time axis) and metadata shape (Batch/Col).


### `is_compatible_exact`

```python
is_compatible_exact(self, other: 'Any') -> 'bool'
```

Check strict compatibility with another matrix.

### `is_contiguous`

```python
is_contiguous(self, other: 'Any', tol: 'float' = 3.814697265625e-06) -> 'int'
```

Check if this matrix is contiguous with another.

### `is_contiguous_exact`

```python
is_contiguous_exact(self, other: 'Any', tol: 'float' = 3.814697265625e-06) -> 'int'
```

Check contiguity with strict shape matching.

### `is_regular`

Return True if this series has a regular grid (constant spacing).

### `keys`

```python
keys(self) -> 'tuple[tuple[Any, ...], tuple[Any, ...]]'
```

Get both row and column keys.

### `list_class`

```python
list_class(initlist=None)
```


List of Spectrogram objects.
Reference: similar to TimeSeriesList but for 2D Spectrograms.

:::{note}
Spectrogram objects can be very large in memory.
Use `inplace=True` where possible to avoid deep copies.


:::
### `loc`

Label-based indexer for direct value access.

### `max`

```python
max(self, axis=None, out=None, keepdims=False, initial=None, where=True, ignore_nan=True)
```

a.max(axis=None, out=None, keepdims=False, initial=<no value>, where=True)

Return the maximum along a given axis.

Refer to `numpy.amax` for full documentation.

See Also
--------
numpy.amax : equivalent function

*(Inherited from `ndarray`)*

### `mean`

```python
mean(self, axis=None, dtype=None, out=None, keepdims=False, *, where=True, ignore_nan=True)
```

a.mean(axis=None, dtype=None, out=None, keepdims=False, *, where=True)

Returns the average of the array elements along given axis.

Refer to `numpy.mean` for full documentation.

See Also
--------
numpy.mean : equivalent function

*(Inherited from `ndarray`)*

### `median`

```python
median(self, axis=None, out=None, overwrite_input=False, keepdims=False, ignore_nan=True)
```

_No documentation available._

### `min`

```python
min(self, axis=None, out=None, keepdims=False, initial=None, where=True, ignore_nan=True)
```

a.min(axis=None, out=None, keepdims=False, initial=<no value>, where=True)

Return the minimum along a given axis.

Refer to `numpy.amin` for full documentation.

See Also
--------
numpy.amin : equivalent function

*(Inherited from `ndarray`)*

### `names`

2D array of names for each matrix element. Alias for channel_names if 1D.

### `pad`

```python
pad(self, pad_width, **kwargs)
```

Pad the matrix along the sample axis.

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
    Passed to `radian()` or `degree()`. `SpectrogramMatrix` accepts only
    `unwrap` there, so any other keyword raises `TypeError`.

Returns
-------
`Series` or `Matrix` or `Collection`
    The phase of the data.


### `plot`

```python
plot(self, **kwargs)
```

Plot the matrix data using gwexpy.plot.Plot.

### `plot_summary`

```python
plot_summary(self, **kwargs)
```


Plot Matrix as side-by-side Spectrograms and percentile summaries.


### `prepend`

```python
prepend(self, other, inplace=True, pad=None, gap=None, resize=True)
```

Prepend another matrix at the beginning along the sample axis.

### `prepend_exact`

```python
prepend_exact(self, other, inplace=False, pad=None, gap=None, tol=3.814697265625e-06)
```

Prepend another matrix with strict contiguity checking.

### `radian`

```python
radian(self, unwrap: 'bool' = False) -> 'Any'
```


Calculate the phase of the matrix in radians.


### `read`

```python
read(source, format=None, **kwargs)
```

Read a SeriesMatrix from file.

Parameters
----------
source : str, path-like, or binary file-like object
    Path to the file. HDF5 can also be read from an open binary file-like
    object (a file opened with `"rb"`, or `io.BytesIO`) with `format="hdf5"`.
    The reader does not close it; closing it is up to the caller. The stream
    position is not restored, so call `seek(0)` before reading it again.
format : str, optional
    File format. If None, inferred from extension.
**kwargs
    Additional arguments passed to the reader.

Returns
-------
SeriesMatrix
    The loaded matrix.

The available built-in formats are:

======== ==== ===== =============
 Format  Read Write Auto-identify
======== ==== ===== =============
     ats  Yes    No            No
  dttxml  Yes    No            No
     gbd  Yes    No            No
    gse2  Yes    No            No
    knet  Yes    No            No
      li  Yes    No            No
     lsf  Yes    No            No
     mem  Yes    No            No
miniseed  Yes    No            No
     orf  Yes    No            No
     sac  Yes    No            No
     sdb  Yes    No            No
  sqlite  Yes    No            No
 sqlite3  Yes    No            No
 taffmat  Yes    No            No
    tdms  Yes    No            No
     wav  Yes    No            No
     wdf  Yes    No            No
     win  Yes    No            No
   win32  Yes    No            No
     wvf  Yes    No            No
======== ==== ===== =============

### `real`

```python
real(self)
```

Real part of the matrix.

### `reshape`

```python
reshape(self, shape, order='C')
```

Reshape the matrix dimensions.

### `rms`

```python
rms(self, axis=None, keepdims=False, ignore_nan=True)
```

Root mean square of the sample values (`sqrt(mean(x**2))` for real data).

`axis` is an integer or `None` (default, all elements) on the
`(row, col, time, frequency)` array. Axis names are not accepted.
`keepdims=True` keeps the reduced axis with length 1. NaNs are ignored unless
`ignore_nan=False`. The result is a `Quantity` with the matrix-level `unit`;
per-cell `units` are not carried over.

### `row_index`

```python
row_index(self, key)
```

Get the integer index for a row key.

*(Inherited from `SeriesMatrix`)*

### `row_keys`

```python
row_keys(self)
```

Get the keys (labels) for all rows.

*(Inherited from `SeriesMatrix`)*

### `schur`

```python
schur(self, keep_rows, keep_cols=None, eliminate_rows=None, eliminate_cols=None)
```

Compute the Schur complement of a block matrix.

### `series_class`

```python
series_class(data, unit=None, t0=None, dt=None, f0=None, df=None, times=None, frequencies=None, name=None, channel=None, **kwargs)
```


Extends gwpy.spectrogram.Spectrogram with additional interop methods.


### `shape3D`

Shape of the matrix as a 3-tuple (n_rows, n_cols, n_samples).
For 4D matrices (spectrograms), the last dimension is likely frequency,
so n_samples is determined by _x_axis_index.


*(Inherited from `SeriesMatrix`)*

### `shift`

```python
shift(self, delta)
```

Shift the sample axis by a constant offset.

### `std`

```python
std(self, axis=None, dtype=None, out=None, ddof=0, keepdims=False, *, where=True, ignore_nan=True)
```

a.std(axis=None, dtype=None, out=None, ddof=0, keepdims=False, *, where=True)

Returns the standard deviation of the array elements along given axis.

Refer to `numpy.std` for full documentation.

See Also
--------
numpy.std : equivalent function

*(Inherited from `ndarray`)*

### `step`

```python
step(self, where: 'str' = 'post', **kwargs: 'Any') -> 'Any'
```

Plot the matrix as a step function.

### `submatrix`

```python
submatrix(self, row_keys, col_keys)
```

Extract a submatrix by selecting specific rows and columns.

### `t0`

Start time (x0).

### `times`

Time array (xindex).

### `to_cupy`

```python
to_cupy(self, dtype=None) -> Any
```

Convert to CuPy Array.

### `to_dask`

```python
to_dask(self, chunks='auto') -> Any
```

Convert to Dask Array.

### `to_dict`

```python
to_dict(self)
```

Convert to SpectrogramDict.

### `to_dict_flat`

```python
to_dict_flat(self) -> 'dict[str, Series]'
```

Convert matrix to a flat dictionary mapping name to Series.

### `to_hdf5`

```python
to_hdf5(self, filepath, **kwargs)
```

Write matrix to HDF5 file.

### `to_jax`

```python
to_jax(self) -> Any
```

Convert to JAX Array.

### `to_list`

```python
to_list(self)
```

Convert to SpectrogramList.

### `to_pandas`

```python
to_pandas(self, format='wide')
```

Convert matrix to a pandas DataFrame.

### `to_series_1Dlist`

```python
to_series_1Dlist(self)
```

Convert matrix to a flat 1D list of Spectrogram objects.

### `to_series_2Dlist`

```python
to_series_2Dlist(self)
```

Convert matrix to a 2D nested list of Spectrogram objects.

### `to_tensorflow`

```python
to_tensorflow(self, dtype: Any = None) -> Any
```

Convert to tensorflow.Tensor.

### `to_torch`

```python
to_torch(self, device: Optional[str] = None, dtype: Any = None, requires_grad: bool = False, copy: bool = False) -> Any
```

Convert to torch.Tensor.

### `to_zarr`

```python
to_zarr(self, store, path=None, **kwargs) -> Any
```

Save to Zarr storage.

### `trace`

```python
trace(self)
```

Compute the trace of the matrix (sum of diagonal elements).

### `transpose`

```python
transpose(self, *axes)
```

Transpose rows and columns, preserving sample axis as 2.

### `units`

2D array of units for each matrix element.

### `update`

```python
update(self, other, inplace=True, pad=None, gap=None)
```

Update matrix by appending without resizing (rolling buffer style).

### `value`

Underlying numpy array of data values.

### `value_at`

```python
value_at(self, x)
```

Get the matrix values at a specific x-axis location.

### `var`

```python
var(self, axis=None, dtype=None, out=None, ddof=0, keepdims=False, *, where=True, ignore_nan=True)
```

a.var(axis=None, dtype=None, out=None, ddof=0, keepdims=False, *, where=True)

Returns the variance of the array elements, along given axis.

Refer to `numpy.var` for full documentation.

See Also
--------
numpy.var : equivalent function

*(Inherited from `ndarray`)*

### `write`

```python
write(self, target, format=None, **kwargs)
```

Write matrix to file.

### `x0`

Starting value of the sample axis.

### `xarray`

Return the sample axis values.

### `xindex`

Sample axis index array.

### `xspan`

Full extent of the sample axis as a tuple (start, end).

### `xunit`

_No documentation available._
