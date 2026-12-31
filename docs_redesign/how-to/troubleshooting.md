# Troubleshooting

Common issues encountered when using GWexpy and their solutions.

## Start Here

Use this page as a reverse lookup by symptom:

- Install worked for the minimal example, but you now need NDS2 / FrameLIB / other binary dependencies: go back to the {ref}`Installation Guide <conda-environment-recommended-gw-analysis>`.
- The first example from [Quickstart](../tutorials/quickstart.md) does not import or plot cleanly: check the matching issue below, then retry the quick example.
- The environment feels mixed or broken after repeated `pip` and Conda changes: rebuild the dedicated Conda environment from the {ref}`Installation Guide <conda-environment-recommended-gw-analysis>`.
- Plots with a GPS time axis are very slow in Jupyter or IPython: check issue 6 below.
- Reading a GWF file with `start` / `end` raises "does not cover requested interval" although the data is there: check issue 7 below.
- `TimeSeriesMatrix.read` with `start` / `end` returns the whole HDF5 file: check issue 8 below.

## Installation Issues

### 1. Cannot install `nds2` / `framel`
Binary libraries used in the `[gw]` extra cannot be installed via `pip`.

**Solution:**
Use Conda (Miniforge, etc.) in a dedicated environment, then install GWexpy from PyPI there.
```bash
conda create -n gwexpy python=3.11
conda activate gwexpy
conda install -c conda-forge python-nds2-client python-framel ldas-tools-framecpp
pip install "gwexpy[gw,analysis,fitting]"
```

See also: {ref}`Installation Guide <conda-environment-recommended-gw-analysis>`

### 2. Errors on Apple Silicon (M1/M2/M3) Mac
Some GW analysis packages may be built for Intel (x86_64) and might not work out of the box.

**Solution:**
Native (arm64) support for packages from the `conda-forge` channel is improving. Always ensure you are using the latest versions.
```bash
conda update -c conda-forge --all
```

### 3. Compilation error for `minepy` (MIC calculation)
`pip install minepy` may fail due to C extension compilation issues.

**Solution:**
The automated build script is available only from a source checkout of the GWexpy repository. Clone the repository first, then run:
```bash
python scripts/dev_tools/install_minepy.py
```

If this happened while expanding a minimal install, review the extras guidance in the {ref}`Installation Guide <optional-dependencies-extras>`.

## Plotting & Visualization Issues

### 4. Plots not displaying / `Tcl_AsyncDelete` error
There may be an inconsistency with the Matplotlib backend in Jupyter Notebook or GUI applications.

**Solution:**
Try explicitly specifying the backend:
```python
import matplotlib
matplotlib.use('Qt5Agg')  # or 'Agg', 'TkAgg'
```

### 5. Map (`GeoMap`) not displaying
Verify the installation status of `pygmt` and ensure the GMT (Generic Mapping Tools) binary is in your path.

**Solution:**
We recommend reinstalling `pygmt` via Conda.
```bash
conda install -c conda-forge pygmt
```

If you started from the smallest example in [Quickstart](../tutorials/quickstart.md), note that `pygmt` is optional and is not part of the minimal install.

### 6. Plots with a GPS time axis are very slow in Jupyter or IPython
Such plots can be several to tens of times slower than with the redirection turned off (see below). The factor depends on the figure and on the disk that holds `/tmp`; the difference is much smaller when `/tmp` is in memory (tmpfs).
The cause is that LALSuite redirects its standard output and error under IPython, so every LAL call syncs temporary files in `/tmp`.

**Solution:**
If LALSuite (`lal`) is installed, turn the redirection off at the top of your notebook or session:
```python
import lal
lal.swig_redirect_standard_output_error(False)
```

With redirection off, the place where LAL error messages appear may change (Python exceptions are unaffected).

## Data Reading Issues

### 7. Reading a GWF interval raises "does not cover requested interval"
`TimeSeries.read(..., start=..., end=...)` can raise this error for a GWF file even though the file holds the data:

```text
# end is not on a sample time (256 Hz)
ValueError: TimeSeries with span [1400000015.3984375 ... 1400000017.3984375) does not cover requested interval [1400000015.4 ... 1400000017.4)
# both ends are on a sample time (256 Hz)
ValueError: TimeSeries with span [1400000000.0039062 ... 1400000001.0039062) does not cover requested interval [1400000000.0039062 ... 1400000001.0039062)
```

GWexpy raises it when the samples read fall short of the requested interval, even by a fraction of a sample. This happens when `end` is not on a sample time (for example, an event time ± 1 s), and can also happen for ends on a sample time because of rounding in GPS times.

**Solution:**
Read a wider interval that starts and ends on integer GPS seconds, then cut it. The file must start on an integer GPS second, and the widened interval must lie inside the file. Do not use `gap="ignore"` to silence the error, because it also hides data that is really missing.

To cut around a time:
```python
import math

from gwexpy.timeseries import TimeSeries

# t: event time (GPS seconds)
x = TimeSeries.read(
    "data.gwf", "K1:A", start=math.floor(t - 1), end=math.ceil(t + 1)
).crop(t - 1, t + 1)
```

The ends follow `crop`, so both can be one sample early: the first sample can be just before `t - 1`, and the last sample before `t + 1` can be left out.

To take samples by their number, read the whole file and slice it if it fits in memory:
```python
from gwexpy.timeseries import TimeSeries

# take n samples starting at sample k (the first sample in the file is 0)
full = TimeSeries.read("data.gwf", "K1:A")
if not 0 <= k <= k + n <= len(full):
    raise ValueError("the requested samples are not inside the file")
part = full[k : k + n]
```

For a large file, read whole seconds and then slice:
```python
import math

from gwexpy.timeseries import TimeSeries

# t0: GPS time of the first sample in the file (integer), rate: sample rate in Hz
# k, n: take n samples starting at sample k (the first sample in the file is 0)
x = TimeSeries.read(
    "data.gwf",
    "K1:A",
    start=t0 + math.floor(k / rate),
    end=t0 + math.ceil((k + n) / rate),
)
i = k - round((x.t0.value - t0) * rate)
part = x[i : i + n]
if len(part) != n:
    raise ValueError("the requested samples are not inside the file")
```

With HDF5 files, the same error can appear at sample rates such as 100 or 1000 Hz. The code above also works for them; change the file name.

### 8. `TimeSeriesMatrix.read` ignores `start` / `end` for HDF5 files
For an HDF5 file written by `TimeSeriesMatrix.write`, `TimeSeriesMatrix.read(..., start=..., end=...)` returns the whole matrix without an error or a warning, because the HDF5 matrix reader does not use these arguments.

**Solution:**
Read the whole matrix and take the values by sample index:
```python
from gwexpy.timeseries import TimeSeries, TimeSeriesMatrix

# start, end: GPS times of the interval you want, rate: sample rate in Hz
full = TimeSeriesMatrix.read("matrix.h5")
i0 = round((start - full.t0.value) * rate)
i1 = round((end - full.t0.value) * rate)
if not 0 <= i0 <= i1 <= full.shape[-1]:
    raise ValueError("the requested interval is not inside the file")
values = full.value[:, :, i0:i1]  # (rows, columns, samples)

# one element as a TimeSeries with its time axis
meta = full.meta[0, 0]
part = TimeSeries(
    values[0, 0],
    t0=full.t0.value + i0 / rate,
    sample_rate=rate,
    unit=meta.unit,
    name=meta.name,
    channel=meta.channel,
)
```

`i0` and `i1` are the samples nearest to `start` and `end`, and sample `i1` is not included. Give `rate` yourself: at GPS times, `full.sample_rate` and the time axis of a matrix slice can be inexact at rates such as 1000 Hz.

---

## Still Not Working?

For lightweight bug reports and feature requests, use the
[feedback form](https://forms.gle/c8jJaf9UCs5tb5cC8). For reproducible
technical issues that need public tracking, please report the issue with the
error logs on the GitHub [Issues](https://github.com/tatsuki-washimi/gwexpy/issues)
page. Do not include private data, credentials, or security vulnerability
details in the form or public issues; follow the repository [Security Policy](https://github.com/tatsuki-washimi/gwexpy/security/policy).
Including the following information will help us assist you faster:
* OS Version
* Python Version
* The command executed and the full Traceback
