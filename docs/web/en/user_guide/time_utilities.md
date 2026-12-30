---
myst:
  html_meta:
    description: "Use GWexpy time helpers safely for GPS and UTC conversion, including to_gps, from_gps, tconvert, LIGOTimeGPS, vectorized inputs, and timezone edge cases."
---

# GPS Time Utility Functions (`gwexpy.time`)

`gwexpy` extends GWpy's time utilities to support vector operations on pandas Series, NumPy ndarrays, and Astropy Time objects, in addition to standard string/datetime scalars.

## At a Glance

| Item | Details |
| --- | --- |
| **Page Role** | Guide |
| **Audience** | Users who need safe GPS/UTC conversion and contributors looking for the public `gwexpy.time` entry points |
| **Prerequisites** | Basic familiarity with Python `datetime`, timezones, and the use of GPS time in GW workflows |
| **Use Cases** | Choose between `to_gps`, `from_gps`, and `tconvert`, or avoid leap-second and timezone pitfalls |
| **Search Keywords** | GPS time, `to_gps`, `from_gps`, `tconvert`, `LIGOTimeGPS`, leap second, timezone |

**Search hints:** GPS time, `to_gps`, `from_gps`, `tconvert`, `LIGOTimeGPS`, leap second, timezone

## On This Page

- [Quick Guide: Important Considerations](#quick-guide-important-considerations-faq)
- [Function Selection Quick Reference](#function-selection-quick-reference)
- [Basic Examples](#basic-examples)
- [`to_gps`](#to_gps--datetime--gps-seconds)
- [`from_gps`](#from_gps--gps-seconds--datetime)
- [`tconvert`](#tconvert--automatic-conversion)
- [`LIGOTimeGPS`](#ligotimegps--high-precision-gps-time)
- [TimeSeries Integration](#timeseries-integration)

```python
from gwexpy.time import to_gps, from_gps, tconvert, LIGOTimeGPS
```

(time-utils-en-faq)=
## Quick Guide: Important Considerations (FAQ)

It is important to understand these fundamental behaviors before performing conversions.

### Handling Leap Seconds
- **GPS Time**: Continuous seconds starting from 1980-01-06 00:00:00 UTC. It does not include leap seconds.
- **Conversion**: When converting to/from UTC, `astropy.time`'s IERS leap second tables are automatically applied.
- **Note**: For future dates or very recent leap seconds, you may need to update `astropy` data or use the latest IERS table.

### Strings Without Timezones
- Strings like `"2015-09-14 09:50:45"` without a timezone are treated as **UTC by default** in `to_gps` and `tconvert`.
- For reliable local time conversion, always include the timezone name (e.g., `"Asia/Tokyo"`) or provide a timezone-aware `datetime` object.

### Common Failure Modes
- Strings that cannot be parsed as datetimes, such as `to_gps("not-a-time")` or `tconvert("not-a-time")`, fail with `ValueError`.
- Inputs that cannot be converted to numeric GPS seconds, such as `from_gps("abc")`, fail with `ValueError`.
- A GPS instant that lies inside a UTC leap second cannot be represented by
  Python `datetime`, so `from_gps` fails with `ValueError` for that scalar or
  for the complete vector containing it. Use `astropy.time.Time` directly when
  the `23:59:60` representation is required.
- Unsupported keyword arguments such as `to_gps(..., timezone="Asia/Tokyo")` raise `TypeError` in the current implementation. Pass the timezone in the string itself or use a timezone-aware `datetime`.
- Naive `datetime` inputs are treated as UTC. If you mean a local civil time, use a timezone-aware `datetime`.
- Reader routes that localize naive civil time reject daylight-saving folds
  and gaps as ambiguous or nonexistent. Prefer an explicit UTC offset or an
  already timezone-aware `datetime` at transition boundaries.

## Function Selection Quick Reference

Choose the most appropriate function for your goal.

| Goal | Use | Input types | Output | Key args |
| :--- | :--- | :--- | :--- | :--- |
| **DateTime → GPS** | `to_gps` | `str`, `datetime`, `datetime64`, `Time`, `Series` | `LIGOTimeGPS` / `ndarray`; `dtype=float` for f8 | — |
| **GPS → DateTime** | `from_gps` | `int`, `float`, `LIGOTimeGPS`, `Time`, `ndarray` | UTC-aware `datetime` / object `ndarray` | — |
| **Convenience (Auto)** | `tconvert` | All above + `"now"` | Context-dependent (Scalar pref.) | — |
| **High-Precision Object** | `LIGOTimeGPS` | `seconds`, `nanoseconds` | `LIGOTimeGPS` (integer s+ns) | — |

---

## Basic Examples

### 1. Simple Conversion

- Purpose: verify round-trip conversion between a datetime string and GPS seconds
- Input: one UTC string and one GPS scalar
- Output: `LIGOTimeGPS`, `datetime`, and `tconvert` return values

```python
from gwexpy.time import to_gps, from_gps, tconvert

# Convert date string to GPS seconds (default UTC)
gps = to_gps("2015-09-14 09:50:45.391")
# → 1126259462.391

# Convert GPS seconds back to datetime object
dt = from_gps(1126259462.391)
# → datetime.datetime(2015, 9, 14, 9, 50, 45, ...)

# Automatic type detection via tconvert
tconvert("now")     # Current GPS time
tconvert(1126259462) # Formatted string ("September 14 2015, ...")
```

### 2. Vectorized Operations

Passing lists or NumPy arrays will invoke optimized batch conversions.

- Purpose: convert multiple timestamps in one call
- Input: a list of datetime strings or a NumPy array of GPS seconds
- Output: a numeric `numpy.ndarray` or an object array of UTC-aware `datetime`

```python
import numpy as np

# Convert lists or arrays in bulk
gps_list = to_gps(["2015-09-14 09:50:00", "2015-09-14 09:51:00"])
# → array([1126259417., 1126259477.])

# Convert numeric arrays to UTC-aware datetime objects
times = from_gps(np.arange(1126259400, 1126259410))
# → array([datetime.datetime(..., tzinfo=datetime.timezone.utc), ...])
```

### 3. Timezones & Leap Seconds

- Purpose: show the difference between timezone-free input and timezone-aware input
- Input: strings or `datetime` objects
- Output: GPS-second conversions with explicit interpretation

```python
# Use explicit timezone strings (recommended)
to_gps("2024-01-01 09:00:00 JST") 

# Be careful: inputs without timezones are treated as UTC
to_gps("2024-01-01 09:00:00") # UTC 09:00:00
```

```python
# Naive datetime is treated as UTC
from datetime import datetime
to_gps(datetime(2024, 1, 1, 9, 0, 0))

# For local civil time, use a timezone-aware datetime
from zoneinfo import ZoneInfo
to_gps(datetime(2024, 1, 1, 9, 0, 0, tzinfo=ZoneInfo("Asia/Tokyo")))
```

### 4. Invalid Input Examples

- Purpose: identify representative `ValueError` and `TypeError` cases before wiring this into a workflow
- Input: unparsable strings, non-numeric GPS input, unsupported keyword arguments
- Output: failure-mode examples

```python
# String cannot be parsed as a datetime
to_gps("not-a-time")  # -> ValueError

# GPS input is not numeric
from_gps("abc")       # -> ValueError

# Unsupported keyword argument
to_gps("2024-01-01 09:00:00", timezone="Asia/Tokyo")  # -> TypeError
```

(time-utils-en-to-gps)=
## `to_gps` — DateTime → GPS Seconds

**Signature**: `to_gps(t, *args, dtype=None, **kwargs)`

Converts various time representations into GPS seconds. It performs efficient vectorized operations on lists, arrays, and Series in addition to individual scalars.

### Working with Strings and DateTime Objects

- Purpose: convert a scalar datetime-like value into GPS seconds
- Input: a string or `datetime`
- Output: `LIGOTimeGPS` or equivalent scalar GPS representation

```python
from gwexpy.time import to_gps

# ISO 8601 string (assumed UTC if no timezone is specified)
to_gps("2015-09-14 09:50:45.391 UTC")
# → LIGOTimeGPS(1126259462, 391000000)

# Python datetime (timezone-aware recommended)
from datetime import datetime, timezone
to_gps(datetime(2015, 9, 14, 9, 50, 45, 391000, tzinfo=timezone.utc))
```

### Choosing the Output Type

By default, scalar calls mirror GWpy and return `LIGOTimeGPS`. Use `dtype` when
you need a specific representation:

```python
from gwexpy.time import to_gps

to_gps("2015-09-14 09:50:45.391 UTC", dtype=float)
# -> 1126259462.391

gps = to_gps("2015-09-14 09:50:45.391 UTC", dtype="quantity")
# -> <Quantity 1126259462.391 s>
```

`dtype="quantity"` is useful for direct comparison or arithmetic with GWpy/GWexpy
time axes:

```python
threshold = to_gps("2015-09-14 09:50:45.391 UTC", dtype="quantity")
mask = ts.times > threshold
offset = ts.times - threshold
```

### Astropy `Time`

A scalar `Time` returns a `LIGOTimeGPS` rounded to microseconds, as in GWpy. A `Time` array returns a `float64` array (spacing about 0.24 µs at present-day GPS values). Neither keeps nanoseconds. If you need them, pass `datetime64[ns]` values (UTC).

### Working with pandas (Vectorized)

- Purpose: convert multiple timestamps in one call
- Input: a pandas `Series`
- Output: an exact object array by default, or a float array with `dtype=float`

```python
import pandas as pd
from gwexpy.time import to_gps

dates = pd.Series(pd.to_datetime(["2015-09-14", "2015-09-15", "2015-09-16"]))
gps_array = to_gps(dates)
# → array([LIGOTimeGPS(...), ...], dtype=object)

gps_float = to_gps(dates, dtype=float)
# → numpy array([1126224017., 1126310417., 1126396817.])
```

### Working with NumPy datetime64

Scalar `datetime64[s]`, `[ms]`, `[us]`, and `[ns]` values are converted as the
instant represented by that dtype. The nanosecond scalar route does not pass
through a Unix-epoch integer, and therefore does not discard sub-microsecond
precision. With the default `dtype=None`, datetime64 vectors are object arrays
of exact `LIGOTimeGPS` elements so a binary64 rounding boundary cannot change
the classified instant. Select `dtype=float` only when a float array and its
ULP-scale precision limit are acceptable.

```python
import numpy as np

instant = np.datetime64("2017-01-01T00:00:00.123456789", "ns")
to_gps(instant)
# → LIGOTimeGPS(1167264018, 123456789)

to_gps(np.asarray([instant]))
# → array([LIGOTimeGPS(1167264018, 123456789)], dtype=object)

to_gps(np.asarray([instant]), dtype=float)
# → array([1.16726402e+09])
```

---

(time-utils-en-from-gps)=
## `from_gps` — GPS Seconds → DateTime

**Signature**: `from_gps(t, *args, **kwargs)`

Converts GPS seconds into UTC-aware Python `datetime` values. Scalar and
Astropy scalar inputs return one `datetime`; vector inputs return a NumPy
object array of `datetime` values.

- Scalar input such as `int`, `float`, `LIGOTimeGPS`, or scalar `Time`: returns a UTC-aware `datetime.datetime`
- Vector input such as a list, NumPy array, pandas object, or vector `Time`: returns `numpy.ndarray[object]` containing UTC-aware datetimes

```python
from_gps(1126259462)
# → datetime.datetime(2015, 9, 14, 9, 50, 45, tzinfo=datetime.timezone.utc)

from_gps([1126259462, 1126259472])
# → array([datetime.datetime(..., tzinfo=datetime.timezone.utc), ...])
```

The conversion fails closed if any element is the instant of a UTC leap second,
because Python `datetime` has no `second=60` representation. The vector is not
partially returned.

---

(time-utils-en-tconvert)=
## `tconvert` — Automatic Conversion

**Signature**: `tconvert(t=None, *args, **kwargs)`

Automatically detects the input type and dispatches to `to_gps` or `from_gps`.
NumPy `datetime64` scalars and vectors use the same exact conversion contract
described under `to_gps`.

- Purpose: use one convenience function when the input type may vary
- Input: a datetime-like value, a GPS value, or `"now"`
- Output: GPS seconds or a formatted UTC-side representation depending on input type

```python
from gwexpy.time import tconvert

tconvert("2015-09-14 09:50:45 UTC") # → 1126259462
tconvert("now")                     # Current time as GPS
```

---

(time-utils-en-ligotimegps)=
## `LIGOTimeGPS` — High-Precision GPS Time

`LIGOTimeGPS` stores GPS time with nanosecond precision (integer seconds + integer nanoseconds).

- Purpose: preserve integer-second and nanosecond precision explicitly
- Input: integer seconds and optional nanoseconds
- Output: a `LIGOTimeGPS` object

```python
from gwexpy.time import LIGOTimeGPS

t = LIGOTimeGPS(1126259462, 391000000)
```

---

(time-utils-en-timeseries)=
## TimeSeries Integration

Many methods in `gwexpy` accept time specifications in any format supported by `to_gps()`.

- Purpose: show where the time helpers surface in everyday `TimeSeries` workflows
- Input: time strings, datetimes, or GPS-style values accepted by `to_gps()`
- Output: fetched or cropped `TimeSeries` objects

```python
import gwexpy

ts = gwexpy.TimeSeries.fetch("H1:GDS-CALIB_STRAIN",
                             "2015-09-14 09:50:40",
                             "2015-09-14 09:51:00")

# .crop() accepts strings, datetimes, etc.
segment = ts.crop("2015-09-14 09:50:44", "2015-09-14 09:50:50")
```

---

(time-utils-en-time-reference)=
## Relative Origin 0 vs. Absolute GPS Epoch 0 (`time_reference`)

GWexpy containers (`TimeSeries`, `FrequencySeries`, `Spectrogram`, their `Matrix` counterparts, and `ScalarField`) track whether their time origin is an absolute GPS time or a relative offset via the read-only `time_reference` property:

| Constructor `t0` / `epoch` / `x0` | `time_reference` | Meaning |
| --- | --- | --- |
| Omitted | `"absolute"` | GWpy-compatible default (`t0` is `0 s`, `FrequencySeries.epoch` stays `None` if no GPS epoch was supplied). |
| Explicit `None` or `NaN` | `"relative"` | Explicitly marks the container as having no absolute GPS origin; public `t0` remains finite (e.g. `0 s`) for GWpy compatibility. |
| Finite value (including `0.0`) | `"absolute"` | Origin is a known GPS time (`0.0` means GPS epoch `1980-01-06 00:00:00 UTC`). |
| `+Inf` or `-Inf` | Raises `ValueError` | Infinite origins are rejected. |

`ScalarField` does not follow the "Omitted" row: without `epoch` it is `"relative"`, even if `axis0` holds GPS times.

Passing an object that has a state back to its own class without a new origin keeps the state (`ScalarField` excepted), but a matrix built directly from series does not inherit it, so use `to_matrix()` on a `TimeSeriesDict` or `TimeSeriesList` instead.

Because a relative object still reports a finite `t0` (such as `0.0 s`) for GWpy compatibility, check `.time_reference` rather than `t0 == 0` to distinguish relative origin `0` from GPS epoch `0`.

### Anchoring Relative Data with `with_epoch()`

Use `.with_epoch(gps)` to anchor a relative container to an explicit GPS epoch while preserving any nonzero relative offset (for example, a sliced relative axis `[3, 3.25, ...] s` becomes `[gps + 3, gps + 3.25, ...] s`):

```python
import numpy as np
from gwexpy.timeseries import TimeSeries

rel = TimeSeries(np.arange(20.0), dt=0.25, t0=None)
assert rel.time_reference == "relative"

sliced = rel[12:]  # relative offset 3.0 s
anchored = sliced.with_epoch(1_400_000_000.0)
assert anchored.time_reference == "absolute"
assert anchored.t0.value == 1_400_000_003.0
```

If `dt` is below 10 float64 ULPs of the target GPS epoch, `with_epoch()` emits a `UserWarning` to alert you about potential float64 coordinate rounding.

### Absolute-Time-Only Exporters

Exporters that require an absolute UTC/GPS timestamp (such as GWF, ObsPy / miniSEED / SAC / GSE2, and ndscope HDF5) reject `relative` data with `ValueError` instead of silently writing GPS `0` (`1980-01-06`). Anchor relative data with `.with_epoch(epoch)` before exporting.

### HDF5 Compatibility with Plain GWpy Readers

GWexpy stores `time_reference` in an HDF5 sidecar attribute (`_gwexpy_time_reference_v1`) so files remain readable by plain GWpy readers. Readers that ignore this sidecar only see the public finite coordinates (such as `t0 = 0 s`), so a `relative` dataset opened directly with plain GWpy will appear to start at GPS `0` (`1980-01-06`).

---

## Next to Read

- [API Reference](../reference/api/time.rst) — Complete API reference for `gwexpy.time`
- [Migration from GWpy](gwexpy_for_gwpy_users_en.md) — Overview of all GWexpy extensions
- [Prerequisites and Conventions](prerequisites_and_conventions.md) — Shared assumptions for GPS time, timezones, and FFT behavior
