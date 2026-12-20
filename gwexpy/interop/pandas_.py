from __future__ import annotations

import datetime
from typing import TYPE_CHECKING, Literal, Optional, TypeVar

import numpy as np
from gwpy.time import LIGOTimeGPS

from ._optional import require_optional
from ._time import datetime_utc_to_gps

if TYPE_CHECKING:
    import pandas as pd

    from gwexpy.timeseries import TimeSeries, TimeSeriesDict

T = TypeVar("T", bound="TimeSeries")


def _utc_datetimes_from_gps(times_gps: np.ndarray):
    """Return naive UTC datetimes, rejecting leap and leap-edge samples."""
    from astropy.time import Time

    utc = Time(times_gps, format="gps").utc
    # Astropy uses ERFA d2dtf at nanosecond precision here; isot's default
    # millisecond rendering can itself round across the leap boundary.
    if np.any(np.asarray(utc.ymdhms.second) >= 60):
        raise ValueError("UTC datetime export cannot represent leap second samples")
    # Astropy strict conversion rejects ordinary instants that round into the
    # unrepresentable leap second. Elsewhere normal microsecond rounding is OK.
    return utc.to_datetime(leap_second_strict="raise")


def _utc_times_for_series(ts: TimeSeries) -> np.ndarray:
    """Return UTC datetimes from physical coordinates, honoring exact GPS state."""
    from astropy import units as u
    from astropy.time import Time

    exact_start = getattr(ts, "_gwex_t0_gps_ns", None)
    if exact_start is not None:
        exact_dt = getattr(ts, "_gwex_dt_gps_ns", None)
        if len(ts) > 1 and exact_dt is None:
            raise ValueError(
                "utc_datetime requires an exact whole-nanosecond cadence for this exact epoch"
            )
        ticks = [int(exact_start) + i * int(exact_dt or 0) for i in range(len(ts))]
        parts = [divmod(tick, 10**9) for tick in ticks]
        seconds = np.asarray([part[0] for part in parts], dtype=np.float64)
        nanos = np.asarray([part[1] for part in parts], dtype=np.float64)
        utc = Time(
            seconds,
            nanos / 10**9,
            format="gps",
        ).utc
        if np.any(np.asarray(utc.ymdhms.second) >= 60):
            raise ValueError("UTC datetime export cannot represent leap second samples")
        return utc.to_datetime(leap_second_strict="raise")
    physical = ts.times.to_value(u.s)
    return _utc_datetimes_from_gps(np.asarray(physical))


def to_pandas_series(
    ts: TimeSeries,
    index: Literal["datetime", "utc_datetime", "seconds", "gps"] = "datetime",
    name: Optional[str] = None,
    copy: bool = False,
) -> pd.Series:
    """Convert TimeSeries to pandas.Series.

    Parameters
    ----------
    ts : TimeSeries
        Input time series to convert.
    index : str, default "datetime"
        "datetime" (legacy UTC-aware conversion), ``"utc_datetime"`` (explicit
        UTC-scale conversion), "seconds" (unix), or "gps".
    name : str, optional
        Override name for the resulting series.
    copy : bool
        Whether to copy data.

    Returns
    -------
    pandas.Series

    """
    pd = require_optional("pandas")
    from .base import to_plain_array

    data = to_plain_array(ts, copy=copy)
    if index == "utc_datetime":
        if getattr(ts, "time_reference", None) == "relative":
            raise ValueError(
                "index='utc_datetime' requires an absolute epoch; provide with_epoch(...) first"
            )
        if len(data):
            dts = _utc_times_for_series(ts)
            idx = pd.DatetimeIndex(dts, name="time_utc").tz_localize("UTC")
        else:
            idx = pd.DatetimeIndex([], tz="UTC", name="time_utc")
        return pd.Series(data, index=idx, name=name or ts.name)

    # Build index
    times_gps = to_plain_array(ts.times)

    if index == "gps":
        idx = pd.Index(times_gps, name="gps_time")
    elif index == "seconds":
        # Convert GPS array to Unix array?
        # For array conversion, using astropy Time on array is slow.
        # Vectorized simple offset is t_unix = t_gps + (gps_to_unix(0) - 0)?
        # NO. GPS-UTC offset changes with leap seconds.
        # However, for short durations (most TimeSeries), offset is constant.
        # For exact correctness across leap seconds within a Series, we need vector conversion.
        # Here we assume constant offset for simplicity if len is small, or use Time(array).

        # Safe route: Use Time(times_gps, format='gps').unix
        # But this requires astropy constraint.
        # Optimization: check span. If no leap second in span, linear shift.
        # For now, minimal impl -> vector offset.
        from astropy.time import Time

        idx = pd.Index(Time(times_gps, format="gps").unix, name="time_unix")
    elif index == "datetime":
        from astropy.time import Time

        # Time(..).to_datetime() returns array of datetimes (naive or aware?)
        # astropy usually returns naive. We need aware.
        dts = Time(times_gps, format="gps").to_datetime()
        # Localize to UTC
        idx = pd.DatetimeIndex(dts).tz_localize("UTC")
        idx.name = "time_utc"
    else:
        raise ValueError(f"Unknown index type: {index}")

    return pd.Series(data, index=idx, name=name or ts.name)


def from_pandas_series(
    cls: type[T],
    series: pd.Series,
    *,
    unit: Optional[str] = None,
    t0: Optional[float] = None,
    dt: Optional[float] = None,
    channel: Optional[str] = None,
    name: Optional[str] = None,
) -> T:
    """Create a `TimeSeries` from `pandas.Series`.

    ``t0``/``dt`` are inferred from the index when possible; if inference fails
    they fall back to ``0``/``1`` with a :class:`UserWarning` rather than
    silently. ``channel``/``name`` (which a plain Series cannot carry) may be
    supplied explicitly.
    """
    pd = require_optional("pandas")
    from .base import resolve_meta, resolve_timing, to_plain_array

    values = to_plain_array(series)  # Use to_plain_array on the series values
    index = series.index

    # Infer t0, dt if not provided
    inferred_t0 = None
    inferred_dt = None

    if t0 is None or dt is None:
        if isinstance(index, pd.DatetimeIndex):
            # Convert first and second to GPS
            t0_dt = index[0]
            # Handle naive as UTC
            if t0_dt.tzinfo is None:
                t0_dt = t0_dt.replace(tzinfo=datetime.UTC)

            inferred_t0 = datetime_utc_to_gps(t0_dt)

            if len(index) > 1:
                if hasattr(index, "freq") and index.freq is not None:
                    try:
                        inferred_dt = index.freq.delta.total_seconds()
                    except (AttributeError, ValueError):
                        pass

                if inferred_dt is None:
                    # Robust dt estimation using median of differences
                    # (Limit to first 1000 items for performance)
                    sample_size = min(len(index), 1000)
                    subset = index[:sample_size]

                    if isinstance(index, pd.DatetimeIndex):
                        # Convert to GPS float array for calculation
                        t_gps = []
                        for t in subset:
                            if t.tzinfo is None:
                                t = t.replace(tzinfo=datetime.UTC)
                            t_gps.append(float(datetime_utc_to_gps(t)))
                        diffs = np.diff(t_gps)
                    else:
                        diffs = np.diff(subset.to_numpy().astype(float))

                    inferred_dt = float(np.median(diffs))

                    # Warn if intervals are not uniform (std > 0.1% of median)
                    if len(diffs) > 1 and np.std(diffs) > (1e-3 * np.abs(inferred_dt)):
                        import warnings

                        warnings.warn(
                            "Non-uniform time intervals detected in pandas index. "
                            f"Using median interval (dt={inferred_dt}). "
                            "Consider providing dt explicitly if this is unexpected.",
                            UserWarning,
                        )
        elif isinstance(
            index, (pd.Index, pd.RangeIndex)
        ) and pd.api.types.is_numeric_dtype(index):
            inferred_t0 = float(index[0])
            if len(index) > 1:
                diffs = np.diff(index[:1000].to_numpy())
                inferred_dt = float(np.median(diffs))
                if len(diffs) > 1 and np.std(diffs) > (1e-3 * np.abs(inferred_dt)):
                    import warnings

                    warnings.warn(
                        "Non-uniform intervals detected in numeric index. "
                        f"Using median interval (dt={inferred_dt}). "
                        "Consider providing dt explicitly if this is unexpected.",
                        UserWarning,
                    )

    final_t0, final_dt = resolve_timing(
        t0,
        dt,
        source="pandas Series",
        inferred_t0=inferred_t0,
        inferred_dt=inferred_dt,
    )

    # Ensure dt is not LIGOTimeGPS (convert to float seconds)
    if isinstance(final_dt, LIGOTimeGPS):
        final_dt = float(final_dt)

    final_name = resolve_meta(name, series.name)

    return cls(
        values,
        t0=final_t0,
        dt=final_dt,
        unit=unit,
        name=final_name,
        channel=channel,
    )


def to_pandas_dataframe(
    tsd: TimeSeriesDict,
    index: Literal["datetime", "utc_datetime", "seconds", "gps"] = "datetime",
    copy: bool = False,
) -> pd.DataFrame:
    """Convert a `TimeSeriesDict` to a pandas `DataFrame`.

    Each series is converted independently and combined with
    ``pandas.concat(axis=1)``. Pandas aligns column indexes by label using
    their union, so staggered grids can introduce missing values (typically
    ``NaN``). Row order follows pandas concat behavior and is not guaranteed
    to be numerically sorted.

    Column labels are the dictionary keys. See :func:`to_pandas_series` for
    the meaning of ``index``. This conversion does not resample series.
    """
    pd = require_optional("pandas")

    # pandas.concat below aligns all series indexes by label and determines
    # the resulting index.

    keys = list(tsd.keys())
    if not keys:
        return pd.DataFrame()

    tsd[keys[0]]
    # Check consistency
    # (Simplified)

    # Build Series
    series_dict = {}
    for k, v in tsd.items():
        s_pd = to_pandas_series(v, index=index, name=k, copy=copy)
        series_dict[k] = s_pd

    # Concat
    # axis=1 maps keys to columns
    df = pd.concat(series_dict.values(), axis=1, keys=keys)
    return df


def from_pandas_dataframe(
    cls: type[TimeSeriesDict],
    df: pd.DataFrame,
    *,
    unit_map: Optional[dict[str, str]] = None,
    t0: Optional[float] = None,
    dt: Optional[float] = None,
) -> TimeSeriesDict:
    """Create a `TimeSeriesDict` from a pandas `DataFrame`.

    Each column is converted in its existing row order; the index is not
    sorted or used to reorder samples. For numeric indexes, when ``t0`` or
    ``dt`` is omitted, timing is inferred from the first index value and the
    median of row-order differences, respectively. The median uses up to the
    first 1,000 index entries. Substantially varying intervals produce a
    warning when timing inference runs, but samples still receive a regular
    ``t0``/``dt`` grid. A nonuniform or unsorted index may therefore not
    retain each sample's original coordinate. Explicit ``t0`` and ``dt``
    assign a regular grid and can also shift samples if it differs from the
    index.

    DataFrame column labels are stringified to become dictionary keys;
    ``unit_map``, when provided, is looked up using the original column
    labels. This conversion does not resample data or retain per-column axis
    metadata.
    """
    tsd = cls()
    for col in df.columns:
        s = df[col]
        unit = unit_map.get(col) if unit_map else None
        tsd[str(col)] = from_pandas_series(tsd.EntryClass, s, unit=unit, t0=t0, dt=dt)
    return tsd


# Note: to_pandas_frequencyseries and from_pandas_frequencyseries
# are defined in gwexpy.interop.frequency module to avoid duplication.
