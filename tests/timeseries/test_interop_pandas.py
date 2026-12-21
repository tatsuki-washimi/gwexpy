import numpy as np
import pytest
from astropy import units as u
from astropy.time import Time
from gwpy.time import LIGOTimeGPS

from gwexpy.timeseries import TimeSeries, TimeSeriesDict, TimeSeriesList

# Optional dependencies check
try:
    import pandas as pd
except ImportError:
    pd = None


@pytest.mark.skipif(pd is None, reason="pandas not installed")
def test_pandas_interop():
    t0 = LIGOTimeGPS(1234567890, 123000000)
    dt = 0.01 * u.s
    data = np.arange(100)
    ts = TimeSeries(data, t0=t0, dt=dt, name="test_ts", unit="V")

    # 1. to_pandas (datetime)
    s_dt = ts.to_pandas(index="datetime")
    assert isinstance(s_dt, pd.Series)
    assert s_dt.index.tz is not None  # aware
    assert len(s_dt) == 100
    assert s_dt.name == "test_ts"

    # 2. from_pandas
    ts_restored = TimeSeries.from_pandas(s_dt, unit="V")
    # allow small precision difference due to float64/datetime conversions
    assert np.isclose(ts_restored.t0.value, float(t0), atol=1e-6)
    np.testing.assert_allclose(ts_restored.dt.value, dt.value, atol=1e-6)
    np.testing.assert_array_equal(ts_restored.value, data)

    # 3. TimeSeriesDict -> DataFrame
    tsd = TimeSeriesDict()
    tsd["ch1"] = ts
    tsd["ch2"] = TimeSeries(data * 2, t0=t0, dt=dt, name="ch2")

    df = tsd.to_pandas()
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (100, 2)
    assert list(df.columns) == ["ch1", "ch2"]

    # 4. DataFrame -> TimeSeriesDict
    tsd_restored = TimeSeriesDict.from_pandas(df)
    assert "ch1" in tsd_restored
    assert "ch2" in tsd_restored


@pytest.mark.skipif(pd is None, reason="pandas not installed")
def test_pandas_explicit_utc_datetime_export_preserves_contract():
    t0 = LIGOTimeGPS(1_400_000_000, 125_000_000)
    dt = 0.25 * u.s
    data = np.array([2.0, -1.0, 4.5, 0.0])
    ts = TimeSeries(data, t0=t0, dt=dt, name="utc_probe", unit="V")

    utc_series = ts.to_pandas(index="utc_datetime")
    expected_utc = pd.date_range(
        "2024-05-17T16:53:02.125Z", periods=4, freq="250ms", name="time_utc"
    )
    assert utc_series.index.tz is not None
    assert str(utc_series.index.tz) == "UTC"
    np.testing.assert_array_equal(utc_series.index.to_numpy(), expected_utc.to_numpy())
    np.testing.assert_array_equal(utc_series.to_numpy(), data)
    assert utc_series.name == "utc_probe"

    restored = TimeSeries.from_pandas(utc_series, unit="V")
    assert restored.name == "utc_probe"
    assert restored.unit == u.V
    assert restored.xunit == u.s
    assert restored.dt.to_value(u.s) == dt.to_value(u.s)
    np.testing.assert_array_equal(restored.value, data)
    np.testing.assert_allclose(restored.times.value, ts.times.value, rtol=0, atol=1e-6)

    # The new opt-in leaves the existing default and numeric coordinate modes intact.
    legacy = ts.to_pandas()
    gps = ts.to_pandas(index="gps")
    seconds = ts.to_pandas(index="seconds")
    assert legacy.index.equals(ts.to_pandas(index="datetime").index)
    np.testing.assert_array_equal(gps.index.to_numpy(), ts.times.value)
    np.testing.assert_array_equal(
        seconds.index.to_numpy(), Time(ts.times.value, format="gps").unix
    )


@pytest.mark.skipif(pd is None, reason="pandas not installed")
def test_pandas_utc_datetime_rejects_relative_axes_and_leap_seconds():
    relative = TimeSeries([0, 1], t0=None, dt=1)
    assert relative.time_reference == "relative"
    with pytest.raises(ValueError, match="absolute epoch"):
        relative.to_pandas(index="utc_datetime")
    leap = TimeSeries([0], t0=1167264017.5, dt=1)
    with pytest.raises(ValueError, match="leap second"):
        leap.to_pandas(index="utc_datetime")

    for gps in (1167264016.9999998, 1167264017.5, 1167264017.9999998):
        with pytest.raises(ValueError, match="leap second|rounding"):
            TimeSeries([0], t0=gps, dt=1).to_pandas(index="utc_datetime")

    # Adjacent 2-point samples collapse to one datetime label; reject them.
    collision = TimeSeries([0, 1], t0=1167264017.9999998, dt=2**-22)
    with pytest.raises(ValueError, match="leap second|rounding"):
        collision.to_pandas(index="utc_datetime")

    empty = TimeSeries([], t0=1_400_000_000, dt=1).to_pandas(index="utc_datetime")
    assert isinstance(empty.index, pd.DatetimeIndex)
    assert str(empty.index.tz) == "UTC"


@pytest.mark.skipif(pd is None, reason="pandas not installed")
def test_utc_exports_exact_ns_ms_axes_and_gwpy_collections():
    from gwpy.timeseries import TimeSeries as GWpyTimeSeries

    exact = TimeSeries([3], t0_ns=1_167_264_018_000_000_000 - 1, dt=1)
    with pytest.raises(ValueError, match="leap second"):
        exact.to_pandas(index="utc_datetime")

    milliseconds = TimeSeries([3, 4], times=[1000, 1250] * u.ms)
    expected = pd.DatetimeIndex(
        ["1980-01-06 00:00:01+00:00", "1980-01-06 00:00:01.250+00:00"],
        name="time_utc",
    )
    pd.testing.assert_index_equal(
        milliseconds.to_pandas(index="utc_datetime").index, expected
    )

    gwpy_member = GWpyTimeSeries([1, 2], t0=1_400_000_000, dt=1)
    collection = TimeSeriesDict()
    collection["plain"] = gwpy_member
    frame = collection.to_pandas(index="utc_datetime")
    assert list(frame.columns) == ["plain"]
    assert str(frame.index.tz) == "UTC"
    listed = TimeSeriesList([gwpy_member])
    list_frame = listed.to_pandas(index="utc_datetime")
    assert list_frame.shape == (2, 1)
    assert str(list_frame.index.tz) == "UTC"


@pytest.mark.parametrize("exporter", ["pandas", "xarray"])
def test_exact_one_ns_utc_dispatch_avoids_public_times(exporter):
    class NoTimesTimeSeries(TimeSeries):
        @property
        def times(self):
            raise AssertionError("UTC exact export must not read rounded times")

    leap = NoTimesTimeSeries([1, 2], t0_ns=1167264017999999999, dt=1e-9)
    valid = NoTimesTimeSeries([1, 2], t0_ns=1167264018000000000, dt=1e-9)
    if exporter == "pandas":
        with pytest.raises(ValueError, match="leap second"):
            leap.to_pandas(index="utc_datetime")
        assert len(valid.to_pandas(index="utc_datetime")) == 2
    else:
        pytest.importorskip("xarray")
        with pytest.raises(ValueError, match="leap second"):
            leap.to_xarray(time_coord="utc_datetime")
        assert valid.to_xarray(time_coord="utc_datetime").sizes["time"] == 2
