import numpy as np
import pytest
from astropy import units as u
from astropy.time import Time
from gwpy.time import LIGOTimeGPS

from gwexpy.timeseries import TimeSeries

try:
    import xarray as xr
except ImportError:
    xr = None


@pytest.mark.skipif(xr is None, reason="xarray not installed")
def test_xarray_interop():
    t0 = LIGOTimeGPS(1000000000, 0)
    dt = 0.5 * u.s
    data = np.random.randn(20)
    ts = TimeSeries(data, t0=t0, dt=dt, name="xr_test", unit="m")

    # 1. to_xarray
    da = ts.to_xarray()
    assert isinstance(da, xr.DataArray)
    assert da.name == "xr_test"
    assert da.attrs["unit"] == "m"
    assert da.coords["time"].shape == (20,)

    # 2. from_xarray
    ts_restored = TimeSeries.from_xarray(da)
    assert ts_restored.name == "xr_test"
    assert ts_restored.unit == u.m
    assert np.isclose(ts_restored.t0.value, float(t0), atol=1e-6)
    np.testing.assert_allclose(ts_restored.dt.value, dt.value)
    np.testing.assert_array_equal(ts_restored.value, data)


@pytest.mark.skipif(xr is None, reason="xarray not installed")
def test_xarray_explicit_utc_datetime_export_preserves_contract():
    t0 = LIGOTimeGPS(1_400_000_000, 125_000_000)
    dt = 0.25 * u.s
    data = np.array([3.0, -2.0, 0.5, 8.0])
    ts = TimeSeries(data, t0=t0, dt=dt, name="utc_xr_probe", unit="Pa")

    utc_array = ts.to_xarray(time_coord="utc_datetime")
    expected_values = np.datetime64("2024-05-17T16:53:02.125") + np.arange(
        4
    ) * np.timedelta64(250, "ms")
    np.testing.assert_array_equal(utc_array.coords["time"].values, expected_values)
    np.testing.assert_array_equal(utc_array.values, data)
    assert utc_array.name == "utc_xr_probe"
    assert utc_array.attrs["unit"] == "Pa"
    assert utc_array.attrs["time_coord"] == "utc_datetime"
    assert utc_array.dims == ("time",)

    restored = TimeSeries.from_xarray(utc_array)
    assert restored.name == "utc_xr_probe"
    assert restored.unit == u.Pa
    assert restored.xunit == u.s
    assert restored.dt.to_value(u.s) == dt.to_value(u.s)
    np.testing.assert_array_equal(restored.value, data)
    np.testing.assert_array_equal(restored.times.to_value(u.s), ts.times.to_value(u.s))

    # Existing default and GPS/seconds coordinate paths remain available unchanged.
    assert ts.to_xarray().attrs["time_coord"] == "datetime"
    np.testing.assert_array_equal(
        ts.to_xarray(time_coord="gps").coords["time"].values, ts.times.value
    )
    np.testing.assert_array_equal(
        ts.to_xarray(time_coord="seconds").coords["time"].values,
        Time(ts.times.value, format="gps").unix,
    )


@pytest.mark.skipif(xr is None, reason="xarray not installed")
def test_xarray_utc_datetime_roundtrip_across_a_leap_second():
    ts = TimeSeries([0, 1], t0=1167264016.5, dt=2)
    exported = ts.to_xarray(time_coord="utc_datetime")
    expected = np.array(
        ["2016-12-31T23:59:59.500", "2017-01-01T00:00:00.500"],
        dtype="datetime64[ms]",
    )
    np.testing.assert_array_equal(exported.coords["time"].values, expected)
    restored = TimeSeries.from_xarray(exported)
    assert restored.t0.to_value(u.s) == 1167264016.5
    assert restored.dt.to_value(u.s) == 2
    np.testing.assert_array_equal(
        restored.times.to_value(u.s), [1167264016.5, 1167264018.5]
    )

    relative = TimeSeries([0, 1], t0=None, dt=1)
    assert relative.time_reference == "relative"
    with pytest.raises(ValueError, match="absolute epoch"):
        relative.to_xarray(time_coord="utc_datetime")
    with pytest.raises(ValueError, match="leap second"):
        TimeSeries([0], t0=1167264017.5, dt=1).to_xarray(time_coord="utc_datetime")

    for gps in (1167264016.9999998, 1167264017.5, 1167264017.9999998):
        with pytest.raises(ValueError, match="leap second|rounding"):
            TimeSeries([0], t0=gps, dt=1).to_xarray(time_coord="utc_datetime")

    collision = TimeSeries([0, 1], t0=1167264017.9999998, dt=2**-22)
    with pytest.raises(ValueError, match="leap second|rounding"):
        collision.to_xarray(time_coord="utc_datetime")
    empty = TimeSeries([], t0=1_400_000_000, dt=1).to_xarray(time_coord="utc_datetime")
    assert empty.coords["time"].dtype == np.dtype("datetime64[us]")


@pytest.mark.skipif(xr is None, reason="xarray not installed")
def test_xarray_utc_units_and_legacy_nonsecond_coordinates():
    ts = TimeSeries([3, 4], times=[1000, 1250] * u.ms)
    expected_legacy = ts.times.value
    assert ts.to_xarray(time_coord="gps").coords["time"].values.tolist() == list(
        expected_legacy
    )
    utc = ts.to_xarray(time_coord="utc_datetime")
    np.testing.assert_array_equal(
        utc.coords["time"].values,
        np.array(
            ["1980-01-06T00:00:01", "1980-01-06T00:00:01.250"], dtype="datetime64[us]"
        ),
    )
    assert utc.attrs["epoch"] == pytest.approx(1.0)
