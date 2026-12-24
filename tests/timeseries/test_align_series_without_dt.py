"""Alignment of series that count as regular but have no ``dt``.

A ``times=`` array whose spacing differs only by float rounding (an interval of
1/3 s at a GPS time, for example) passes the loose ``is_regular`` check, while
``dt`` is undefined for it.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u
from gwpy.timeseries import TimeSeries as GWpyTimeSeries

from gwexpy.timeseries import TimeSeries, TimeSeriesDict
from gwexpy.timeseries.preprocess import align_timeseries_collection

T0 = 1.3e9
TIMES = T0 + np.arange(4) * (1 / 3)


def _without_dt(cls=TimeSeries, times=TIMES):
    series = cls(np.arange(float(len(times))), times=times, name="x", unit="m")
    with pytest.raises(AttributeError):
        series.dt
    return series


@pytest.mark.parametrize("times", [TIMES, TIMES[:1]], ids=["uneven", "one-sample"])
@pytest.mark.parametrize("cls", [TimeSeries, GWpyTimeSeries])
def test_series_without_dt_is_rejected_by_name(cls, times):
    series = _without_dt(cls, times)

    with pytest.raises(ValueError, match="series 'x' has no dt") as error:
        align_timeseries_collection([series])

    assert isinstance(error.value.__cause__, AttributeError)


def test_to_matrix_rejects_it_beside_a_regular_series():
    other = TimeSeries(np.arange(4.0), t0=T0, sample_rate=3, name="y", unit="m")
    collection = TimeSeriesDict({"x": _without_dt(), "y": other})

    with pytest.raises(ValueError, match="series 'x' has no dt"):
        collection.to_matrix()


@pytest.mark.parametrize(
    "times", [TIMES, (TIMES * 1000) * u.ms], ids=["seconds", "milliseconds"]
)
def test_the_advised_rebuild_aligns_every_sample(times):
    x = _without_dt(times=times)
    rebuilt = TimeSeries(
        x.value,
        t0=x.t0.to_value("s") - T0,
        sample_rate=3,
        name=x.name,
        unit=x.unit,
    )

    values, aligned_times, _ = align_timeseries_collection([rebuilt])

    np.testing.assert_array_equal(values[:, 0], np.arange(4.0))
    np.testing.assert_allclose(aligned_times.value, np.arange(4) / 3, atol=1e-6)


@pytest.mark.parametrize(
    "kwargs",
    [{"t0": T0, "sample_rate": 4}, {"times": T0 + np.arange(4.0)}],
    ids=["t0-and-rate", "even-times"],
)
def test_other_attribute_errors_of_a_series_are_not_converted(monkeypatch, kwargs):
    series = TimeSeries(np.arange(4.0), name="x", **kwargs)

    def broken(self):
        raise AttributeError("sensor configuration missing")

    monkeypatch.setattr(TimeSeries, "dt", property(broken))

    # GWpy's ``__getattr__`` replaces the message of a failing property.
    with pytest.raises(AttributeError, match="no 'dt' member"):
        align_timeseries_collection([series])


def test_an_object_with_an_xindex_that_is_not_a_series_is_not_converted():
    class Sensor:
        xindex = np.array([0.0, 1.0, 3.0])
        regular = True
        name = "x"

        @property
        def dt(self):
            raise AttributeError("sensor configuration missing")

    with pytest.raises(AttributeError, match="sensor configuration missing"):
        align_timeseries_collection([Sensor()])
