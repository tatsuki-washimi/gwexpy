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
from gwpy.types.index import Index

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


def test_the_message_advises_sample_numbers_not_a_subtraction():
    with pytest.raises(ValueError) as error:
        align_timeseries_collection([_without_dt()])

    message = str(error.value)
    assert "t0=j / rate" in message
    assert "subtracting" in message
    assert "align_timeseries_collection" in message


def _rebuild(x, j, rate):
    """The rebuild that the Notes of ``align_timeseries_collection`` advise."""
    return TimeSeries(x.value, t0=j / rate, sample_rate=rate, name=x.name, unit=x.unit)


@pytest.mark.parametrize("scale", [1 * u.s, 1000 * u.ms], ids=["s", "ms"])
@pytest.mark.parametrize("n", [1, 64])
def test_the_advised_rebuild_aligns_every_sample(scale, n):
    # ``y`` starts one sample after ``x``.
    series = {}
    for name, j in (("x", 0), ("y", 1)):
        times = (T0 + (j + np.arange(n)) / 3) * scale.value * scale.unit
        source = TimeSeries(j + np.arange(float(n)), times=times, name=name, unit="m")
        series[name] = _rebuild(source, j, 3)

    values, aligned_times, _ = align_timeseries_collection(
        list(series.values()), how="union"
    )

    # A column holds its sample number in every row that it covers.
    expected = np.arange(n + 1.0)
    np.testing.assert_array_equal(values[:n, 0], expected[:n])
    np.testing.assert_array_equal(values[1:, 1], expected[1:])
    assert np.isnan(values[n:, 0]).all()
    assert np.isnan(values[0, 1])
    np.testing.assert_allclose(aligned_times.value, expected / 3, atol=1e-6)


def _raise_attribute_error(self):
    raise AttributeError("bug in subclass")


@pytest.mark.parametrize("times", [TIMES, TIMES[:1]], ids=["uneven", "one-sample"])
@pytest.mark.parametrize("base", [TimeSeries, GWpyTimeSeries])
@pytest.mark.parametrize("name", ["dt", "dx"])
def test_a_subclass_that_overrides_dt_or_dx_keeps_its_attribute_error(
    name, base, times
):
    # GWpy's constructor deletes ``dx`` for uneven ``times``.
    override = property(_raise_attribute_error, fdel=lambda self: None)
    cls = type("Override", (base,), {name: override})
    series = cls(np.arange(float(len(times))), times=times, name="x", unit="m")

    with pytest.raises(AttributeError, match="no 'dt' member"):
        align_timeseries_collection([series])


@pytest.mark.parametrize("cls", [TimeSeries, GWpyTimeSeries])
def test_a_broken_time_index_keeps_its_attribute_error(cls):
    series = cls([1.0], times=np.array([T0]), name="x")
    series._xindex = np.array([T0])

    with pytest.raises(AttributeError, match="no 'dt' member"):
        align_timeseries_collection([series])


@pytest.mark.parametrize(
    "xindex",
    [
        Index([np.nan], unit="s"),
        Index([np.inf], unit="s"),
        Index(TIMES, unit="s"),
        Index([[T0]], unit="s"),
    ],
    ids=["nan", "inf", "wrong-length", "two-dimensional"],
)
@pytest.mark.parametrize("cls", [TimeSeries, GWpyTimeSeries])
def test_an_index_that_does_not_fit_the_series_keeps_its_attribute_error(cls, xindex):
    series = cls([1.0], times=np.array([T0]), name="x")
    series._xindex = xindex

    with pytest.raises(AttributeError, match="no 'dt' member"):
        align_timeseries_collection([series])


def test_judging_does_not_read_the_axis_of_a_subclass_that_overrides_dt():
    # A GWexpy series reads its axis for ``is_regular``, before ``dt``.
    built = False

    def read(self):
        if built:
            raise RuntimeError("time axis is not available")
        try:
            return self.__dict__["_xindex"]
        except KeyError:
            raise AttributeError("_xindex") from None

    def write(self, value):
        self.__dict__["_xindex"] = value

    members = {
        "_xindex": property(read, write),
        "dt": property(_raise_attribute_error),
    }
    cls = type("Guarded", (GWpyTimeSeries,), members)
    series = cls([1.0], times=np.array([T0]), name="x")
    built = True

    with pytest.raises(AttributeError, match="no 'dt' member"):
        align_timeseries_collection([series])


def test_a_failure_while_judging_does_not_hide_the_first_error(monkeypatch):
    series = _without_dt(times=TIMES[:1])
    monkeypatch.setattr(Index, "regular", property(_raise_attribute_error))

    with pytest.raises(AttributeError, match="no 'dt' member"):
        align_timeseries_collection([series])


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
