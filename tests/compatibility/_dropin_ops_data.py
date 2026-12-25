"""Operations on containers, times, segments and tables."""

from __future__ import annotations

import datetime
import importlib
from typing import Any

import numpy as np
from astropy.time import Time

from tests.compatibility._dropin_describe import describe
from tests.compatibility._dropin_ops_calc import GPS, noise, series
from tests.compatibility._dropin_table import (
    ABSENT,
    Raises,
    Returns,
    always,
    case,
    differs,
    numpy_rejects,
)


def _register(name: str, func: Any, **options: Any) -> None:
    case(name, **options)(func)


def _module(ns: Any, name: str) -> Any:
    return importlib.import_module(f"{ns.library}.{name}")


# -- time ---------------------------------------------------------------------

_ONE_ELEMENT = np.array([5.0])


def _five_seconds() -> np.ndarray:
    utc = datetime.timezone.utc
    return np.array([datetime.datetime(1980, 1, 6, 0, 0, 5, tzinfo=utc)], dtype=object)


def _in_an_array(time: Any) -> Any:
    """Describe an array that holds only the described ``time``."""
    if time[0] == "gps":
        return describe(np.array([time[1] + time[2] / 1e9]))
    return ("ndarray", ("objects", (1,), [time]))


def _array_of_one(build: Any) -> dict[str, Any]:
    """Return the options of an operation on ``_ONE_ELEMENT``.

    GWexpy returns an array on purpose.  GWpy converts the input to one number,
    which only older NumPy allows.  It then returns a single time, a known
    difference; with newer NumPy it raises, and GWexpy's array is accepted.
    """
    rejected = numpy_rejects(lambda: float(_ONE_ELEMENT))
    if rejected:
        return {"gwpy_raises": rejected, "expect": Returns(build)}
    return {
        "known": "a one-element array gives an array, not a single time",
        "expect": differs({"result": _in_an_array}),
    }


_TO_GPS: dict[str, Any] = {
    "string": "2026-01-02 03:04:05.5",
    "datetime": datetime.datetime(2026, 1, 2, 3, 4, 5, 500000),
    "float": GPS + 0.125,
    "time": Time(GPS + 0.25, format="gps", scale="tai"),
}
for _label, _value in _TO_GPS.items():
    _register(f"to-gps-{_label}", lambda ns, ctx, v=_value: ns.to_gps(v))


@case("to-gps-one-element-array", **_array_of_one(lambda: np.array([5.0])))
def _to_gps_one(ns, ctx):
    return ns.to_gps(_ONE_ELEMENT)


# GWpy accepts no array of several times; GWexpy converts it on purpose.
@case(
    "to-gps-array",
    gwpy_raises="TypeError",
    expect=Returns(lambda: np.array([5.0, 6.5])),
)
def _to_gps_array(ns, ctx):
    return ns.to_gps(np.array([5.0, 6.5]))


@case("to-gps-nanoseconds")
def _to_gps_nanoseconds(ns, ctx):
    return [
        ns.to_gps("2026-01-02 03:04:05.999999999"),
        ns.to_gps(Time(GPS, 0.999999999, format="gps", scale="tai")),
    ]


@case("from-gps")
def _from_gps(ns, ctx):
    return [ns.from_gps(GPS), ns.from_gps(GPS + 0.5), ns.from_gps(0)]


@case("from-gps-one-element-array", **_array_of_one(_five_seconds))
def _from_gps_array(ns, ctx):
    return ns.from_gps(_ONE_ELEMENT)


@case("tconvert-both-ways")
def _tconvert(ns, ctx):
    return [ns.tconvert(GPS), ns.tconvert("2026-01-02 00:00:00")]


@case("tconvert-one-element-array", **_array_of_one(_five_seconds))
def _tconvert_array(ns, ctx):
    return ns.tconvert(_ONE_ELEMENT)


# -- containers ---------------------------------------------------------------


def _dict(ns: Any) -> Any:
    data = ns.TimeSeriesDict()
    data["X1:A"] = series(ns)
    data["X1:B"] = series(ns, noise(seed=2), name="X1:B", unit="V")
    return data


@case("dict-crop")
def _dict_crop(ns, ctx):
    return _dict(ns).crop(GPS + 1, GPS + 2)


@case("dict-resample")
def _dict_resample(ns, ctx):
    return _dict(ns).resample(50)


@case("list-join")
def _list_join(ns, ctx):
    full = series(ns)
    return ns.TimeSeriesList(full[500:], full[:500]).coalesce().join()


@case("list-join-gap", gwpy_raises="ValueError")
def _list_gap(ns, ctx):
    full = series(ns)
    return ns.TimeSeriesList(full[:100], full[200:]).join()


@case(
    "spectrogramlist-two-items",
    known="SpectrogramList(a, b) raises",
    expect=Raises("TypeError", "positional arguments"),
)
def _spectrogram_list(ns, ctx):
    one = series(ns).spectrogram(1)
    owner = _module(ns, "spectrogram")
    cls = getattr(owner, "SpectrogramList", None)
    if cls is None:  # GWpy defines it only in the submodule.
        cls = _module(ns, "spectrogram.spectrogram").SpectrogramList
    return list(cls(one, one.copy()))


@case(
    "array-of-timeseries",
    known="Array(timeseries) loses the type and the time axis",
    expect=differs(
        {
            "result.kind": always("Array"),
            "result.epoch": always(None),
            "result.x0": always(ABSENT),
            "result.dx": always(ABSENT),
            "result.xunit": always(ABSENT),
            "result.xindex": always(ABSENT),
        }
    ),
)
def _array(ns, ctx):
    return _module(ns, "types").Array(series(ns))


@case(
    "delete-epoch",
    known="the epoch of an Array cannot be deleted",
    expect=Raises("AttributeError", "has no deleter"),
)
def _delete_epoch(ns, ctx):
    data = _module(ns, "types").Array([1.0, 2.0], epoch=GPS)
    del data.epoch
    return data.epoch


@case(
    "spectrogram-epoch-none",
    known="Spectrogram.epoch = None raises",
    expect=Raises("AttributeError", "has no deleter"),
)
def _epoch_none(ns, ctx):
    data = series(ns).spectrogram(1)
    data.epoch = None
    return data


@case(
    "infinite-t0",
    known="an infinite t0 raises",
    expect=Raises("ValueError", "t0 must not be infinite"),
)
def _infinite(ns, ctx):
    return ns.TimeSeries([1.0, 2.0], t0=np.inf, dt=1).t0


@case(
    "import-spectral-variance",
    known="gwexpy.frequencyseries does not export SpectralVariance",
    expect=Raises("AttributeError", "SpectralVariance"),
)
def _spectral_variance(ns, ctx):
    return _module(ns, "frequencyseries").SpectralVariance.__name__


@case("statevector-bits")
def _statevector(ns, ctx):
    data = ns.StateVector(
        [0, 1, 3, 3, 2, 0], t0=GPS, dt=1, bits=["a", "b"], name="X1:STATE"
    )
    flags = data.to_dqflags()
    cropped = data.crop(GPS + 1, GPS + 4)
    names = [str(bit) for bit in cropped.bits]
    return [data, data.boolean.value, flags, cropped, names]


# -- segments -----------------------------------------------------------------


@case("segment")
def _segment(ns, ctx):
    one = ns.Segment(1.25, 3.5)
    two = ns.Segment(3, 6)
    return [one, abs(one), one.intersects(two), one & two, one | two, 2 in one]


@case("segmentlist")
def _segment_list(ns, ctx):
    one = ns.SegmentList([ns.Segment(5, 7), ns.Segment(0.5, 2), ns.Segment(1, 3)])
    two = ns.SegmentList([ns.Segment(2.5, 6)])
    one.coalesce()
    return [one, one & two, one | two, one - two, abs(one), one.extent()]


@case("segmentlist-segwizard")
def _segment_file(ns, ctx):
    path = ctx.out / "segments.txt"
    ns.SegmentList([ns.Segment(1, 2), ns.Segment(4.5, 6)]).write(
        path, format="segwizard"
    )
    return [path.read_bytes(), ns.SegmentList.read(path, format="segwizard")]


def _flags(ns: Any) -> tuple[Any, Any]:
    one = ns.DataQualityFlag("X1:FLAG:1", active=[(1, 3), (2, 4)], known=[(0, 10)])
    two = ns.DataQualityFlag("X1:OTHER:1", active=[(3.5, 7)], known=[(2, 8)])
    return one, two


_FLAG: dict[str, Any] = {
    "coalesce": lambda a, b: a.coalesce(),
    "and": lambda a, b: a & b,
    "or": lambda a, b: a | b,
    "difference": lambda a, b: a - b,
    "pad": lambda a, b: a.pad(-0.25, 0.25),
}
for _label, _operation in _FLAG.items():
    _register(f"flag-{_label}", lambda ns, ctx, f=_operation: f(*_flags(ns)))


@case("flagdict-intersection")
def _flag_dict(ns, ctx):
    one, two = _flags(ns)
    data = ns.DataQualityDict()
    data[one.name] = one
    data[two.name] = two
    return [data, data.intersection(), data.union()]


# -- tables -------------------------------------------------------------------


def _table(ns: Any) -> Any:
    return ns.EventTable(
        {"time": [GPS + 3.5, GPS + 0.25, GPS + 1.0], "snr": [7.0, 12.5, 5.0]}
    )


@case("table-filter")
def _table_filter(ns, ctx):
    return _table(ns).filter("snr > 6")


@case("table-event-rate")
def _table_rate(ns, ctx):
    return _table(ns).event_rate(1, start=GPS, end=GPS + 5, timecolumn="time")


def _table_file(filename: str, **kwargs: Any) -> Any:
    def operation(ns: Any, ctx: Any) -> Any:
        _table(ns).write(ctx.out / filename, **kwargs)
        return ns.EventTable.read(ctx.out / filename, **kwargs)

    return operation


_register("table-csv-round-trip", _table_file("t.csv", format="ascii.csv"))
_register("table-hdf5-round-trip", _table_file("t.h5", format="hdf5", path="events"))
