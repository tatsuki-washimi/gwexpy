"""Tests for ObsPy interop adapter."""

import numpy as np
import pytest

obspy = pytest.importorskip("obspy")

from gwexpy.interop.obspy_ import from_obspy, from_obspy_trace, to_obspy
from gwexpy.timeseries import TimeSeries


def _make_ts(n=100, t0=1000000000.0):
    return TimeSeries(
        np.random.default_rng(42).standard_normal(n),
        t0=t0,
        dt=0.01,
        unit="m",
        name="test",
    )


def _make_masked_integer_trace(values=None):
    from obspy import Trace, UTCDateTime

    if values is None:
        values = np.ma.array(
            np.array([7, 11, 13, 17], dtype=np.int16),
            mask=[False, True, False, False],
        )
    trace = Trace(
        data=values,
        header={
            "network": "XX",
            "station": "STATION",
            "location": "00",
            "channel": "BHZ",
            "starttime": UTCDateTime("2020-01-02T03:04:05"),
            "sampling_rate": 4,
        },
    )
    return trace


@pytest.mark.parametrize("as_stream", [False, True])
def test_timeseries_from_obspy_gap_policy_nan_preserves_trace(as_stream):
    from obspy import Stream

    trace = _make_masked_integer_trace()
    original_data = np.ma.getdata(trace.data).copy()
    original_mask = np.ma.getmaskarray(trace.data).copy()
    original_dtype = trace.data.dtype
    original_buffer = np.ma.getdata(trace.data)
    source = Stream(traces=[trace]) if as_stream else trace

    legacy = TimeSeries.from_obspy(source, unit="m")
    converted = TimeSeries.from_obspy(source, unit="m", gap_policy="nan")

    np.testing.assert_array_equal(legacy.value, [7, 11, 13, 17])
    assert legacy.value.dtype == np.dtype(np.int16)
    np.testing.assert_array_equal(converted.value[[0, 2, 3]], [7, 13, 17])
    assert converted.value.dtype == np.dtype(np.float64)
    assert np.isnan(converted.value[1])
    assert converted.dt == legacy.dt
    assert converted.t0 == legacy.t0
    assert converted.unit == legacy.unit
    assert converted.name == legacy.name
    assert converted.name == "XX.STATION.00.BHZ"
    assert not np.shares_memory(converted.value, original_buffer)
    assert trace.data.dtype == original_dtype
    np.testing.assert_array_equal(np.ma.getdata(trace.data), original_data)
    np.testing.assert_array_equal(np.ma.getmaskarray(trace.data), original_mask)


def test_timeseries_from_obspy_gap_policy_rejects_unknown_value():
    trace = _make_masked_integer_trace()
    with pytest.raises(ValueError, match="gap_policy must be None or 'nan'"):
        TimeSeries.from_obspy(trace, gap_policy="fill")


@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        (np.float32, [1.25, 2.5, 3.75]),
        (np.complex64, [1.25 + 2j, 2.5 + 3j, 3.75 + 4j]),
    ],
)
def test_timeseries_from_obspy_gap_policy_preserves_nan_capable_dtype(dtype, values):
    trace = _make_masked_integer_trace(
        np.ma.array(np.asarray(values, dtype=dtype), mask=[False, True, False])
    )

    converted = TimeSeries.from_obspy(trace, gap_policy="nan")

    assert converted.value.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(
        converted.value[[0, 2]], np.asarray(values, dtype=dtype)[[0, 2]]
    )
    assert np.isnan(converted.value[1])


@pytest.mark.parametrize(
    ("dtype", "values", "mask", "should_raise"),
    [
        (np.int64, [2**53 + 1, 0], [False, True], True),
        (np.uint64, [2**53 + 1, 0], [False, True], True),
        (np.uint64, [np.iinfo(np.uint64).max, 0], [False, True], True),
        (np.int64, [2**60, 2**53 + 1], [False, True], False),
        (
            np.uint64,
            [2**63, np.iinfo(np.uint64).max],
            [False, True],
            False,
        ),
        (np.int64, [7, 2**53 + 1], [False, True], False),
        (np.uint64, [7, np.iinfo(np.uint64).max], [False, True], False),
    ],
)
def test_timeseries_from_obspy_gap_policy_checks_only_valid_integer_samples(
    dtype, values, mask, should_raise
):
    trace = _make_masked_integer_trace(
        np.ma.array(np.asarray(values, dtype=dtype), mask=mask)
    )

    if should_raise:
        with pytest.raises(ValueError, match="exactly representable as float64"):
            TimeSeries.from_obspy(trace, gap_policy="nan")
    else:
        converted = TimeSeries.from_obspy(trace, gap_policy="nan")
        assert converted.value.dtype == np.dtype(np.float64)
        np.testing.assert_array_equal(
            converted.value[~np.asarray(mask)],
            np.asarray(values, dtype=np.float64)[~np.asarray(mask)],
        )
        assert np.isnan(converted.value[np.asarray(mask)]).all()


def test_timeseries_from_obspy_gap_policy_rejects_array_policy_consistently():
    trace = _make_masked_integer_trace()
    with pytest.raises(ValueError, match="gap_policy must be None or 'nan'"):
        TimeSeries.from_obspy(trace, gap_policy=np.array(["nan"]))


def test_from_obspy_trace_helper_preserves_complex64_when_filling_mask():
    values = np.ma.array(
        np.asarray([1 + 2j, 3 + 4j], dtype=np.complex64), mask=[False, True]
    )
    trace = _make_masked_integer_trace(values)

    converted = from_obspy_trace(TimeSeries, trace, gap_policy="nan")

    assert converted.value.dtype == np.dtype(np.complex64)
    assert converted.value[0] == np.complex64(1 + 2j)
    assert np.isnan(converted.value[1])


def test_timeseries_from_obspy_gap_policy_preserves_multitrace_failure():
    from obspy import Stream

    trace = _make_masked_integer_trace()
    with pytest.raises(TypeError, match="TimeSeriesDict.from_obspy"):
        TimeSeries.from_obspy(Stream(traces=[trace, trace.copy()]))


class TestToObspy:
    def test_ts_to_trace(self):
        ts = _make_ts()
        tr = to_obspy(ts)
        assert isinstance(tr, obspy.Trace)
        assert len(tr.data) == 100
        np.testing.assert_allclose(tr.data, ts.value)

    def test_sampling_rate_preserved(self):
        ts = _make_ts()
        tr = to_obspy(ts)
        assert np.isclose(tr.stats.sampling_rate, ts.sample_rate.value)


class TestFromObspy:
    def test_trace_to_ts(self):
        tr = obspy.Trace(data=np.ones(50))
        tr.stats.delta = 0.01
        tr.stats.starttime = obspy.UTCDateTime(0)

        ts = from_obspy(TimeSeries, tr, unit="m")
        assert len(ts) == 50
        np.testing.assert_array_equal(ts.value, np.ones(50))

    def test_roundtrip(self):
        ts = _make_ts()
        tr = to_obspy(ts)
        ts2 = from_obspy(TimeSeries, tr, unit="m")
        np.testing.assert_allclose(ts2.value, ts.value)
        assert np.isclose(ts2.sample_rate.value, ts.sample_rate.value)

    def test_dict_to_stream(self):
        from gwexpy.timeseries import TimeSeriesDict

        tsd = TimeSeriesDict(
            {
                "ch1": TimeSeries(np.ones(50), t0=1000000000.0, dt=0.01, name="ch1"),
                "ch2": TimeSeries(np.zeros(50), t0=1000000000.0, dt=0.01, name="ch2"),
            }
        )
        st = to_obspy(tsd)
        assert isinstance(st, obspy.Stream)
        assert len(st) == 2


def _make_trace(data, *, channel, t0=0):
    tr = obspy.Trace(data=np.asarray(data, dtype=float))
    tr.stats.delta = 0.01
    tr.stats.starttime = obspy.UTCDateTime(t0)
    tr.stats.channel = channel
    return tr


class TestStreamToList:
    def test_classmethod_matches_generic_and_supports_subclass(self):
        from obspy import Stream

        from gwexpy.interop import from_obspy
        from gwexpy.timeseries import TimeSeriesList

        class Channels(TimeSeriesList):
            pass

        first = _make_masked_integer_trace()
        stream = Stream([first])
        for options in ({}, {"gap_policy": "nan"}):
            expected = from_obspy(Channels, stream, unit="m", **options)
            actual = Channels.from_obspy(stream, unit="m", **options)
            assert isinstance(actual, Channels)
            assert len(actual) == len(expected) == 1
            np.testing.assert_array_equal(actual[0].value, expected[0].value)
            assert actual[0].name == expected[0].name
            assert str(actual[0].unit) == "m"
        default = Channels.from_obspy(stream, unit="m")
        nan_filled = Channels.from_obspy(stream, unit="m", gap_policy="nan")
        assert default[0].value.dtype == np.dtype(np.int16)
        np.testing.assert_array_equal(default[0].value, [7, 11, 13, 17])
        assert nan_filled[0].value.dtype == np.dtype(np.float64)
        assert np.isnan(nan_filled[0].value[1])
        np.testing.assert_array_equal(nan_filled[0].value[[0, 2, 3]], [7, 13, 17])

    def test_classmethod_requires_stream_without_changing_generic_trace_route(self):
        from gwexpy.timeseries import TimeSeriesList

        trace = _make_trace(np.arange(4, dtype=float), channel="HHZ")
        with pytest.raises(TypeError, match="requires an obspy.Stream"):
            TimeSeriesList.from_obspy(trace)
        with pytest.raises(TypeError, match="unexpected keyword argument 't0'"):
            from_obspy(TimeSeriesList, trace)

    def test_stream_to_timeserieslist_gap_policy_nan_preserves_order_and_data(self):
        from obspy import Stream

        from gwexpy.interop import from_obspy
        from gwexpy.timeseries import TimeSeriesList

        first = _make_masked_integer_trace()
        second = _make_masked_integer_trace(
            np.ma.array(
                np.asarray([23, 29, 31, 37], dtype=np.float32),
                mask=[False, True, False, False],
            )
        )
        second.stats.starttime += 2
        second.stats.sampling_rate = 8
        stream = Stream([first, second])
        originals = [
            (np.ma.getdata(trace.data).copy(), np.ma.getmaskarray(trace.data).copy())
            for trace in stream
        ]
        default = from_obspy(TimeSeriesList, stream, unit="m")
        result = from_obspy(TimeSeriesList, stream, unit="m", gap_policy="nan")

        assert isinstance(result, TimeSeriesList)
        assert isinstance(default, TimeSeriesList)
        assert len(result) == 2
        assert [item.name for item in result] == [first.id, second.id]
        assert [item.name for item in default] == [first.id, second.id]
        assert [item.value.dtype for item in default] == [
            np.dtype(np.int16),
            np.dtype(np.float32),
        ]
        assert [item.value.dtype for item in result] == [
            np.dtype(np.float64),
            np.dtype(np.float32),
        ]
        for items in (default, result):
            assert all(str(item.unit) == "m" for item in items)
            assert [item.t0.to_value("s") for item in items] == [1261969463, 1261969465]
            assert [item.dt.to_value("s") for item in items] == [0.25, 0.125]
        np.testing.assert_array_equal(default[0].value, [7, 11, 13, 17])
        np.testing.assert_array_equal(default[1].value, [23, 29, 31, 37])
        assert np.isnan(result[0].value[1])
        assert np.isnan(result[1].value[1])
        np.testing.assert_array_equal(result[0].value[[0, 2, 3]], [7, 13, 17])
        np.testing.assert_array_equal(result[1].value[[0, 2, 3]], [23, 31, 37])
        for trace, (values, mask) in zip(stream, originals):
            np.testing.assert_array_equal(np.ma.getdata(trace.data), values)
            np.testing.assert_array_equal(np.ma.getmaskarray(trace.data), mask)

    def test_stream_to_timeserieslist_rejects_invalid_policy_when_empty(self):
        from obspy import Stream

        from gwexpy.interop import from_obspy
        from gwexpy.timeseries import TimeSeriesList

        assert not from_obspy(TimeSeriesList, Stream())
        assert not from_obspy(TimeSeriesList, Stream(), gap_policy="nan")
        with pytest.raises(ValueError, match="gap_policy"):
            from_obspy(TimeSeriesList, Stream(), gap_policy="fill")

    def test_stream_to_timeserieslist_gap_policy_rejects_inexact_integer(self):
        from obspy import Stream

        from gwexpy.interop import from_obspy
        from gwexpy.timeseries import TimeSeriesList

        trace = _make_masked_integer_trace(
            np.ma.array(
                np.asarray([2**53 + 1, 0, 7, 9], dtype=np.int64),
                mask=[False, True, False, False],
            )
        )
        with pytest.raises(ValueError, match="exactly representable"):
            from_obspy(TimeSeriesList, Stream([trace]), gap_policy="nan")


class TestStreamToDict:
    def test_stream_to_timeseriesdict(self):
        from gwexpy.timeseries import TimeSeriesDict

        st = obspy.Stream(
            [
                _make_trace(np.ones(50), channel="HHZ"),
                _make_trace(np.zeros(50), channel="HHN"),
            ]
        )
        tsd = TimeSeriesDict.from_obspy(st)
        assert isinstance(tsd, TimeSeriesDict)
        assert len(tsd) == 2
        keys = list(tsd.keys())
        np.testing.assert_array_equal(tsd[keys[0]].value, np.ones(50))
        np.testing.assert_array_equal(tsd[keys[1]].value, np.zeros(50))

    def test_duplicate_keys_are_unique(self):
        from gwexpy.timeseries import TimeSeriesDict

        st = obspy.Stream(
            [
                _make_trace(np.ones(50), channel="HHZ"),
                _make_trace(np.full(50, 2.0), channel="HHZ"),
            ]
        )
        tsd = TimeSeriesDict.from_obspy(st)
        # Both traces preserved despite identical ids.
        assert len(tsd) == 2

    def test_gap_policy_nan_preserves_order_duplicate_keys_and_dtype(self):
        from obspy import Stream

        from gwexpy.timeseries import TimeSeriesDict

        integer_trace = _make_masked_integer_trace()
        float_values = np.ma.array(
            np.asarray([1.25, 2.5, 3.75], dtype=np.float32),
            mask=[False, True, False],
        )
        float_trace = _make_masked_integer_trace(float_values)
        original_integer_data = np.ma.getdata(integer_trace.data).copy()
        original_integer_mask = np.ma.getmaskarray(integer_trace.data).copy()
        original_float_data = np.ma.getdata(float_trace.data).copy()
        original_float_mask = np.ma.getmaskarray(float_trace.data).copy()

        result = TimeSeriesDict.from_obspy(
            Stream([integer_trace, float_trace]), unit="m", gap_policy="nan"
        )

        base_key = "XX.STATION.00.BHZ"
        assert list(result) == [base_key, f"{base_key}_1"]
        integer_series, float_series = result.values()
        assert integer_series.value.dtype == np.dtype(np.float64)
        np.testing.assert_array_equal(integer_series.value[[0, 2, 3]], [7, 13, 17])
        assert np.isnan(integer_series.value[1])
        assert float_series.value.dtype == np.dtype(np.float32)
        np.testing.assert_array_equal(float_series.value[[0, 2]], [1.25, 3.75])
        assert np.isnan(float_series.value[1])
        assert integer_series.name == float_series.name == base_key
        assert integer_series.t0 == float_series.t0
        integer_dt = float(integer_series.dt.value)
        float_dt = float(float_series.dt.value)
        assert integer_dt == float_dt == 0.25
        assert str(integer_series.unit) == str(float_series.unit) == "m"
        np.testing.assert_array_equal(
            np.ma.getdata(integer_trace.data), original_integer_data
        )
        np.testing.assert_array_equal(
            np.ma.getmaskarray(integer_trace.data), original_integer_mask
        )
        np.testing.assert_array_equal(
            np.ma.getdata(float_trace.data), original_float_data
        )
        np.testing.assert_array_equal(
            np.ma.getmaskarray(float_trace.data), original_float_mask
        )

    def test_default_masked_integer_stream_preserves_legacy_values_and_dtype(self):
        from obspy import Stream

        from gwexpy.timeseries import TimeSeriesDict

        first = _make_masked_integer_trace()
        second = _make_masked_integer_trace(
            np.ma.array(
                np.asarray([23, 29, 31, 37], dtype=np.int16),
                mask=[False, True, False, False],
            )
        )

        result = TimeSeriesDict.from_obspy(Stream([first, second]))

        base_key = "XX.STATION.00.BHZ"
        assert list(result) == [base_key, f"{base_key}_1"]
        assert result[base_key].value.dtype == np.dtype(np.int16)
        assert result[f"{base_key}_1"].value.dtype == np.dtype(np.int16)
        np.testing.assert_array_equal(result[base_key].value, [7, 11, 13, 17])
        np.testing.assert_array_equal(result[f"{base_key}_1"].value, [23, 29, 31, 37])

    def test_trace_input_matches_one_trace_stream_for_both_gap_policies(self):
        from obspy import Stream

        from gwexpy.timeseries import TimeSeriesDict

        trace = _make_masked_integer_trace()
        for options in ({}, {"gap_policy": "nan"}):
            from_trace = TimeSeriesDict.from_obspy(trace, unit="m", **options)
            from_stream = TimeSeriesDict.from_obspy(
                Stream([trace.copy()]), unit="m", **options
            )

            assert list(from_trace) == list(from_stream) == [trace.id]
            trace_series = from_trace[trace.id]
            stream_series = from_stream[trace.id]
            np.testing.assert_array_equal(trace_series.value, stream_series.value)
            assert trace_series.value.dtype == stream_series.value.dtype
            assert trace_series.name == stream_series.name == trace.id
            assert trace_series.t0 == stream_series.t0
            assert trace_series.dt == stream_series.dt
            assert trace_series.unit == stream_series.unit

    @pytest.mark.parametrize("as_stream", [False, True])
    def test_named_timeseriesdict_subclass_accepts_obspy_with_gap_policy(
        self, as_stream
    ):
        from gwexpy.timeseries import TimeSeriesDict

        class Channels(TimeSeriesDict):
            pass

        trace = _make_masked_integer_trace()
        source = obspy.Stream([trace.copy()]) if as_stream else trace

        result = Channels.from_obspy(source, gap_policy="nan")

        assert isinstance(result, Channels)
        assert list(result) == [trace.id]
        series = result[trace.id]
        assert series.value.dtype == np.dtype(np.float64)
        np.testing.assert_array_equal(series.value[[0, 2, 3]], [7, 13, 17])
        assert np.isnan(series.value[1])

    def test_non_timeseriesdict_name_with_dict_uses_scalar_trace_dispatch(self):
        class ScalarSeriesDict(TimeSeries):
            pass

        trace = _make_masked_integer_trace()

        result = ScalarSeriesDict.from_obspy(trace, gap_policy="nan")

        assert isinstance(result, ScalarSeriesDict)
        assert result.name == trace.id
        assert result.value.dtype == np.dtype(np.float64)
        np.testing.assert_array_equal(result.value[[0, 2, 3]], [7, 13, 17])
        assert np.isnan(result.value[1])

    def test_gap_policy_is_validated_for_empty_stream(self):
        from obspy import Stream

        from gwexpy.timeseries import TimeSeriesDict

        assert TimeSeriesDict.from_obspy(Stream()) == {}
        with pytest.raises(ValueError, match="gap_policy must be None or 'nan'"):
            TimeSeriesDict.from_obspy(Stream(), gap_policy="fill")

    def test_gap_policy_rejects_inexact_valid_integer_in_stream(self):
        from obspy import Stream

        from gwexpy.timeseries import TimeSeriesDict

        values = np.ma.array(
            np.asarray([2**53 + 1, 0], dtype=np.int64), mask=[False, True]
        )
        trace = _make_masked_integer_trace(values)

        with pytest.raises(ValueError, match="exactly representable as float64"):
            TimeSeriesDict.from_obspy(Stream([trace]), gap_policy="nan")

    def test_roundtrip_dict(self):
        from gwexpy.timeseries import TimeSeriesDict

        tsd = TimeSeriesDict(
            {
                "ch1": TimeSeries(
                    np.arange(50.0), t0=1000000000.0, dt=0.01, name="ch1"
                ),
                "ch2": TimeSeries(np.ones(50), t0=1000000000.0, dt=0.01, name="ch2"),
            }
        )
        st = to_obspy(tsd)
        tsd2 = TimeSeriesDict.from_obspy(st)
        assert len(tsd2) == 2
        values = sorted((ts.value.tolist() for ts in tsd2.values()))
        expected = sorted((ts.value.tolist() for ts in tsd.values()))
        assert values == expected


class TestStreamToTimeSeries:
    def test_single_trace_stream(self):
        st = obspy.Stream([_make_trace(np.ones(50), channel="HHZ")])
        ts = TimeSeries.from_obspy(st, unit="m")
        assert isinstance(ts, TimeSeries)
        np.testing.assert_array_equal(ts.value, np.ones(50))

    def test_multi_trace_stream_raises(self):
        st = obspy.Stream(
            [
                _make_trace(np.ones(50), channel="HHZ"),
                _make_trace(np.zeros(50), channel="HHN"),
            ]
        )
        with pytest.raises(TypeError, match="TimeSeriesDict"):
            TimeSeries.from_obspy(st)


def test_spectrogram_integer_precision_survives_obspy_roundtrip():
    from gwexpy.spectrogram import Spectrogram

    values = np.array([[2**53 + 1, 2**53 + 3], [2**53 + 5, 2**53 + 7]], dtype=np.int64)
    source = Spectrogram(values, t0=1234567890, dt=1, frequencies=[10.0, 20.0])
    result = from_obspy(Spectrogram, to_obspy(source))
    assert result.dtype == values.dtype
    assert int(result.value[0, 0]) == 2**53 + 1
    np.testing.assert_array_equal(result.value, values)


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_spectrogram_obspy_stream_preserves_dtype_and_is_independent(dtype):
    from gwexpy.spectrogram import Spectrogram

    values = np.arange(6).reshape(3, 2).astype(dtype)
    source = Spectrogram(values, t0=1234567890, dt=1, frequencies=[10.0, 20.0])
    stream = to_obspy(source)
    assert stream[0].data.dtype == values.dtype
    np.testing.assert_array_equal(stream[0].data, values[:, 0])
    stream[0].data[0] = 99
    assert source.value[0, 0] == 0
