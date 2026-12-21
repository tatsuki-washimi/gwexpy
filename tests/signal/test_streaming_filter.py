import numpy as np
import pytest
from astropy import units as u
from gwpy.types import Index
from scipy.signal import butter, lfilter, sosfilt

from gwexpy.signal.streaming_filter import StreamingFilter
from gwexpy.timeseries import TimeSeries


def ts(data, start=1_000_000_000.0, dt=0.1, unit="V", channel="X1:TEST"):
    return TimeSeries(data, t0=start, dt=dt, unit=unit, channel=channel)


@pytest.mark.parametrize("kind", ["fir", "sos"])
def test_chunking_rejection_and_reset_match_scipy(kind):
    data = np.arange(12.0)
    if kind == "fir":
        coeff = [0.2, 0.3, 0.5]

        def reference(x):
            return lfilter(coeff, [1.0], x)
    else:
        coeff = butter(2, 0.2, output="sos")

        def reference(x):
            return sosfilt(coeff, x)

    stream = StreamingFilter(coeff, kind=kind)
    a = stream.process(ts(data[:5]))
    expected = reference(data[:5])
    np.testing.assert_allclose(a.value, expected)
    with pytest.raises(ValueError):
        stream.process(ts([2.0], start=1_000_000_000.7))
    with pytest.raises(ValueError):
        stream.process(ts([np.nan], start=1_000_000_000.5))
    with pytest.raises(ValueError, match="contiguous"):
        stream.process(ts([0], start=1_000_000_000.4))
    b = stream.process(ts(data[5:], start=1_000_000_000.5))
    np.testing.assert_allclose(np.r_[a.value, b.value], reference(data))
    assert b.t0_gps_ns == ts(data[5:], start=1_000_000_000.5).t0_gps_ns
    assert b.dt == a.dt and b.unit == a.unit and b.channel == a.channel
    stream.reset()
    fresh = stream.process(ts(data[5:], start=1_000_000_000.5))
    np.testing.assert_allclose(fresh.value, reference(data[5:]))
    assert not np.allclose(fresh.value, b.value)


def test_absolute_grid_retains_exact_epoch_and_integer_input_is_promoted():
    origin_ns = 1_400_000_000_000_000_003
    series = TimeSeries([1, 2, 4, 8], t0_ns=origin_ns, dt=0.1, unit="V", name="probe")
    stream = StreamingFilter([0.5, 0.5], kind="fir")
    outputs = [stream.process(series[i : i + 1]) for i in range(len(series))]
    np.testing.assert_array_equal(
        [part.t0_gps_ns for part in outputs],
        [origin_ns + i * 100_000_000 for i in range(len(series))],
    )
    np.testing.assert_array_equal(
        np.concatenate([part.value for part in outputs]), [0.5, 1.5, 3.0, 6.0]
    )
    assert all(
        part.unit == series.unit and part.name == series.name for part in outputs
    )
    np.testing.assert_array_equal(series.value, [1, 2, 4, 8])


def test_float_gps_accepts_the_rounded_grid_and_rejects_adjacent_float_values():
    origin = 1_400_000_000.0
    stream = StreamingFilter([0.5, 0.5], kind="fir")
    for i in range(4):
        start = origin + i / 10
        if i:
            for direction in (-np.inf, np.inf):
                with pytest.raises(ValueError, match="contiguous"):
                    stream.process(ts([10], start=np.nextafter(start, direction)))
        actual = stream.process(ts([10], start=start))
        assert actual.t0.to_value("s") == start
        np.testing.assert_array_equal(actual.value, [5 if i == 0 else 10])


def test_exact_gps_rejects_one_nanosecond_displacements_and_irregular_axis():
    origin_ns = 1_400_000_000_000_000_003
    stream = StreamingFilter([0.5, 0.5], kind="fir")
    stream.process(TimeSeries([2], t0_ns=origin_ns, dt=0.1))
    next_ns = origin_ns + 100_000_000
    for offset in (-1, 1):
        with pytest.raises(ValueError, match="contiguous"):
            stream.process(TimeSeries([4], t0_ns=next_ns + offset, dt=0.1))
    irregular = TimeSeries(
        [4, 4, 4], times=[1_400_000_000.1, 1_400_000_000.2, 1_400_000_000.4]
    )
    with pytest.raises(ValueError, match="time axis"):
        stream.process(irregular)
    output = stream.process(TimeSeries([4], t0_ns=next_ns, dt=0.1))
    np.testing.assert_array_equal(output.value, [3])


def test_exact_and_float_gps_chunks_are_mutually_contiguous():
    origin_ns = 1_400_000_000_000_000_003
    stream = StreamingFilter([0.5, 0.5], kind="fir")
    first = TimeSeries([2], t0_ns=origin_ns, dt=0.1)
    stream.process(first)
    next_ns = origin_ns + 100_000_000
    float_chunk = TimeSeries([4], t0=next_ns / 1_000_000_000, dt=0.1)
    middle = stream.process(float_chunk)
    np.testing.assert_array_equal(middle.value, [3])
    np.testing.assert_array_equal(middle.times.value, float_chunk.times.value)
    last = stream.process(TimeSeries([6], t0_ns=next_ns + 100_000_000, dt=0.1))
    np.testing.assert_array_equal(last.value, [5])
    assert last.t0_gps_ns == next_ns + 100_000_000


def test_float_gps_rejects_unrepresentable_adjacent_ticks_without_advancing():
    origin_ns = 1_400_000_000_000_000_003
    stream = StreamingFilter([0.5, 0.5], kind="fir")
    stream.process(TimeSeries([2], t0_ns=origin_ns, dt=2e-7))
    next_ns = origin_ns + 200
    rounded = TimeSeries([4], t0=next_ns / 1_000_000_000, dt=2e-7)
    with pytest.raises(ValueError, match="contiguous"):
        stream.process(rounded)
    exact = stream.process(TimeSeries([4], t0_ns=next_ns, dt=2e-7))
    np.testing.assert_array_equal(exact.value, [3])
    assert exact.t0_gps_ns == next_ns


def test_one_nanosecond_cadence_survives_unit_conversion():
    stream = StreamingFilter([0.5, 0.5], kind="fir")
    first = stream.process(TimeSeries([2], t0_ns=0, dt=1e-9))
    second = stream.process(TimeSeries([4], t0_ns=1, dt=1e-9))
    np.testing.assert_array_equal(first.value, [1])
    np.testing.assert_array_equal(second.value, [3])
    assert second.t0_gps_ns == 1


def test_float_reader_boundary_accepts_observed_tick_and_rejects_neighbors():
    origin = np.nextafter(1_400_000_000.0, np.inf)

    def reader_chunk(start, stop):
        sample_rate = 4_000_000.0
        series = TimeSeries(
            np.arange(start, stop, dtype=np.float64),
            t0=origin + start / sample_rate,
            sample_rate=sample_rate,
            name="A",
            channel="A",
        )
        series._xindex = Index(
            (origin + np.arange(start, stop, dtype=np.float64) / sample_rate).copy(),
            unit=u.s,
            copy=False,
        )
        return series

    stream = StreamingFilter([0.5, 0.5], kind="fir")
    first = reader_chunk(0, 87)
    stream.process(first)
    expected = reader_chunk(87, 88).times.value[0]
    state = stream._next
    zi = stream._zi.copy()
    for displaced in (np.nextafter(expected, -np.inf), np.nextafter(expected, np.inf)):
        neighbor = reader_chunk(87, 88)
        neighbor._xindex = Index(np.array([displaced]), unit=u.s, copy=False)
        with pytest.raises(ValueError, match="contiguous"):
            stream.process(neighbor)
        assert stream._next == state
        np.testing.assert_array_equal(stream._zi, zi)
    result = stream.process(reader_chunk(87, 88))
    assert result.t0.to_value("s") == expected
    np.testing.assert_array_equal(result.value, [86.5])


def test_float_led_rejects_next_start_not_after_observed_axis_tail():
    origin = np.nextafter(1_400_000_000.0, np.inf)
    sample_rate = 4_000_000.0

    def reader_chunk(start, stop):
        series = TimeSeries(
            np.arange(start, stop, dtype=np.float64),
            t0=origin + start / sample_rate,
            sample_rate=sample_rate,
            name="A",
            channel="A",
        )
        series._xindex = Index(
            (origin + np.arange(start, stop, dtype=np.float64) / sample_rate).copy(),
            unit=u.s,
            copy=False,
        )
        return series

    first = reader_chunk(0, 2)
    canonical_tail = first.times.value[-1]
    first.times.value[-1] = np.nextafter(canonical_tail, np.inf)
    following = reader_chunk(2, 3)
    assert following.times.value[0] == first.times.value[-1]
    stream = StreamingFilter([0.5, 0.5], kind="fir")
    stream.process(first)
    state = stream._next
    zi = stream._zi.copy()
    with pytest.raises(ValueError, match="contiguous"):
        stream.process(following)
    assert stream._next == state
    np.testing.assert_array_equal(stream._zi, zi)


def test_float_led_collapsed_singleton_tick_rejects_without_advancing():
    origin = 1_400_000_000.0
    sample_rate = 5_000_000.0
    axis = origin + np.arange(9, dtype=np.float64) / sample_rate

    def reader_singleton(index):
        series = TimeSeries(
            np.array([float(index)]),
            t0=axis[index],
            sample_rate=sample_rate,
            name="A",
            channel="A",
        )
        series._xindex = Index(np.array([axis[index]]), unit=u.s, copy=False)
        return series

    repeats = np.flatnonzero(np.diff(axis) == 0)
    assert repeats.size
    stream = StreamingFilter([0.5, 0.5], kind="fir")
    for index in range(int(repeats[0]) + 1):
        stream.process(reader_singleton(index))
    index = int(repeats[0]) + 1
    state = stream._next
    zi = stream._zi.copy()
    with pytest.raises(ValueError, match="contiguous"):
        stream.process(reader_singleton(index))
    assert stream._next == state
    np.testing.assert_array_equal(stream._zi, zi)
