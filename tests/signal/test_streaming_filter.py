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


@pytest.mark.parametrize("direction", [-np.inf, np.inf])
def test_float_gps_accepts_adjacent_float_values_and_rejects_eight_ulps(direction):
    origin = 1_400_000_000.0
    stream = StreamingFilter([0.5, 0.5], kind="fir")
    for i in range(4):
        start = origin + i / 10
        if i:
            eight_ulps = np.copysign(8 * np.spacing(origin), direction)
            with pytest.raises(ValueError, match="contiguous"):
                stream.process(ts([10], start=start + eight_ulps))
            start = np.nextafter(start, direction)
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


@pytest.mark.parametrize("direction", [-np.inf, np.inf])
def test_float_chunk_after_exact_ones_must_match_the_grid_exactly(direction):
    """The float tolerance must not loosen a stream that has integer epochs."""
    origin_ns = 1_400_000_000_000_000_000
    stream = StreamingFilter([0.5, 0.5], kind="fir")
    stream.process(TimeSeries([2, 2], t0_ns=origin_ns, sample_rate=256))
    expected = (origin_ns + 2 * 3_906_250) / 1_000_000_000
    displaced = TimeSeries([4], t0=np.nextafter(expected, direction), sample_rate=256)
    assert_rejected(stream, displaced, match="contiguous")
    stream.process(TimeSeries([4], t0=expected, sample_rate=256))


@pytest.mark.parametrize("factor", [0.999999, 1.000001])
@pytest.mark.parametrize("t0", [1_000_000_000.0, 1_400_000_000.123456789])
@pytest.mark.parametrize("rate", [256, 512])
def test_resampled_cached_slice_of_a_t0_ns_series_is_rejected(rate, t0, factor):
    def cached_slice(sample_rate):
        parent = TimeSeries(
            np.ones(128), t0_ns=round(t0 * 1_000_000_000), sample_rate=sample_rate
        )
        parent.times  # noqa: B018
        return parent

    stream = StreamingFilter([0.5, 0.5], kind="fir")
    good = cached_slice(rate)
    stream.process(good[:64])
    assert_rejected(stream, cached_slice(rate * factor)[64:], match="contiguous")
    stream.process(good[64:])


def test_exact_and_float_gps_rounding_is_not_accumulated_after_exact_chunks():
    origin_ns = 1_400_000_000_000_000_000
    stream = StreamingFilter([1.0], kind="fir")
    stream.process(TimeSeries(np.ones(256), t0_ns=origin_ns, sample_rate=256))
    for i in range(1, 50):
        stream.process(
            TimeSeries(np.ones(256), t0=(origin_ns + i * 10**9) / 1e9, sample_rate=256)
        )
    assert stream._next.samples == 50 * 256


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


GPS = 1_400_000_000
RATES = [100, 200, 256, 1000, 1024, 2000, 4096, 16384]
SIZES = [16, 4096, 17, 1000, 2, 4096, 4096, 16, 1000, 4096, 4096, 4096, 4096, 3]
FORMS = ["slice", "slice_of_cached", "slice_then_times", "t0_per_chunk"]
COEFF = butter(2, 0.2, output="sos")


def long_series(t0, rate, size=sum(SIZES)):
    data = np.random.default_rng(1223).normal(size=size)
    return TimeSeries(
        data, t0=t0, sample_rate=rate, unit="m", name="X1:N", channel="X1:CH"
    )


def make_chunk(parent, form, start, stop, t0, rate):
    if form == "t0_per_chunk":
        return TimeSeries(
            parent.value[start:stop].copy(),
            t0=t0 + start / rate,
            sample_rate=rate,
            unit=parent.unit,
            name=parent.name,
            channel=parent.channel,
        )
    if form == "slice_of_cached":
        parent.times  # noqa: B018
    chunk = parent[start:stop]
    if form == "slice_then_times":
        chunk.times  # noqa: B018
    return chunk


def bounds(sizes):
    edges = np.cumsum([0, *sizes])
    return list(zip(edges[:-1].tolist(), edges[1:].tolist()))


def assert_rejected(stream, chunk, match=None):
    """Assert that ``chunk`` raises and leaves the stream state untouched."""
    state, zi = stream._next, stream._zi.copy()
    with pytest.raises(ValueError, match=match):
        stream.process(chunk)
    assert stream._next == state
    np.testing.assert_array_equal(stream._zi, zi)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("t0", [0, GPS])
@pytest.mark.parametrize("rate", RATES)
def test_long_series_chunks_match_the_one_shot_result(rate, t0, form):
    parent = long_series(t0, rate)
    if form == "slice_of_cached":
        parent.times  # noqa: B018
    whole = StreamingFilter(COEFF).process(parent)
    stream = StreamingFilter(COEFF)
    for start, stop in bounds(SIZES):
        chunk = make_chunk(parent, form, start, stop, t0, rate)
        out = stream.process(chunk)
        expected = whole[start:stop]
        np.testing.assert_allclose(out.value, expected.value, rtol=0, atol=1e-12)
        # The output keeps the coordinates of its own input chunk.
        assert out.t0 == chunk.t0 and out.dt == chunk.dt
        if form == "t0_per_chunk":
            tolerance = 4 * np.spacing(max(float(t0 + stop / rate), 1.0))
            assert abs(out.t0.value - expected.t0.value) <= tolerance
            assert out.dt == expected.dt
        else:
            assert out.t0.value == pytest.approx(expected.t0.value, abs=1e-6, rel=0)
            assert out.dt.value == pytest.approx(expected.dt.value, rel=1e-9)
        assert (out.name, out.channel, out.unit) == (
            expected.name,
            expected.channel,
            expected.unit,
        )


@pytest.mark.parametrize("sizes", [[16] * 8, [1000] * 4, [4096] * 3, [2] * 8])
@pytest.mark.parametrize("offset", [1, 777, 20000])
@pytest.mark.parametrize("t0", [0, 100.5])
@pytest.mark.parametrize("form", ["slice_of_cached", "times"])
@pytest.mark.parametrize("rate", [100, 1000, 3000])
def test_stored_axis_slices_from_mid_series_near_zero_epoch(
    rate, form, t0, offset, sizes
):
    """A stored axis rounds each coordinate, so ``dt`` carries an error."""
    size = offset + sum(sizes)
    if form == "times":
        parent = TimeSeries(np.ones(size), times=t0 + np.arange(size) / rate)
    else:
        parent = TimeSeries(np.ones(size), t0=t0, sample_rate=rate)
        parent.times  # noqa: B018
    stream = StreamingFilter([1.0], kind="fir")
    for start, stop in bounds(sizes):
        stream.process(parent[offset + start : offset + stop])
    assert stream._next.samples == sum(sizes)


@pytest.mark.parametrize("sizes", [[16] * 12, [1000] * 8, [2] * 12])
@pytest.mark.parametrize("offset", [0, 1, 777, 20000])
@pytest.mark.parametrize("rate", [100, 1000, 8000])
def test_cached_slices_of_a_t0_ns_series_at_the_zero_epoch(rate, offset, sizes):
    """Slices whose integer epoch is dropped still continue the stream."""
    parent = TimeSeries(np.ones(offset + sum(sizes)), t0_ns=0, sample_rate=rate)
    parent.times  # noqa: B018
    stream = StreamingFilter([1.0], kind="fir")
    for start, stop in bounds(sizes):
        stream.process(parent[offset + start : offset + stop])
    assert stream._next.samples == sum(sizes)


@pytest.mark.parametrize(
    ("rate", "t0"),
    [(12.6, 803_784.833), (1.051, 1_000_712_437.0), (600, 100.5)],
)
def test_reading_times_after_slicing_does_not_replace_the_exact_dt(rate, t0):
    parent = TimeSeries(np.ones(16 * 200), t0=t0, sample_rate=rate)
    stream = StreamingFilter([1.0], kind="fir")
    for start, stop in bounds([16] * 200):
        chunk = parent[start:stop]
        chunk.times  # noqa: B018
        stream.process(chunk)
    assert stream._next.samples == 16 * 200


@pytest.mark.parametrize("t0", [0, 100.5])
@pytest.mark.parametrize("rate", [1024, 3000, 16384])
def test_t0_ns_chunks_near_zero_epoch_tolerate_nanosecond_rounding(rate, t0):
    origin_ns = round(t0 * 1_000_000_000)
    stream = StreamingFilter([1.0], kind="fir")
    for start, stop in bounds([17] * 8):
        epoch_ns = origin_ns + round(start * 1_000_000_000 / rate)
        stream.process(
            TimeSeries(np.ones(stop - start), t0_ns=epoch_ns, sample_rate=rate)
        )
    assert stream._next.samples == 17 * 8


@pytest.mark.parametrize("defect", [-0.3, 0.3, 1.0])
@pytest.mark.parametrize("t0", [0, 100.5])
@pytest.mark.parametrize("rate", [1000, 16384, 1_000_000, 4_000_000])
def test_displaced_chunk_near_zero_epoch_is_rejected(rate, t0, defect):
    stream = StreamingFilter([1.0], kind="fir")
    stream.process(TimeSeries(np.ones(64), t0=t0, sample_rate=rate))
    chunk = TimeSeries(np.ones(64), t0=t0 + (64 + defect) / rate, sample_rate=rate)
    assert_rejected(stream, chunk, match="contiguous")


DEFECTS = {
    "one_sample_gap": (1.0, 1.0),
    "one_sample_overlap": (-1.0, 1.0),
    "half_sample": (0.5, 1.0),
    "three_tenths_sample": (0.3, 1.0),
    "minus_three_tenths_sample": (-0.3, 1.0),
    "rate_plus_0p1_percent": (0.0, 1.001),
    "rate_plus_1_ppm": (0.0, 1.000001),
}


@pytest.mark.parametrize("stored", [False, True])
@pytest.mark.parametrize("defect", DEFECTS)
@pytest.mark.parametrize("t0", [0, GPS])
@pytest.mark.parametrize("rate", [*RATES, 16000, 65536, 131072])
def test_displaced_or_resampled_chunk_is_rejected(rate, t0, defect, stored):
    offset, factor = DEFECTS[defect]
    size, done = 64, 640
    stream = StreamingFilter([0.5, 0.5], kind="fir")
    first = TimeSeries(np.ones(done), t0=t0, sample_rate=rate)
    stream.process(first)
    chunk = TimeSeries(
        np.ones(size), t0=t0 + (done + offset) / rate, sample_rate=rate * factor
    )
    if stored:
        chunk.times  # noqa: B018
    assert_rejected(stream, chunk)


@pytest.mark.parametrize("defect", DEFECTS)
def test_displaced_or_resampled_chunk_at_262144_hz_zero_epoch(defect):
    """At the zero epoch float64 still resolves 262144 Hz samples."""
    offset, factor = DEFECTS[defect]
    rate = 262144
    stream = StreamingFilter([0.5, 0.5], kind="fir")
    stream.process(TimeSeries(np.ones(640), t0=0, sample_rate=rate))
    chunk = TimeSeries(np.ones(64), t0=(640 + offset) / rate, sample_rate=rate * factor)
    assert_rejected(stream, chunk)


@pytest.mark.parametrize("rate", [262144, 3_000_000])
def test_rate_float64_cannot_resolve_needs_whole_nanoseconds(rate):
    """Above 131072 Hz at this epoch the exact rules apply."""
    stream = StreamingFilter([0.5, 0.5], kind="fir")
    chunk = TimeSeries(np.ones(2), t0=GPS, sample_rate=rate)
    assert_rejected(stream, chunk, match="nanoseconds")


@pytest.mark.parametrize("skip", [-1, 1])
@pytest.mark.parametrize("t0", [0, GPS])
@pytest.mark.parametrize("rate", RATES)
def test_gap_between_slices_of_a_cached_series_is_rejected(rate, t0, skip):
    parent = long_series(t0, rate, size=4096)
    parent.times  # noqa: B018
    stream = StreamingFilter(COEFF)
    stream.process(parent[:2000])
    assert_rejected(stream, parent[2000 + skip : 3000], match="contiguous")
    stream.process(parent[2000:3000])


@pytest.mark.parametrize("t0", [0, GPS])
@pytest.mark.parametrize("position", [0, 20, 63])
def test_stored_axis_with_one_displaced_sample_is_rejected(t0, position):
    rate, size = 1000, 64
    axis = t0 + (640 + np.arange(size)) / rate
    axis[position] += 0.3 / rate
    chunk = TimeSeries(np.ones(size), t0=t0 + 640 / rate, sample_rate=rate)
    chunk._xindex = Index(axis, unit=u.s, copy=False)
    stream = StreamingFilter([0.5, 0.5], kind="fir")
    stream.process(TimeSeries(np.ones(640), t0=t0, sample_rate=rate))
    assert_rejected(stream, chunk, match="time axis")


@pytest.mark.parametrize("rate", [100, 1000, 1024, 3000, 4096, 16384])
def test_t0_ns_chunks_are_accepted_and_keep_their_epoch(rate):
    origin_ns = GPS * 1_000_000_000 + 3
    parent = long_series(0, rate, size=5000)
    stream = StreamingFilter(COEFF)
    outputs = []
    for start, stop in bounds([1000] * 5):
        epoch_ns = origin_ns + round(start * 1_000_000_000 / rate)
        chunk = TimeSeries(
            parent.value[start:stop].copy(),
            t0_ns=epoch_ns,
            sample_rate=rate,
            unit="m",
        )
        out = stream.process(chunk)
        assert out.t0_gps_ns == epoch_ns
        outputs.append(out.value)
    np.testing.assert_allclose(np.concatenate(outputs), sosfilt(COEFF, parent.value))
    late_ns = origin_ns + round(5001 * 1_000_000_000 / rate)
    late = TimeSeries(np.ones(8), t0_ns=late_ns, sample_rate=rate, unit="m")
    assert_rejected(stream, late, match="contiguous")


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("rate", [100, 1000, 1024, 16384])
def test_slices_of_a_t0_ns_series_are_accepted(rate, cached):
    data = np.random.default_rng(5).normal(size=12000)
    parent = TimeSeries(data, t0_ns=GPS * 1_000_000_000 + 3, sample_rate=rate)
    if cached:
        parent.times  # noqa: B018
    stream = StreamingFilter(COEFF)
    outputs = [stream.process(parent[a:b]).value for a, b in bounds([3000] * 4)]
    np.testing.assert_allclose(np.concatenate(outputs), sosfilt(COEFF, data))


def test_uncertainty_series_is_rejected_without_advancing():
    stream = StreamingFilter([0.5, 0.5], kind="fir")
    stream.process(ts([1.0, 2.0], start=GPS))
    chunk = ts([3.0, 4.0], start=GPS + 0.2)
    chunk._set_uncertainty(lower=chunk.copy(), uncertainty_kind="interval")
    assert_rejected(stream, chunk, match="uncertainty")
    assert chunk._has_uncertainty()


@pytest.mark.parametrize("kind", ["fir", "sos"])
def test_complex_data_matches_the_one_shot_result(kind):
    rng = np.random.default_rng(7)
    data = rng.normal(size=300) + 1j * rng.normal(size=300)
    coeff = [0.2, 0.3, 0.5] if kind == "fir" else COEFF
    expected = lfilter(coeff, [1.0], data) if kind == "fir" else sosfilt(coeff, data)
    parent = TimeSeries(data, t0=GPS, sample_rate=1000)
    stream = StreamingFilter(coeff, kind=kind)
    outputs = [stream.process(parent[a:b]).value for a, b in bounds([100] * 3)]
    assert np.iscomplexobj(outputs[0])
    np.testing.assert_allclose(np.concatenate(outputs), expected)


@pytest.mark.parametrize(
    ("coefficients", "kind"),
    [([0.5, 0.5j], "fir"), (np.array([[1, 0, 0, 1, 0j, 0]]), "sos")],
)
def test_complex_coefficients_are_rejected(coefficients, kind):
    with pytest.raises(ValueError, match="real"):
        StreamingFilter(coefficients, kind=kind)


@pytest.mark.parametrize("attribute", ["name", "channel", "unit"])
def test_changed_identity_metadata_is_rejected(attribute):
    values = {"name": "X1:A", "channel": None, "unit": "m"}
    changed = {"name": "X1:B", "channel": "X1:OTHER", "unit": "s"}
    stream = StreamingFilter([0.5, 0.5], kind="fir")
    stream.process(TimeSeries([1.0, 2.0], t0=GPS, sample_rate=10, **values))
    other = {**values, attribute: changed[attribute]}
    chunk = TimeSeries([3.0, 4.0], t0=GPS + 0.2, sample_rate=10, **other)
    assert_rejected(stream, chunk, match="metadata")


@pytest.mark.parametrize(
    ("rate", "size", "kwargs"),
    [
        (1000, 32, {"t0": GPS}),
        # Exact float rules: two samples is what a lazy 4 MHz axis can hold.
        (4_000_000, 2, {"t0": GPS}),
        (1000, 32, {"t0_ns": GPS * 1_000_000_000 + 3}),
    ],
)
def test_processing_does_not_change_the_input_chunk(rate, size, kwargs):
    chunk = TimeSeries(np.arange(size) * 1.0, sample_rate=rate, name="X1:N", **kwargs)
    chunk.channel, chunk.name  # noqa: B018
    keys = set(chunk.__dict__)
    before = (chunk.value.copy(), chunk.x0, chunk.dt, chunk.unit, chunk.t0_gps_ns)
    StreamingFilter([0.5, 0.5], kind="fir").process(chunk)
    assert set(chunk.__dict__) == keys
    assert "_xindex" not in chunk.__dict__
    np.testing.assert_array_equal(chunk.value, before[0])
    assert (chunk.x0, chunk.dt, chunk.unit, chunk.t0_gps_ns) == before[1:]


@pytest.mark.parametrize(
    ("rate", "size", "exact"),
    [(1000, 1000, False), (1024, 17, False), (100, 16, True)],
)
def test_three_thousand_chunks_do_not_accumulate_drift(rate, size, exact):
    origin_ns = GPS * 1_000_000_000 + 3
    stream = StreamingFilter([1.0], kind="fir")
    for i in range(3000):
        if exact:
            epoch = {"t0_ns": origin_ns + i * size * 1_000_000_000 // rate}
        else:
            epoch = {"t0": GPS + i * size / rate}
        chunk = TimeSeries(np.zeros(size), sample_rate=rate, **epoch)
        out = stream.process(chunk)
    assert stream._next.samples == 3000 * size
    assert out.t0 == chunk.t0
    late = TimeSeries(np.zeros(size), t0=GPS + (3000 * size + 1) / rate, dt=out.dt)
    assert_rejected(stream, late, match="contiguous")


@pytest.mark.parametrize("rate", [1000, 1024, 16384])
def test_explicit_times_at_zero_epoch_are_accepted(rate):
    stream = StreamingFilter([1.0], kind="fir")
    for start, stop in bounds([4096] * 4):
        times = np.arange(start, stop) / rate
        stream.process(TimeSeries(np.zeros(stop - start), times=times))


def test_explicit_times_at_gps_epoch_remain_rejected():
    """``dt`` is the rounded difference of two coordinates, so it varies."""
    stream = StreamingFilter([1.0], kind="fir")
    with pytest.raises(ValueError):
        for start, stop in bounds([16] * 4):
            times = GPS + np.arange(start, stop) / 1000
            stream.process(TimeSeries(np.zeros(stop - start), times=times))


@pytest.mark.parametrize("shift_ns", [0, -64])
def test_cached_slice_with_another_integer_cadence_is_rejected(shift_ns):
    """Rounded coordinates hide 1 ns in ``dt``; the integer state does not.

    With ``shift_ns=-64`` the wrong slice has the expected integer epoch, so
    only its cadence tells it apart.
    """

    def parent(dt_ns, t0_ns=10**18):
        series = TimeSeries(
            np.ones(128), t0_ns=t0_ns, sample_rate=1_000_000_000 / dt_ns
        )
        series.times  # noqa: B018
        return series

    good, bad = parent(10_000_000), parent(10_000_001, 10**18 + shift_ns)
    stream = StreamingFilter([0.5, 0.5], kind="fir")
    stream.process(good[:64])
    wrong = bad[64:]
    assert wrong.t0 == good[64:].t0 and wrong.dt == good[64:].dt
    assert_rejected(stream, wrong, match="contiguous")
    stream.process(good[64:])


def test_long_stream_from_the_start_with_a_two_sample_first_chunk():
    """The raw ``dt`` of a later chunk is off by more than 1e-9; its mean is not."""
    parent = TimeSeries(np.ones(8000), t0=2047.50037, sample_rate=5000)
    parent.times  # noqa: B018
    stream = StreamingFilter([1.0], kind="fir")
    for start, stop in [(0, 2), (2, 4000), (4000, 8000)]:
        stream.process(parent[start:stop])
    assert stream._next.samples == 8000


@pytest.mark.parametrize("epoch_kind", ["t0", "t0_ns"])
@pytest.mark.parametrize("rate", [10, 1000, 16000])
def test_long_slices_of_a_series_whose_times_were_read_join(rate, epoch_kind):
    """The rounded ``dt`` drifts from the true time exactly as the slices do."""
    t0_ns = 1_450_000_000_123_456_789
    sizes = [8192, 64, 8192]
    data = np.random.default_rng(1223).normal(size=sum(sizes))
    epoch = {"t0": t0_ns / 1e9} if epoch_kind == "t0" else {"t0_ns": t0_ns}
    parent = TimeSeries(data, sample_rate=rate, **epoch)
    parent.times  # noqa: B018
    whole = StreamingFilter(COEFF).process(parent)
    stream = StreamingFilter(COEFF)
    for start, stop in bounds(sizes):
        out = stream.process(parent[start:stop])
        np.testing.assert_allclose(out.value, whole.value[start:stop], atol=1e-12)


@pytest.mark.parametrize("ulps", [-5, -4, 4, 5])
def test_float_start_tolerance_is_four_ulp(ulps):
    stream = StreamingFilter([1.0], kind="fir")
    stream.process(TimeSeries(np.ones(64), t0=GPS, sample_rate=128))
    start = GPS + 0.5
    chunk = TimeSeries(
        np.ones(64), t0=start + ulps * np.spacing(start), sample_rate=128
    )
    if abs(ulps) > 4:
        assert_rejected(stream, chunk, match="contiguous")
    else:
        stream.process(chunk)


@pytest.mark.parametrize("offset", [-3e-10, -2e-10, 2e-10, 3e-10])
def test_zero_epoch_tolerance_is_a_thousandth_of_a_sample(offset):
    """At 4 MHz the floor is 0.25 ns, not 2 ns."""
    rate = 4_000_000
    stream = StreamingFilter([1.0], kind="fir")
    stream.process(TimeSeries(np.ones(64), t0=0, sample_rate=rate))
    chunk = TimeSeries(np.ones(64), t0=64 / rate + offset, sample_rate=rate)
    if abs(offset) > 2.5e-10:
        assert_rejected(stream, chunk, match="contiguous")
    else:
        stream.process(chunk)


def test_coarse_stored_dt_is_replaced_by_its_mean_step():
    """At 12.6 Hz the first two coordinates give ``dt`` too coarsely."""
    t0, rate, offset = 803_784.833, 12.6, 200_003
    size = offset + 1233
    parent = TimeSeries(np.ones(size), times=t0 + np.arange(size) / rate)
    stream = StreamingFilter([1.0], kind="fir")
    for start, stop in bounds([33, 100, 100, 1000]):
        stream.process(parent[offset + start : offset + stop])
    assert stream._next.samples == 1233


def test_stored_axis_is_compared_on_the_grid_of_the_first_chunk():
    """A chunk ``dt`` within 1e-9 must not move the grid of its stored axis."""
    stream = StreamingFilter([1.0], kind="fir")
    stream.process(TimeSeries(np.ones(640), t0=0, dt=0.1))
    start = 640 * 0.1
    chunk = TimeSeries(np.ones(64), t0=start, dt=0.1 * (1 + 0.9e-9))
    chunk._xindex = Index(start + np.arange(64) * 0.1, unit=u.s, copy=False)
    stream.process(chunk)


def shifted(delta):
    def apply(chunk):
        chunk = chunk.copy()
        chunk.shift(delta)
        return chunk

    return apply


def reassigned(name):
    """Assign the epoch of a chunk back to itself through one of its aliases."""

    def apply(chunk):
        chunk = chunk.copy()
        setattr(
            chunk, name, chunk.t0.value if name == "epoch" else getattr(chunk, name)
        )
        return chunk

    return apply


EPOCH_OPERATIONS = {
    "shift0": shifted(0),
    "shift1": shifted(1),
    "shift-2": shifted(-2),
    "t0": reassigned("t0"),
    "x0": reassigned("x0"),
    "epoch": reassigned("epoch"),
}


def cached_t0_ns_chunks(t0_ns, rate, size=64, count=4):
    parent = TimeSeries(np.arange(float(size * count)), t0_ns=t0_ns, sample_rate=rate)
    parent.times  # noqa: B018
    return [parent[i * size : (i + 1) * size] for i in range(count)]


@pytest.mark.parametrize("operation", EPOCH_OPERATIONS)
@pytest.mark.parametrize("rate", [10, 100, 1000, 4096, 65536])
@pytest.mark.parametrize(
    "t0_ns", [1_000_000_000_640_000_000, 1_300_000_000_123_456_789]
)
def test_cached_slices_after_an_epoch_operation_are_accepted(t0_ns, rate, operation):
    """These operations rebuild the integer epoch from a rounded float64."""
    stream = StreamingFilter([0.5, 0.5], kind="fir")
    chunks = [EPOCH_OPERATIONS[operation](c) for c in cached_t0_ns_chunks(t0_ns, rate)]
    output = np.concatenate([stream.process(chunk).value for chunk in chunks])
    data = np.arange(256.0)
    np.testing.assert_allclose(output, lfilter([0.5, 0.5], [1.0], data))


@pytest.mark.parametrize("operation", ["shift0", "t0", "x0", "epoch"])
def test_epoch_operation_on_the_first_chunk_only_is_accepted(operation):
    chunks = cached_t0_ns_chunks(1_000_000_000_000_000_000, 100)
    chunks[0] = EPOCH_OPERATIONS[operation](chunks[0])
    stream = StreamingFilter([1.0], kind="fir")
    for chunk in chunks:
        stream.process(chunk)


def test_reference_dt_stays_that_of_the_first_chunk():
    dt = 0.1
    stream = StreamingFilter([1.0], kind="fir")
    stream.process(TimeSeries(np.ones(64), t0=0, dt=dt))
    for i, factor in enumerate([1 + 0.9e-9, 1 - 0.9e-9, 1 + 0.9e-9], start=1):
        stream.process(TimeSeries(np.ones(64), t0=i * 64 * dt, dt=dt * factor))
        assert stream._next.dt == dt


@pytest.mark.parametrize("first_form", ["t0", "t0_ns"])
@pytest.mark.parametrize("offset", [-3e-9, -1e-9, 1e-9, 3e-9])
def test_float_chunk_near_zero_epoch_tolerates_two_nanoseconds(first_form, offset):
    """Both a float stream and a ``t0_ns`` stream stop at 2 ns there."""
    rate = 128
    first = {"t0": 1.0} if first_form == "t0" else {"t0_ns": 1_000_000_000}
    stream = StreamingFilter([1.0], kind="fir")
    stream.process(TimeSeries(np.ones(64), sample_rate=rate, **first))
    chunk = TimeSeries(np.ones(64), t0=1.5 + offset, sample_rate=rate)
    if abs(offset) > 2e-9:
        assert_rejected(stream, chunk, match="contiguous")
    else:
        stream.process(chunk)


def test_mean_step_far_from_dt_does_not_replace_it():
    """Only a mean step within 1e-9 of the reference replaces a derived ``dt``."""
    dt = 1 / 1024  # not a whole number of nanoseconds; exact in float64
    start = 1_000_000_000.0
    chunk = TimeSeries(np.ones(64), t0=start, dt=dt)
    axis = start + np.arange(64) * dt
    axis[-1] = np.nextafter(axis[-1], np.inf)
    chunk._xindex = Index(axis, unit=u.s, copy=False)
    stream = StreamingFilter([1.0], kind="fir")
    stream.process(chunk)
    assert stream._next.dt == dt
    stream.process(TimeSeries(np.ones(64), t0=start + 64 * dt, dt=dt))
