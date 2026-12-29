"""Alignment of regularly sampled series in ``to_matrix()``.

Series whose ``t0`` and ``dt`` put every sample on one grid are placed by sample
number. Any other call matches time stamps with ``asfreq`` as before, and warns
when values may be missing or come from another sample.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from gwexpy.timeseries import (
    TimeSeries,
    TimeSeriesDict,
    TimeSeriesList,
    TimeSeriesMatrix,
)
from gwexpy.timeseries._sample_grid import _dt_read_from_stamps, regular_axis
from gwexpy.timeseries.preprocess import align_timeseries_collection

GPS = 1126259446.0
WARNING = "may be missing or taken from another sample"


def _series(t0, n, fs, *, start=0, **kwargs):
    """Series whose values are sample numbers ``start .. start + n - 1``."""
    return TimeSeries(
        np.arange(start, start + n, dtype=float), t0=t0, sample_rate=fs, **kwargs
    )


def _align(series, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        values, times, _ = align_timeseries_collection(series, **kwargs)
    messages = [str(w.message) for w in caught if "align_timeseries" in str(w.message)]
    return values, times, messages


def _by_stamps(series, times, *, method=None, tolerance=None, fill_value=np.nan):
    """Time-stamp matching of every series with ``asfreq`` (the unchanged path)."""
    t0 = times[0]
    dt = max(
        s.dt if s.is_regular else (s.times[-1] - s.times[0]) / (len(s) - 1)
        for s in series
    )
    out = np.full((len(times), len(series)), fill_value, dtype=complex)
    for i, s in enumerate(series):
        got = s.asfreq(
            dt,
            method=method,
            fill_value=fill_value,
            origin=t0,
            tolerance=tolerance,
            align="floor",
        )
        offset = int(np.floor((got.t0.value - t0.value) / dt.value + 0.5))
        lo, hi = max(0, offset), min(len(times), offset + len(got))
        if hi > lo:
            out[lo:hi, i] = got.value[lo - offset : hi - offset]
    return out


def _assert_by_stamps(series, **kwargs):
    values, times, messages = _align(series, **kwargs)
    kwargs.pop("how", None)
    np.testing.assert_array_equal(values, _by_stamps(series, times, **kwargs))
    return values, messages


@pytest.mark.parametrize("t0", [0.0, 100.0, 1e9, GPS, 1400000000.1])
@pytest.mark.parametrize("fs", [10, 100, 200, 1000, 10000, 1024])
def test_identical_grids_give_every_sample_once(t0, fs):
    n = 1203
    values, times, messages = _align([_series(t0, n, fs), _series(t0, n, fs)])

    assert len(times) == n
    np.testing.assert_array_equal(values, np.c_[np.arange(n), np.arange(n)])
    assert messages == []


@pytest.mark.parametrize("t0", [0.0, GPS])
@pytest.mark.parametrize("fs", [200, 1000])
def test_integer_sample_offset(t0, fs):
    a = _series(t0, 4000, fs)
    b = _series(t0 + 5 / fs, 4000, fs)

    values, _, messages = _align([a, b])
    np.testing.assert_array_equal(values[:, 0], np.arange(5, 4000))
    np.testing.assert_array_equal(values[:, 1], np.arange(3995))
    assert messages == []

    values, _, messages = _align([a, b], how="union")
    np.testing.assert_array_equal(values[:, 0], np.r_[np.arange(4000), [np.nan] * 5])
    np.testing.assert_array_equal(values[:, 1], np.r_[[np.nan] * 5, np.arange(4000)])
    assert messages == []


@pytest.mark.parametrize("t0", [0.0, GPS])
def test_integer_rate_ratio(t0):
    a = _series(t0, 4000, 1000)
    b = _series(t0, 400, 100)

    values, _, messages = _align([a, b])

    np.testing.assert_array_equal(values[:, 0], np.arange(0, 4000, 10))
    np.testing.assert_array_equal(values[:, 1], np.arange(400))
    assert messages == []


def test_rates_that_all_divide_the_coarsest():
    """1000, 500 and 100 Hz; series starting at different samples."""
    a = _series(GPS, 4000, 1000)
    b = _series(GPS + 0.01, 2000, 500)
    c = _series(GPS + 0.02, 400, 100)

    values, _, messages = _align([a, b, c])

    rows = np.arange(len(values))
    np.testing.assert_array_equal(values[:, 0], 20 + 10 * rows)
    np.testing.assert_array_equal(values[:, 1], 5 + 5 * rows)
    np.testing.assert_array_equal(values[:, 2], rows)
    assert messages == []


@pytest.mark.parametrize("t0", [0.0, GPS])
@pytest.mark.parametrize("offset", [0.5e-3, 2e-6])
def test_offset_off_the_grid_keeps_time_stamp_matching_and_warns(t0, offset):
    a = _series(t0, 2000, 1000)
    b = _series(t0 + offset, 2000, 1000)

    values, messages = _assert_by_stamps([a, b], how="union")

    if t0 == 0.0:
        assert np.isnan(values[:, 1]).all()
    assert len(messages) == 1 and WARNING in messages[0]


@pytest.mark.parametrize("t0", [0.0, GPS])
@pytest.mark.parametrize("method", [None, "pad", "nearest"])
def test_offset_beyond_tolerance_leaves_rows_empty_and_warns(t0, method):
    a = _series(t0, 2000, 1000)
    b = _series(t0 + 0.4e-3, 2000, 1000)

    values, messages = _assert_by_stamps(
        [a, b], how="union", method=method, tolerance=1e-4
    )

    assert np.isnan(values[5:-5, 1]).all()
    assert len(messages) == 1 and WARNING in messages[0]


def test_distance_just_beyond_tolerance_is_not_counted_as_missing():
    """Row 10 is 1.00001e-7 s from its sample: ``asfreq`` rightly leaves it empty."""
    a = _series(0.0, 400, 999.99)
    b = _series(0.0, 227, 1000)

    values, messages = _assert_by_stamps([a, b], tolerance=1e-7)

    assert np.isnan(values[10:, 1]).all() and not np.isnan(values[:10, 1]).any()
    assert messages == []


@pytest.mark.parametrize("kwargs", [{}, {"tolerance": 1e-7}])
@pytest.mark.parametrize("t0", [5e8, 2e9])
def test_close_but_different_rates_do_not_warn_at_late_epochs(t0, kwargs):
    """999.99 Hz is not 1000 Hz, though the ``dt`` differ by under one float step.

    ``b`` starts late enough that no row is within the time resolution of it.
    """
    a = _series(t0, 1, 999.99)
    b = _series(t0 + 0.129, 173, 1000)

    _, messages = _assert_by_stamps([a, b], how="union", **kwargs)

    assert messages == []


def test_drifted_fine_series_that_loses_every_row_warns():
    """The slice keeps a ``dt`` read from stamps, so no row meets its samples."""
    parent = _series(5e8, 3000, 10)
    parent.times
    cropped = parent[1712:2228]
    one_hertz = _series(5e8 + 161.2, 62, 1)  # starts earlier: sets the rows

    values, messages = _assert_by_stamps([one_hertz, cropped], how="union")

    np.testing.assert_array_equal(values[:, 0], np.arange(62))
    assert np.isnan(values[:, 1]).all()
    assert len(messages) == 1 and WARNING in messages[0]


def test_non_integer_rate_ratio_is_left_alone_without_warning():
    a = _series(0.0, 3000, 1000)
    b = _series(0.0, 900, 300)

    values, messages = _assert_by_stamps([a, b])

    np.testing.assert_array_equal(values[::3, 0].real, np.arange(0, 3000, 10))
    assert np.isnan(values[1::3, 0]).all()
    assert messages == []


def test_non_integer_rate_ratio_at_gps_time_warns_about_drift():
    a = _series(GPS, 30000, 1000)
    b = _series(GPS, 9000, 300)

    _, messages = _assert_by_stamps([a, b])

    assert len(messages) == 1 and WARNING in messages[0]


@pytest.mark.parametrize("fs, n", [(10, 3), (10, 6), (100, 7), (1000, 12)])
def test_grid_has_no_extra_row(fs, n):
    a = _series(0.0, n, fs)
    longer = _series(0.0, n + 2, fs)

    assert len(_align([a, a])[1]) == n
    assert len(_align([a, a], how="union", method="pad")[1]) == n
    values, times, messages = _align([a, longer])
    assert len(times) == n and messages == []
    np.testing.assert_array_equal(values[:, 1], np.arange(n))
    assert len(_align([a, longer], how="union")[1]) == n + 2


def test_grid_has_no_extra_row_across_a_power_of_two():
    t0 = 2.0**30 - 0.3
    a = _series(t0, 1024, 256)

    values, times, _ = _align([a, a])

    assert len(times) == 1024
    np.testing.assert_array_equal(values[:, 0], np.arange(1024))


@pytest.mark.parametrize("method", ["pad", "ffill", "bfill", "backfill", "nearest"])
@pytest.mark.parametrize("fs", [200, 1000])
def test_fill_methods_at_gps_time(method, fs):
    a = _series(GPS, 4000, fs)
    b = _series(GPS + 3 / fs, 4000, fs)

    values, _, messages = _align([a, b], method=method)

    np.testing.assert_array_equal(values[:, 0], np.arange(3, 4000))
    np.testing.assert_array_equal(values[:, 1], np.arange(3997))
    assert messages == []


@pytest.mark.parametrize("t0", [0.0, GPS])
@pytest.mark.parametrize("ignore_nan", [False, True])
@pytest.mark.parametrize("statistic", ["mean", "std", "rms", "min", "max"])
@pytest.mark.parametrize("container", [TimeSeriesDict, TimeSeriesList])
def test_collection_statistics(t0, ignore_nan, statistic, container):
    n = 4000
    a = _series(t0, n, 1000, name="a")
    b = _series(t0 + 5 / 1000, n, 1000, start=7, name="b")
    data = (
        container({"a": a, "b": b}) if container is TimeSeriesDict else container(a, b)
    )
    truth = np.stack([np.arange(5.0, n), np.arange(7.0, n + 2)])
    expected = {
        "mean": truth.mean(axis=1),
        "std": truth.std(axis=1),
        "rms": np.sqrt((truth**2).mean(axis=1)),
        "min": truth.min(axis=1),
        "max": truth.max(axis=1),
    }[statistic]

    result = getattr(data, statistic)(ignore_nan=ignore_nan)

    np.testing.assert_allclose(np.ravel(result), expected, rtol=1e-12)


def test_fill_value_does_not_replace_samples():
    a = _series(GPS, 4000, 1000, name="a")

    mean = TimeSeriesDict(a=a, b=a.copy()).to_matrix(fill_value=0).mean(ignore_nan=True)

    np.testing.assert_allclose(np.ravel(mean), 1999.5)


def test_long_series_never_take_another_sample():
    n = 100_000
    values, _, messages = _align([_series(GPS, n, 1000), _series(GPS, n, 1000)])

    np.testing.assert_array_equal(values, np.c_[np.arange(n), np.arange(n)])
    assert messages == []


@pytest.mark.parametrize("dtype", [np.int32, np.float32, np.complex128, bool])
def test_dtypes_units_and_nan_samples(dtype):
    data = (np.arange(100) % 7).astype(dtype)
    a = TimeSeries(data, t0=GPS, sample_rate=1000, unit="V", name="a")
    b = TimeSeries(np.arange(100.0), t0=GPS, sample_rate=1000, unit="m", name="b")
    b.value[10] = np.nan

    values, _, messages = _align([a, b])

    assert values.dtype == (np.complex128 if dtype is np.complex128 else np.float64)
    np.testing.assert_array_equal(values[:, 0], data)
    np.testing.assert_array_equal(values[:, 1].real, b.value)
    assert messages == []


def test_integer_fill_value_outside_a_series():
    a = TimeSeries(np.arange(5, dtype=np.int16), t0=GPS, sample_rate=100)
    b = TimeSeries(np.arange(8, dtype=np.int16), t0=GPS, sample_rate=100)

    values, _, _ = _align([a, b], how="union", fill_value=-1)

    np.testing.assert_array_equal(values[:, 0], [0, 1, 2, 3, 4, -1, -1, -1])
    with pytest.raises(ValueError, match="cannot be represented"):
        _align([a, b], how="union", fill_value=100000)


@pytest.mark.parametrize("kwargs", [{}, {"method": "nearest"}, {"tolerance": 2e-9}])
def test_irregular_series_keep_time_stamp_matching(kwargs):
    times = np.array([0.0, 0.001, 0.0025, 0.003])
    a = TimeSeries(np.arange(4.0), times=times)
    b = _series(0.0, 4, 1000)

    _assert_by_stamps([a, b], **kwargs)


def test_jittered_times_array_is_not_taken_as_a_regular_grid():
    """gwpy calls stamps with ns jitter regular; their values still decide."""
    times = np.arange(100) / 1000
    times[50] += 3e-9
    a = TimeSeries(np.arange(100.0), times=times)
    b = _series(0.0, 100, 1000)

    values, _ = _assert_by_stamps([a, b])

    assert np.isnan(values[50, 0])


@pytest.mark.parametrize("tolerance", [0, 1e-12])
def test_tolerance_below_the_time_resolution_is_left_to_asfreq(tolerance):
    a = _series(GPS, 2000, 1000)

    _assert_by_stamps([a, a.copy()], tolerance=tolerance)


@pytest.mark.parametrize("kwargs", [{"method": "nearest"}, {"tolerance": 0.001}])
def test_exact_ties_are_left_to_asfreq(kwargs):
    """A coarse series half way between rows has two equally near samples."""
    a = _series(GPS, 400, 1000)
    b = _series(GPS + 0.001, 200, 500)

    _assert_by_stamps([a, b], how="union", **kwargs)


def test_series_cropped_after_times_is_not_repaired_but_warns():
    """Known limitation: ``.times`` leaves a drifted t0/dt on the slice."""
    a = _series(GPS, 20000, 1000)
    a.times
    cropped = a[13795:]
    fresh = _series(GPS, 20000, 1000)

    values, messages = _assert_by_stamps([fresh, cropped])

    assert np.isnan(values).any()
    assert len(messages) == 1 and WARNING in messages[0]


def test_cropped_series_that_matches_stamp_for_stamp_does_not_warn():
    """At 200 Hz the drifted slice sets the output ``dt``; every row agrees."""
    a = _series(GPS, 20000, 200)
    a.times
    cropped = a[13795:]

    values, messages = _assert_by_stamps([_series(GPS, 20000, 200), cropped])

    np.testing.assert_array_equal(values.real[:, 0], np.arange(13795, 20000))
    np.testing.assert_array_equal(values.real[:, 1], values.real[:, 0])
    assert messages == []


def test_start_that_is_also_a_drifted_stamp_of_another_series_warns():
    """``GPS + 13795 / 1000`` equals ``a.times[13796]``, as after ``a[13796:13797]``.

    The metadata cannot tell which was meant, so the previous result (13796,
    not the 13795 of the nominal time) is kept, with a warning.
    """
    a = _series(GPS, 20000, 1000)
    b = TimeSeries([0.0], t0=GPS + 13795 / 1000, sample_rate=1000)
    assert b.t0.value == a.times.value[13796]

    values, messages = _assert_by_stamps([a, b])

    np.testing.assert_array_equal(values.real, [[13796.0, 0.0]])
    assert len(messages) == 1 and WARNING in messages[0]


def test_single_sample_series_on_the_grid():
    a = _series(GPS, 20000, 1000)
    b = TimeSeries([0.0], t0=GPS + 5000 / 1000, sample_rate=1000)

    values, _, messages = _align([a, b])

    np.testing.assert_array_equal(values, [[5000.0, 0.0]])
    assert messages == []


def test_tolerance_equal_to_the_distance_keeps_the_row():
    """Review counterexample 1: a row at exactly ``tolerance`` must not be lost."""
    base = 1.4e9
    c = _series(base + 0.001, 40, 500)
    b = _series(base + 0.002, 60, 1000)
    a = _series(base + 0.004, 4, 1000)

    values, _, _ = _align([c, b, a], how="union", tolerance=0.001)

    assert values[1, 2] == 0.0


@pytest.mark.parametrize("fill_value", [np.nan, 0.0])
@pytest.mark.parametrize("method", [None, "bfill", "nearest"])
@pytest.mark.parametrize("t0", [5e8, 1262304018.4])
def test_row_exactly_at_tolerance_before_a_series_is_left_to_asfreq(
    t0, method, fill_value
):
    """The row before ``b`` is exactly ``tolerance`` from its first sample.

    Float rounding decides whether ``asfreq`` fills it, so the call keeps the
    previous result.
    """
    a = _series(t0, 400, 1000)
    b = _series(t0 + 0.045, 100, 500)

    _assert_by_stamps(
        [a, b], how="union", method=method, tolerance=0.001, fill_value=fill_value
    )


@pytest.mark.parametrize("method", [None, "pad", "nearest"])
def test_tolerance_away_from_every_row_is_still_placed_by_number(method):
    a = _series(GPS, 400, 1000)
    b = _series(GPS + 0.005, 400, 1000)

    values, _, messages = _align([a, b], method=method, tolerance=1.5e-3)

    np.testing.assert_array_equal(values, np.c_[np.arange(5, 400), np.arange(395)])
    assert messages == []


def test_value_of_another_sample_at_its_own_time_warns():
    """Time-stamp matching with ``bfill`` takes the next sample at GPS times.

    No row is empty: every row of ``a`` holds a value, mostly the wrong one.
    """
    a = _series(GPS, 4000, 1000)
    b = _series(GPS + 0.5e-3, 4000, 1000)

    values, messages = _assert_by_stamps([a, b], method="bfill", how="union")

    assert (values[:3999, 0].real == np.arange(1, 4000)).mean() > 0.9
    assert len(messages) == 1 and WARNING in messages[0]


@pytest.mark.parametrize("method", ["pad", "bfill", "nearest"])
def test_nan_sample_carried_to_an_offset_row_does_not_warn(method):
    """The row is empty because the sample ``method`` takes is NaN itself."""
    a = _series(0.0, 50, 100)
    b = _series(0.0005, 50, 100)
    b.value[10:12] = np.nan

    values, messages = _assert_by_stamps([a, b], how="union", method=method)

    assert np.isnan(values[:, 1]).any()
    assert messages == []


def test_parent_and_slices_with_cached_times_keep_their_column():
    """Review counterexample 2: a whole column must not disappear."""
    m = 13796
    pa = _series(-m * 0.05, m + 400, 20)
    pb = _series(-m * 0.1, m + 200, 10)
    pa.times
    pb.times
    a, b = pa[m : m + 400], pb[m : m + 200]

    values, _ = _assert_by_stamps([pa, a, b])

    np.testing.assert_array_equal(values[:, 2].real, np.arange(m, m + 200))


def test_coarse_series_off_the_output_rows():
    """Review counterexample 3: the fine series is right, the coarse one empty."""
    a = _series(GPS + 0.001, 3999, 1000)
    b = _series(GPS, 2000, 500)

    values, _, messages = _align([a, b])

    np.testing.assert_array_equal(values[:, 0], np.arange(0, 3999, 2)[: len(values)])
    assert np.isnan(values[:, 1]).all()
    assert len(messages) == 1 and WARNING in messages[0]


def test_slice_at_non_integer_ratio_is_unchanged():
    """Review counterexample 4."""
    a = _series(GPS, 15000, 1000)
    parent = _series(GPS, 4500, 300)
    parent.times

    _assert_by_stamps([a, parent[0:]], method="pad")


def test_limit_is_not_an_argument():
    with pytest.raises(TypeError, match="limit"):
        align_timeseries_collection([_series(0.0, 3, 10)], limit=1)


def _read_slice(t0, n, fs, *, pre, **kwargs):
    """Slice ``pre:pre + n`` of a longer series whose ``.times`` were read."""
    data = np.concatenate([np.zeros(pre), np.arange(1.0, n + 1), np.zeros(3)])
    parent = TimeSeries(data, t0=t0, sample_rate=fs, **kwargs)
    parent.times
    return parent[pre : pre + n]


def test_unaligned_series_that_loses_almost_every_sample_warns():
    """500 Hz series against rows of a 200 Hz slice with a ``dt`` read from stamps."""
    t0 = 1187008882.0
    a = _series(t0, 1000, 500)
    b = _read_slice(t0 - 100 / 200, 400, 200, pre=100)

    values, messages = _assert_by_stamps([a, b])

    assert np.isnan(values[:, 0]).sum() >= 199
    assert len(messages) == 1 and WARNING in messages[0]


def test_empty_rows_explained_by_nan_samples_do_not_warn():
    t0 = 1187008882.0
    a = TimeSeries(np.full(1000, np.nan), t0=t0, sample_rate=500)
    b = _read_slice(t0 - 100 / 200, 400, 200, pre=100)

    _, messages = _assert_by_stamps([a, b])

    assert messages == []


def test_bfill_neighbours_of_times_arrays_warn():
    """``times=`` series: rows at sample times take the next sample."""
    epoch = 123456789 / 1000

    def from_times(offset, n, dt):
        t0 = epoch + offset
        return TimeSeries(np.arange(float(n)), times=t0 + np.arange(n) * dt)

    a = from_times(-0.99, 220, 0.01)
    b = from_times(-0.14, 14, 0.1)
    c = _series(epoch + 0.2, 260, 100)

    values, messages = _assert_by_stamps([a, b, c], method="bfill")

    assert (values.real[1:, 2] != np.arange(10, 10 * len(values), 10)).any()
    assert len(messages) == 1 and WARNING in messages[0]


def test_ffill_neighbours_of_a_read_back_dt_warn_at_small_times():
    """``dt`` off by one float step at ``t0`` near 1 s: ``ffill`` lags a sample."""
    a = _read_slice(1 + 1 / 100 - 158 / 1000, 32, 1000, pre=158)
    pre = np.zeros(367)
    b = TimeSeries(
        np.concatenate([pre, np.arange(1.0, 10), np.zeros(3)]),
        t0=1 + 3 / 1000 - 367 * 3 / 1000,
        sample_rate=1000 / 3,
    )[367:376]

    values, messages = _assert_by_stamps([a, b], how="union", method="ffill")

    assert not np.isnan(values[3:7, 0]).any()
    assert len(messages) == 1 and WARNING in messages[0]


@pytest.mark.parametrize("delta", [5e-10, 9e-10])
@pytest.mark.parametrize("method", ["pad", "bfill", "nearest"])
@pytest.mark.parametrize("t0", [0.0, 1.0, 1000.0])
def test_offset_above_float_resolution_is_not_taken_as_one_instant(t0, method, delta):
    """Offsets under 1 ns are real at small times: the previous values are kept."""
    a = _series(t0, 40, 1000)
    b = _series(t0 + delta, 40, 1000)

    values, messages = _assert_by_stamps([a, b], how="union", method=method)

    # ``bfill`` takes neighbours in ``a`` at t0 = 1 and 1000: warned only then.
    wrong = not np.array_equal(values[:40, 0].real, np.arange(40))
    assert bool(messages) == wrong


def test_rounding_noise_of_a_longer_parent_still_warns():
    """A slice keeps the rounding of its parent's ``t0``, far above 2 ULP here.

    ``bfill`` then takes the next sample, so the warning must not be lost.
    """
    pre = 100_000
    a = TimeSeries(
        np.r_[np.zeros(pre), np.arange(4.0), 0.0],
        t0=12 - pre / 300,
        sample_rate=300,
    )[pre : pre + 4]
    assert a.t0.value != 12
    b = _series(12.0, 4, 300)

    values, messages = _assert_by_stamps([a, b], method="bfill")

    assert not np.array_equal(values[:, 0], values[:, 1])
    assert len(messages) == 1 and WARNING in messages[0]


@pytest.mark.parametrize("fs", [1000, 1024])
def test_series_ending_at_zero_raises_no_runtime_warning(fs):
    a = _series(-1.0, fs, fs)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        values, _, _ = align_timeseries_collection([a, a.copy()])

    np.testing.assert_array_equal(values[:, 0], np.arange(fs))


@pytest.mark.parametrize("rates", [(1000, 400, 100), (1000, 500, 1000 / 3)])
@pytest.mark.parametrize("t0", [0.0, GPS])
def test_rates_that_are_not_integer_multiples_keep_time_stamp_matching(t0, rates):
    """1000 is not a multiple of 400 Hz; 500 is not one of 1000/3 Hz."""
    series = [_series(t0, int(2 * fs), fs) for fs in rates]

    _assert_by_stamps(series)
    _assert_by_stamps(series, how="union", method="pad")


@pytest.mark.parametrize("accept", [{"method": "nearest"}, {"tolerance": 5e-4}])
def test_advice_in_the_warning_removes_it(accept):
    """Offset by 0.3 samples: resampling would not help, these options do."""
    a = _series(GPS, 4000, 1000)
    b = _series(GPS + 0.3e-3, 4000, 1000)

    _, _, messages = _align([a, b])
    values, _, accepted = _align([a, b], **accept)

    assert len(messages) == 1
    assert "method='nearest'" in messages[0] and "tolerance=" in messages[0]
    assert "resample" not in messages[0]
    # The advice must not be taken as a repair for rounded times.
    assert "really start at offset times" in messages[0]
    assert "does not repair times rounded by .times" in messages[0]
    assert "removes this warning" in messages[0]
    # The last row can lie past the last sample of ``a``.
    assert not np.isnan(values[:-1]).any() and accepted == []


@pytest.mark.parametrize("t0", [0.0, GPS])
def test_pad_leaves_rows_before_a_series_starts_empty(t0):
    """The 100 Hz series starts between the first rows of the 10 Hz series."""
    slow = _series(t0, 5, 10, start=100)
    fast = _series(t0 + 0.21, 30, 100, start=1)

    values, _, _ = _align([slow, fast], how="union", method="pad")

    np.testing.assert_array_equal(values[:5, 0], np.arange(100, 105))
    np.testing.assert_array_equal(values[:5, 1], [np.nan, np.nan, np.nan, 10, 20])


@pytest.mark.parametrize("t0", [0.0, GPS])
def test_bfill_leaves_rows_after_a_series_ends_empty(t0):
    """The 10 Hz series is half a sample off the output rows and ends first."""
    fast = _series(t0, 100, 20)
    slow = _series(t0 + 0.05, 5, 10, start=100)

    values, _, messages = _align([fast, slow], how="union", method="bfill")

    np.testing.assert_array_equal(values[:5, 1], np.arange(100, 105))
    # Row 5 is inside the span of ``slow`` but past its last sample.
    assert np.all(np.isnan(values[5:, 1]))
    assert messages == []


@pytest.mark.parametrize(
    "rebuild",
    [
        lambda x: x[13795:].copy(),
        lambda x: x[13795:][0:],
        lambda x: x[13795:].impute(),
        lambda x: x[13795:].standardize(),
    ],
    ids=["copy", "slice_all", "impute", "standardize"],
)
def test_series_rebuilt_after_times_is_not_repaired_but_warns(rebuild):
    """Known limitation: the drifted t0/dt is inherited."""
    a = _series(GPS, 20000, 1000)
    a.times

    values, messages = _assert_by_stamps([_series(GPS, 20000, 1000), rebuild(a)])

    assert np.isnan(values).any()
    assert len(messages) == 1 and WARNING in messages[0]


def test_drifted_start_is_found_among_many_series():
    """The check for drifted starts looks at each distinct time axis once."""
    a = _series(GPS, 20000, 1000)
    b = TimeSeries([0.0], t0=GPS + 13795 / 1000, sample_rate=1000)

    values, messages = _assert_by_stamps([a, a.copy(), b, b.copy(), a.copy()])

    np.testing.assert_array_equal(values.real, [[13796.0, 13796.0, 0.0, 0.0, 13796.0]])
    assert len(messages) == 1 and WARNING in messages[0]


def test_right_result_with_a_half_filled_column_does_not_warn():
    """Fewer rows than the rate ratio gives, but not fewer than half of them."""
    epoch = 2_200_000_000.0
    a = _read_slice(epoch - 137 / 25, 152, 25, pre=137).copy()
    gaps = [3, 9, 17, 30, 39, 59, 79, 88, 103, 111, 118, 119, 124, 129, 133, 135]
    a.value[gaps + [145, 146]] = np.nan
    b = TimeSeries(np.arange(19.0), times=epoch + 0.125 + np.arange(19) * 0.5)

    _, messages = _assert_by_stamps([a, b])

    assert messages == []


def test_dt_is_taken_as_read_from_stamps_only_if_rounded():
    def read_from_stamps(series):
        return _dt_read_from_stamps(regular_axis(series, series.t0.value))

    assert read_from_stamps(_read_slice(GPS, 4, 1000, pre=10))
    assert not read_from_stamps(_series(GPS, 4, 1000))
    # A whole number of float steps, but exactly one sample of 1024 Hz.
    assert not read_from_stamps(_series(GPS, 4, 1024))
    # Times of the size of ``dt`` round nothing.
    assert not read_from_stamps(_series(0.0, 1, 1000 / 3))


@pytest.mark.parametrize("t0", [0.0, 1e9, GPS, 2.2e9])
@pytest.mark.parametrize("dt", [0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 16.0, 60.0])
def test_slow_channel_with_an_exact_dt_is_not_taken_as_read_from_stamps(t0, dt):
    """A multiple of 1/1024 s is stored exactly and ``.times`` cannot round it."""
    series = TimeSeries(np.arange(20.0), t0=t0, dt=dt)

    assert not _dt_read_from_stamps(regular_axis(series, t0))


@pytest.mark.parametrize("dt", [0.1, 0.001, 0.3, 1.6, 1 / 3])
def test_slice_of_a_rounded_dt_is_taken_as_read_from_stamps(dt):
    parent = TimeSeries(np.arange(50.0), t0=GPS, dt=dt)
    parent.times
    series = parent[3:20]

    assert _dt_read_from_stamps(regular_axis(series, series.t0.value))


@pytest.mark.parametrize("t0", [1.3e9, GPS])
def test_parts_of_two_stretches_cut_after_times_are_matched_by_time_stamp(t0):
    """``b`` starts 13798 samples before ``a``; both are cropped after ``.times``.

    Their drifted ``t0`` come out almost one sample apart, so placing them by
    number would fill ``b`` with values one sample off, without a warning.
    """
    a = _series(t0, 710, 1000)
    b = _series((round(t0) * 1000 - 13798) / 1000, 14508, 1000, start=-13798)
    a.times
    b.times
    parts = [x.crop(t0 + 0.5, t0 + 0.7) for x in (a, b)]

    values, messages = _assert_by_stamps(parts)

    assert np.isnan(values[:, 1]).all()
    assert len(messages) == 1 and WARNING in messages[0]


@pytest.mark.parametrize("t0", [1.3e9, GPS])
def test_grid_keeps_its_last_row_if_a_dt_was_read_from_stamps(t0):
    a = _series(t0, 100, 1000)
    b = _series(t0, 100, 1000)
    b.times
    parts = [x.crop(t0, t0 + 0.012) for x in (a, b)]

    values, times, _ = _align(parts)

    assert len(times) == 13
    np.testing.assert_array_equal(values, _by_stamps(parts, times))


@pytest.mark.parametrize("dt", [1.0, 1.5, 2.0, 2.5, 16.0, 60.0])
def test_slow_channel_does_not_stop_placement_by_number(dt):
    fast = _series(GPS, int(2 * dt * 1000), 1000)
    mid = _series(GPS, int(2 * dt * 100), 100)
    slow = TimeSeries(np.arange(2.0), t0=GPS, dt=dt)

    values, _, messages = _align([fast, mid, slow])

    np.testing.assert_array_equal(values[:, 0], [0, int(dt * 1000)])
    np.testing.assert_array_equal(values[:, 1], [0, int(dt * 100)])
    np.testing.assert_array_equal(values[:, 2], [0, 1])
    assert messages == []


def test_matrix_made_twice_from_the_same_series_is_complete():
    """Aligning reads ``.times`` but does not change ``t0`` or ``dt``."""
    data = TimeSeriesDict(a=_series(GPS, 500, 1000), b=_series(GPS, 500, 1000))

    for _ in range(2):
        matrix = data.to_matrix()
        np.testing.assert_array_equal(matrix.value[0, 0], np.arange(500))
        np.testing.assert_array_equal(matrix.value[1, 0], np.arange(500))


def test_times_too_coarse_for_the_sample_interval_keep_time_stamp_matching():
    """1 MHz at 1.2e9 s: the float step is half a sample."""
    a = _series(1.2e9, 50, 1_000_000)
    b = _series(1.2e9 + 5e-6, 50, 1_000_000)

    _assert_by_stamps([a, b])


def test_row_inside_the_span_is_kept_when_times_are_too_coarse_to_trim():
    a = _series(1.2e9, 40, 1_000_000)
    b = _series(1.2e9, 9, 4_000_000)

    _, times, _ = _align([a, b])

    assert len(times) == 3


def test_grid_with_an_irregular_series_is_unchanged():
    a = _series(0.0, 3, 10)
    stamps = np.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.41])
    b = TimeSeries(np.arange(9.0), times=stamps)

    _, times, _ = _align([a, b])

    assert len(times) == 4


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"method": "interpolate"}, "does not interpolate"),
        ({"tolerance": np.array([0.001, 0.002])}, "broadcast"),
    ],
)
def test_invalid_arguments_are_still_rejected_by_asfreq(kwargs, match):
    a = _series(GPS, 100, 100)

    with pytest.raises(ValueError, match=match):
        _align([a, a.copy()], **kwargs)


def test_to_matrix_result_keeps_times_and_names():
    a = _series(GPS, 100, 100, name="a")
    b = _series(GPS, 100, 100, name="b")

    matrix = TimeSeriesDict(a=a, b=b).to_matrix()

    np.testing.assert_array_equal(matrix.times.value, GPS + np.arange(100) * 0.01)
    assert matrix.value.shape == (2, 1, 100)


def test_zarr_matrix_read_with_different_lengths(tmp_path):
    pytest.importorskip("zarr")
    path = tmp_path / "lengths.zarr"
    TimeSeriesDict(
        a=_series(GPS, 4000, 1000, name="a"),
        b=_series(GPS, 3000, 1000, name="b"),
    ).write(path, format="zarr")

    matrix = TimeSeriesMatrix.read(path, format="zarr")

    np.testing.assert_array_equal(matrix.value[0, 0], np.arange(3000))
    np.testing.assert_array_equal(matrix.value[1, 0], np.arange(3000))


def test_miniseed_100hz_matrix(tmp_path):
    pytest.importorskip("obspy")
    path = tmp_path / "pair.mseed"
    TimeSeriesDict(
        a=_series(GPS, 500, 100, name="a"),
        b=_series(GPS, 500, 100, name="b"),
    ).write(path, format="mseed")

    matrix = TimeSeriesMatrix.read(path, format="mseed")

    assert matrix.value.shape == (2, 1, 500)
    assert not np.isnan(matrix.value).any()
