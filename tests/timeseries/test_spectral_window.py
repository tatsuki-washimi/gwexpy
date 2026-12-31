"""Tests for ``TimeSeries.spectral_window`` (sampling window, #1001)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from gwexpy.frequencyseries import FrequencySeries
from gwexpy.timeseries import TimeSeries


def _direct_window(t, freqs, weights=None):
    """Reference implementation: explicit sum, one frequency at a time."""
    t = np.asarray(t, dtype=float)
    w = np.ones_like(t) if weights is None else np.asarray(weights, dtype=float)
    out = np.empty(len(freqs), dtype=complex)
    for i, f in enumerate(freqs):
        out[i] = np.sum(w * np.exp(-2j * np.pi * f * t)) / np.sum(w)
    return out


def _regular(n=64, dt=0.01, **kwargs):
    return TimeSeries(np.ones(n), dt=dt, **kwargs)


def _irregular(seed=3, n=80):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0.0, 20.0, n))
    t = t - t[0]  # first sample at 0 so that phases are directly comparable
    return TimeSeries(rng.standard_normal(n), times=t, unit="m", name="irr"), t


# 1. Regular sampling: Fejer kernel -----------------------------------------


def test_regular_power_is_fejer_kernel():
    n, dt = 50, 0.02
    ts = _regular(n, dt)
    fs = 1.0 / dt
    f = np.linspace(0.0, 3 * fs, 1201) + 0.123  # avoid exact zeros of sin
    res = ts.spectral_window(f)
    expected = (np.sin(np.pi * f * n * dt) / (n * np.sin(np.pi * f * dt))) ** 2
    np.testing.assert_allclose(res.value, expected, rtol=1e-9, atol=1e-14)


@pytest.mark.parametrize("m", [0, 1, 2, 3])
def test_regular_window_is_one_at_multiples_of_fs(m):
    n, dt = 40, 0.05
    ts = _regular(n, dt)
    res = ts.spectral_window([m / dt])
    assert res.value[0] == pytest.approx(1.0, rel=1e-9)


# 2. DC normalisation -------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dc_is_one_for_any_positive_weights(seed):
    ts, _ = _irregular(seed=seed)
    w = np.random.default_rng(seed).uniform(0.1, 5.0, len(ts))
    p = ts.spectral_window([0.0], weights=w, output="power")
    c = ts.spectral_window([0.0], weights=w, output="complex")
    assert p.value[0] == pytest.approx(1.0, rel=1e-12)
    assert c.value[0] == pytest.approx(1.0 + 0.0j, rel=1e-12)


# 3. Weights ----------------------------------------------------------------


def test_weight_scale_invariance_and_zero_weight_removal():
    ts, t = _irregular()
    rng = np.random.default_rng(9)
    w = rng.uniform(0.5, 2.0, len(ts))
    f = np.linspace(-3.0, 3.0, 41)
    base = ts.spectral_window(f, weights=w, output="complex")
    scaled = ts.spectral_window(f, weights=7.5 * w, output="complex")
    np.testing.assert_allclose(scaled.value, base.value, rtol=1e-12, atol=1e-15)

    w0 = w.copy()
    w0[10:20] = 0.0
    keep = np.ones(len(ts), dtype=bool)
    keep[10:20] = False
    zeroed = ts.spectral_window(f, weights=w0, output="complex")
    np.testing.assert_allclose(
        zeroed.value, _direct_window(t[keep], f, w[keep]), rtol=1e-12, atol=1e-15
    )


def test_zero_weight_at_ends_equals_removed_samples_for_complex():
    """Zero weight == removal, including the phase origin (first/last samples)."""
    ts, t = _irregular()
    rng = np.random.default_rng(11)
    w = rng.uniform(0.5, 2.0, len(ts))
    w[[0, 1, -1]] = 0.0  # the first valid samples and the last one carry no weight
    f = np.linspace(-4.0, 4.0, 57)
    got = ts.spectral_window(f, weights=w, output="complex")

    keep = w > 0
    removed = TimeSeries(np.ones(keep.sum()), times=t[keep])
    ref = removed.spectral_window(f, weights=w[keep], output="complex")
    np.testing.assert_allclose(got.value, ref.value, rtol=1e-12, atol=1e-14)
    # origin is the first positive-weight sample: matches the direct sum
    np.testing.assert_allclose(
        got.value,
        _direct_window(t[keep] - t[keep][0], f, w[keep]),
        rtol=1e-12,
        atol=1e-14,
    )


def test_zero_weight_first_sample_on_regular_grid_complex():
    n, dt = 20, 0.1
    w = np.ones(n)
    w[:3] = 0.0
    ts = TimeSeries(np.ones(n), dt=dt)
    f = np.linspace(0.0, 5.0, 26)
    got = ts.spectral_window(f, weights=w, output="complex")
    ref = TimeSeries(np.ones(n - 3), dt=dt).spectral_window(f, output="complex")
    np.testing.assert_allclose(got.value, ref.value, rtol=1e-12, atol=1e-14)


# 4. NaN handling -----------------------------------------------------------


def test_nan_samples_are_removed_like_missing_times():
    n, dt = 100, 0.1
    values = np.ones(n)
    bad = np.zeros(n, dtype=bool)
    bad[[5, 6, 7, 40, 41, 90]] = True
    values[bad] = np.nan
    values[20] = np.inf
    bad[20] = True
    ts = TimeSeries(values, dt=dt)
    f = np.linspace(0.0, 12.0, 97)
    res = ts.spectral_window(f, output="complex")

    t_keep = (np.arange(n) * dt)[~bad]
    ref = TimeSeries(np.ones(t_keep.size), times=t_keep)
    np.testing.assert_allclose(
        res.value, ref.spectral_window(f, output="complex").value, atol=1e-12
    )
    np.testing.assert_allclose(res.value, _direct_window(t_keep, f), atol=1e-12)


def test_nan_mask_applies_to_weight_array():
    n, dt = 60, 0.1
    rng = np.random.default_rng(4)
    w = rng.uniform(0.5, 2.0, n)
    values = np.ones(n)
    bad = np.zeros(n, dtype=bool)
    bad[[0, 3, 4, 30]] = True
    values[bad] = np.nan
    ts = TimeSeries(values, dt=dt)
    f = np.linspace(0.0, 10.0, 51)
    res = ts.spectral_window(f, weights=w, output="power")
    t_keep = (np.arange(n) * dt)[~bad]
    expected = np.abs(_direct_window(t_keep - t_keep[0], f, w[~bad])) ** 2
    np.testing.assert_allclose(res.value, expected, atol=1e-12)


def test_complex_valued_series_uses_finiteness_of_both_parts():
    n, dt = 30, 0.1
    values = np.ones(n, dtype=complex)
    values[3] = complex(np.nan, 0.0)
    values[8] = complex(1.0, np.inf)
    ts = TimeSeries(values, dt=dt)
    real = np.ones(n)
    real[[3, 8]] = np.nan
    ref = TimeSeries(real, dt=dt)
    f = np.linspace(0.0, 5.0, 33)
    np.testing.assert_allclose(
        ts.spectral_window(f, output="complex").value,
        ref.spectral_window(f, output="complex").value,
        atol=1e-14,
    )


def test_all_invalid_samples_raise():
    ts = TimeSeries(np.full(5, np.nan), dt=0.1)
    with pytest.raises(ValueError):
        ts.spectral_window([1.0])


# 5. Periodic gaps ----------------------------------------------------------


def test_periodic_gap_sidebands_at_multiples_of_inverse_period():
    dt, per_samples, n_periods = 0.1, 100, 20
    period = per_samples * dt  # 10 s
    k = np.arange(per_samples * n_periods)
    observed = (k % per_samples) < per_samples // 2
    values = np.where(observed, 1.0, np.nan)
    ts = TimeSeries(values, dt=dt)

    m = np.arange(0, 8)
    f = m / period
    res = ts.spectral_window(f)
    # exact coherent sum over whole periods: one-period DFT coefficient,
    # normalised by the number of observed samples per period (DC -> 1)
    half = per_samples // 2
    c = np.abs(np.sin(np.pi * m * half / per_samples)) / np.maximum(
        half * np.abs(np.sin(np.pi * m / per_samples)), 1e-300
    )
    c[0] = 1.0
    np.testing.assert_allclose(res.value, c**2, rtol=1e-9, atol=1e-20)
    # direct sum agreement as well
    np.testing.assert_allclose(
        res.value,
        np.abs(_direct_window(k[observed] * dt, f)) ** 2,
        rtol=1e-9,
        atol=1e-20,
    )
    # sidebands: odd multiples about (2/(pi m))^2, even multiples vanish
    assert res.value[1] == pytest.approx(4 / np.pi**2, rel=2e-3)
    assert res.value[3] == pytest.approx(4 / (3 * np.pi) ** 2, rel=2e-2)
    assert res.value[2] < 1e-20
    assert res.value[4] < 1e-20
    # and they are local maxima compared with the neighbours
    off = np.array([0.5, 1.5]) / period
    neigh = ts.spectral_window(off).value
    assert res.value[1] > 10 * neigh[0]


# 6. complex vs power, sign convention --------------------------------------


def test_power_equals_abs_squared_of_complex():
    ts, _ = _irregular()
    f = np.linspace(-2.0, 5.0, 60)
    p = ts.spectral_window(f, output="power").value
    c = ts.spectral_window(f, output="complex").value
    np.testing.assert_allclose(p, np.abs(c) ** 2, rtol=1e-12, atol=1e-16)
    assert np.iscomplexobj(c)
    assert not np.iscomplexobj(p)


def test_complex_sign_convention_matches_negative_exponent():
    tau = 0.37
    ts = TimeSeries([1.0, 1.0], times=[2.0, 2.0 + tau])  # origin: first sample
    f = np.array([0.5, 1.0, 2.2])
    w = ts.spectral_window(f, output="complex").value
    np.testing.assert_allclose(
        w, (1 + np.exp(-2j * np.pi * f * tau)) / 2, rtol=1e-12, atol=1e-15
    )
    # for small f*tau the imaginary part is negative (e^{-i...})
    small = ts.spectral_window([0.1], output="complex").value[0]
    assert small.imag < 0


def test_complex_sign_matches_numpy_fft_convention():
    """Gappy regular grid: W(fftfreq) == fft(mask)/sum(mask).

    A 0/1 observation mask is not symmetric, so its DFT is not real and a
    flipped sign of the exponent would return the complex conjugate (fails).
    """
    n, dt = 32, 0.25
    rng = np.random.default_rng(5)
    mask = (rng.random(n) < 0.6).astype(float)
    mask[0] = 1.0  # first valid sample sits at index 0 (the time origin)
    mask[3] = 1.0
    values = np.where(mask > 0, 1.0, np.nan)
    ts = TimeSeries(values, dt=dt)
    f = np.fft.fftfreq(n, d=dt)
    w = ts.spectral_window(f, output="complex").value
    expected = np.fft.fft(mask) / mask.sum()
    assert np.max(np.abs(expected.imag)) > 1e-3  # sign is observable
    np.testing.assert_allclose(w, expected, atol=1e-12)


def test_single_valid_sample_has_unit_window():
    ts = TimeSeries([np.nan, 2.0, np.nan], dt=0.5)
    w = ts.spectral_window([0.0, 0.3, -1.7], output="complex").value
    np.testing.assert_allclose(w, np.ones(3), atol=1e-14)


# 7. Large GPS offset -------------------------------------------------------


def test_large_gps_t0_does_not_change_result():
    n, dt = 200, 0.01
    rng = np.random.default_rng(1)
    values = np.where(rng.random(n) < 0.8, 1.0, np.nan)
    f = np.linspace(0.0, 150.0, 301)
    a = TimeSeries(values, dt=dt, t0=0).spectral_window(f)
    b = TimeSeries(values, dt=dt, t0=1.4e9).spectral_window(f)
    np.testing.assert_allclose(b.value, a.value, rtol=1e-10, atol=1e-14)


# 8. Invalid input ----------------------------------------------------------


def test_invalid_output_raises():
    with pytest.raises(ValueError, match="output"):
        _regular().spectral_window([1.0], output="amplitude")


@pytest.mark.parametrize(
    "weights",
    [
        np.ones(5),  # wrong length
        np.r_[-1.0, np.ones(63)],  # negative
        np.zeros(64),  # zero sum
        np.r_[np.nan, np.ones(63)],  # non-finite
        np.ones((8, 8)),  # wrong ndim
    ],
)
def test_invalid_weights_raise(weights):
    with pytest.raises(ValueError, match="weights"):
        _regular().spectral_window([1.0], weights=weights)


def test_complex_weights_are_rejected():
    with pytest.raises(ValueError, match="weights"):
        _regular().spectral_window([1.0], weights=np.ones(64) * (1 + 1j))


def test_quantity_weights_dimensionless_ok_dimensional_rejected():
    ref = _regular().spectral_window([1.0, 2.0], weights=np.ones(64))
    ok = _regular().spectral_window(
        [1.0, 2.0], weights=np.ones(64) * u.dimensionless_unscaled
    )
    np.testing.assert_allclose(ok.value, ref.value, rtol=1e-12)
    with pytest.raises(ValueError, match="weights"):
        _regular().spectral_window([1.0], weights=np.ones(64) * u.m)


def test_weights_sum_over_valid_samples_must_be_positive():
    values = np.ones(10)
    values[5:] = np.nan
    w = np.r_[np.zeros(5), np.ones(5)]  # all weight on invalid samples
    with pytest.raises(ValueError, match="weights"):
        TimeSeries(values, dt=0.1).spectral_window([1.0], weights=w)


@pytest.mark.parametrize(
    "freqs",
    [
        [],
        [1.0, np.nan],
        [np.inf],
        np.ones((2, 2)),
        "abc",
        1.0 * u.m,
    ],
)
def test_invalid_frequencies_raise(freqs):
    with pytest.raises(ValueError, match="frequencies"):
        _regular().spectral_window(freqs)


def test_frequencies_are_required():
    with pytest.raises(TypeError):
        _regular().spectral_window()  # type: ignore[call-arg]


def test_zero_and_negative_frequencies_are_allowed():
    res = _regular().spectral_window([-5.0, 0.0, 5.0])
    assert res.value[1] == pytest.approx(1.0)
    assert res.value[0] == pytest.approx(res.value[2], rel=1e-12)  # even in f


# 9. Return type and axes ---------------------------------------------------


def test_regular_grid_uses_f0_and_df():
    f = 0.5 + 0.25 * np.arange(20)
    res = _regular().spectral_window(f * u.Hz)
    assert isinstance(res, FrequencySeries)
    assert res.f0.to("Hz").value == pytest.approx(0.5)
    assert res.df.to("Hz").value == pytest.approx(0.25)
    np.testing.assert_allclose(res.frequencies.to("Hz").value, f, rtol=1e-12)
    assert res.unit == u.dimensionless_unscaled


def test_irregular_grid_uses_explicit_axis():
    f = np.array([0.0, 0.3, 1.1, 4.0, 4.5])
    res = _regular().spectral_window(f, output="complex")
    np.testing.assert_allclose(res.frequencies.to("Hz").value, f, rtol=1e-12)
    assert res.unit == u.dimensionless_unscaled


def test_descending_frequency_grid_uses_explicit_axis():
    f_up = np.linspace(0.0, 4.0, 17)
    ts, _ = _irregular()
    up = ts.spectral_window(f_up, output="complex")
    down = ts.spectral_window(f_up[::-1], output="complex")
    axis = down.frequencies.to("Hz").value
    np.testing.assert_allclose(axis, f_up[::-1], rtol=1e-12)
    assert axis[0] > axis[-1]  # an explicit descending axis, not f0/df
    # values follow the given (descending) order
    np.testing.assert_allclose(down.value, up.value[::-1], rtol=1e-12, atol=1e-15)


def test_unsorted_times_power_matches_sorted_series():
    t = np.array([3.0, 0.5, 7.2, 1.1, 5.0, 2.4, 9.3])
    vals = np.arange(1.0, 8.0)
    order = np.argsort(t)
    unsorted_ts = TimeSeries(vals, times=t)
    sorted_ts = TimeSeries(vals[order], times=t[order])
    f = np.linspace(-3.0, 3.0, 41)
    np.testing.assert_allclose(
        unsorted_ts.spectral_window(f).value,
        sorted_ts.spectral_window(f).value,
        rtol=1e-12,
        atol=1e-15,
    )


def test_quantity_frequencies_in_khz_are_converted():
    a = _regular().spectral_window([1.0, 2.0, 3.0] * u.kHz)
    b = _regular().spectral_window([1000.0, 2000.0, 3000.0])
    np.testing.assert_allclose(a.value, b.value, rtol=1e-12)


def test_name_and_channel():
    ts = TimeSeries(np.ones(8), dt=0.1, name="sig", channel="X1:TEST")
    res = ts.spectral_window([0.0, 1.0])
    assert res.name == "sig spectral window"
    assert str(res.channel) == "X1:TEST"
    assert _regular().spectral_window([0.0]).name == "spectral window"


def test_many_frequencies_chunked_matches_direct():
    ts, t = _irregular(n=300)
    f = np.linspace(-10.0, 10.0, 5003)
    res = ts.spectral_window(f, output="complex")
    ref = _direct_window(t, f[::97])
    np.testing.assert_allclose(res.value[::97], ref, rtol=1e-10, atol=1e-13)


# 10. Input is not modified -------------------------------------------------


def test_input_is_not_modified():
    ts, _ = _irregular()
    vals = np.array(ts.value, copy=True)
    times = np.array(ts.times.value, copy=True)
    w = np.random.default_rng(0).uniform(1.0, 2.0, len(ts))
    w_copy = w.copy()
    f = np.linspace(0.0, 2.0, 5)
    f_copy = f.copy()
    ts.spectral_window(f, weights=w)
    np.testing.assert_array_equal(ts.value, vals)
    np.testing.assert_array_equal(ts.times.value, times)
    np.testing.assert_array_equal(w, w_copy)
    np.testing.assert_array_equal(f, f_copy)


# 11. Relation to Lomb-Scargle ----------------------------------------------


def test_lombscargle_side_peaks_follow_spectral_window():
    dt, per_samples, n_periods = 0.05, 200, 20
    period = per_samples * dt  # 10 s
    f_sig = 3.0
    k = np.arange(per_samples * n_periods)
    observed = (k % per_samples) < per_samples // 2
    t = k[observed] * dt
    ts = TimeSeries(np.sin(2 * np.pi * f_sig * t), times=t)

    offsets = np.linspace(0.04, 0.16, 481)  # around 1/period = 0.1 Hz
    ls = ts.lombscargle(f_sig + offsets)
    win = ts.spectral_window(offsets)
    ls_peak = offsets[np.argmax(ls.value)]
    win_peak = offsets[np.argmax(win.value)]
    step = offsets[1] - offsets[0]
    assert abs(win_peak - 1 / period) < 3 * step
    assert abs(ls_peak - win_peak) < 3 * step
    # same on the lower side: window is even in frequency
    off_desc = offsets[::-1]  # ascending frequencies f_sig - offsets
    ls_lo = ts.lombscargle(f_sig - off_desc)
    assert abs(off_desc[np.argmax(ls_lo.value)] - win_peak) < 3 * step
