"""Tests for ``TimeSeries.lombscargle`` (generalized Lomb-Scargle, #986)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u
from astropy.timeseries import LombScargle

from gwexpy.frequencyseries import FrequencySeries
from gwexpy.timeseries import TimeSeries

F_TRUE = 7.3  # Hz


def test_internal_wosa_averages_per_window_standard_power():
    t = np.array([0.1, 0.4, 0.8, 1.2, 1.6, 2.1, 2.4, 2.8, 3.2, 3.6, 4.1, 4.4, 4.8])
    y = np.sin(2 * np.pi * 0.7 * t) + 0.2 * np.cos(2 * np.pi * 1.1 * t)
    ts = TimeSeries(y, times=t, unit="m")
    f = np.array([0.3, 0.7, 1.1])
    windows = np.array([[0.0, 2.5], [2.0, 5.0]])
    actual = ts._wosa_lombscargle(f, windows)
    expected = np.mean(
        [ts[(t >= a) & (t < b)].lombscargle(f).value for a, b in windows], axis=0
    )
    np.testing.assert_allclose(actual.value, expected)
    assert actual.unit == u.dimensionless_unscaled
    with pytest.raises(ValueError, match="three finite"):
        ts._wosa_lombscargle(f, [[0.0, 0.5]])


def test_internal_wosa_independent_reference_and_fail_closed():
    t = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 2.25, 2.75, 4.0, 4.25, 4.5, 5.0, 6.0])
    y = np.array([np.nan, 3.0, -1.0, 1.0, 4.0, 10.0, -0.5, 2.0, 1.0, 8.0, 20.0, -80.0])
    f = np.array([0.17, 0.31, 0.66])
    bounds = [[0.0, 2.0], [2.0, 6.0]]
    refs, improvements, nulls = [], [], []
    for start, stop in bounds:
        take = (t >= start) & (t < stop) & np.isfinite(y)
        tx, yy = t[take], y[take]
        tx -= tx[0]
        rss0 = np.sum((yy - yy.mean()) ** 2)
        fit_improvements = []
        for freq in f:
            phase = 2 * np.pi * freq * tx
            design = np.column_stack((np.ones(tx.size), np.sin(phase), np.cos(phase)))
            coef, _, rank, _ = np.linalg.lstsq(design, yy, rcond=None)
            assert rank == 3
            fit_improvements.append(rss0 - np.sum((yy - design @ coef) ** 2))
        nulls.append(rss0)
        improvements.append(fit_improvements)
        refs.append(np.asarray(fit_improvements) / rss0)
    equal = np.mean(refs, axis=0)
    pooled = np.sum(improvements, axis=0) / np.sum(nulls)
    assert not np.allclose(equal, pooled)
    for epoch in (11.0, 1_400_000_000.125):
        ts = TimeSeries(y, times=t + epoch, unit="m")
        np.testing.assert_allclose(
            ts._wosa_lombscargle(f, bounds).value, equal, atol=2e-13
        )
    with pytest.raises(ValueError, match="numeric relative seconds"):
        TimeSeries(y, times=t)._wosa_lombscargle(f, np.array(bounds) * u.s)
    with pytest.raises(ValueError, match="rank-deficient"):
        TimeSeries(np.arange(6.0), t0=0, dt=1)._wosa_lombscargle([1.0], [[0, 6]])
    with pytest.raises(ValueError, match="null residual"):
        TimeSeries(np.ones(6), t0=0, dt=1)._wosa_lombscargle(f, [[0, 6]])
    with pytest.raises(TypeError, match="real-valued"):
        TimeSeries(np.arange(6.0) + 1j, t0=0, dt=1)._wosa_lombscargle(f, [[0, 6]])


def test_internal_wosa_stable_low_frequency_and_scale_invariance():
    t = np.arange(6.0)
    y = np.array([3.0, 4.0, 1.0, 5.0, 2.0, 6.0])
    freq = np.array([1e-7, 1e-5, 0.17])
    rss0 = np.dot(y - y.mean(), y - y.mean())
    reference = []
    for frequency in freq:
        phase = 2 * np.pi * frequency * t
        sine = np.sin(phase)
        cos_minus_one = -2 * np.sin(phase / 2) ** 2
        design = np.column_stack(
            (
                np.ones(6),
                sine / np.linalg.norm(sine),
                cos_minus_one / np.linalg.norm(cos_minus_one),
            )
        )
        coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
        assert rank == 3
        residual = y - design @ coef
        reference.append(1 - np.dot(residual, residual) / rss0)
    for scale in (1.0, 1e-170, 1e170):
        actual = (
            TimeSeries(y * scale, t0=0, dt=1)._wosa_lombscargle(freq, [[0, 6]]).value
        )
        np.testing.assert_allclose(actual, reference, rtol=2e-12, atol=2e-13)
    with pytest.raises(ValueError, match="nonfinite phase.*Hz"):
        TimeSeries(y, t0=0, dt=1)._wosa_lombscargle([1e308], [[0, 6]])


def test_internal_wosa_preserves_regular_gaps_at_gps_epoch():
    dt = 1e-7
    y = np.array([2.0, np.nan, 3.0, -1.0, np.nan, 4.0, -0.5, 2.0])
    t = np.arange(y.size) * dt
    freq = np.array([0.033, 0.11, 0.205]) / dt
    keep = np.isfinite(y)
    selected_t, selected_y = t[keep], y[keep]
    selected_t = selected_t - selected_t[0]
    reference = []
    rss0 = np.sum((selected_y - selected_y.mean()) ** 2)
    for frequency in freq:
        phase = 2 * np.pi * frequency * selected_t
        design = np.column_stack(
            (np.ones(keep.sum()), np.sin(phase), np.cos(phase) - 1)
        )
        coef, _, rank, _ = np.linalg.lstsq(design, selected_y, rcond=None)
        assert rank == 3
        reference.append(1 - np.sum((selected_y - design @ coef) ** 2) / rss0)
    series = TimeSeries(y, t0=1_400_000_000.125, dt=dt)
    np.testing.assert_allclose(
        series._wosa_lombscargle(freq, [[0, 8 * dt]]).value,
        reference,
        atol=2e-13,
        rtol=0,
    )


def test_internal_wosa_exact_half_cycle_and_additive_offset():
    y = np.array([3.0, 4.0, 1.0, 5.0, 2.0, 6.0])
    series = TimeSeries(y, t0=0, dt=1)
    with pytest.raises(ValueError, match="rank-deficient.*0.5 Hz"):
        series._wosa_lombscargle([0.5], [[0, 6]])
    freq = np.array([1e-7, 1e-5, 0.17])
    scale = np.spacing(1.0)
    plain = series._wosa_lombscargle(freq, [[0, 6]]).value
    shifted = (
        TimeSeries(1.0 + y * scale, t0=0, dt=1)._wosa_lombscargle(freq, [[0, 6]]).value
    )
    np.testing.assert_allclose(shifted, plain, atol=4e-10, rtol=0)


def test_internal_wosa_rejects_unresolved_extreme_phase():
    y = np.array([3.0, 4.0, 1.0, 5.0, 2.0, 6.0])
    t = np.array([0.0, 0.375, 0.625, 1.125, 1.375, 1.625])
    series = TimeSeries(y, times=t)
    with pytest.raises(ValueError, match="phase resolution.*Hz"):
        series._wosa_lombscargle([2**51 + 0.5], [[0, 2]])
    near_alias = TimeSeries(np.array([3.0, 4.0, 1.0, 5.0, 2.0, 6.0]), t0=0, dt=1)
    with pytest.raises(ValueError, match="phase resolution is insufficient.*Hz"):
        near_alias._wosa_lombscargle([np.nextafter(0.5, 1.0)], [[0, 6]])


def _irregular_series(
    *, seed: int = 0, t_base: float = 0.0, unit: str = "m", amp: float = 1.0
):
    """Sine of ``F_TRUE`` Hz on randomly thinned times with a gap."""
    rng = np.random.default_rng(seed)
    t_full = np.arange(0.0, 40.0, 0.01)
    keep = rng.random(t_full.size) < 0.12
    keep &= ~((t_full > 12.0) & (t_full < 18.0))  # missing interval
    t = t_full[keep] + rng.uniform(-0.002, 0.002, keep.sum())
    t = np.sort(t)
    y = amp * np.sin(2 * np.pi * F_TRUE * t) + 0.1 * amp * rng.standard_normal(t.size)
    ts = TimeSeries(y, times=t + t_base, unit=unit, name="irr", channel="X1:TEST")
    return ts, t, y


# 1. Agreement with astropy -------------------------------------------------


@pytest.mark.parametrize("normalization", ["standard", "model", "log", "psd"])
def test_matches_astropy_direct(normalization):
    ts, t, y = _irregular_series()
    freqs = np.linspace(0.5, 20.0, 400)
    res = ts.lombscargle(freqs, normalization=normalization)
    expected = LombScargle(t, y, normalization=normalization).power(freqs)
    np.testing.assert_allclose(res.value, expected, rtol=1e-9, atol=0)


def test_matches_astropy_nterms2_and_dy():
    ts, t, y = _irregular_series()
    freqs = np.linspace(0.5, 20.0, 300)
    dy = np.full(t.size, 0.2)
    res = ts.lombscargle(freqs, nterms=2, dy=dy)
    expected = LombScargle(t, y, dy, nterms=2).power(freqs)
    np.testing.assert_allclose(res.value, expected, rtol=1e-9, atol=0)


def test_matches_astropy_options_and_autofrequency():
    ts, t, y = _irregular_series()
    res = ts.lombscargle(
        fit_mean=False,
        center_data=False,
        minimum_frequency=1.0,
        maximum_frequency=15.0,
        samples_per_peak=7,
    )
    ls = LombScargle(t, y, fit_mean=False, center_data=False)
    freq = ls.autofrequency(
        samples_per_peak=7, minimum_frequency=1.0, maximum_frequency=15.0
    )
    np.testing.assert_allclose(res.frequencies.value, freq)
    np.testing.assert_allclose(res.value, ls.power(freq), rtol=1e-9, atol=0)


# 2. Irregular sampling: peak recovery ---------------------------------------


def test_irregular_peak_frequency():
    ts, t, _ = _irregular_series()
    T = t[-1] - t[0]
    res = ts.lombscargle(np.linspace(0.5, 30.0, 6000))
    peak = res.frequencies.value[np.argmax(res.value)]
    assert abs(peak - F_TRUE) < 1.0 / T


def test_irregular_result_has_explicit_frequency_axis():
    ts, _, _ = _irregular_series()
    freqs = np.array([1.0, 2.0, 4.5, 9.0])  # not equally spaced
    res = ts.lombscargle(freqs)
    assert isinstance(res, FrequencySeries)
    np.testing.assert_allclose(res.frequencies.value, freqs)
    assert res.frequencies.unit == u.Hz
    assert res.name == "irr"
    assert str(res.channel) == "X1:TEST"


# 3. Regular sampling --------------------------------------------------------


def test_regular_sampling_peak_and_axis():
    fs = 100.0
    t = np.arange(0, 20, 1 / fs)
    ts = TimeSeries(np.sin(2 * np.pi * F_TRUE * t), dt=1 / fs, unit="V", name="reg")
    # Uniform 100 Hz sampling aliases F_TRUE to 200 + F_TRUE Hz, which the
    # default nyquist_factor=5 grid (up to ~250 Hz) reaches; cap at 50 Hz.
    res = ts.lombscargle(maximum_frequency=50.0)
    assert isinstance(res, FrequencySeries)
    peak = res.frequencies.value[np.argmax(res.value)]
    assert abs(peak - F_TRUE) < 1.0 / 20.0
    # equally spaced astropy grid -> f0/df representation
    assert res.df.value > 0
    np.testing.assert_allclose(
        res.frequencies.value, res.f0.value + res.df.value * np.arange(res.size)
    )
    assert res.name == "reg"


def test_regular_explicit_grid_keeps_f0_df():
    ts = TimeSeries(np.sin(np.arange(200) * 0.3), dt=0.1, unit="V")
    res = ts.lombscargle(np.arange(1.0, 5.0, 0.25))
    assert res.f0.value == pytest.approx(1.0)
    assert res.df.value == pytest.approx(0.25)


# 4. Units -------------------------------------------------------------------


def test_units():
    ts, _, _ = _irregular_series(unit="m")
    freqs = np.linspace(1.0, 10.0, 50)
    assert ts.lombscargle(freqs, normalization="psd").unit == u.m**2
    assert (
        ts.lombscargle(freqs, normalization="psd", dy=0.1).unit
        == u.dimensionless_unscaled
    )
    for norm in ("standard", "model", "log"):
        assert (
            ts.lombscargle(freqs, normalization=norm).unit == u.dimensionless_unscaled
        )


def test_dy_quantity_converted_to_series_unit():
    ts, t, y = _irregular_series(unit="m")
    freqs = np.linspace(1.0, 10.0, 50)
    r1 = ts.lombscargle(freqs, dy=0.2 * u.m)
    r2 = ts.lombscargle(freqs, dy=200 * u.mm)
    r3 = ts.lombscargle(freqs, dy=0.2)
    np.testing.assert_allclose(r1.value, r2.value, rtol=1e-12)
    np.testing.assert_allclose(r1.value, r3.value, rtol=1e-12)
    with pytest.raises(ValueError):
        ts.lombscargle(freqs, dy=0.2 * u.s)


def test_frequencies_quantity_units():
    ts, _, _ = _irregular_series()
    r_hz = ts.lombscargle(np.array([1.0, 2.0, 3.0]) * u.Hz)
    r_khz = ts.lombscargle(np.array([0.001, 0.002, 0.003]) * u.kHz)
    r_plain = ts.lombscargle([1.0, 2.0, 3.0])
    np.testing.assert_allclose(r_hz.value, r_khz.value, rtol=1e-12)
    np.testing.assert_allclose(r_hz.value, r_plain.value, rtol=1e-12)
    assert r_khz.frequencies.unit == u.Hz


# 5. Invalid samples ---------------------------------------------------------


def test_nan_samples_are_dropped_with_aligned_dy():
    ts, t, y = _irregular_series()
    rng = np.random.default_rng(3)
    dy = rng.uniform(0.1, 0.3, t.size)
    bad = np.zeros(t.size, dtype=bool)
    bad[[3, 10, 50]] = True
    y_bad = y.copy()
    y_bad[bad[:]] = np.nan
    y_bad[[10]] = np.inf
    ts_bad = TimeSeries(y_bad, times=t, unit="m")
    ts_clean = TimeSeries(y[~bad], times=t[~bad], unit="m")
    freqs = np.linspace(1.0, 15.0, 120)
    r_bad = ts_bad.lombscargle(freqs, dy=dy)
    r_clean = ts_clean.lombscargle(freqs, dy=dy[~bad])
    np.testing.assert_allclose(r_bad.value, r_clean.value, rtol=1e-12)
    # autofrequency also follows the valid samples only
    a_bad = ts_bad.lombscargle(dy=dy)
    a_clean = ts_clean.lombscargle(dy=dy[~bad])
    np.testing.assert_allclose(a_bad.frequencies.value, a_clean.frequencies.value)
    np.testing.assert_allclose(a_bad.value, a_clean.value, rtol=1e-12)


# 6. Invalid input -----------------------------------------------------------


@pytest.mark.parametrize(
    "bad_freqs",
    [[0.0, 1.0], [-1.0, 2.0], [], [np.nan, 1.0], np.ones((2, 2))],
)
def test_invalid_frequencies_raise(bad_freqs):
    ts, _, _ = _irregular_series()
    with pytest.raises(ValueError):
        ts.lombscargle(bad_freqs)


def test_frequencies_with_wrong_unit_raises():
    ts, _, _ = _irregular_series()
    with pytest.raises(ValueError):
        ts.lombscargle([1.0, 2.0] * u.s)


def test_dy_length_mismatch_raises():
    ts, t, _ = _irregular_series()
    with pytest.raises(ValueError):
        ts.lombscargle(np.linspace(1, 5, 10), dy=np.ones(t.size - 1))


def test_nonpositive_dy_raises():
    ts, t, _ = _irregular_series()
    with pytest.raises(ValueError):
        ts.lombscargle(np.linspace(1, 5, 10), dy=np.zeros(t.size))


def test_unknown_normalization_raises():
    ts, _, _ = _irregular_series()
    with pytest.raises(ValueError):
        ts.lombscargle(np.linspace(1, 5, 10), normalization="bogus")


def test_too_few_valid_samples_raises():
    ts = TimeSeries([1.0, np.nan, np.nan], dt=1.0)
    with pytest.raises(ValueError):
        ts.lombscargle([0.1, 0.2])


def test_frequencies_conflicts_with_frequency_limits():
    ts, _, _ = _irregular_series()
    with pytest.raises(ValueError):
        ts.lombscargle([1.0, 2.0], minimum_frequency=1.0)


def test_astropy_nterms_error_is_not_swallowed():
    ts, _, _ = _irregular_series()
    freqs = np.linspace(1.0, 5.0, 10)
    # Astropy: nterms != 1 is only supported with 'chi2' or 'fastchi2'.
    with pytest.raises(ValueError, match="nterms != 1 only supported"):
        ts.lombscargle(freqs, nterms=2, method="cython")


# 7. Scale invariance --------------------------------------------------------


def test_scale_invariance_standard():
    freqs = np.linspace(1.0, 20.0, 200)
    ts1, _, _ = _irregular_series(amp=1.0)
    ts2, _, _ = _irregular_series(amp=1e-21)
    r1 = ts1.lombscargle(freqs, normalization="standard")
    r2 = ts2.lombscargle(freqs, normalization="standard")
    np.testing.assert_allclose(r2.value, r1.value, rtol=1e-8, atol=1e-12)


def test_scale_covariance_psd_without_dy():
    """'psd' power scales as the square of the data (1e-21 -> 1e-42)."""
    freqs = np.linspace(1.0, 20.0, 200)
    ts1, _, _ = _irregular_series(amp=1.0)
    ts2, _, _ = _irregular_series(amp=1e-21)
    r1 = ts1.lombscargle(freqs, normalization="psd")
    r2 = ts2.lombscargle(freqs, normalization="psd")
    np.testing.assert_allclose(r2.value, r1.value * 1e-42, rtol=1e-9, atol=0)


# 8. Large GPS t0 ------------------------------------------------------------


def test_large_gps_time_equals_zero_based():
    ts0, t, y = _irregular_series(t_base=0.0)
    # regular-grid case: t0 = GPS vs 0
    freqs = np.linspace(1.0, 20.0, 200)
    reg0 = TimeSeries(y[:500], t0=0.0, dt=0.02, unit="m")
    regg = TimeSeries(y[:500], t0=1.4e9, dt=0.02, unit="m")
    np.testing.assert_allclose(
        regg.lombscargle(freqs).value, reg0.lombscargle(freqs).value, rtol=1e-9
    )
    # irregular case on an exactly representable offset grid
    tt = np.arange(0, 400) * 0.0625 + np.sin(np.arange(400)) * 0.01
    tt = np.round(tt * 16) / 16  # multiples of 1/16 s: exact in float64 at 1.4e9
    tt = np.unique(tt)
    yy = np.sin(2 * np.pi * 1.7 * tt)
    a = TimeSeries(yy, times=tt, unit="m")
    b = TimeSeries(yy, times=tt + 1.4e9, unit="m")
    np.testing.assert_allclose(
        b.lombscargle(freqs).value, a.lombscargle(freqs).value, rtol=1e-9
    )
    np.testing.assert_allclose(
        b.lombscargle().frequencies.value, a.lombscargle().frequencies.value
    )


# 9. No mutation -------------------------------------------------------------


def test_input_not_modified():
    ts, t, y = _irregular_series()
    y_nan = y.copy()
    y_nan[5] = np.nan
    ts = TimeSeries(y_nan, times=t, unit="m", name="irr")
    values_before = ts.value.copy()
    times_before = ts.times.value.copy()
    dy = np.full(t.size, 0.2)
    dy_before = dy.copy()
    freqs = np.linspace(1.0, 10.0, 30)
    freqs_before = freqs.copy()
    ts.lombscargle(freqs, dy=dy)
    ts.lombscargle(dy=dy)
    np.testing.assert_array_equal(ts.value, values_before)
    np.testing.assert_array_equal(ts.times.value, times_before)
    np.testing.assert_array_equal(dy, dy_before)
    np.testing.assert_array_equal(freqs, freqs_before)
    assert ts.unit == u.m
    assert ts.name == "irr"


# 10. Complex input ----------------------------------------------------------


def test_complex_input_raises_type_error_without_warning():
    import warnings

    ts, t, y = _irregular_series()
    cts = TimeSeries(y + 1j * y, times=t, unit="m")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(TypeError, match="complex"):
            cts.lombscargle(np.linspace(1.0, 5.0, 10))
    # the message points to explicit real-valued alternatives
    with pytest.raises(TypeError, match=r"\.real"):
        cts.lombscargle()


# 11. Frequency axis fidelity (#986 review) -----------------------------------


def _assert_axis_matches(res, expected):
    """Result axis equals the frequencies used, within representation error."""
    got = res.frequencies.value
    assert got.shape == expected.shape
    if res.size > 1:
        df = (expected[-1] - expected[0]) / (expected.size - 1)
        tol = 1e-9 * abs(df)
    else:
        tol = 0.0
    assert np.max(np.abs(got - expected)) <= tol


def test_slightly_nonuniform_grid_gets_explicit_axis():
    ts, _, _ = _irregular_series()
    freqs = np.linspace(1.0, 10.0, 1001)
    df = freqs[1] - freqs[0]
    freqs[500] += 1e-6 * df
    res = ts.lombscargle(freqs)
    np.testing.assert_array_equal(res.frequencies.value, freqs)


def test_linspace_grid_gets_f0_df_axis():
    ts, _, _ = _irregular_series()
    freqs = np.linspace(1.0, 10.0, 1001)
    res = ts.lombscargle(freqs)
    assert res.f0.value == pytest.approx(1.0)
    assert res.df.value == pytest.approx(freqs[1] - freqs[0], rel=1e-12)
    np.testing.assert_allclose(res.frequencies.value, freqs, rtol=1e-12, atol=0)
    _assert_axis_matches(res, freqs)


def test_accumulating_step_error_does_not_drift_the_axis():
    """Every step is within 1e-9 of the first, yet the grid drifts overall."""
    ts, _, _ = _irregular_series()
    n = 5000
    df = 1e-3
    steps = np.full(n - 1, df * (1.0 + 5e-10))
    steps[0] = df
    freqs = 1.0 + np.concatenate([[0.0], np.cumsum(steps)])
    res = ts.lombscargle(freqs)
    _assert_axis_matches(res, freqs)


@pytest.mark.parametrize("kind", ["auto", "explicit"])
def test_result_axis_always_matches_frequencies_used(kind):
    ts, t, y = _irregular_series()
    if kind == "auto":
        res = ts.lombscargle(samples_per_peak=10)
        expected = LombScargle(t, y).autofrequency(samples_per_peak=10)
    else:
        expected = np.geomspace(0.5, 20.0, 700)  # not equally spaced
        res = ts.lombscargle(expected)
    _assert_axis_matches(res, np.asarray(expected))


# 12. Explicit, equally spaced times with a nonzero origin --------------------
# Characterization test: passes before and after the review; it pins that the
# time origin (here 100 s) does not change the result.


@pytest.mark.parametrize("nterms", [1, 2])
def test_explicit_regular_times_with_nonzero_origin_match_astropy(nterms):
    n, dt = 500, 0.02  # 50 Hz sampling, Nyquist 25 Hz
    times = 100.0 + np.arange(n) * dt
    rng = np.random.default_rng(11)
    y = np.sin(2 * np.pi * 3.1 * times) + 0.2 * rng.standard_normal(n)
    ts = TimeSeries(y, times=times, unit="m")
    # The grid avoids 12.5 Hz, whose second harmonic sits exactly at Nyquist
    # where the nterms=2 design matrix is singular and not shift invariant.
    freqs = np.linspace(0.53, 19.9, 300)
    # Exact (non-FFT) methods: 'fast' is approximate and only shift invariant
    # to its own tolerance.
    method = "chi2" if nterms > 1 else "cython"
    res = ts.lombscargle(freqs, nterms=nterms, method=method)
    expected = LombScargle(times, y, nterms=nterms).power(freqs, method=method)
    # Standard-normalized power is O(1); atol absorbs ~1e-11 cancellation
    # error that astropy itself incurs on the unshifted times.
    np.testing.assert_allclose(res.value, expected, rtol=1e-9, atol=1e-10)
