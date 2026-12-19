import warnings
from decimal import Decimal

import numpy as np
import pytest
import scipy.signal as sps
from astropy import units as u

from gwexpy.frequencyseries import FrequencySeries
from gwexpy.time._reference import (
    TIME_REFERENCE_ABSOLUTE,
    TIME_REFERENCE_RELATIVE,
)
from gwexpy.timeseries import TimeSeries


class TestLaplace:
    @pytest.fixture
    def exp_decay(self):
        # x(t) = exp(-a * t)
        # L(s) = 1 / (s + a)
        dt = 0.01
        t = np.arange(0, 10.0, dt)
        a = 2.0
        data = np.exp(-a * t)
        return TimeSeries(data, t0=0, dt=dt, unit="V", name="decay"), a

    def test_laplace_basic(self, exp_decay):
        ts, a = exp_decay
        sigma = 0.0

        # Calculate Laplace (Fourier mode since sigma=0) at f=0
        # Expected: integral_0^10 exp(-2t) dt = [-1/2 exp(-2t)]_0^10
        # = 0.5 * (1 - exp(-20)) approx 0.5

        frequencies = np.array([0.0]) * u.Hz
        fs = ts.laplace(sigma=sigma, frequencies=frequencies, normalize="integral")

        assert isinstance(fs, FrequencySeries)
        assert len(fs) == 1
        assert fs.unit == u.V * u.s
        assert np.isclose(fs.value[0].real, 0.5, atol=1e-2)
        assert hasattr(fs, "laplace_sigma")
        assert fs.laplace_sigma == 0.0

    def test_laplace_sigma(self, exp_decay):
        ts, a = exp_decay
        # Use sigma which cancels decay? No, s = sigma + iw
        # L(s) = integral x(t) exp(-s t) dt
        # If sigma = -1, then exp(-2t) * exp(-(-1)t) = exp(-t)
        # Integ exp(-t) from 0 to 10 = 1 - exp(-10) approx 1.0

        fs = ts.laplace(sigma=-1.0, frequencies=[0], normalize="integral")
        assert np.isclose(fs.value[0].real, 1.0, atol=1e-2)

    def test_laplace_default_freqs(self, exp_decay):
        ts, _ = exp_decay
        fs = ts.laplace()
        # Should match rfftfreq length
        n = len(ts)
        expected_len = n // 2 + 1
        assert len(fs) == expected_len
        assert fs.frequencies[0].value == 0

    def test_chunking(self, exp_decay):
        ts, _ = exp_decay
        frequencies = np.linspace(0, 10, 100) * u.Hz

        # All at once
        fs1 = ts.laplace(frequencies=frequencies)

        # Chunked
        fs2 = ts.laplace(frequencies=frequencies, chunk_size=10)

        assert np.allclose(fs1.value, fs2.value)

    def test_window_detrend(self, exp_decay):
        ts, _ = exp_decay
        # Just check it runs without error
        fs = ts.laplace(window="hann", detrend=True)
        assert len(fs) > 0

    def test_cropping(self, exp_decay):
        ts, _ = exp_decay
        # Crop 0 to 1 sec
        fs = ts.laplace(
            t_start=0 * u.s, t_stop=1 * u.s, frequencies=[0], normalize="integral"
        )

        # Integral exp(-2t) from 0 to 1 = 0.5 * (1 - exp(-2))
        expected = 0.5 * (1 - np.exp(-2))
        assert np.isclose(fs.value[0].real, expected, atol=1e-2)


# ---------------------------------------------------------------------------
# #1114: default-grid finite-real FFT route with existing fallbacks (v0.3.0)
# ---------------------------------------------------------------------------

_DT = 1.0 / 128.0
_EPS64 = np.finfo(np.float64).eps


def _weighted(data, *, dt=_DT, sigma=0.0, window=None, detrend=False):
    """Replicate prep+decay in float64 for scale-aware tolerances."""
    x = (
        np.asarray(data, dtype=np.float64).copy()
        if np.iscomplexobj(data)
        else np.array(data, copy=True)
    )
    # Keep float32 window rounding of the real prep: caller passes the
    # already-prepared-equivalent samples (see _parity_case), so only the
    # detrend/window/decay order matters here for an L1 estimate.
    if detrend:
        x = sps.detrend(x, type="linear")
    if window is not None:
        if isinstance(window, (str, tuple)):
            win = sps.get_window(window, len(x))
        else:
            win = np.asarray(window)
        x = x * win
    tau = np.arange(len(x)) * dt
    return x * np.exp(-sigma * tau)


def _assert_close_scale_aware(
    actual, reference, weighted, coeff, out_dtype=np.complex128
):
    actual = np.asarray(actual)
    reference = np.asarray(reference)
    assert actual.shape == reference.shape
    assert actual.dtype == np.dtype(out_dtype)
    n = len(weighted)
    l1 = float(np.sum(np.abs(weighted))) if n else 0.0
    # Direct-sum phase rounding: 32 * eps64 * N * L1 * |coeff| (plan supplement).
    atol = 32.0 * _EPS64 * n * l1 * abs(coeff)
    rtol = 16.0 * _EPS64
    if np.dtype(out_dtype) == np.dtype(np.complex64):
        # complex64 result is the float64 value cast after normalisation.
        atol += np.finfo(np.float32).eps * max(1.0, float(np.max(np.abs(reference))))
        rtol = max(rtol, 4.0 * np.finfo(np.float32).eps)
    err = np.abs(actual - reference)
    tol = atol + rtol * np.abs(reference)
    assert np.all(err <= tol), (
        f"max err {err.max() if err.size else 0} > scale-aware tol {tol.max() if tol.size else 0}"
    )


def _coeff(normalize, n, dt=_DT):
    return dt if normalize == "integral" else 1.0 / n


@pytest.mark.parametrize("n", [127, 128, 511, 512])
@pytest.mark.parametrize("sigma", [0.0, 0.2, -0.2])
@pytest.mark.parametrize("normalize", ["integral", "mean"])
def test_default_grid_parity_with_explicit_direct(n, sigma, normalize):
    rng = np.random.default_rng(111420261214 + n)
    data = rng.standard_normal(n)
    ts = TimeSeries(data, dt=_DT, unit="V", name="sig", channel="ch")
    before = ts.value.copy()
    fs = ts.laplace(sigma=sigma, normalize=normalize)
    ref = ts.laplace(
        sigma=sigma,
        frequencies=np.fft.rfftfreq(n, d=_DT) * u.Hz,
        normalize=normalize,
    )
    w = _weighted(data, sigma=sigma)
    _assert_close_scale_aware(fs.value, ref.value, w, _coeff(normalize, n))
    # metadata / coordinates
    assert fs.dtype == ref.dtype == np.dtype(np.complex128)
    np.testing.assert_array_equal(fs.frequencies.value, np.fft.rfftfreq(n, d=_DT))
    assert fs.unit == u.V * (u.s if normalize == "integral" else 1)
    assert fs.name == "sig_laplace"
    assert fs.channel.name == "ch"
    assert fs.laplace_sigma == sigma
    assert fs.epoch.gps == ts.epoch.gps
    np.testing.assert_array_equal(ts.value, before)


@pytest.mark.parametrize(
    "window,detrend", [(None, False), ("hann", False), (None, True), ("hann", True)]
)
def test_default_grid_window_detrend_parity(window, detrend):
    n = 128
    rng = np.random.default_rng(7)
    data = rng.standard_normal(n)
    ts = TimeSeries(data, dt=_DT, unit="V")
    fs = ts.laplace(sigma=0.2, window=window, detrend=detrend)
    ref = ts.laplace(
        sigma=0.2,
        frequencies=np.fft.rfftfreq(n, d=_DT) * u.Hz,
        window=window,
        detrend=detrend,
    )
    w = _weighted(data, sigma=0.2, window=window, detrend=detrend)
    _assert_close_scale_aware(fs.value, ref.value, w, _DT)


def test_default_grid_array_window_and_subinterval_phase():
    n = 512
    rng = np.random.default_rng(11)
    data = rng.standard_normal(n)
    win = np.hanning(n - 4)
    ts = TimeSeries(data, dt=_DT, unit="V", t0=1234567890.125)
    # t_start/t_stop are offsets (seconds) from the series start; phase and
    # decay restart at the sliced start, the public epoch stays the input's.
    slice_data = data[2:-2]
    fs = ts.laplace(
        sigma=-0.2, window=win, t_start=2 * _DT * u.s, t_stop=(n - 2) * _DT * u.s
    )
    ref = ts.laplace(
        sigma=-0.2,
        frequencies=np.fft.rfftfreq(len(slice_data), d=_DT) * u.Hz,
        window=win,
        t_start=2 * _DT * u.s,
        t_stop=(n - 2) * _DT * u.s,
    )
    w = _weighted(slice_data, sigma=-0.2, window=win)
    _assert_close_scale_aware(fs.value, ref.value, w, _DT)
    assert float(fs.epoch.gps) == float(ts.epoch.gps)
    assert len(fs) == len(slice_data) // 2 + 1


def test_default_grid_dc_nyquist_and_odd_impulse_analytic():
    # DC: plain sum; even Nyquist: alternating sum.
    n = 128
    data = np.full(n, 2.0)
    ts = TimeSeries(data, dt=_DT, unit="V")
    fs = ts.laplace(sigma=0.0, normalize="integral")
    assert fs.value[0] == np.complex128(2.0 * n * _DT)
    alt = np.where(np.arange(n) % 2, -1.0, 1.0)
    ts_alt = TimeSeries(alt, dt=_DT, unit="V")
    fs_alt = ts_alt.laplace(sigma=0.0, normalize="mean")
    np.testing.assert_allclose(fs_alt.value[-1], 1.0 + 0j, atol=1e-12, rtol=0)
    # Odd n, impulse at position 1: last bin has nonzero imaginary part.
    m = 127
    imp = np.zeros(m)
    imp[1] = 3.0
    ts_imp = TimeSeries(imp, dt=_DT, unit="V")
    fs_imp = ts_imp.laplace(sigma=0.2, normalize="integral")
    f_last = np.fft.rfftfreq(m, d=_DT)[-1]
    expected = 3.0 * np.exp(-0.2 * _DT) * np.exp(-2j * np.pi * f_last * _DT) * _DT
    np.testing.assert_allclose(fs_imp.value[-1], expected, rtol=1e-12, atol=1e-15)


def test_default_grid_float32_and_complex64_output():
    n = 256
    rng = np.random.default_rng(3)
    data32 = rng.standard_normal(n).astype(np.float32)
    ts = TimeSeries(data32, dt=_DT, unit="V")
    fs = ts.laplace(sigma=0.1)
    ref = ts.laplace(sigma=0.1, frequencies=np.fft.rfftfreq(n, d=_DT) * u.Hz)
    assert fs.value.dtype == np.dtype(np.complex128)  # result_type(float32, complex128)
    w = _weighted(data32, sigma=0.1)
    _assert_close_scale_aware(fs.value, ref.value, w, _DT)
    # Explicit complex64 output: cast after normalisation in both routes.
    fs64 = ts.laplace(sigma=0.1, dtype=np.complex64)
    ref64 = ts.laplace(
        sigma=0.1, frequencies=np.fft.rfftfreq(n, d=_DT) * u.Hz, dtype=np.complex64
    )
    assert fs64.value.dtype == np.dtype(np.complex64)
    _assert_close_scale_aware(fs64.value, ref64.value, w, _DT, out_dtype=np.complex64)


def test_explicit_frequencies_and_chunk_keep_direct_route(monkeypatch):
    calls = []
    orig_rfft = np.fft.rfft

    def counting(*a, **k):
        calls.append(1)
        return orig_rfft(*a, **k)

    n = 128
    rng = np.random.default_rng(5)
    ts = TimeSeries(rng.standard_normal(n), dt=_DT, unit="V")
    default_freqs = np.fft.rfftfreq(n, d=_DT)
    monkeypatch.setattr(np.fft, "rfft", counting)
    # Explicit frequencies, even numerically equal to the default grid: direct.
    ts.laplace(frequencies=default_freqs * u.Hz)
    assert calls == []
    # Explicit chunk_size: direct.
    ts.laplace(chunk_size=8)
    assert calls == []
    # Default grid + default chunk: FFT route must be taken.
    ts.laplace()
    assert len(calls) >= 1


def test_complex_and_nonfinite_keep_direct_route_exact(monkeypatch):
    calls = []
    orig_rfft = np.fft.rfft

    def counting(*a, **k):
        calls.append(1)
        return orig_rfft(*a, **k)

    n = 128
    rng = np.random.default_rng(9)
    cx = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    ts_cx = TimeSeries(cx.astype(np.complex128), dt=_DT, unit="V")
    monkeypatch.setattr(np.fft, "rfft", counting)
    got = ts_cx.laplace(sigma=0.2)
    assert calls == []
    ref = ts_cx.laplace(sigma=0.2, frequencies=np.fft.rfftfreq(n, d=_DT) * u.Hz)
    np.testing.assert_array_equal(got.value, ref.value)

    calls.clear()
    for detrend in (False, True):
        bad = rng.standard_normal(n)
        bad[3] = np.inf
        bad[10] = np.nan
        ts_bad = TimeSeries(bad, dt=_DT, unit="V")
        if detrend:
            # Shared prep (scipy detrend) rejects non-finite input before
            # either route; both routes must keep that behaviour.
            with pytest.raises(ValueError, match="inf|NaN"):
                ts_bad.laplace(detrend=True)
            with pytest.raises(ValueError, match="inf|NaN"):
                ts_bad.laplace(
                    detrend=True, frequencies=np.fft.rfftfreq(n, d=_DT) * u.Hz
                )
            assert calls == []
            continue
        with np.errstate(all="ignore"):
            got = ts_bad.laplace(detrend=detrend)
            ref = ts_bad.laplace(
                detrend=detrend, frequencies=np.fft.rfftfreq(n, d=_DT) * u.Hz
            )
        assert calls == []
        np.testing.assert_array_equal(np.isfinite(got.value), np.isfinite(ref.value))
        np.testing.assert_array_equal(got.value, ref.value)


def test_huge_amplitude_falls_back_to_direct_exact():
    n = 128
    data = np.full(n, 1e308)
    ts = TimeSeries(data, dt=_DT, unit="V")
    with np.errstate(all="ignore"):
        got = ts.laplace(sigma=0.0)
        ref = ts.laplace(frequencies=np.fft.rfftfreq(n, d=_DT) * u.Hz)
    np.testing.assert_array_equal(got.value, ref.value)


def test_negative_sigma_exponent_guard_boundary():
    # n=129, dt=1/128 -> tau_max == 1 s, so exponent == -sigma exactly.
    n = 129
    ts = TimeSeries(np.ones(n), dt=_DT, unit="V")
    fs = ts.laplace(sigma=-700.0)  # exponent exactly 700: guard passes
    assert len(fs) == n // 2 + 1
    too_far = np.nextafter(-700.0, -np.inf)
    with pytest.raises(ValueError, match="overflow"):
        ts.laplace(sigma=too_far)
    with pytest.raises(ValueError, match="overflow"):
        ts.laplace(sigma=too_far, frequencies=np.array([0.0]) * u.Hz)


def test_chunk_size_zero_keeps_existing_error():
    ts = TimeSeries(np.ones(16), dt=_DT, unit="V")
    with pytest.raises(ValueError):
        ts.laplace(chunk_size=0)


@pytest.mark.parametrize(
    ("kind", "expected_state", "expected_epoch"),
    [
        ("relative", TIME_REFERENCE_RELATIVE, None),
        ("absolute_zero", TIME_REFERENCE_ABSOLUTE, 0.0),
        ("absolute_gps", TIME_REFERENCE_ABSOLUTE, 1234567890.125),
    ],
)
def test_default_fft_route_inherits_time_reference(
    kind, expected_state, expected_epoch
):
    kw = {"t0": None} if kind == "relative" else {"t0": expected_epoch}
    rng = np.random.default_rng(2)
    ts = TimeSeries(rng.standard_normal(256), sample_rate=128.0, unit="V", **kw)
    fs = ts.laplace()  # default-grid FFT route
    assert fs.time_reference == expected_state
    assert float(fs.epoch.gps) == float(ts.epoch.gps)
    if expected_epoch is not None:
        assert abs(float(fs.epoch.gps) - expected_epoch) <= 16 * np.spacing(
            expected_epoch or 1.0
        )


@pytest.mark.parametrize(
    "epoch_ns",
    [
        0,
        100_000_000_000,
        101_000_000_000,
        100_125_000_000,
        1_700_000_000_123_456_789,
        1_234_567_890_123_456_789,
    ],
)
def test_laplace_preserves_exact_source_epoch_and_transform(epoch_ns):
    values = np.sin(np.arange(128) * 0.17) + 0.02 * np.arange(128)
    kwargs = {"sigma": 0.1, "window": "hann", "detrend": True}
    ts = TimeSeries(
        values,
        t0_ns=epoch_ns,
        dt=0.01,
        unit=u.V,
        name="epoch_probe",
        channel="H1:TEST",
    )
    reference = TimeSeries(
        values,
        t0_ns=0,
        dt=0.01,
        unit=u.V,
        name="epoch_probe",
        channel="H1:TEST",
    )

    default = ts.laplace(**kwargs)  # default-grid FFT route
    explicit = ts.laplace(frequencies=default.frequencies, **kwargs)
    reference_default = reference.laplace(**kwargs)
    reference_explicit = reference.laplace(
        frequencies=reference_default.frequencies, **kwargs
    )

    expected_stored_epoch = Decimal(epoch_ns).scaleb(-9)
    assert default._epoch == explicit._epoch == expected_stored_epoch
    assert default.time_reference == explicit.time_reference == "absolute"
    assert np.array_equal(default.frequencies.value, explicit.frequencies.value)
    assert np.array_equal(
        default.frequencies.value, reference_default.frequencies.value
    )
    assert np.array_equal(
        explicit.frequencies.value, reference_explicit.frequencies.value
    )
    for result, reference_result in (
        (default, reference_default),
        (explicit, reference_explicit),
    ):
        np.testing.assert_allclose(
            result.value, reference_result.value, rtol=1e-12, atol=1e-12
        )
        assert result.unit == u.V * u.s
        assert result.name == "epoch_probe_laplace"
        assert str(result.channel) == "H1:TEST"
        assert result.laplace_sigma == 0.1


def test_laplace_preserves_shifted_relative_epoch():
    values = np.sin(np.arange(128) * 0.17) + 0.02 * np.arange(128)
    source = TimeSeries(
        values,
        t0=None,
        dt=0.01,
        unit=u.V,
        name="relative_probe",
        channel="L1:TEST",
    )
    ts = source[10:]
    kwargs = {"sigma": 0.1, "window": "hann", "detrend": True}
    assert ts.t0_gps_ns == 100_000_000

    default = ts.laplace(**kwargs)
    explicit = ts.laplace(frequencies=default.frequencies, **kwargs)
    expected_stored_epoch = Decimal(ts.t0_gps_ns).scaleb(-9)

    assert default.time_reference == explicit.time_reference == "relative"
    assert default._epoch == explicit._epoch == expected_stored_epoch
    assert np.array_equal(default.frequencies.value, explicit.frequencies.value)
    np.testing.assert_allclose(default.value, explicit.value, rtol=1e-12, atol=1e-12)
    for result in (default, explicit):
        assert result.unit == u.V * u.s
        assert result.name == "relative_probe_laplace"
        assert str(result.channel) == "L1:TEST"
        assert result.laplace_sigma == 0.1


# ---------------------------------------------------------------------------
# #1114 independent-review HIGH: N*dt overflow collapses the rfftfreq grid
# ---------------------------------------------------------------------------


def test_huge_dt_overflowing_duration_keeps_direct_route():
    dt = 5e307
    # Times stay finite, but N*dt overflows float64, so rfftfreq returns a
    # zero-step grid [0, 0, 0].  The old direct route therefore returns
    # sum(data)/N on every bin; the FFT route must not be taken.
    times = np.array([0.0, dt, 2.0 * dt, 3.0 * dt]) * u.s
    ts = TimeSeries(np.array([0.0, 1.0, 0.0, 0.0]), times=times, unit="V")
    assert ts.is_regular
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        got = ts.laplace(sigma=0.0, normalize="mean")
    # Exactly one overflow warning: rfftfreq's internal N*dt multiply.
    # The eligibility comparison itself must not add another.
    assert len(rec) == 1
    assert "overflow" in str(rec[0].message)
    with np.errstate(all="ignore"):
        ref = ts.laplace(
            sigma=0.0,
            normalize="mean",
            frequencies=np.fft.rfftfreq(4, d=dt) * u.Hz,
        )
    np.testing.assert_array_equal(got.value, ref.value)
    np.testing.assert_array_equal(got.value, np.full(3, 0.25 + 0j))
    np.testing.assert_array_equal(got.frequencies.value, np.zeros(3))


def test_negative_chunk_size_keeps_zero_output():
    # Existing behaviour (agreed plan): a negative explicit chunk_size makes
    # range() empty, so the direct route returns zeros of the grid length.
    ts = TimeSeries(np.ones(16), dt=_DT, unit="V")
    fs = ts.laplace(chunk_size=-1)
    assert len(fs) == 9
    np.testing.assert_array_equal(fs.value, np.zeros(9, dtype=np.complex128))
    fs_explicit = ts.laplace(
        frequencies=np.fft.rfftfreq(16, d=_DT) * u.Hz, chunk_size=-5
    )
    np.testing.assert_array_equal(fs_explicit.value, fs.value)


def _warning_signatures(call):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = call()
    return out, [(w.category.__name__, str(w.message)) for w in rec]


@pytest.mark.parametrize("detrend", [False, True])
def test_nonfinite_input_warnings_and_mask_match_explicit_direct(detrend):
    n = 128
    rng = np.random.default_rng(9)
    bad = rng.standard_normal(n)
    bad[3] = np.inf
    bad[10] = np.nan
    ts = TimeSeries(bad, dt=_DT, unit="V")
    grid = np.fft.rfftfreq(n, d=_DT) * u.Hz
    if detrend:
        # Shared prep rejects non-finite input before either route.
        with pytest.raises(ValueError, match="inf|NaN"):
            ts.laplace(detrend=True)
        with pytest.raises(ValueError, match="inf|NaN"):
            ts.laplace(detrend=True, frequencies=grid)
        return
    got, got_warn = _warning_signatures(lambda: ts.laplace(sigma=0.2, detrend=False))
    ref, ref_warn = _warning_signatures(
        lambda: ts.laplace(sigma=0.2, detrend=False, frequencies=grid)
    )
    assert got_warn == ref_warn
    np.testing.assert_array_equal(np.isfinite(got.value), np.isfinite(ref.value))
    np.testing.assert_array_equal(got.value, ref.value)
