"""Scientific checks for the selected-band Fourier transform."""

import warnings

import numpy as np
import pytest
from astropy import units as u

from gwexpy.timeseries import TimeSeries


@pytest.mark.parametrize("n", [63, 64, 65, 66])
def test_zoom_fft_matches_direct_dft_for_dense_grid(n):
    sample_rate = 64.0
    dt = 1 / sample_rate
    t0 = 1234567890.25
    index = np.arange(n)
    values = 2.5 * np.cos(2 * np.pi * 7 * index / n + 0.37) + 0.2
    series = TimeSeries(
        values,
        dt=dt,
        t0=t0,
        unit="m",
        name="test",
        channel="H1:TEST",
    )
    frequencies = np.linspace(3.0, 12.0, 101)

    result = series.zoom_fft(3 * u.Hz, 12 * u.Hz, m=101, endpoint=True)
    direct = (
        np.exp(-2j * np.pi * frequencies[:, None] * index[None, :] * dt) @ values / n
    )
    # Follow default GWpy FFT scaling: DC is unique and all other positive
    # frequencies, including even-length Nyquist, are doubled.
    scale = np.full(frequencies.shape, 2.0)
    scale[np.isclose(frequencies, 0)] = 1.0

    np.testing.assert_allclose(result.value, direct * scale, atol=2e-12)
    np.testing.assert_allclose(result.frequencies.to_value(u.Hz), frequencies)
    assert result.unit == u.m
    assert result.epoch == series.epoch
    assert result.name == series.name
    assert result.channel == series.channel
    assert result.time_reference == series.time_reference


@pytest.mark.parametrize("n", [64, 65])
def test_zoom_fft_on_fft_bins_matches_existing_fft(n):
    sample_rate = 128.0
    rng = np.random.default_rng(n)
    series = TimeSeries(rng.normal(size=n), dt=1 / sample_rate, t0=1000, unit="strain")
    fft = series.fft()
    frequencies = fft.frequencies.to_value(u.Hz)

    result = series.zoom_fft(
        frequencies[0] * u.Hz,
        frequencies[-1] * u.Hz,
        m=len(frequencies),
        endpoint=True,
    )

    np.testing.assert_allclose(result.value, fft.value, atol=2e-14)
    np.testing.assert_allclose(result.frequencies, fft.frequencies)


def test_zoom_fft_accepts_named_limits_with_non_hz_quantity():
    series = TimeSeries(np.arange(64, dtype=float), sample_rate=64)

    named = series.zoom_fft(flow=0.004 * u.kHz, fhigh=12 * u.Hz, m=8)
    positional = series.zoom_fft(4 * u.Hz, 12 * u.Hz, m=8)

    np.testing.assert_allclose(named.frequencies, positional.frequencies)
    np.testing.assert_allclose(named.value, positional.value)
    np.testing.assert_allclose(named.frequencies.to_value(u.Hz), 4 + np.arange(8))


@pytest.mark.parametrize(
    ("flow", "fhigh", "m", "match"),
    [
        (0.0, 4.0, 0, "m must be a positive integer"),
        (-1.0, 4.0, 10, "flow must be non-negative"),
        (0.0, 33.0, 10, "fhigh must not exceed the Nyquist"),
        (4.0, 2.0, 10, "fhigh must be greater than flow"),
        (0.0, 4.0, 1, "endpoint=True requires m >= 2"),
    ],
)
def test_zoom_fft_rejects_invalid_band_or_grid(flow, fhigh, m, match):
    series = TimeSeries(np.ones(64), sample_rate=64)
    with pytest.raises(ValueError, match=match):
        series.zoom_fft(flow * u.Hz, fhigh * u.Hz, m=m, endpoint=(m == 1))


def test_zoom_fft_requires_regular_sampling():
    series = TimeSeries(np.ones(64), times=np.arange(64) ** 1.01)
    with pytest.raises(ValueError):
        series.zoom_fft(1 * u.Hz, 2 * u.Hz, m=10)


def test_zoom_fft_requires_both_limits_and_real_data():
    series = TimeSeries(np.ones(64), sample_rate=64)
    with pytest.raises(TypeError, match="fhigh"):
        series.zoom_fft(1 * u.Hz, m=10)
    with pytest.raises(TypeError, match="real numeric data"):
        TimeSeries(np.ones(64, dtype=complex), sample_rate=64).zoom_fft(
            1 * u.Hz, 2 * u.Hz, m=10
        )


def test_zoom_fft_default_grid_matches_scipy_endpoint_convention():
    series = TimeSeries(np.ones(64), sample_rate=64)
    result = series.zoom_fft(4 * u.Hz, 12 * u.Hz, m=8)
    np.testing.assert_allclose(result.frequencies.to_value(u.Hz), 4 + np.arange(8))


def test_zoom_fft_warns_once_when_dropping_uncertainty():
    series = TimeSeries(np.arange(64, dtype=float), sample_rate=64, unit="m")
    series._set_uncertainty(lower=series.copy(), upper=series.copy())

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = series.zoom_fft(1 * u.Hz, 8 * u.Hz, m=32)

    uncertainty_warnings = [
        warning for warning in caught if "Uncertainty metadata" in str(warning.message)
    ]
    assert len(uncertainty_warnings) == 1
    assert "zoom_fft" in str(uncertainty_warnings[0].message)
    assert series._has_uncertainty()
    assert not result._has_uncertainty()


def test_zoom_fft_rejects_object_dtype_before_scipy():
    values = np.array([complex(index, 1) for index in range(64)], dtype=object)
    series = TimeSeries(values, sample_rate=64)
    assert series.value.dtype.kind == "O"

    with pytest.raises(TypeError, match="real numeric data"):
        series.zoom_fft(1 * u.Hz, 8 * u.Hz, m=32)


@pytest.mark.parametrize(
    "dtype", [np.bool_, np.int16, np.float16, np.float32, np.float64, np.longdouble]
)
def test_zoom_fft_accepts_real_numeric_dtypes(dtype):
    values = (np.arange(64) % 2).astype(dtype)
    series = TimeSeries(values, sample_rate=64)

    result = series.zoom_fft(1 * u.Hz, 8 * u.Hz, m=32)

    assert np.all(np.isfinite(result.value))


def test_zoom_fft_propagates_nan_samples_like_fft():
    values = np.ones(64)
    values[10] = np.nan
    series = TimeSeries(values, sample_rate=64)

    zoom = series.zoom_fft(1 * u.Hz, 8 * u.Hz, m=32)
    standard = series.fft()

    assert np.all(np.isnan(zoom.value))
    assert np.all(np.isnan(standard.value))


def test_zoom_fft_rejects_empty_input_explicitly():
    series = TimeSeries([], sample_rate=64)
    with pytest.raises(ValueError, match="at least one sample"):
        series.zoom_fft(1 * u.Hz, 8 * u.Hz)


def test_zoom_fft_half_open_grid_stays_finite_for_large_hz_values():
    series = TimeSeries(np.arange(8, dtype=float), dt=1e-308)

    result = series.zoom_fft(1e307, 5e307, m=8, endpoint=False)

    expected = 1e307 + np.arange(8) * (4e307 / 8)
    frequencies = result.frequencies.to_value(u.Hz)
    assert np.all(np.isfinite(frequencies))
    assert np.all(np.diff(frequencies) > 0)
    np.testing.assert_allclose(frequencies, expected, rtol=1e-15)


def test_zoom_fft_rejects_unrepresentable_sample_rate():
    series = TimeSeries(np.arange(8, dtype=float), dt=1e-309)

    with pytest.warns(RuntimeWarning, match="overflow"):
        with pytest.raises(ValueError, match="finite, positive sample rate"):
            series.zoom_fft(1e308, 1.1e308, m=8)


def test_zoom_fft_rejects_unrepresentable_frequency_spacing():
    series = TimeSeries(np.arange(8, dtype=float), dt=1e-18)

    with pytest.raises(ValueError, match="strictly increasing"):
        series.zoom_fft(1e16, 1e16 + 2, m=8, endpoint=False)


@pytest.mark.parametrize(
    "t0",
    [0.0, 10.0, 1000.0, 1000.125, 1000.000000001, 1234567890.25],
    ids=["zero", "ten", "gps1000", "gps1000-frac", "gps1000-1ns", "large-frac"],
)
def test_zoom_fft_retains_epoch_for_absolute_t0(t0):
    series = TimeSeries(np.arange(64, dtype=float), dt=1 / 64, t0=t0, unit="m")

    result = series.zoom_fft(1 * u.Hz, 8 * u.Hz, m=8)

    # Compare against the source's public epoch projection, which is the
    # contract for near-nanosecond values (pure float t0 has ~ns rounding).
    assert result.epoch == series.epoch
    assert result.time_reference == series.time_reference == "absolute"


@pytest.mark.parametrize("origin", [0.0, 10.0, 1000.0, 1000.125])
def test_zoom_fft_retains_epoch_for_explicit_times(origin):
    times = origin + np.arange(64) / 64
    series = TimeSeries(np.arange(64, dtype=float), times=times, unit="m")

    result = series.zoom_fft(1 * u.Hz, 8 * u.Hz, m=8)

    assert result.epoch == series.epoch
    assert result.time_reference == series.time_reference == "absolute"


def test_zoom_fft_retains_relative_epoch():
    series = TimeSeries(np.arange(64, dtype=float), dt=1 / 64, t0=None, unit="m")
    assert series.time_reference == "relative"

    result = series.zoom_fft(1 * u.Hz, 8 * u.Hz, m=8)

    assert result.epoch == series.epoch
    assert result.time_reference == "relative"


def test_zoom_fft_retains_nonzero_shifted_relative_epoch():
    times = 10.0 + np.arange(64) / 64
    series = TimeSeries(np.arange(64, dtype=float), times=times, t0=None, unit="m")
    assert series.time_reference == "relative"
    assert float(series.t0.to_value(u.s)) == 10.0

    result = series.zoom_fft(1 * u.Hz, 8 * u.Hz, m=8)

    assert result.epoch == series.epoch
    assert result.time_reference == "relative"


def test_zoom_fft_retains_epoch_for_t0_ns_near_nanosecond():
    series = TimeSeries(
        np.arange(64, dtype=float), dt=1 / 64, t0_ns=1_000_000_000_001, unit="m"
    )

    result = series.zoom_fft(1 * u.Hz, 8 * u.Hz, m=8)

    assert result.epoch == series.epoch
    assert result.time_reference == series.time_reference == "absolute"


def test_zoom_fft_shifted_signals_have_equal_values_and_grid():
    values = np.sin(np.arange(64) * 0.3) + 0.2 * np.cos(np.arange(64) * 1.1)
    origins = [
        TimeSeries(values, dt=1 / 64, t0=0.0, unit="m"),
        TimeSeries(values, dt=1 / 64, t0=1000.0, unit="m"),
        TimeSeries(values, dt=1 / 64, t0=1000.125, unit="m"),
        TimeSeries(values, times=10.0 + np.arange(64) / 64, t0=None, unit="m"),
    ]
    expected_refs = ["absolute", "absolute", "absolute", "relative"]

    results = [series.zoom_fft(1 * u.Hz, 8 * u.Hz, m=16) for series in origins]

    for series, result, ref in zip(origins, results, expected_refs, strict=True):
        assert result.epoch == series.epoch
        assert result.time_reference == ref
        np.testing.assert_array_equal(result.value, results[0].value)
        np.testing.assert_array_equal(
            result.frequencies.to_value(u.Hz), results[0].frequencies.to_value(u.Hz)
        )
