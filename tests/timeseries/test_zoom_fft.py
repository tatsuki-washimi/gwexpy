"""Scientific checks for the selected-band Fourier transform."""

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

    result = series.zoom_fft((3 * u.Hz, 12 * u.Hz), m=101, endpoint=True)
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
        (frequencies[0] * u.Hz, frequencies[-1] * u.Hz),
        m=len(frequencies),
        endpoint=True,
    )

    np.testing.assert_allclose(result.value, fft.value, atol=2e-14)
    np.testing.assert_allclose(result.frequencies, fft.frequencies)


@pytest.mark.parametrize(
    ("f1", "f2", "m"),
    [
        (0.0, 4.0, 0),
        (-1.0, 4.0, 10),
        (0.0, 33.0, 10),
        (4.0, 2.0, 10),
        (0.0, 4.0, 1),
    ],
)
def test_zoom_fft_rejects_invalid_band_or_grid(f1, f2, m):
    series = TimeSeries(np.ones(64), sample_rate=64)
    with pytest.raises(ValueError):
        series.zoom_fft((f1 * u.Hz, f2 * u.Hz), m=m, endpoint=(m == 1))


def test_zoom_fft_requires_regular_sampling():
    series = TimeSeries(np.ones(64), times=np.arange(64) ** 1.01)
    with pytest.raises(ValueError):
        series.zoom_fft((1 * u.Hz, 2 * u.Hz), m=10)


def test_zoom_fft_requires_two_frequency_limits_and_real_data():
    with pytest.raises(ValueError, match="exactly two"):
        TimeSeries(np.ones(64), sample_rate=64).zoom_fft((1 * u.Hz,), m=10)
    with pytest.raises(ValueError, match="real-valued"):
        TimeSeries(np.ones(64, dtype=complex), sample_rate=64).zoom_fft(
            (1 * u.Hz, 2 * u.Hz), m=10
        )


def test_zoom_fft_default_grid_matches_scipy_endpoint_convention():
    series = TimeSeries(np.ones(64), sample_rate=64)
    result = series.zoom_fft((4 * u.Hz, 12 * u.Hz), m=8)
    np.testing.assert_allclose(result.frequencies.to_value(u.Hz), 4 + np.arange(8))
