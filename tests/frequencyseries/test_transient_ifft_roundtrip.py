import numpy as np
import pytest

from gwexpy.timeseries import TimeSeries


def _composite_signal(n: int, *, nyquist_amplitude: float = 0.0) -> np.ndarray:
    samples = np.arange(n)
    values = 1.25 + 0.7 * np.cos(2 * np.pi * 3 * samples / n)
    values += 0.3 * np.sin(2 * np.pi * 3 * samples / n)
    if n % 2 == 0:
        values += nyquist_amplitude * (-1.0) ** samples
    return values


@pytest.mark.parametrize("inverse_mode", ["auto", "transient"])
def test_even_transient_ifft_restores_dc_interior_and_nonzero_nyquist(inverse_mode):
    values = _composite_signal(16, nyquist_amplitude=0.4)
    source = TimeSeries(
        values,
        sample_rate=32,
        t0=123.25,
        unit="V",
        name="nyquist signal",
        channel="H1:NYQUIST",
    )

    spectrum = source.fft(mode="transient")
    expected_spectrum = np.fft.rfft(values, n=16) / 16
    expected_spectrum[1:-1] *= 2
    np.testing.assert_allclose(spectrum.value, expected_spectrum, rtol=0, atol=1e-15)
    assert spectrum.value[0].real == pytest.approx(1.25)
    assert spectrum.value[-1].real == pytest.approx(0.4)

    restored = spectrum.ifft(mode=inverse_mode)

    np.testing.assert_allclose(restored.value, values, rtol=1e-12, atol=1e-12)
    assert restored.unit == source.unit
    assert restored.name == source.name
    assert restored.channel == source.channel
    assert restored.t0.to_value("s") == pytest.approx(source.t0.to_value("s"))
    assert restored.dt.to_value("s") == pytest.approx(source.dt.to_value("s"))
    assert restored.time_reference == source.time_reference


def test_odd_transient_ifft_restores_last_positive_frequency_bin():
    n = 15
    samples = np.arange(n)
    values = 0.6 + 0.9 * np.cos(2 * np.pi * 7 * samples / n)
    values += 0.25 * np.sin(2 * np.pi * 7 * samples / n)
    source = TimeSeries(values, sample_rate=30, unit="V")

    spectrum = source.fft(mode="transient")
    expected_spectrum = np.fft.rfft(values, n=n) / n
    expected_spectrum[1:] *= 2
    np.testing.assert_allclose(spectrum.value, expected_spectrum, rtol=0, atol=1e-15)
    assert spectrum.value[-1] != 0

    restored = spectrum.ifft(mode="transient")

    np.testing.assert_allclose(restored.value, values, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    ("source_n", "nfft", "pad_left", "pad_right", "expected_nfft"),
    [
        (16, 17, 0, 0, 17),  # original even, effective transform odd
        (15, None, 2, 3, 20),  # original odd, effective transform even
    ],
)
def test_transient_ifft_uses_padded_transform_parity_and_crops_original(
    source_n, nfft, pad_left, pad_right, expected_nfft
):
    values = _composite_signal(source_n, nyquist_amplitude=0.4)
    source = TimeSeries(values, sample_rate=32, t0=123.25, unit="mV")

    spectrum = source.fft(
        mode="transient",
        nfft=nfft,
        pad_left=pad_left,
        pad_right=pad_right,
        pad_mode="zero",
    )
    assert spectrum._gwex_target_nfft == expected_nfft
    restored = spectrum.ifft()

    np.testing.assert_allclose(restored.value, values, rtol=1e-12, atol=1e-12)
    assert restored.size == source_n
    assert restored.unit == source.unit
    assert restored.t0.to_value("s") == pytest.approx(source.t0.to_value("s"))
    assert restored.dt.to_value("s") == pytest.approx(source.dt.to_value("s"))
    assert restored.time_reference == source.time_reference
