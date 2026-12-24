import numpy as np
from scipy.signal.windows import dpss

from gwexpy.signal.multitaper_candidate import multitaper_psd_candidate


def test_multitaper_density_parseval_even_and_odd_nfft():
    fs = 128.0
    x = np.random.default_rng(12).normal(size=128)
    NW = 3.5
    K = 5
    tapers = dpss(x.size, NW, Kmax=K, sym=False)
    expected_power = np.mean(
        np.sum((tapers * x) ** 2, axis=1) / np.sum(tapers**2, axis=1)
    )
    for nfft in (128, 129):
        freq, psd = multitaper_psd_candidate(x, fs=fs, NW=NW, K=K, nfft=nfft)
        assert freq.shape == psd.shape == (nfft // 2 + 1,)
        assert np.isclose(np.sum(psd) * (freq[1] - freq[0]), expected_power, rtol=1e-12)


def test_multitaper_rejects_single_sample():
    with np.testing.assert_raises_regex(ValueError, "at least 2 samples"):
        multitaper_psd_candidate(np.array([1.0]), fs=1.0, NW=0.25, K=1)


def test_multitaper_rejects_nonfinite_density_from_finite_input():
    with np.testing.assert_raises_regex(ValueError, "PSD is not finite"):
        multitaper_psd_candidate(np.array([1e200, 0.0]), fs=1.0, NW=0.5, K=1)


def test_multitaper_known_narrow_band_peak():
    fs = 256.0
    t = np.arange(1024) / fs
    x = np.sin(2 * np.pi * 32 * t)
    freq, psd = multitaper_psd_candidate(x, fs=fs, NW=3.5, K=5)
    assert freq[np.argmax(psd)] == 32.0


def test_multitaper_preserves_representable_small_psd():
    # The unscaled FFT power underflows even though the density is representable.
    freq, psd = multitaper_psd_candidate(
        np.array([1e-170, 0.0]), fs=1e-100, NW=0.5, K=1
    )
    assert np.array_equal(freq, np.array([0.0, 5e-101]))
    assert np.all(psd > 0.0)
    assert np.allclose(psd, np.full(2, 4.15467063e-241), rtol=2e-8, atol=0.0)


def test_multitaper_preserves_subnormal_one_sided_density():
    _, unit = multitaper_psd_candidate([1.0, 0.0], fs=1.0, NW=0.5, K=1, nfft=3)
    _, tiny = multitaper_psd_candidate([2e-162, 0.0], fs=1.0, NW=0.5, K=1, nfft=3)
    expected = unit[1] * (2e-162**2)
    assert expected == 5e-324
    assert tiny[1] == expected


def test_multitaper_averages_large_finite_taper_powers_without_overflow():
    tapers = dpss(16, 2.0, Kmax=2, sym=False)
    rows = tapers / np.linalg.norm(tapers, axis=1)[:, None]
    data = np.linalg.lstsq(rows, [1.0, 1.0], rcond=None)[0] * 1e154
    _, psd = multitaper_psd_candidate(data, fs=1.0, NW=2.0, K=2)
    powers = np.abs(np.fft.rfft(rows * (data / 1e154))) ** 2
    powers[:, 1:-1] *= 2
    expected = powers.mean(axis=0) * 1e308
    assert np.isfinite(expected).all()
    np.testing.assert_allclose(psd, expected, rtol=1e-13)


def test_multitaper_keeps_finite_mean_when_individual_taper_power_exceeds_max():
    tapers = dpss(16, 2.0, Kmax=2, sym=False)
    rows = tapers / np.linalg.norm(tapers, axis=1)[:, None]
    unit_signal = np.linalg.lstsq(rows, [1.0, 0.0], rcond=None)[0]
    unit_power = np.abs(np.fft.rfft(rows * unit_signal)) ** 2
    unit_power[:, 1:-1] *= 2

    factor = 1.05 / unit_power.max()
    data = unit_signal * np.sqrt(np.finfo(float).max) * np.sqrt(factor)
    expected = (unit_power.mean(axis=0) * factor) * np.finfo(float).max
    assert np.isfinite(data).all()
    assert unit_power.max() * factor > 1.0
    assert np.isfinite(expected).all()
    assert np.isclose(expected.max(), 1.4561417737138898e308, rtol=1e-12)

    _, actual = multitaper_psd_candidate(data, fs=1.0, NW=2.0, K=2)
    np.testing.assert_allclose(actual, expected, rtol=1e-13)
