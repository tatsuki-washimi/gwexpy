import numpy as np
import pytest
from scipy.integrate import trapezoid

from gwexpy.signal.ar_psd_candidate import _ar_psd_candidate


def test_ar1_one_sided_density_and_integrated_variance():
    phi, variance, fs = 0.5, 2.0, 128.0
    freq = np.linspace(0, fs / 2, 65537)
    actual = _ar_psd_candidate([phi], variance, fs, freq)
    expected = variance / fs / np.abs(1 - phi * np.exp(-2j * np.pi * freq / fs)) ** 2
    expected[1:-1] *= 2
    np.testing.assert_allclose(actual, expected)
    assert trapezoid(actual, freq) == pytest.approx(variance / (1 - phi**2), rel=2e-5)


def test_stationary_ar2_matches_off_dc_analytic_density():
    phi1, phi2, variance, fs, freq = 0.4, -0.2, 1.7, 40.0, 7.0
    actual = _ar_psd_candidate([phi1, phi2], variance, fs, [freq])[0]
    response = (
        1
        - phi1 * np.exp(-2j * np.pi * freq / fs)
        - phi2 * np.exp(-4j * np.pi * freq / fs)
    )
    expected = 2 * variance / fs / abs(response) ** 2
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize(
    "args",
    [
        ([1.0], 1, 10, [1]),
        ([np.uint8(1)], 1, 10, [1]),
        ([0.2], 0, 10, [1]),
        ([0.2], 1, -10, [1]),
        ([0.2], 1, 10, [6]),
    ],
)
def test_rejects_invalid_or_unstable_candidate(args):
    with pytest.raises(ValueError):
        _ar_psd_candidate(*args)


@pytest.mark.parametrize(
    ("coefficients", "frequencies"),
    [(np.array([0.2 + 0.1j]), [0.1]), ([0.2], np.array([0.1 + 1j]))],
)
def test_complex_inputs_rejected_before_conversion(coefficients, frequencies):
    with pytest.raises(ValueError, match="real"):
        _ar_psd_candidate(coefficients, 1.0, 1.0, frequencies)


def test_interior_density_overflow_rejected_after_doubling():
    with pytest.raises(ValueError, match="PSD is not finite"):
        _ar_psd_candidate([], 1e308, 1.0, [0.25])


def test_tiny_ar_coefficient_stationarity_does_not_overflow_root_solver():
    actual = _ar_psd_candidate([1e-310], 1.0, 10.0, [0.0, 1.0, 5.0])
    np.testing.assert_allclose(actual, [0.1, 0.2, 0.1], rtol=1e-14)


def test_small_dc_density_avoids_intermediate_underflow():
    actual = _ar_psd_candidate([0.5], 1e-310, 1.0, [0.0])
    assert actual[0] == pytest.approx(4e-310, rel=1e-14)


def test_near_boundary_stationary_ar2_uses_exact_jury_margin_at_dc():
    phi = [1.25, -np.nextafter(0.25, np.inf)]
    actual = _ar_psd_candidate(phi, 1e-32, 1.0, [0.0])
    assert actual[0] == pytest.approx(3.2451855365842674, rel=1e-14)


def test_reflected_near_boundary_ar2_uses_exact_nyquist_margin():
    phi = [-1.25, -np.nextafter(0.25, np.inf)]
    actual = _ar_psd_candidate(phi, 1e-32, 1.0, [0.5])
    assert actual[0] == pytest.approx(3.2451855365842674, rel=1e-14)


def test_trailing_zero_ar2_coefficient_preserves_stationary_model():
    phi = [1.25, -np.nextafter(0.25, np.inf)]
    actual = _ar_psd_candidate([*phi, 0.0], 1e-32, 1.0, [0.0, 0.5])
    expected = _ar_psd_candidate(phi, 1e-32, 1.0, [0.0, 0.5])
    np.testing.assert_array_equal(actual, expected)


def test_smallest_positive_sample_rate_keeps_dc_endpoint():
    smallest = np.nextafter(0.0, 1.0)
    actual = _ar_psd_candidate([0.25, 0.125], smallest, smallest, [0.0])
    assert actual[0] == pytest.approx(2.56, rel=1e-14)


def test_subnormal_rate_interior_frequency_uses_one_sided_doubling():
    smallest = np.nextafter(0.0, 1.0)
    actual = _ar_psd_candidate(
        [0.25, 0.125], 5 * smallest, 5 * smallest, [2 * smallest]
    )
    normalized = 2 / 5
    response = (
        1
        - 0.25 * np.exp(-2j * np.pi * normalized)
        - 0.125 * np.exp(-4j * np.pi * normalized)
    )
    expected = 2 / abs(response) ** 2
    assert actual[0] == pytest.approx(expected, rel=1e-14)


def test_subnormal_rate_frequency_above_nyquist_is_rejected():
    smallest = np.nextafter(0.0, 1.0)
    with pytest.raises(ValueError, match="Nyquist"):
        _ar_psd_candidate([0.25, 0.125], 3 * smallest, 3 * smallest, [2 * smallest])


def test_negative_max_frequency_rejected_without_overflow_warning():
    maximum = np.finfo(np.float64).max
    with np.errstate(all="raise"):
        with pytest.raises(ValueError, match="zero and Nyquist"):
            _ar_psd_candidate([], 1.0, maximum, [-maximum])
