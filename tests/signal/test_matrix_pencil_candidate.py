import numpy as np
import pytest

from gwexpy.signal.matrix_pencil_candidate import _matrix_pencil_candidate


def test_fixed_rank_damped_modes_reconstruct():
    dt = 0.01
    poles = np.array([0.97 * np.exp(0.31j), 0.94 * np.exp(-0.52j)])
    amps = np.array([1.2 * np.exp(0.4j), 0.7 * np.exp(-0.8j)])
    n = 80
    y = (poles[None, :] ** np.arange(n)[:, None]) @ amps
    exponents, estimated, rebuilt = _matrix_pencil_candidate(
        y, dt=dt, rank=2, pencil_width=30
    )
    assert np.allclose(np.sort_complex(np.exp(exponents * dt)), np.sort_complex(poles))
    expected_exponents = np.log(poles) / dt
    assert np.allclose(np.sort_complex(exponents), np.sort_complex(expected_exponents))
    assert np.allclose(np.sort_complex(estimated), np.sort_complex(amps))
    assert np.allclose(rebuilt, y, rtol=1e-10, atol=1e-10)
    assert estimated.shape == (2,)


def test_rank_deficient_rejected():
    with pytest.raises(ValueError, match="rank deficient"):
        _matrix_pencil_candidate(np.ones(40), dt=0.1, rank=2, pencil_width=12)


def test_zero_input_is_warning_free_rank_deficiency():
    with np.errstate(all="raise"):
        with pytest.raises(ValueError, match="rank deficient"):
            _matrix_pencil_candidate(np.zeros(8), dt=0.1, rank=1, pencil_width=2)


def test_zero_pole_rejected_before_log():
    with pytest.raises(ValueError, match="finite and nonzero"):
        _matrix_pencil_candidate(
            np.array([1.0, 0.0, 0.0]), dt=1.0, rank=1, pencil_width=1
        )


def test_vandermonde_overflow_rejected_before_amplitude_fit():
    # The single-column pencil has a pole near 1e140 / 3; its cube overflows.
    samples = np.array([1e-140, 1e-140, 1e-140, 1.0])
    with pytest.raises(ValueError, match="non-finite amplitude matrix"):
        _matrix_pencil_candidate(samples, dt=1.0, rank=1, pencil_width=1)


def test_low_amplitude_exponential_is_scale_invariant():
    scale = 1e-310
    samples = scale * np.array([1.0, 0.5, 0.25, 0.125])
    exponents, amplitudes, rebuilt = _matrix_pencil_candidate(
        samples, dt=1.0, rank=1, pencil_width=1
    )
    assert np.allclose(exponents, [np.log(0.5)])
    np.testing.assert_allclose(amplitudes.real / scale, [1.0], atol=0.0, rtol=1e-12)
    assert np.allclose(rebuilt, samples, rtol=1e-12, atol=0.0)


def test_minimum_subnormal_decay_preserves_encoded_ratio():
    scale = 8 * np.nextafter(0.0, 1.0)
    samples = scale * np.array([1.0, 0.5, 0.25, 0.125])
    np.testing.assert_array_equal(samples / np.nextafter(0.0, 1.0), [8, 4, 2, 1])
    exponents, amplitudes, rebuilt = _matrix_pencil_candidate(
        samples, dt=1.0, rank=1, pencil_width=1
    )
    np.testing.assert_allclose(exponents, [np.log(0.5)], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(amplitudes.real / scale, [1.0], atol=0.0, rtol=1e-12)
    np.testing.assert_array_equal(rebuilt, samples)
