import numpy as np
import pytest

from gwexpy.signal.subspace_candidate import esprit, music


def test_coherent_fixture_music_and_esprit_reference_frequency():
    spacing = 0.01
    frequency = 7.0
    t = np.arange(128) * spacing
    samples = np.exp(2j * np.pi * frequency * t)
    grid = np.linspace(-20, 20, 4001)
    spectrum = music(samples, 1, spacing, grid)
    assert grid[np.argmax(spectrum)] == frequency
    estimate = esprit(samples, 1, spacing)
    assert np.min(np.abs(estimate - frequency)) < 1e-10


def test_negative_frequency_and_exact_pole():
    spacing = 0.01
    frequency = -7.0
    samples = np.exp(2j * np.pi * frequency * np.arange(128) * spacing)
    grid = np.array([-7.0, 7.0])
    spectrum = music(samples, np.int64(1), spacing, grid)
    assert np.argmax(spectrum) == 0
    assert np.isinf(spectrum[0])
    assert esprit(samples, 1, spacing)[0] == pytest.approx(frequency)


def test_rejects_rank_deficiency_and_invalid_order_or_grid():
    samples = np.ones(32, dtype=complex)
    with pytest.raises(ValueError, match="rank"):
        music(samples, 2, 0.1, np.array([0.0]))
    with pytest.raises(ValueError, match="rank"):
        esprit(samples, 2, 0.1)
    with pytest.raises(ValueError, match="n_sources"):
        music(samples, True, 0.1, np.array([0.0]))
    with pytest.raises(ValueError, match="real"):
        music(samples, 1, 0.1, np.array([1 + 0j]))


def test_undefined_poles_are_rejected_and_large_grid_stays_finite():
    with pytest.raises(ValueError, match="finite and nonzero"):
        esprit(np.array([1.0, 0.0, 0.0, 0.0]), 1, 1.0)
    samples = np.exp(2j * np.pi * 0.2 * np.arange(32))
    assert np.isfinite(music(samples, 1, 1.0, np.array([1e308]))).all()


def test_music_preserves_exact_aliases_on_large_explicit_grid():
    samples = np.ones(16, dtype=complex)
    scores = music(samples, 1, 1.0, np.array([0.0, 2**52]))
    assert np.isinf(scores).all()


def test_music_preserves_fractional_cycles_in_large_frequency_alias():
    spacing = 0.75
    ordinary_frequency = 1.0
    aliased_frequency = float(2**52 + 1)
    samples = np.ones(16, dtype=complex)
    n_samples = 8
    exact_cycles = 3 / 4
    steering = np.exp(2j * np.pi * np.arange(n_samples) * exact_cycles)
    residual_squared = n_samples - abs(np.sum(steering)) ** 2 / n_samples
    expected = 1 / residual_squared

    ordinary, aliased = music(
        samples,
        1,
        spacing,
        np.array([ordinary_frequency, aliased_frequency]),
    )
    assert np.isclose(ordinary, expected, rtol=1e-14)
    assert np.isclose(aliased, expected, rtol=1e-14)
    negative = music(samples, 1, spacing, np.array([-aliased_frequency]))[0]
    assert np.isclose(negative, expected, rtol=1e-14)


def test_music_reduces_overflowing_signed_frequency_without_fp_warning():
    samples = np.ones(16, dtype=complex)
    max_frequency = np.finfo(float).max
    # Multiplication by two overflows, while the exact binary64 values have
    # frequency modulo 1 equal to zero for either sign.
    with np.errstate(all="raise"):
        scores = music(samples, 1, 2.0, np.array([-max_frequency, max_frequency]))
    assert np.isinf(scores).all()


def test_esprit_reports_spacing_units_and_positive_nyquist_endpoint():
    spacing = 0.25
    samples = (-1.0) ** np.arange(16)
    estimate = esprit(samples, 1, spacing)
    assert estimate[0] == pytest.approx(0.5 / spacing)
