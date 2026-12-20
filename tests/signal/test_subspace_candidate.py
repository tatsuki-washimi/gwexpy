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


def test_undefined_poles_and_steering_phase_are_rejected():
    with pytest.raises(ValueError, match="finite and nonzero"):
        esprit(np.array([1.0, 0.0, 0.0, 0.0]), 1, 1.0)
    samples = np.exp(2j * np.pi * 0.2 * np.arange(32))
    with pytest.raises(ValueError, match="steering phase"):
        music(samples, 1, 1.0, np.array([1e308]))
