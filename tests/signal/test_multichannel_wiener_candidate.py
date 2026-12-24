import numpy as np
import pytest

from gwexpy.signal.multichannel_wiener_candidate import _mean_psd_hermitian_gram


def test_complex_gram_predicts_independent_holdout_and_rejects_rank_deficiency():
    rng = np.random.default_rng(1211)
    x = rng.normal(size=(8, 80, 2)) + 1j * rng.normal(size=(8, 80, 2))
    expected = np.array([0.7 + 0.2j, -0.3 + 0.6j])
    y = np.einsum("wsc,c->ws", x, expected)
    coeff = _mean_psd_hermitian_gram(x, y)
    holdout = rng.normal(size=(2, 100, 2)) + 1j * rng.normal(size=(2, 100, 2))
    prediction = np.einsum("wsc,c->ws", holdout, coeff)
    assert np.allclose(coeff, expected, atol=1e-12, rtol=0)
    assert np.allclose(
        prediction, np.einsum("wsc,c->ws", holdout, expected), atol=1e-12, rtol=0
    )

    rank_one = np.repeat(x[..., :1], 2, axis=2)
    with pytest.raises(np.linalg.LinAlgError):
        _mean_psd_hermitian_gram(rank_one, y)

    dependent = x.copy()
    dependent[..., 1] = 2 * dependent[..., 0]
    with pytest.raises(np.linalg.LinAlgError):
        _mean_psd_hermitian_gram(dependent, y)


def test_underdetermined_fit_requires_positive_ridge():
    underdetermined = np.array([[[1.0, 0.0]]])
    target = np.ones((1, 1))
    with pytest.raises(np.linalg.LinAlgError):
        _mean_psd_hermitian_gram(underdetermined, target)
    actual = _mean_psd_hermitian_gram(underdetermined, target, ridge=0.1)
    np.testing.assert_allclose(actual, [1 / 1.1, 0], atol=1e-12, rtol=0)


def test_ridge_matches_mean_objective_and_extreme_finite_scale():
    x = np.zeros((2, 2, 1), dtype=complex)
    x[:, :, 0] = [[1, 0], [0, 2]]
    y = np.ones((2, 2), dtype=complex)
    ridge = 0.5
    # SSE per window gives XᴴX / 2 + λ = 2.5 + λ.
    expected = 1.5 / (2.5 + ridge)
    assert _mean_psd_hermitian_gram(x, y, ridge=ridge)[0] == pytest.approx(expected)

    large = np.full((2, 4, 1), 1e150 + 1e150j)
    target = large[..., 0] * (0.25 - 0.5j)
    assert _mean_psd_hermitian_gram(large, target)[0] == pytest.approx(0.25 - 0.5j)

    huge = np.full((1, 1, 1), 1e200 + 0j)
    huge_target = np.full((1, 1), 1e200 + 0j)
    huge_ridge = 1e300
    ridge_solution = _mean_psd_hermitian_gram(huge, huge_target, ridge=huge_ridge)[0]
    expected = 1 / (1 + huge_ridge / 1e200 / 1e200)
    assert ridge_solution == pytest.approx(expected, rel=1e-12)
