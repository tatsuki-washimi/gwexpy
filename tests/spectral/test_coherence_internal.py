import warnings

import numpy as np
import pytest

from gwexpy.spectral.coherence import multiple_coherence, partial_coherence


def _witness_gram():
    z = np.array([4, 4, 4, 4], dtype=complex)
    u = np.array([3, -3, 3, -3], dtype=complex)
    v = 4j * np.array([1, 1, -1, -1])
    channels = [2 * z + u, 3 * z + (1 + 1j) * u + v, z]
    return np.array([[np.mean(np.conj(a) * b) for b in channels] for a in channels])


def test_complex_gram_fixed_partial_and_multiple_coherence():
    gram = _witness_gram()
    assert gram[0, 1].imag == pytest.approx(9)
    assert partial_coherence(gram, 0, 1, (2,)) == pytest.approx(9 / 17)
    assert multiple_coherence(gram, 1, (0, 2)) == pytest.approx(81 / 89)


@pytest.mark.parametrize(
    "bad", [np.array([[1, 1j], [1j, 1]]), np.array([[1, 2], [2, 1]])]
)
def test_rejects_non_hermitian_or_degenerate_gram(bad):
    with pytest.raises(ValueError):
        partial_coherence(bad, 0, 1, ())


@pytest.mark.parametrize("factor", [1e-200, 1e200])
def test_scale_invariant_witness(factor):
    gram = _witness_gram() * factor
    assert partial_coherence(gram, 0, 1, (2,)) == pytest.approx(9 / 17)
    assert partial_coherence(gram, 0, 1, ()) == pytest.approx(11106 / 12994)
    assert multiple_coherence(gram, 1, (0, 2)) == pytest.approx(81 / 89)


@pytest.mark.parametrize("factor", [2.0**-1060, 2.0**-1074])
def test_subnormal_scale_is_warning_free(factor):
    gram = _witness_gram() * factor
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert partial_coherence(gram, 0, 1, (2,)) == pytest.approx(9 / 17)
        assert partial_coherence(gram, 0, 1, ()) == pytest.approx(11106 / 12994)
        assert multiple_coherence(gram, 1, (0, 2)) == pytest.approx(81 / 89)


@pytest.mark.parametrize("entry", [0.3, 2.0])
@pytest.mark.parametrize(
    "operation",
    [
        lambda g: partial_coherence(g, 0, 1, ()),
        lambda g: multiple_coherence(g, 0, (1,)),
    ],
)
def test_rejects_singular_psd(entry, operation):
    with pytest.raises(ValueError):
        operation(np.full((2, 2), entry, dtype=complex))


def test_scaled_asymmetry_rejected_by_both():
    gram = 1e-18 * np.array([[1, 100], [0, 1]], dtype=complex)
    for operation in (
        lambda g: partial_coherence(g, 0, 1, ()),
        lambda g: multiple_coherence(g, 0, (1,)),
    ):
        with pytest.raises(ValueError):
            operation(gram)


@pytest.mark.parametrize("bad", [0.5, -1, 2])
def test_partial_index_contract(bad):
    with pytest.raises(ValueError):
        partial_coherence(np.eye(2), bad, 1, ())


@pytest.mark.parametrize("bad", [0.5, -1, 2])
def test_multiple_index_contract(bad):
    with pytest.raises(ValueError):
        multiple_coherence(np.eye(2), bad, (1,))
