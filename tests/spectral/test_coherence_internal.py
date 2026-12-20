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


@pytest.mark.parametrize("bad", [np.array([[1, 1j], [1j, 1]]), np.array([[1, 2], [2, 1]])])
def test_rejects_non_hermitian_or_degenerate_gram(bad):
    with pytest.raises(ValueError):
        partial_coherence(bad, 0, 1, ())
