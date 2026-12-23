"""Row and column keys of ``MetaDataMatrix`` survive pickling."""

import pickle
import warnings

import numpy as np
import pytest
from astropy import units as u

from gwexpy.frequencyseries import FrequencySeriesMatrix
from gwexpy.spectrogram import SpectrogramMatrix
from gwexpy.timeseries import TimeSeriesMatrix
from gwexpy.types.metadata import MetaData, MetaDataMatrix
from gwexpy.types.seriesmatrix import SeriesMatrix

PROTOCOLS = range(pickle.HIGHEST_PROTOCOL + 1)
KEYS = {"row_keys": ["a", "b"], "col_keys": ["x", "y", "z"]}


def _meta(**kwargs):
    return MetaDataMatrix(
        [
            [MetaData(unit="m", name=f"c{i}{j}", channel=f"K{i}{j}") for j in range(3)]
            for i in range(2)
        ],
        **kwargs,
    )


def _cells(meta):
    return [(c.unit, c.name, str(c.channel)) for c in meta.reshape(-1)]


def _series_matrix(cls, **axis):
    return cls(
        np.arange(1.0, 25.0).reshape(2, 3, 4),
        meta=_meta(),
        rows=["a", "b"],
        cols=["x", "y", "z"],
        name="n",
        **axis,
    )


MATRICES = {
    "timeseries": lambda: _series_matrix(TimeSeriesMatrix, t0=0, dt=1),
    "frequencyseries": lambda: _series_matrix(FrequencySeriesMatrix, f0=0, df=1),
    "series": lambda: _series_matrix(SeriesMatrix, x0=0, dx=1),
}


def _spectrogram_matrix():
    return SpectrogramMatrix(
        np.arange(24.0).reshape(2, 3, 2, 2),
        times=np.arange(2) * u.s,
        frequencies=np.arange(2) * u.Hz,
        meta=_meta(),
    )


def _as_written_before_the_fix(monkeypatch, obj, protocol):
    """Pickle ``obj`` with the plain ``ndarray`` state that older releases wrote."""
    with monkeypatch.context() as patch:
        patch.setattr(MetaDataMatrix, "__reduce__", np.ndarray.__reduce__)
        return pickle.dumps(obj, protocol=protocol)


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_metadata_matrix_keeps_its_keys(protocol):
    meta = _meta(**KEYS)
    result = pickle.loads(pickle.dumps(meta, protocol=protocol))

    assert type(result) is MetaDataMatrix
    assert result.row_keys == KEYS["row_keys"]
    assert result.col_keys == KEYS["col_keys"]
    assert _cells(result) == _cells(meta)


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("build", MATRICES.values(), ids=MATRICES)
def test_matrix_transposes_after_pickle(build, protocol):
    for matrix in (build(), build().T):
        result = pickle.loads(pickle.dumps(matrix, protocol=protocol))

        assert result.meta.row_keys == matrix.meta.row_keys
        assert result.meta.col_keys == matrix.meta.col_keys
        np.testing.assert_array_equal(result.T.value, matrix.T.value)
        assert _cells(result.T.meta) == _cells(matrix.T.meta)
        assert result.T.meta.row_keys == matrix.T.meta.row_keys
        assert list(result.T.rows) == list(matrix.T.rows)
        assert list(result.T.cols) == list(matrix.T.cols)


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_spectrogram_matrix_keeps_its_meta_keys(protocol):
    matrix = _spectrogram_matrix()
    matrix.meta.row_keys = ["a", "b"]
    result = pickle.loads(pickle.dumps(matrix, protocol=protocol))

    assert result.meta.row_keys == ["a", "b"]
    assert result.meta.col_keys == ["col0", "col1", "col2"]


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("build", MATRICES.values(), ids=MATRICES)
def test_pickle_written_before_the_fix_gets_default_keys(monkeypatch, build, protocol):
    matrix = build().T
    old = _as_written_before_the_fix(monkeypatch, matrix, protocol)
    result = pickle.loads(old)

    assert result.meta.row_keys == ["row0", "row1", "row2"]
    assert result.meta.col_keys == ["col0", "col1"]
    np.testing.assert_array_equal(result.T.value, matrix.T.value)
    assert _cells(result.T.meta) == _cells(matrix.T.meta)


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_default_keys_leave_the_pickle_bytes_unchanged(monkeypatch, protocol):
    """Older releases can still read the pickle of a matrix with default keys."""
    matrix = MATRICES["timeseries"]()
    new = pickle.dumps(matrix, protocol=protocol)

    assert new == _as_written_before_the_fix(monkeypatch, matrix, protocol)


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize(
    "part",
    [lambda m: m.T, lambda m: m[:1], lambda m: m[0], lambda m: m.view()],
    ids=["T", "slice", "row", "view"],
)
def test_derived_array_without_keys_stays_without_keys(part, protocol):
    meta = part(_meta())
    assert not hasattr(meta, "row_keys")

    result = pickle.loads(pickle.dumps(meta, protocol=protocol))

    assert result.shape == meta.shape
    assert not hasattr(result, "row_keys")
    assert not hasattr(result, "col_keys")


@pytest.mark.parametrize("build", MATRICES.values(), ids=MATRICES)
def test_unpickled_matrix_computes_and_slices_like_the_original(build):
    matrix = build().T
    result = pickle.loads(pickle.dumps(matrix))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        product = result * 2
        sliced = result[1:]

    np.testing.assert_array_equal(product.value, matrix.value * 2)
    assert product.meta.row_keys == (matrix * 2).meta.row_keys
    assert sliced.meta.row_keys == matrix[1:].meta.row_keys
    assert list(sliced.rows) == list(matrix[1:].rows)
