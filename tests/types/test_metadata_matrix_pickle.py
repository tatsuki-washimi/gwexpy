"""Unpickled series matrices get ``meta`` row and column keys back.

The keys are not part of the pickle: the matrix restores them from its row and
column labels when it is loaded.  The pickle format therefore matches that of
earlier releases, and pickles those releases wrote are restored the same way.
"""

import copy
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from astropy import units as u

from gwexpy.frequencyseries import FrequencySeriesMatrix
from gwexpy.spectrogram import SpectrogramMatrix
from gwexpy.timeseries import TimeSeriesMatrix
from gwexpy.types.metadata import MetaData, MetaDataMatrix
from gwexpy.types.seriesmatrix import SeriesMatrix

PROTOCOLS = range(pickle.HIGHEST_PROTOCOL + 1)
NAMED = {"rows": ["a", "b"], "cols": ["x", "y", "z"]}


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
    return cls(np.arange(1.0, 25.0).reshape(2, 3, 4), meta=_meta(), name="n", **axis)


MATRICES = {
    "timeseries": (TimeSeriesMatrix, {"t0": 0, "dt": 1}),
    "frequencyseries": (FrequencySeriesMatrix, {"f0": 0, "df": 1}),
    "series": (SeriesMatrix, {"x0": 0, "dx": 1}),
}


def _build(kind, **labels):
    cls, axis = MATRICES[kind]
    return _series_matrix(cls, **axis, **labels)


def _spectrogram_matrix(**labels):
    return SpectrogramMatrix(
        np.arange(48.0).reshape(2, 3, 4, 2),
        times=np.arange(4) * u.s,
        frequencies=np.arange(2) * u.Hz,
        meta=_meta(),
        **labels,
    )


def _assert_keys_match_labels(matrix):
    assert matrix.meta.row_keys == list(matrix.row_keys())
    assert matrix.meta.col_keys == list(matrix.col_keys())


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("labels", [NAMED, {}], ids=["named", "default"])
@pytest.mark.parametrize("kind", MATRICES)
def test_matrix_transposes_and_slices_after_pickle(kind, labels, protocol):
    original = _build(kind, **labels)
    for matrix in (original, original.T, original[1:], original[:, 1:]):
        result = pickle.loads(pickle.dumps(matrix, protocol=protocol))

        _assert_keys_match_labels(result)
        assert list(result.rows) == list(matrix.rows)
        assert list(result.cols) == list(matrix.cols)
        np.testing.assert_array_equal(result.value, matrix.value)
        np.testing.assert_array_equal(result.T.value, matrix.T.value)
        assert _cells(result.T.meta) == _cells(matrix.T.meta)
        assert result.T.meta.row_keys == list(matrix.col_keys())
        np.testing.assert_array_equal(result[:1].value, matrix[:1].value)
        assert result[:1].meta.row_keys == list(matrix.row_keys())[:1]


def test_timeseries_matrix_crops_after_pickle():
    matrix = _build("timeseries", **NAMED)
    result = pickle.loads(pickle.dumps(matrix)).crop(1, 3)

    np.testing.assert_array_equal(result.value, matrix.value[..., 1:3])
    _assert_keys_match_labels(result)


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_spectrogram_matrix_restores_meta_keys(protocol):
    matrix = _spectrogram_matrix(**NAMED)
    result = pickle.loads(pickle.dumps(matrix, protocol=protocol))

    _assert_keys_match_labels(result)
    sliced = result[1:]
    assert sliced.meta.row_keys == ["b"]
    assert sliced.meta.col_keys == ["x", "y", "z"]


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_pickle_format_does_not_store_meta_keys(protocol):
    """Earlier releases cannot read a ``MetaDataMatrix`` state with extra items."""
    keys = {"row_keys": ["p", "q"], "col_keys": ["r", "s", "t"]}
    matrices = [_build(kind, **NAMED) for kind in MATRICES]
    for obj in [*matrices, _spectrogram_matrix(**NAMED), _meta(**keys)]:
        blob = pickle.dumps(obj, protocol=protocol)

        assert b"row_keys" not in blob
        assert b"col_keys" not in blob


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize(
    "keys",
    [np.array(["a", "b"]), np.array(["row0", "row1"]), pd.Index(["a", "b"])],
    ids=["array", "default-array", "index"],
)
def test_array_like_meta_keys_can_be_pickled(keys, protocol):
    matrix = _build("timeseries", **NAMED)
    matrix.meta.row_keys = keys

    result = pickle.loads(pickle.dumps(matrix, protocol=protocol))

    assert result.meta.row_keys == ["a", "b"]
    pickle.dumps(matrix.meta, protocol=protocol)


@pytest.mark.parametrize("kind", MATRICES)
def test_labels_that_do_not_fit_meta_give_default_keys(kind):
    matrix = _build(kind, **NAMED)
    matrix.rows = None
    del matrix.cols["z"]

    result = pickle.loads(pickle.dumps(matrix))

    assert result.meta.row_keys == ["row0", "row1"]
    assert result.meta.col_keys == ["col0", "col1", "col2"]


@pytest.mark.parametrize("kind", [*MATRICES, "spectrogram"])
def test_round_trip_keeps_shared_meta_and_leaves_the_source_alone(kind):
    matrix = (
        _spectrogram_matrix(**NAMED) if kind == "spectrogram" else _build(kind, **NAMED)
    )
    matrix.meta = matrix.meta.view()  # a view carries no keys

    result, meta = pickle.loads(pickle.dumps((matrix, matrix.meta)))
    shallow = copy.copy(matrix)

    assert result.meta is meta
    _assert_keys_match_labels(result)
    assert shallow.meta is matrix.meta
    assert not hasattr(matrix.meta, "row_keys")
    assert not hasattr(matrix.meta, "col_keys")


@pytest.mark.parametrize("kind", MATRICES)
def test_unpickled_matrix_computes_without_warnings(kind):
    matrix = _build(kind, **NAMED).T
    result = pickle.loads(pickle.dumps(matrix))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        product = result * 2

    np.testing.assert_array_equal(product.value, matrix.value * 2)
    assert _cells(product.meta) == _cells((matrix * 2).meta)
