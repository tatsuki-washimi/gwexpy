"""Reductions of a SpectrogramMatrix whose unit was given as a string."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from gwexpy.spectrogram import SpectrogramMatrix

METHODS = ["min", "max", "mean", "std", "var", "median", "rms"]


def _matrix(unit, shape=(2, 3, 4, 5), *, with_nan=False):
    data = np.arange(float(np.prod(shape))).reshape(shape)
    if with_nan:
        data.flat[0] = np.nan
    return SpectrogramMatrix(data, dt=1.0, df=1.0, unit=unit)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("unit", ["V", "V2", "m / s", ""])
@pytest.mark.parametrize("shape", [(2, 3, 4, 5), (3, 4, 5)])
def test_string_unit_matches_unit_object(method, unit, shape):
    result = getattr(_matrix(unit, shape), method)()
    expected = getattr(_matrix(u.Unit(unit), shape), method)()

    assert result.unit == expected.unit
    np.testing.assert_array_equal(result.value, expected.value)


@pytest.mark.parametrize("method", METHODS)
def test_string_unit_with_ignore_nan_axis_and_keepdims(method):
    kwargs = {"ignore_nan": True, "axis": 0, "keepdims": True}
    result = getattr(_matrix("V", with_nan=True), method)(**kwargs)
    expected = getattr(_matrix(u.V, with_nan=True), method)(**kwargs)

    assert result.unit == expected.unit
    np.testing.assert_array_equal(result.value, expected.value)


def test_reduction_does_not_replace_stored_string_unit():
    matrix = _matrix("V")

    assert matrix.var().unit == u.V**2
    assert matrix.unit == "V"
    assert isinstance(matrix.unit, str)
