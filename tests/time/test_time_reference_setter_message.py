"""The setter error for a non-finite time origin must give working advice."""

from __future__ import annotations

import re

import numpy as np
import pytest

from gwexpy.fields import ScalarField
from gwexpy.frequencyseries import (
    BifrequencyMap,
    FrequencySeries,
    FrequencySeriesMatrix,
)
from gwexpy.spectrogram import Spectrogram, SpectrogramMatrix
from gwexpy.timeseries import TimeSeries, TimeSeriesMatrix
from gwexpy.types import Array, Array2D, Array3D, Array4D, Plane2D, SeriesMatrix

# Keyword arguments meant by each wording of the advice in the error message.
ADVICE = {"with epoch=None": {"epoch": None}, "without t0/epoch": {}}

CASES = [
    (TimeSeries, (2,), {}),
    (FrequencySeries, (2,), {}),
    (BifrequencyMap, (2, 2), {}),
    (Spectrogram, (2, 2), {}),
    (TimeSeriesMatrix, (1, 1, 2), {"xindex": np.arange(2.0)}),
    (FrequencySeriesMatrix, (1, 1, 2), {"xindex": np.arange(2.0)}),
    (SpectrogramMatrix, (1, 1, 2, 2), {}),
    (SeriesMatrix, (1, 1, 2), {"xindex": np.arange(2.0)}),
    (Array, (2,), {}),
    (Array2D, (2, 2), {}),
    (Array3D, (2, 2, 2), {}),
    (Array4D, (2, 2, 2, 2), {}),
    (Plane2D, (2, 2), {}),
    (ScalarField, (2, 2, 2, 2), {}),
]


@pytest.mark.parametrize(
    ("cls", "shape", "kwargs"), CASES, ids=[case[0].__name__ for case in CASES]
)
def test_setter_error_advice_builds_a_relative_object(cls, shape, kwargs):
    anchored = cls(np.ones(shape), epoch=0.0, **kwargs)
    with pytest.raises(ValueError, match="must be a finite time when assigned") as err:
        anchored.epoch = np.nan

    advice = re.search(r"construct the object (.+) \(relative\)", str(err.value))
    rebuilt = cls(np.ones(shape), **kwargs, **ADVICE[advice.group(1)])

    assert rebuilt.time_reference == "relative"
