"""Axis checks used by interop converters before emitting x0/dx (U-7)."""

from __future__ import annotations

import numpy as np
import pytest

from gwexpy.interop._axis import (
    _affine_origin_step,
    affine_representable_axis,
    exactly_affine_axis,
)

_JITTER_887 = np.arange(100) * 1e-6 + np.where(np.arange(100) % 2, 1e-9, 0.0)


@pytest.mark.parametrize(
    "values",
    [
        np.array([]),
        np.array([np.nan, 1.0, 2.0]),
        np.array([3.0, 2.0, 1.0]),
        np.array([0.0, 1.0, 1.0, 2.0]),
        np.arange(6.0).reshape(2, 3),
    ],
    ids=["empty", "nan", "decreasing", "duplicate", "2d"],
)
def test_invalid_axes(values):
    assert not affine_representable_axis(values) or values.size == 0
    assert not exactly_affine_axis(values) or values.size == 0


@pytest.mark.parametrize(
    "values",
    [
        np.array([5.0]),
        np.array([5.0, 7.0]),
        np.arange(4096) / 4096 + 1264316116,
        np.linspace(1, 10, 1000),
        10 + np.arange(300) * (1 / 3),
        np.arange(4) * 1e-21,
    ],
    ids=["one", "two", "gps", "linspace", "define-1/3", "1e-21"],
)
def test_uniform_axes_are_affine_representable(values):
    assert affine_representable_axis(values)


@pytest.mark.parametrize(
    "values",
    [
        _JITTER_887,
        np.geomspace(1, 10, 100),
        np.array([0.0, 1e-21, 3e-21, 6e-21]),
    ],
    ids=["jitter887", "geomspace", "1e-21-irregular"],
)
def test_nonuniform_axes_are_rejected_at_any_scale(values):
    assert not affine_representable_axis(values)
    assert not exactly_affine_axis(values)


def _representation_error(values, representation):
    origin, step = representation
    rebuilt = origin + np.arange(values.size, dtype=float) * step
    return float(np.max(np.abs(rebuilt - values)))


def _floor(values):
    return 4 * np.finfo(float).eps * float(np.max(np.abs(values)))


@pytest.mark.parametrize("step", [1.0, 0.25])
def test_affine_origin_step_high_origin_bin1_ulp_outlier(step):
    # One ULP at bin 1 (~1e9) is within the representation floor for the
    # samples themselves, but the first interval would accumulate that
    # ULP at every subsequent bin.
    values = 1e9 + np.arange(10001, dtype=float) * step
    values[1] = np.nextafter(values[1], np.inf)
    assert affine_representable_axis(values)
    first_error = _representation_error(values, (values[0], values[1] - values[0]))
    assert first_error > _floor(values)

    representation = _affine_origin_step(values)
    assert representation is not None
    origin, cadence = representation
    assert origin == values[0]
    assert cadence == step
    assert _representation_error(values, representation) <= _floor(values)


def test_affine_origin_step_zero_origin_bin1_outlier():
    # Zero-origin counterpart: bin 1 is offset by one ULP at the 1e9
    # scale, which the first interval would also accumulate.
    values = np.arange(10001, dtype=float) * 1e6
    values[1] += np.spacing(1e9)
    assert affine_representable_axis(values)
    first_error = _representation_error(values, (values[0], values[1] - values[0]))
    assert first_error > _floor(values)

    representation = _affine_origin_step(values)
    assert representation is not None
    origin, cadence = representation
    assert origin == 0.0
    assert cadence == 1e6
    assert _representation_error(values, representation) <= _floor(values)


def test_affine_origin_step_preserves_verified_first_cadence():
    values = np.linspace(0, 10, 1000)
    representation = _affine_origin_step(values)
    assert representation is not None
    assert representation == (values[0], values[1] - values[0])
    assert _representation_error(values, representation) <= _floor(values)


@pytest.mark.parametrize(
    "values",
    [
        np.array([]),
        np.array([5.0]),
        np.array([5.0, 7.0]),
        _JITTER_887,
        np.geomspace(1, 10, 100),
        np.array([3.0, 2.0, 1.0]),
        np.array([np.nan, 1.0, 2.0]),
    ],
    ids=["empty", "one", "two", "jitter887", "geomspace", "decreasing", "nan"],
)
def test_affine_origin_step_conventions(values):
    representation = _affine_origin_step(values)
    if values.size == 0:
        assert representation == (0.0, 1.0)
    elif values.size < 3 and np.all(np.isfinite(values)):
        assert representation is not None
        assert _representation_error(values, representation) <= _floor(values)
    else:
        # Jitter/geometric/decreasing/NaN axes have no verified
        # fixed-origin representation.
        if values.size >= 3:
            assert representation is None or values.size == 2


def test_exact_check_distinguishes_roundoff_from_exact_reconstruction():
    # Uniform up to round-off, but x0/dx from the first interval do not
    # reproduce every sample: affine-only exports accept it, explicit-coordinate
    # imports keep the samples.
    values = np.linspace(1, 10, 1000)
    assert affine_representable_axis(values)
    assert not exactly_affine_axis(values)
    assert exactly_affine_axis(np.arange(16) * 0.25 + 3.0)
