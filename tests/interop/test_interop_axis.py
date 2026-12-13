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


def test_affine_origin_step_per_bin_bound_intersection_regression():
    # Every bin is perturbed by a few ULP at 1e9; the old centred guard
    # accepts the axis and step 1.0 reconstructs within the floor, but
    # least-squares/endpoint cadences miss the floor. The intersection
    # of the per-bin fixed-origin cadence bounds contains a verified
    # cadence.
    values = (
        1e9
        + np.arange(7, dtype=float)
        + np.spacing(1e9) * np.array([0, -4, 7, 2, -3, -3, -2], dtype=float)
    )
    assert affine_representable_axis(values)
    step_one_error = _representation_error(values, (values[0], 1.0))
    assert step_one_error <= _floor(values)
    assert step_one_error == pytest.approx(7 * np.spacing(1e9))

    representation = _affine_origin_step(values)
    assert representation is not None
    origin, cadence = representation
    assert origin == values[0]
    assert cadence > 0
    assert _representation_error(values, representation) <= _floor(values)


def test_affine_origin_step_float64_rebuild_monotonicity_regression():
    # Exact-arithmetic bound midpoints round to a cadence whose float64
    # reconstruction misses the floor by 1 ULP of the axis, although
    # the original cadence reconstructs within it. The ordered-bit
    # binary search over actual float64 rebuilding must find one.
    step = 0.009825162765244836
    values = 1.0 + np.arange(100, dtype=float) * step
    values[67] += 7 * np.spacing(1.0)
    values[94] -= 7 * np.spacing(1.0)
    assert affine_representable_axis(values)
    assert _representation_error(values, (values[0], step)) <= _floor(values)

    representation = _affine_origin_step(values)
    assert representation is not None
    origin, cadence = representation
    assert origin == values[0]
    assert np.isfinite(cadence) and cadence > 4 * _floor(values)
    assert _representation_error(values, representation) <= _floor(values)


def test_affine_origin_step_exact_only_tight_grid():
    # Exact reconstruction at a cadence below 4*floor whose first
    # interval is not the exact cadence: neither the old guard nor any
    # approximate cadence accepts it, but the tolerance-0 upper search
    # finds a cadence that rebuilds the axis exactly.
    origin = 1e9
    q = np.spacing(origin)
    values = origin + np.arange(5) * (149 * q / 128)
    np.testing.assert_array_equal((values - origin) / q, [0, 1, 2, 3, 5])
    assert not affine_representable_axis(values)

    representation = _affine_origin_step(values)
    assert representation is not None
    found_origin, cadence = representation
    assert found_origin == origin
    assert cadence > 0
    np.testing.assert_array_equal(
        found_origin + np.arange(values.size, dtype=float) * cadence, values
    )


def test_affine_origin_step_overflow_under_strict_errstate():
    # Internal overflow/invalid results are suppressed so the intended
    # rejection is returned even under a strict floating-point state.
    with np.errstate(all="raise"):
        assert _affine_origin_step(np.array([-1e308, 0.0, 1e308])) is None
        assert _affine_origin_step(np.array([-1e308, 1e308])) is None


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


def test_affine_origin_step_exact_tight_grid_at_high_origin():
    # Exact grid whose cadence is below a quarter of the representation
    # floor: first-cadence reconstruction is exactly equal, so it must
    # be preserved even though approximate output at this cadence
    # would fail the floor/cadence guard.
    origin = 1e9
    step = 2 * np.spacing(origin)
    values = origin + step * np.arange(32)
    assert affine_representable_axis(values)
    assert np.array_equal(origin + np.arange(32) * step, values)
    assert _floor(values) >= 0.25 * step
    assert _affine_origin_step(values) == (origin, step)

    # Perturbing the last sample by 1 ULP breaks the original cadence,
    # but a tolerance-0 exact cadence rebuilds the perturbed axis
    # exactly, so it is accepted (exactly, not approximately).
    perturbed = values.copy()
    perturbed[-1] += np.spacing(perturbed[-1])
    assert not affine_representable_axis(perturbed)
    representation = _affine_origin_step(perturbed)
    assert representation is not None
    found_origin, cadence = representation
    np.testing.assert_array_equal(
        found_origin + np.arange(perturbed.size, dtype=float) * cadence, perturbed
    )


def test_affine_origin_step_two_point_overflow_is_not_representable():
    with np.errstate(over="ignore", invalid="ignore"):
        assert _affine_origin_step(np.array([-1e308, 1e308])) is None
    assert _affine_origin_step(np.array([5.0, 7.0])) == (5.0, 2.0)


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
