"""Tests for LALSuite interoperability.

These tests inject a mock ``gwexpy.utils.lal`` into ``sys.modules`` so they
run without requiring LALSuite to be installed.
"""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import astropy.units as u
import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Module-level sys.modules injection for gwexpy.utils.lal
# ---------------------------------------------------------------------------


def _make_lal_utils_mock(unit=u.m):
    """Return a fake gwexpy.utils.lal module."""
    mod = MagicMock(spec=ModuleType)
    mod.from_lal_unit = MagicMock(return_value=unit)
    mod.LAL_TYPE_FROM_NUMPY = {
        np.dtype("float64").type: "REAL8",
        np.dtype("complex128").type: "COMPLEX16",
    }

    def _create_ts(name, epoch, f0_unused, dt, unit, n):
        lalts = MagicMock()
        lalts.data = SimpleNamespace(data=np.zeros(n))
        return lalts

    mod.find_typed_function = MagicMock(return_value=_create_ts)
    mod.to_lal_ligotimegps = MagicMock(return_value=MagicMock())
    mod.to_lal_unit = MagicMock(return_value=MagicMock())
    return mod


@pytest.fixture()
def lal_utils_mock():
    """Inject a fake gwexpy.utils.lal into sys.modules for the duration of the test."""
    mock = _make_lal_utils_mock()
    original = sys.modules.get("gwexpy.utils.lal")
    sys.modules["gwexpy.utils.lal"] = mock
    yield mock
    if original is None:
        sys.modules.pop("gwexpy.utils.lal", None)
    else:
        sys.modules["gwexpy.utils.lal"] = original


# ---------------------------------------------------------------------------
# Mock LAL struct helpers
# ---------------------------------------------------------------------------


def _make_lal_timeseries(data, epoch=1e9, dt=1 / 1024.0, name="test", unit_str="m"):
    lalts = SimpleNamespace()
    lalts.data = SimpleNamespace(data=np.asarray(data, dtype=np.float64))
    lalts.epoch = epoch
    lalts.deltaT = dt
    lalts.name = name
    lalts.sampleUnits = unit_str
    return lalts


def _make_lal_frequencyseries(
    data, epoch=1e9, f0=0.0, df=1.0, name="test", unit_str="1/sqrt(Hz)"
):
    lalfs = SimpleNamespace()
    lalfs.data = SimpleNamespace(data=np.asarray(data))
    lalfs.epoch = epoch
    lalfs.f0 = f0
    lalfs.deltaF = df
    lalfs.name = name
    lalfs.sampleUnits = unit_str
    return lalfs


# ---------------------------------------------------------------------------
# Imports (after fixture setup concept; done lazily to avoid circular issues)
# ---------------------------------------------------------------------------

from gwexpy.frequencyseries import FrequencySeries
from gwexpy.interop.lal_ import (
    from_lal_frequencyseries,
    from_lal_timeseries,
    to_lal_frequencyseries,
    to_lal_timeseries,
)
from gwexpy.timeseries import TimeSeries

# ---------------------------------------------------------------------------
# from_lal_timeseries
# ---------------------------------------------------------------------------


class TestFromLalTimeSeries:
    def test_basic_data_preserved(self, lal_utils_mock):
        data = np.array([1.0, 2.0, 3.0, 4.0])
        lalts = _make_lal_timeseries(data)

        with patch("gwexpy.interop.lal_.require_optional", return_value=MagicMock()):
            ts = from_lal_timeseries(TimeSeries, lalts)

        np.testing.assert_allclose(ts.value, data)

    def test_epoch_preserved(self, lal_utils_mock):
        data = np.zeros(256)
        lalts = _make_lal_timeseries(data, epoch=1234567890.5)

        with patch("gwexpy.interop.lal_.require_optional", return_value=MagicMock()):
            ts = from_lal_timeseries(TimeSeries, lalts)

        assert float(ts.t0.value) == pytest.approx(1234567890.5)

    def test_dt_preserved(self, lal_utils_mock):
        data = np.zeros(512)
        lalts = _make_lal_timeseries(data, dt=1 / 512.0)

        with patch("gwexpy.interop.lal_.require_optional", return_value=MagicMock()):
            ts = from_lal_timeseries(TimeSeries, lalts)

        assert float(ts.dt.value) == pytest.approx(1 / 512.0)

    def test_name_preserved(self, lal_utils_mock):
        data = np.zeros(64)
        lalts = _make_lal_timeseries(data, name="K1:TEST-CHANNEL")

        with patch("gwexpy.interop.lal_.require_optional", return_value=MagicMock()):
            ts = from_lal_timeseries(TimeSeries, lalts)

        assert ts.name == "K1:TEST-CHANNEL"

    def test_returns_gwexpy_type(self, lal_utils_mock):
        data = np.zeros(64)
        lalts = _make_lal_timeseries(data)

        with patch("gwexpy.interop.lal_.require_optional", return_value=MagicMock()):
            ts = from_lal_timeseries(TimeSeries, lalts)

        assert isinstance(ts, TimeSeries)

    def test_copy_true(self, lal_utils_mock):
        data = np.array([1.0, 2.0, 3.0])
        lalts = _make_lal_timeseries(data)

        with patch("gwexpy.interop.lal_.require_optional", return_value=MagicMock()):
            ts = from_lal_timeseries(TimeSeries, lalts, copy=True)

        # Modifying original should not affect ts
        lalts.data.data[0] = 999.0
        assert ts.value[0] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# from_lal_frequencyseries
# ---------------------------------------------------------------------------


class TestFromLalFrequencySeries:
    def test_basic_data_preserved(self, lal_utils_mock):
        data = np.array([1.0 + 0j, 2.0 + 1j, 3.0 - 1j])
        lalfs = _make_lal_frequencyseries(data, f0=0.0, df=1.0)

        lal_utils_mock.from_lal_unit.return_value = u.Unit("1/sqrt(Hz)")
        with patch("gwexpy.interop.lal_.require_optional", return_value=MagicMock()):
            fs = from_lal_frequencyseries(FrequencySeries, lalfs)

        np.testing.assert_allclose(fs.value, data)

    def test_frequencies_constructed(self, lal_utils_mock):
        data = np.zeros(10)
        lalfs = _make_lal_frequencyseries(data, f0=10.0, df=2.0)

        with patch("gwexpy.interop.lal_.require_optional", return_value=MagicMock()):
            fs = from_lal_frequencyseries(FrequencySeries, lalfs)

        expected = 10.0 + np.arange(10) * 2.0
        np.testing.assert_allclose(fs.frequencies.value, expected)

    def test_epoch_preserved(self, lal_utils_mock):
        data = np.zeros(64)
        lalfs = _make_lal_frequencyseries(data, epoch=1234567890.0)

        with patch("gwexpy.interop.lal_.require_optional", return_value=MagicMock()):
            fs = from_lal_frequencyseries(FrequencySeries, lalfs)

        assert float(fs.epoch.value) == pytest.approx(1234567890.0)

    def test_returns_gwexpy_type(self, lal_utils_mock):
        data = np.zeros(32)
        lalfs = _make_lal_frequencyseries(data)

        with patch("gwexpy.interop.lal_.require_optional", return_value=MagicMock()):
            fs = from_lal_frequencyseries(FrequencySeries, lalfs)

        assert isinstance(fs, FrequencySeries)


# ---------------------------------------------------------------------------
# to_lal_timeseries
# ---------------------------------------------------------------------------


class TestToLalTimeSeries:
    def test_data_transferred(self, lal_utils_mock):
        data = np.array([1.0, 2.0, 3.0, 4.0])
        ts = TimeSeries(data, t0=1e9, dt=1 / 1024.0, name="K1:TEST", unit="m")

        lalts_mock = MagicMock()
        lalts_mock.data = SimpleNamespace(data=np.zeros(len(data)))
        lal_utils_mock.find_typed_function.return_value = lambda *a, **k: lalts_mock

        with patch("gwexpy.interop.lal_.require_optional", return_value=MagicMock()):
            result = to_lal_timeseries(ts)

        np.testing.assert_allclose(result.data.data, data)


# ---------------------------------------------------------------------------
# to_lal_frequencyseries
# ---------------------------------------------------------------------------


class TestToLalFrequencySeries:
    def test_data_transferred(self, lal_utils_mock):
        data = np.zeros(64)
        fs = FrequencySeries(data, frequencies=np.arange(64, dtype=float))

        lalfs_mock = MagicMock()
        lalfs_mock.data = SimpleNamespace(data=np.zeros(len(data)))
        lal_utils_mock.find_typed_function.return_value = lambda *a, **k: lalfs_mock

        with patch("gwexpy.interop.lal_.require_optional", return_value=MagicMock()):
            result = to_lal_frequencyseries(fs)

        np.testing.assert_allclose(result.data.data, data)

    @pytest.mark.parametrize(
        "freqs",
        [
            np.geomspace(1.0, 10.0, 16),
            np.array([0.0, 1e-20, 3e-20, 6e-20]),
            np.array([3.0, 2.0, 1.0]),
        ],
    )
    def test_irregular_or_non_increasing_frequency_axis_raises(
        self, lal_utils_mock, freqs
    ):
        fs = FrequencySeries(np.zeros(len(freqs)), frequencies=freqs)
        with patch("gwexpy.interop.lal_.require_optional", return_value=MagicMock()):
            with pytest.raises(ValueError, match="irregular|non-increasing"):
                to_lal_frequencyseries(fs)

    def test_near_regular_frequency_axis_rejects_lossy_export(self, lal_utils_mock):
        freqs = np.array([0.0, 1.0, 2.0 + 1e-7, 3.0 + 2e-7])
        fs = FrequencySeries(np.zeros(freqs.size), frequencies=freqs)
        with patch("gwexpy.interop.lal_.require_optional", return_value=MagicMock()):
            with pytest.raises(ValueError, match="irregular"):
                to_lal_frequencyseries(fs)

    def test_gwpy_regular_jitter_axis_rejects_lossy_export(self, lal_utils_mock):
        # GWpy's absolute 1e-8 tolerance calls this axis regular (#887).
        freqs = np.arange(100) * 1e-6 + np.where(np.arange(100) % 2, 1e-9, 0.0)
        fs = FrequencySeries(np.zeros(freqs.size), frequencies=freqs)
        assert fs.xindex.regular
        with patch("gwexpy.interop.lal_.require_optional", return_value=MagicMock()):
            with pytest.raises(ValueError, match="irregular"):
                to_lal_frequencyseries(fs)

    @pytest.mark.parametrize(
        "fs",
        [
            FrequencySeries(np.zeros(300), f0=10.0, df=1 / 3),
            FrequencySeries(np.zeros(1000), frequencies=np.linspace(1, 10, 1000)),
        ],
        ids=["define-1/3", "linspace"],
    )
    def test_uniform_axis_with_float_roundoff_is_exported(self, lal_utils_mock, fs):
        create = MagicMock()
        create.return_value.data = SimpleNamespace(data=np.zeros(len(fs)))
        lal_utils_mock.find_typed_function.return_value = create
        with patch("gwexpy.interop.lal_.require_optional", return_value=MagicMock()):
            to_lal_frequencyseries(fs)
        freqs = np.asarray(fs.frequencies.value, dtype=float)
        _, _, f0, df, _, length = create.call_args.args
        assert f0 == freqs[0]
        assert length == len(fs)
        # The returned (f0, df) must physically reconstruct the axis
        # within the float64 floor; the first interval is kept only
        # when it already does so (the define case), not assumed.
        floor = 4 * np.finfo(float).eps * np.max(np.abs(freqs))
        rebuilt = f0 + np.arange(freqs.size, dtype=float) * df
        assert np.max(np.abs(rebuilt - freqs)) <= floor

    def test_exact_tight_grid_at_high_origin_is_exported(self, lal_utils_mock):
        # Cadence below a quarter of the float64 floor, but the
        # reconstruction is exact, so (f0, df) are preserved.
        origin = 1e9
        step = 2 * np.spacing(origin)
        freqs = origin + step * np.arange(32)
        fs = FrequencySeries(np.zeros(freqs.size), frequencies=freqs)
        create = MagicMock()
        create.return_value.data = SimpleNamespace(data=np.zeros(len(fs)))
        lal_utils_mock.find_typed_function.return_value = create
        with patch("gwexpy.interop.lal_.require_optional", return_value=MagicMock()):
            to_lal_frequencyseries(fs)
        _, _, f0, df, _, length = create.call_args.args
        stored = np.asarray(fs.frequencies.value, dtype=float)
        assert (f0, df, length) == (origin, step, len(fs))
        rebuilt = f0 + np.arange(stored.size, dtype=float) * df
        np.testing.assert_array_equal(rebuilt, stored)

    def test_per_bin_bound_intersection_axis_is_exported(self, lal_utils_mock):
        # Jittered 7-bin axis at 1e9 accepted by the old guard; the
        # returned (f0, df) must reconstruct it within the floor.
        freqs = (
            1e9
            + np.arange(7, dtype=float)
            + np.spacing(1e9) * np.array([0, -4, 7, 2, -3, -3, -2], dtype=float)
        )
        fs = FrequencySeries(np.zeros(freqs.size), frequencies=freqs)
        create = MagicMock()
        create.return_value.data = SimpleNamespace(data=np.zeros(len(fs)))
        lal_utils_mock.find_typed_function.return_value = create
        with patch("gwexpy.interop.lal_.require_optional", return_value=MagicMock()):
            to_lal_frequencyseries(fs)
        _, _, f0, df, _, length = create.call_args.args
        stored = np.asarray(fs.frequencies.value, dtype=float)
        floor = 4 * np.finfo(float).eps * np.max(np.abs(stored))
        assert (f0, length) == (stored[0], len(fs))
        rebuilt = f0 + np.arange(stored.size, dtype=float) * df
        assert np.max(np.abs(rebuilt - stored)) <= floor

    def test_float64_rebuild_monotonicity_axis_is_exported(self, lal_utils_mock):
        step = 0.009825162765244836
        freqs = 1.0 + np.arange(100, dtype=float) * step
        freqs[67] += 7 * np.spacing(1.0)
        freqs[94] -= 7 * np.spacing(1.0)
        fs = FrequencySeries(np.zeros(freqs.size), frequencies=freqs)
        create = MagicMock()
        create.return_value.data = SimpleNamespace(data=np.zeros(len(fs)))
        lal_utils_mock.find_typed_function.return_value = create
        with patch("gwexpy.interop.lal_.require_optional", return_value=MagicMock()):
            to_lal_frequencyseries(fs)
        _, _, f0, df, _, length = create.call_args.args
        stored = np.asarray(fs.frequencies.value, dtype=float)
        floor = 4 * np.finfo(float).eps * np.max(np.abs(stored))
        assert (f0, length) == (stored[0], len(fs))
        rebuilt = f0 + np.arange(stored.size, dtype=float) * df
        assert np.max(np.abs(rebuilt - stored)) <= floor

    @pytest.mark.parametrize("step", [1.0, 0.25])
    def test_high_origin_bin1_ulp_outlier_does_not_accumulate(
        self, lal_utils_mock, step
    ):
        # Mock LAL capture (real LAL unit adapter is a separate
        # pre-existing issue): the create call receives f0/deltaF.
        freqs = 1e9 + np.arange(10001, dtype=float) * step
        freqs[1] = np.nextafter(freqs[1], np.inf)
        fs = FrequencySeries(np.zeros(freqs.size), frequencies=freqs)
        create = MagicMock()
        create.return_value.data = SimpleNamespace(data=np.zeros(len(fs)))
        lal_utils_mock.find_typed_function.return_value = create
        with patch("gwexpy.interop.lal_.require_optional", return_value=MagicMock()):
            to_lal_frequencyseries(fs)
        _, _, f0, df, _, length = create.call_args.args
        stored = np.asarray(fs.frequencies.value, dtype=float)
        floor = 4 * np.finfo(float).eps * np.max(np.abs(stored))
        first_error = np.max(
            np.abs(
                stored[0] + np.arange(stored.size) * (stored[1] - stored[0]) - stored
            )
        )
        assert first_error > floor  # regression would fail on first interval
        assert (f0, length) == (stored[0], len(fs))
        assert df == step
        rebuilt = f0 + np.arange(stored.size, dtype=float) * df
        assert np.max(np.abs(rebuilt - stored)) <= floor


# ---------------------------------------------------------------------------
# Missing LAL (import error)
# ---------------------------------------------------------------------------


class TestMissingLal:
    def test_from_lal_timeseries_raises_importerror(self):
        lalts = _make_lal_timeseries(np.zeros(4))
        with patch(
            "gwexpy.interop.lal_.require_optional",
            side_effect=ImportError("lal not installed"),
        ):
            with pytest.raises(ImportError, match="lal"):
                from_lal_timeseries(TimeSeries, lalts)

    def test_from_lal_frequencyseries_raises_importerror(self):
        lalfs = _make_lal_frequencyseries(np.zeros(4))
        with patch(
            "gwexpy.interop.lal_.require_optional",
            side_effect=ImportError("lal not installed"),
        ):
            with pytest.raises(ImportError, match="lal"):
                from_lal_frequencyseries(FrequencySeries, lalfs)
