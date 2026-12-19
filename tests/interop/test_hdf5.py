"""Tests for gwexpy/interop/hdf5_.py."""

from __future__ import annotations

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from gwexpy.interop.hdf5_ import from_hdf5, to_hdf5
from gwexpy.timeseries import TimeSeries


def _make_ts(n=8, t0=0.0, dt=1.0, unit="m", name="ch"):
    return TimeSeries(np.arange(float(n)), t0=t0, dt=dt, unit=unit, name=name)


class TestToHdf5:
    def test_basic_write(self, tmp_path):
        ts = _make_ts()
        fp = tmp_path / "ts.h5"
        with h5py.File(fp, "w") as h5f:
            to_hdf5(ts, h5f, "channel")
        with h5py.File(fp, "r") as h5f:
            assert "channel" in h5f

    def test_attrs_stored(self, tmp_path):
        ts = _make_ts(t0=100.0, dt=0.5, unit="s")
        fp = tmp_path / "ts.h5"
        with h5py.File(fp, "w") as h5f:
            to_hdf5(ts, h5f, "ch")
        with h5py.File(fp, "r") as h5f:
            assert h5f["ch"].attrs["t0"] == pytest.approx(100.0)
            assert h5f["ch"].attrs["dt"] == pytest.approx(0.5)
            assert h5f["ch"].attrs["unit"] == "s"

    def test_overwrite_false_raises(self, tmp_path):
        ts = _make_ts()
        fp = tmp_path / "ts.h5"
        with h5py.File(fp, "w") as h5f:
            to_hdf5(ts, h5f, "ch")
            with pytest.raises(OSError, match="exists"):
                to_hdf5(ts, h5f, "ch", overwrite=False)

    def test_overwrite_true_replaces(self, tmp_path):
        ts = _make_ts()
        fp = tmp_path / "ts.h5"
        with h5py.File(fp, "w") as h5f:
            to_hdf5(ts, h5f, "ch")
            to_hdf5(ts, h5f, "ch", overwrite=True)  # should not raise

    def test_name_attr_stored(self, tmp_path):
        ts = _make_ts(name="myname")
        fp = tmp_path / "ts.h5"
        with h5py.File(fp, "w") as h5f:
            to_hdf5(ts, h5f, "ch")
        with h5py.File(fp, "r") as h5f:
            assert h5f["ch"].attrs.get("name") == "myname"


class TestFromHdf5:
    def test_basic_roundtrip(self, tmp_path):
        ts = _make_ts(n=5)
        fp = tmp_path / "ts.h5"
        with h5py.File(fp, "w") as h5f:
            to_hdf5(ts, h5f, "ch")
            ts2 = from_hdf5(TimeSeries, h5f, "ch")
        np.testing.assert_array_equal(ts2.value, ts.value)

    def test_t0_restored(self, tmp_path):
        ts = _make_ts(t0=50.0)
        fp = tmp_path / "ts.h5"
        with h5py.File(fp, "w") as h5f:
            to_hdf5(ts, h5f, "ch")
            ts2 = from_hdf5(TimeSeries, h5f, "ch")
        assert ts2.t0.value == pytest.approx(50.0)

    def test_dt_restored(self, tmp_path):
        ts = _make_ts(dt=0.25)
        fp = tmp_path / "ts.h5"
        with h5py.File(fp, "w") as h5f:
            to_hdf5(ts, h5f, "ch")
            ts2 = from_hdf5(TimeSeries, h5f, "ch")
        assert ts2.dt.value == pytest.approx(0.25)

    def test_unit_restored(self, tmp_path):
        ts = _make_ts(unit="km")
        fp = tmp_path / "ts.h5"
        with h5py.File(fp, "w") as h5f:
            to_hdf5(ts, h5f, "ch")
            ts2 = from_hdf5(TimeSeries, h5f, "ch")
        assert str(ts2.unit) == "km"

    def test_channel_roundtrip(self, tmp_path):
        # W4-9: to_hdf5 writes channel; from_hdf5 must read it back.
        ts = TimeSeries(
            np.arange(5.0), t0=0.0, dt=1.0, unit="m", channel="X1:TEST-CHAN"
        )
        fp = tmp_path / "ts.h5"
        with h5py.File(fp, "w") as h5f:
            to_hdf5(ts, h5f, "ch")
            ts2 = from_hdf5(TimeSeries, h5f, "ch")
        assert str(ts2.channel) == "X1:TEST-CHAN"

    def test_user_channel_when_absent(self, tmp_path):
        ts = _make_ts()  # no channel
        fp = tmp_path / "ts.h5"
        with h5py.File(fp, "w") as h5f:
            to_hdf5(ts, h5f, "ch")
            ts2 = from_hdf5(TimeSeries, h5f, "ch", channel="X1:SUPPLIED")
        assert str(ts2.channel) == "X1:SUPPLIED"

    def test_missing_timing_warns(self, tmp_path):
        # A dataset without t0/dt attributes should warn (not silently default).
        fp = tmp_path / "raw.h5"
        with h5py.File(fp, "w") as h5f:
            h5f.create_dataset("ch", data=np.arange(5.0))
        with h5py.File(fp, "r") as h5f:
            with pytest.warns(UserWarning, match="timing metadata"):
                ts2 = from_hdf5(TimeSeries, h5f, "ch")
        assert ts2.t0.value == pytest.approx(0.0)
        assert ts2.dt.value == pytest.approx(1.0)

    def test_explicit_timing_no_warning(self, tmp_path):
        import warnings

        fp = tmp_path / "raw.h5"
        with h5py.File(fp, "w") as h5f:
            h5f.create_dataset("ch", data=np.arange(5.0))
        with h5py.File(fp, "r") as h5f:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                ts2 = from_hdf5(TimeSeries, h5f, "ch", t0=0.0, dt=2.0)
        assert ts2.t0.value == pytest.approx(0.0)
        assert ts2.dt.value == pytest.approx(2.0)


class TestExternalHdf5Dataset:
    def test_h5py_authored_dataset_via_from_hdf5_dataset(self, tmp_path):
        # Authored directly with h5py, not via the GWexpy writer, so the
        # reader is checked against an independent on-disk layout.
        data = np.array([0.5, -1.25, 2.0, 3.75, -0.125, 42.0], dtype=np.float32)
        t0 = 1234567892.0
        dt = 0.25  # exact binary fraction; the GPS grid below is exact too
        expected_times = t0 + dt * np.arange(data.size, dtype=np.float64)

        fp = tmp_path / "external.h5"
        path = "strain"
        with h5py.File(fp, "w") as h5f:
            dset = h5f.create_dataset(
                path, data=data, chunks=(2,), compression="gzip", compression_opts=4
            )
            dset.attrs["t0"] = t0
            dset.attrs["dt"] = dt
            dset.attrs["unit"] = "m"
            dset.attrs["name"] = "external"
            dset.attrs["channel"] = "X1:EXT-CHAN"

        # Read after closing via the public TimeSeries wrapper.
        with h5py.File(fp, "r") as h5f:
            original = h5f[path]
            assert original.compression == "gzip"
            assert original.chunks == (2,)
            attrs_before = dict(original.attrs)
            values_before = original[()]

            ts = TimeSeries.from_hdf5_dataset(h5f, path)
            assert ts.value.dtype == data.dtype
            np.testing.assert_array_equal(ts.value, data)
            assert ts.t0.value == t0
            assert ts.dt.value == dt
            np.testing.assert_array_equal(ts.times.value, expected_times)
            assert str(ts.unit) == "m"
            assert ts.name == "external"
            assert str(ts.channel) == "X1:EXT-CHAN"

            # Explicit arguments take priority over stored attributes,
            # even when they contradict them.
            override_t0 = t0 + 100.0
            override_dt = 0.5
            expected_override_times = override_t0 + override_dt * np.arange(
                data.size, dtype=np.float64
            )
            overridden = TimeSeries.from_hdf5_dataset(
                h5f,
                path,
                unit="s",
                name="override",
                channel="X1:OVERRIDE",
                t0=override_t0,
                dt=override_dt,
            )
            assert overridden.t0.value == override_t0
            assert overridden.dt.value == override_dt
            np.testing.assert_array_equal(
                overridden.times.value, expected_override_times
            )
            assert str(overridden.unit) == "s"
            assert overridden.name == "override"
            assert str(overridden.channel) == "X1:OVERRIDE"
            assert overridden.value.dtype == data.dtype
            np.testing.assert_array_equal(overridden.value, data)

            # Neither read mutated the stored dataset.
            assert dict(original.attrs) == attrs_before
            np.testing.assert_array_equal(original[()], values_before)
