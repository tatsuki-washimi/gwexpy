"""Tests for Zarr reader/writer roundtrip."""

import json
import os
from collections import OrderedDict

import numpy as np
import pytest

zarr = pytest.importorskip("zarr")
if os.environ.get("GWEXPY_ALLOW_ZARR", "") != "1":
    pytest.skip("zarr tests require GWEXPY_ALLOW_ZARR=1", allow_module_level=True)

from gwexpy.timeseries import TimeSeries, TimeSeriesDict, TimeSeriesMatrix

_T0 = 1_234_567_890.25
_SAMPLE_RATE = 16.0


def _native_zarr_series(path, values, *, t0=_T0):
    """Create a one-channel native Zarr fixture without GWexpy's writer."""
    store = zarr.open_group(str(path), mode="w")
    creator = getattr(store, "create_array", None) or store.create_dataset
    array = creator("signal", data=np.asarray(values))
    array.attrs["sample_rate"] = _SAMPLE_RATE
    array.attrs["t0"] = t0
    array.attrs["unit"] = "V"
    return path


def _native_zarr_matrix(path, channels):
    """Create a native Zarr matrix fixture with per-cell matrix metadata."""
    store = zarr.open_group(str(path), mode="w")
    creator = getattr(store, "create_array", None) or store.create_dataset
    for col_index, (name, values, t0) in enumerate(channels):
        array = creator(name, data=np.asarray(values))
        array.attrs.update(
            {
                "sample_rate": _SAMPLE_RATE,
                "t0": t0,
                "unit": "V",
                "gwexpy_row_key": json.dumps("row0"),
                "gwexpy_col_key": json.dumps(f"col{col_index}"),
                "gwexpy_key_format": "json",
                "gwexpy_row_index": 0,
                "gwexpy_col_index": col_index,
            }
        )
    return path


def _native_zarr_channels(path, channels):
    """Create a native multi-channel Zarr store without matrix metadata."""
    store = zarr.open_group(str(path), mode="w")
    creator = getattr(store, "create_array", None) or store.create_dataset
    for name, values in channels.items():
        array = creator(name, data=np.asarray(values))
        array.attrs["sample_rate"] = _SAMPLE_RATE
        array.attrs["t0"] = _T0
        array.attrs["unit"] = "V"
    return path


_LOSSLESS_ZARR_VALUES = (
    pytest.param(
        np.array([2**53 + 1, -(2**53) - 3, 17], dtype=np.int64),
        id="int64",
    ),
    pytest.param(
        np.array([1 + 2j, -3 + 4j, 5 - 6j], dtype=np.complex64),
        id="complex64",
    ),
    pytest.param(
        np.array([1.1 + 2.2j, -3.3 + 4.4j, 5.5 - 6.6j], dtype=np.complex128),
        id="complex128",
    ),
)
_LOSSLESS_ZARR_READ_VALUES = (
    *_LOSSLESS_ZARR_VALUES,
    pytest.param(
        np.array([2**63 + 1, 2**64 - 1, 17], dtype=np.uint64),
        id="uint64",
    ),
)


@pytest.mark.parametrize("values", _LOSSLESS_ZARR_READ_VALUES)
@pytest.mark.parametrize("reader_kind", ["single", "dict", "matrix"])
def test_public_zarr_reads_preserve_int64_and_complex_values(
    tmp_path, values, reader_kind
):
    path = _native_zarr_series(tmp_path / f"native-{reader_kind}.zarr", values)
    readers = {
        "single": lambda: TimeSeries.read(path, format="zarr"),
        "dict": lambda: TimeSeriesDict.read(path, format="zarr")["signal"],
        "matrix": lambda: TimeSeriesMatrix.read(path, format="zarr")[0, 0],
    }

    loaded = readers[reader_kind]()
    actual = np.asarray(loaded.value)

    assert actual.dtype == values.dtype
    assert str(loaded.unit) == "V"
    assert float(loaded.t0.value).hex() == _T0.hex()
    assert float(loaded.dt.value).hex() == (1.0 / _SAMPLE_RATE).hex()
    np.testing.assert_array_equal(actual, values)
    if np.iscomplexobj(values):
        np.testing.assert_array_equal(np.real(actual), np.real(values))
        np.testing.assert_array_equal(np.imag(actual), np.imag(values))
        np.testing.assert_array_equal(np.angle(actual), np.angle(values))


@pytest.mark.parametrize("values", _LOSSLESS_ZARR_VALUES)
@pytest.mark.parametrize("writer_kind", ["single", "dict", "matrix"])
def test_public_zarr_writes_preserve_int64_and_complex_values(
    tmp_path, values, writer_kind
):
    path = tmp_path / f"written-{writer_kind}.zarr"
    series = TimeSeries(
        values,
        t0=_T0,
        sample_rate=_SAMPLE_RATE,
        name="signal",
        unit="V",
    )
    writers = {
        "single": lambda: series.write(path, format="zarr"),
        "dict": lambda: TimeSeriesDict({"signal": series}).write(path, format="zarr"),
        "matrix": lambda: TimeSeriesMatrix(
            values.reshape(1, 1, -1),
            t0=_T0,
            sample_rate=_SAMPLE_RATE,
            unit="V",
        ).write(path, format="zarr"),
    }

    writers[writer_kind]()
    store = zarr.open_group(str(path), mode="r")
    actual = np.asarray(store[next(iter(store.keys()))][:])
    attrs = dict(store[next(iter(store.keys()))].attrs)

    assert actual.dtype == values.dtype
    assert attrs["t0"] == _T0
    assert attrs["sample_rate"] == _SAMPLE_RATE
    assert attrs["unit"] == "V"
    np.testing.assert_array_equal(actual, values)
    if np.iscomplexobj(values):
        np.testing.assert_array_equal(np.real(actual), np.real(values))
        np.testing.assert_array_equal(np.imag(actual), np.imag(values))
        np.testing.assert_array_equal(np.angle(actual), np.angle(values))

    if writer_kind == "matrix":
        loaded_matrix = TimeSeriesMatrix.read(path, format="zarr")
        assert loaded_matrix.value.dtype == values.dtype
        np.testing.assert_array_equal(loaded_matrix.value[0, 0], values)


def test_public_zarr_read_write_roundtrip_preserves_uint64(tmp_path):
    values = np.array([2**63 + 1, 2**64 - 1, 17], dtype=np.uint64)
    native_path = _native_zarr_series(tmp_path / "native-uint64.zarr", values)
    loaded = TimeSeries.read(native_path, format="zarr")
    output_path = tmp_path / "roundtrip-uint64.zarr"

    loaded.write(output_path, format="zarr")

    store = zarr.open_group(str(output_path), mode="r")
    written = np.asarray(store["signal"][:])
    assert written.dtype == np.dtype(np.uint64)
    np.testing.assert_array_equal(written, values)


def test_public_single_timeseries_auto_reads_zarr_store(tmp_path):
    values = np.array([2**53 + 1, -(2**53) - 3, 17], dtype=np.int64)
    path = _native_zarr_series(tmp_path / "single-auto.zarr", values)

    loaded = TimeSeries.read(path)

    assert loaded.name == "signal"
    assert str(loaded.unit) == "V"
    np.testing.assert_array_equal(loaded.value, values)


def test_public_zarr_matrix_rejects_mixed_dtypes_that_need_conversion(tmp_path):
    path = tmp_path / "mixed-dtypes.zarr"
    store = zarr.open_group(str(path), mode="w")
    creator = getattr(store, "create_array", None) or store.create_dataset
    channels = (
        ("float_channel", np.array([1.0, 2.0, 3.0], dtype=np.float64), "float", 0),
        (
            "int_channel",
            np.array([2**53 + 1, 2, 3], dtype=np.int64),
            "int",
            1,
        ),
    )
    for name, values, col_key, col_index in channels:
        array = creator(name, data=values)
        array.attrs.update(
            {
                "sample_rate": _SAMPLE_RATE,
                "t0": _T0,
                "unit": "V",
                "gwexpy_row_key": json.dumps("row0"),
                "gwexpy_col_key": json.dumps(col_key),
                "gwexpy_key_format": "json",
                "gwexpy_row_index": 0,
                "gwexpy_col_index": col_index,
            }
        )

    with pytest.raises(ValueError, match="different numeric dtypes"):
        TimeSeriesMatrix.read(path, format="zarr")


def test_public_matrix_read_preserves_multichannel_native_int64(tmp_path):
    values = np.array(
        [
            [2**53 + 1, -(2**53) - 3, 17],
            [2**53 + 5, -(2**53) - 7, 23],
        ],
        dtype=np.int64,
    )
    path = _native_zarr_channels(
        tmp_path / "native-multichannel.zarr",
        {"first": values[0], "second": values[1]},
    )

    loaded = TimeSeriesMatrix.read(path, format="zarr")

    assert loaded.value.dtype == np.dtype(np.int64)
    np.testing.assert_array_equal(loaded.value[:, 0, :], values)


def test_public_matrix_read_preserves_units_for_native_float_channels(tmp_path):
    path = _native_zarr_channels(
        tmp_path / "native-float-multichannel.zarr",
        {
            "first": np.array([1.0, 2.0, 3.0], dtype=np.float64),
            "second": np.array([4.0, 5.0, 6.0], dtype=np.float64),
        },
    )

    loaded = TimeSeriesMatrix.read(path, format="zarr")

    assert all(str(loaded[index, 0].unit) == "V" for index in range(2))
    np.testing.assert_array_equal(
        loaded.value[:, 0, :], [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    )


def test_public_matrix_read_rejects_native_matrix_cells_with_mismatched_epochs(
    tmp_path,
):
    path = _native_zarr_matrix(
        tmp_path / "native-mismatched-epochs.zarr",
        [
            ("first", [1.0, 2.0, 3.0], 1_234_567_890.25),
            ("second", [4.0, 5.0, 6.0], 1_234_567_890.251),
        ],
    )

    with pytest.raises(ValueError, match="matching t0"):
        TimeSeriesMatrix.read(path, format="zarr")


def test_public_matrix_read_rejects_lossy_mixed_dtype_zarr_stores(tmp_path):
    int_path = _native_zarr_series(
        tmp_path / "native-int64.zarr",
        np.array([2**53 + 1, 2**53 + 3], dtype=np.int64),
    )
    float_path = _native_zarr_series(
        tmp_path / "native-float64.zarr",
        np.array([1.25, 2.5], dtype=np.float64),
        t0=_T0 + 2 / _SAMPLE_RATE,
    )

    with pytest.raises(ValueError, match="different numeric dtypes"):
        TimeSeriesMatrix.read([int_path, float_path], format="zarr")


class TestZarrRoundtrip:
    def _write_matrix_array(
        self,
        store,
        name,
        data,
        *,
        sample_rate=16.0,
        t0=1000000000.0,
        unit=None,
        row_key=None,
        col_key=None,
        row_index=None,
        col_index=None,
        include_row_key=True,
        include_col_key=True,
    ):
        creator = getattr(store, "create_array", None) or store.create_dataset
        arr = creator(name, data=np.asarray(data, dtype=np.float64))
        arr.attrs["sample_rate"] = float(sample_rate)
        arr.attrs["dt"] = 1.0 / float(sample_rate)
        arr.attrs["t0"] = float(t0)
        if unit is not None:
            arr.attrs["unit"] = str(unit)

        if include_row_key:
            arr.attrs["gwexpy_row_key"] = json.dumps(row_key)
            arr.attrs["gwexpy_key_format"] = "json"
            if row_index is not None:
                arr.attrs["gwexpy_row_index"] = int(row_index)

        if include_col_key:
            arr.attrs["gwexpy_col_key"] = json.dumps(col_key)
            arr.attrs["gwexpy_key_format"] = "json"
            if col_index is not None:
                arr.attrs["gwexpy_col_index"] = int(col_index)

        return arr

    def test_single_channel_roundtrip(self, tmp_path):
        path = tmp_path / "test.zarr"
        data = np.arange(100, dtype=np.float64)
        ts = TimeSeries(data, t0=1000000000, sample_rate=100, name="ch0")

        tsd_out = TimeSeriesDict({"ch0": ts})
        tsd_out.write(str(path), format="zarr")

        tsd_in = TimeSeriesDict.read(str(path), format="zarr")
        assert "ch0" in tsd_in
        np.testing.assert_allclose(tsd_in["ch0"].value, data)
        assert np.isclose(tsd_in["ch0"].sample_rate.value, 100)

    def test_multi_channel_roundtrip(self, tmp_path):
        path = tmp_path / "multi.zarr"
        tsd_out = TimeSeriesDict(
            {
                "a": TimeSeries(np.ones(50), t0=0, sample_rate=10, name="a"),
                "b": TimeSeries(np.zeros(50), t0=0, sample_rate=10, name="b"),
            }
        )
        tsd_out.write(str(path), format="zarr")

        tsd_in = TimeSeriesDict.read(str(path), format="zarr")
        assert set(tsd_in.keys()) >= {"a", "b"}
        np.testing.assert_array_equal(tsd_in["a"].value, np.ones(50))

    def test_channel_selection_is_deterministic_and_fail_closed(self, tmp_path):
        """Selection order is explicit; absent/duplicate channels are errors (#614)."""
        path = tmp_path / "ordered.zarr"
        TimeSeriesDict(
            {
                "z": TimeSeries([1.0], t0=0.0, sample_rate=1.0),
                "a": TimeSeries([2.0], t0=0.0, sample_rate=1.0),
            }
        ).write(str(path), format="zarr")

        assert list(TimeSeriesDict.read(str(path), format="zarr")) == ["a", "z"]
        explicit = TimeSeriesDict.read(str(path), format="zarr", channels=["z", "a"])
        assert list(explicit) == ["z", "a"]
        with pytest.raises(ValueError, match="duplicate"):
            TimeSeriesDict.read(str(path), format="zarr", channels=["a", "a"])
        with pytest.raises(ValueError, match="missing"):
            TimeSeriesDict.read(str(path), format="zarr", channels=["missing"])

    def test_selected_channel_does_not_open_unselected_root_nodes(
        self, tmp_path, monkeypatch
    ):
        """Selected reads inspect only requested array metadata before payload."""
        path = tmp_path / "selected-metadata.zarr"
        TimeSeriesDict(
            {
                "selected": TimeSeries([1, 2, 3], t0=10.0, sample_rate=2.0, unit="V"),
                "unselected_a": TimeSeries([4, 5, 6], t0=10.0, sample_rate=2.0),
                "unselected_b": TimeSeries([7, 8, 9], t0=10.0, sample_rate=2.0),
            }
        ).write(str(path), format="zarr")

        counts = {"getitem": {}, "shape": {}, "payload": {}}
        real_open_group = zarr.open_group

        class TrackedArray:
            def __init__(self, array, key):
                self._array = array
                self._key = key

            def __getattr__(self, name):
                if name == "shape":
                    counts["shape"][self._key] = counts["shape"].get(self._key, 0) + 1
                return getattr(self._array, name)

            def __getitem__(self, item):
                counts["payload"][self._key] = counts["payload"].get(self._key, 0) + 1
                return self._array[item]

        class TrackedGroup:
            def __init__(self, group):
                self._group = group

            def keys(self):
                return self._group.keys()

            def __getitem__(self, key):
                counts["getitem"][str(key)] = counts["getitem"].get(str(key), 0) + 1
                return TrackedArray(self._group[key], str(key))

            def __getattr__(self, name):
                return getattr(self._group, name)

        monkeypatch.setattr(
            zarr,
            "open_group",
            lambda *args, **kwargs: TrackedGroup(real_open_group(*args, **kwargs)),
        )
        loaded = TimeSeriesDict.read(str(path), format="zarr", channels="selected")

        assert list(loaded) == ["selected"]
        np.testing.assert_array_equal(loaded["selected"].value, [1, 2, 3])
        assert loaded["selected"].name == "selected"
        assert float(loaded["selected"].t0.value) == 10.0
        assert float(loaded["selected"].sample_rate.value) == 2.0
        assert str(loaded["selected"].unit) == "V"
        assert set(counts["getitem"]) == {"selected"}
        assert counts["shape"] == {"selected": 1}
        assert counts["payload"] == {"selected": 1}

    def test_single_zarr_read_requires_one_channel(self, tmp_path):
        from gwexpy.timeseries.io.zarr_ import read_timeseries_zarr

        path = tmp_path / "multiple.zarr"
        TimeSeriesDict(
            {
                "a": TimeSeries([1.0], t0=0.0, sample_rate=1.0),
                "b": TimeSeries([2.0], t0=0.0, sample_rate=1.0),
            }
        ).write(str(path), format="zarr")

        with pytest.raises(ValueError, match="exactly one"):
            read_timeseries_zarr(str(path))

    def test_attrs_preserved(self, tmp_path):
        path = tmp_path / "attrs.zarr"
        ts = TimeSeries(np.ones(10), t0=12345.0, sample_rate=256, name="x", unit="m")
        TimeSeriesDict({"x": ts}).write(str(path), format="zarr")

        tsd = TimeSeriesDict.read(str(path), format="zarr")
        assert np.isclose(tsd["x"].t0.value, 12345.0)
        assert np.isclose(tsd["x"].sample_rate.value, 256)

    def test_fallback_dt_to_sample_rate(self, tmp_path):
        """When only dt is stored (not sample_rate), sample_rate = 1/dt."""
        path = tmp_path / "dt_only.zarr"
        store = zarr.open_group(str(path), mode="w")
        creator = getattr(store, "create_array", None) or store.create_dataset
        arr = creator("sig", data=np.ones(10))
        arr.attrs["dt"] = 0.004  # 250 Hz
        arr.attrs["t0"] = 0.0

        tsd = TimeSeriesDict.read(str(path), format="zarr")
        assert np.isclose(tsd["sig"].sample_rate.value, 250.0)

    def test_missing_timing_metadata_raises_clear_error(self, tmp_path):
        """Missing timing metadata should fail fast instead of silently assuming 1 Hz."""
        path = tmp_path / "bare.zarr"
        store = zarr.open_group(str(path), mode="w")
        creator = getattr(store, "create_array", None) or store.create_dataset
        creator("bare", data=np.ones(5))

        with pytest.raises(ValueError, match="sample_rate|dt|timing"):
            TimeSeriesDict.read(str(path), format="zarr")

    def test_missing_timing_metadata_recovers_with_sample_rate_override(self, tmp_path):
        """Explicit sample-rate override should recover bare Zarr arrays."""
        path = tmp_path / "bare_sample_rate_override.zarr"
        store = zarr.open_group(str(path), mode="w")
        creator = getattr(store, "create_array", None) or store.create_dataset
        creator("bare", data=np.arange(5, dtype=np.float64))

        tsd = TimeSeriesDict.read(
            str(path),
            format="zarr",
            sample_rate_override=32.0,
        )

        assert np.isclose(tsd["bare"].sample_rate.value, 32.0)
        assert np.isclose(tsd["bare"].dt.value, 1.0 / 32.0)

    def test_missing_timing_metadata_recovers_with_dt_override(self, tmp_path):
        """Explicit dt override should also recover bare Zarr arrays."""
        path = tmp_path / "bare_dt_override.zarr"
        store = zarr.open_group(str(path), mode="w")
        creator = getattr(store, "create_array", None) or store.create_dataset
        creator("bare", data=np.arange(5, dtype=np.float64))

        tsd = TimeSeriesDict.read(
            str(path),
            format="zarr",
            dt_override=0.125,
        )

        assert np.isclose(tsd["bare"].dt.value, 0.125)
        assert np.isclose(tsd["bare"].sample_rate.value, 8.0)

    def test_missing_t0_warns_and_defaults(self, tmp_path):
        """A store lacking t0 must not silently fabricate GPS epoch 1980."""
        path = tmp_path / "no_t0.zarr"
        store = zarr.open_group(str(path), mode="w")
        creator = getattr(store, "create_array", None) or store.create_dataset
        arr = creator("sig", data=np.ones(5))
        arr.attrs["sample_rate"] = 8.0
        # deliberately omit t0

        with pytest.warns(UserWarning, match="t0"):
            tsd = TimeSeriesDict.read(str(path), format="zarr")
        assert np.isclose(tsd["sig"].t0.value, 0.0)

    def test_missing_t0_recovers_with_t0_override(self, tmp_path):
        """t0_override sets the epoch explicitly (mirrors sample_rate_override)."""
        path = tmp_path / "no_t0_override.zarr"
        store = zarr.open_group(str(path), mode="w")
        creator = getattr(store, "create_array", None) or store.create_dataset
        arr = creator("sig", data=np.ones(5))
        arr.attrs["sample_rate"] = 8.0

        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error")  # no silent default warning expected
            tsd = TimeSeriesDict.read(
                str(path), format="zarr", t0_override=1234567890.0
            )
        assert np.isclose(tsd["sig"].t0.value, 1234567890.0)

    def test_unit_override(self, tmp_path):
        path = tmp_path / "unit.zarr"
        ts = TimeSeries(np.ones(10), t0=0, sample_rate=1, name="x", unit="m")
        TimeSeriesDict({"x": ts}).write(str(path), format="zarr")

        tsd = TimeSeriesDict.read(str(path), format="zarr", unit="V")
        assert str(tsd["x"].unit) == "V"

    def test_single_timeseries_read(self, tmp_path):
        from gwexpy.timeseries.io.zarr_ import (
            read_timeseries_zarr,
            write_timeseriesdict_zarr,
        )

        path = tmp_path / "single.zarr"
        ts = TimeSeries(np.arange(20, dtype=np.float64), t0=0, sample_rate=10, name="x")
        write_timeseriesdict_zarr(TimeSeriesDict({"x": ts}), str(path))

        ts_in = read_timeseries_zarr(str(path))
        assert len(ts_in) == 20

    def test_public_single_timeseries_read_preserves_data_and_identity(self, tmp_path):
        path = tmp_path / "public-single.zarr"
        channel = "H1:PUBLIC-ZARR"
        source = TimeSeries(
            np.arange(20, dtype=np.float64),
            t0=1_234_567_890.0,
            sample_rate=16.0,
            name=channel,
        )
        TimeSeriesDict({channel: source}).write(str(path), format="zarr")

        loaded = TimeSeries.read(str(path), format="zarr")

        assert loaded.name == channel
        assert str(loaded.channel) == channel
        np.testing.assert_array_equal(loaded.value, source.value)
        assert float(loaded.t0.value).hex() == float(source.t0.value).hex()
        assert float(loaded.dt.value).hex() == float(source.dt.value).hex()

    def test_public_single_timeseries_read_rejects_positional_arguments(self, tmp_path):
        path = tmp_path / "public-positional.zarr"
        TimeSeriesDict({"x": TimeSeries([1.0, 2.0], t0=10.0, sample_rate=2.0)}).write(
            str(path), format="zarr"
        )

        with pytest.raises(TypeError, match="channels=.*start=.*end"):
            TimeSeries.read(str(path), "ignored", format="zarr")

    def test_public_single_timeseries_read_requires_one_channel(self, tmp_path):
        path = tmp_path / "public-multi.zarr"
        TimeSeriesDict(
            {
                "a": TimeSeries([1.0], t0=0.0, sample_rate=4.0),
                "b": TimeSeries([2.0], t0=0.0, sample_rate=4.0),
            }
        ).write(str(path), format="zarr")

        with pytest.raises(ValueError, match="exactly one channel"):
            TimeSeries.read(str(path), format="zarr")

    def test_public_single_timeseries_read_selects_explicit_channel(self, tmp_path):
        path = tmp_path / "public-selected.zarr"
        selected = "second"
        TimeSeriesDict(
            {
                "first": TimeSeries([1.0, 2.0], t0=10.0, sample_rate=2.0),
                selected: TimeSeries([3.0, 4.0], t0=10.0, sample_rate=2.0),
            }
        ).write(str(path), format="zarr")

        loaded = TimeSeries.read(str(path), format="zarr", channels=selected)

        assert loaded.name == selected
        assert str(loaded.channel) == selected
        np.testing.assert_array_equal(loaded.value, [3.0, 4.0])

    def test_public_single_timeseries_read_applies_time_bounds_like_crop(
        self, tmp_path
    ):
        path = tmp_path / "public-bounded.zarr"
        source = TimeSeries(
            np.arange(20, dtype=np.float64),
            t0=1_234_567_890.0,
            sample_rate=8.0,
        )
        TimeSeriesDict({"x": source}).write(str(path), format="zarr")
        start = source.t0.value + 4 * source.dt.value
        end = source.t0.value + 14 * source.dt.value

        full = TimeSeries.read(str(path), format="zarr")
        bounded = TimeSeries.read(str(path), format="zarr", start=start, end=end)
        expected = full.crop(start, end)

        np.testing.assert_array_equal(bounded.value, expected.value)
        assert float(bounded.t0.value).hex() == float(expected.t0.value).hex()
        assert float(bounded.dt.value).hex() == float(expected.dt.value).hex()

    def test_matrix_roundtrip(self, tmp_path):
        path = tmp_path / "matrix.zarr"
        matrix = TimeSeriesMatrix(
            np.arange(24, dtype=np.float64).reshape(2, 2, 6),
            t0=1000000000.0,
            sample_rate=16.0,
        )

        matrix.write(str(path), format="zarr")

        loaded = TimeSeriesMatrix.read(str(path), format="zarr")
        np.testing.assert_allclose(loaded.value, matrix.value)
        assert loaded.shape == matrix.shape
        assert np.isclose(float(loaded.sample_rate.value), 16.0)

    def test_matrix_reader_preserves_dict_axis_during_bounded_read(self, tmp_path):
        """Dict-shaped stores must not be realigned through float timestamps."""
        path = tmp_path / "bounded-dict-as-matrix.zarr"
        t0 = 1_234_567_890.1234567
        dt = 1.0 / 30.0
        source = TimeSeries(np.arange(768), t0=t0, dt=dt, name="x", unit="m")
        TimeSeriesDict({"x": source}).write(str(path), format="zarr")

        loaded = TimeSeriesMatrix.read(
            str(path),
            format="zarr",
            start=t0 + 100 * dt,
            end=t0 + 600 * dt,
        )
        expected = source[100:600]

        assert loaded.shape == (1, 1, 500)
        assert list(loaded.channel_names) == ["x"]
        assert str(loaded[0, 0].unit) == "m"
        np.testing.assert_array_equal(loaded.value[0, 0], expected.value)
        assert float(loaded.t0.value).hex() == float(expected.t0.value).hex()
        assert float(loaded.dt.value).hex() == float(expected.dt.value).hex()

    def test_dict_subclass_reads_memory_store_with_copied_provenance(self, monkeypatch):
        """Store-object reads retain subclass type and non-aliased provenance."""
        from gwexpy.timeseries.io import zarr_ as zarr_io

        class RequestedTimeSeriesDict(TimeSeriesDict):
            pass

        store = zarr.storage.MemoryStore()
        TimeSeriesDict(
            {"signal": TimeSeries([1.0, 2.0], t0=10.0, sample_rate=2.0)}
        ).write(store, format="zarr")

        actual_reader = zarr_io.read_timeseriesdict_zarr
        observed = {}

        def recording_reader(source, **kwargs):
            observed["source"] = source
            observed["result"] = actual_reader(source, **kwargs)
            return observed["result"]

        monkeypatch.setattr(zarr_io, "read_timeseriesdict_zarr", recording_reader)

        result = RequestedTimeSeriesDict.read(store, format="zarr")

        assert type(result) is RequestedTimeSeriesDict
        assert observed["source"] is store
        assert result._gwexpy_io == observed["result"]._gwexpy_io
        assert result._gwexpy_io is not observed["result"]._gwexpy_io
        result._gwexpy_io["request"] = "changed"
        assert "request" not in observed["result"]._gwexpy_io

    def test_matrix_roundtrip_1col_integer_row_keys(self, tmp_path):
        from gwexpy.types.metadata import MetaData, MetaDataDict

        path = tmp_path / "matrix_int_rows_1col.zarr"
        data = np.arange(12, dtype=np.float64).reshape(2, 1, 6)
        matrix = TimeSeriesMatrix(data, t0=1000000000.0, sample_rate=16.0)
        matrix.rows = MetaDataDict(
            OrderedDict({10: MetaData(), 11: MetaData()}),
            expected_size=2,
            key_prefix="row",
        )

        matrix.write(str(path), format="zarr")

        loaded = TimeSeriesMatrix.read(str(path), format="zarr")
        assert list(loaded.row_keys()) == [10, 11]
        assert loaded.shape == (2, 1, 6)
        np.testing.assert_allclose(loaded.value, data)

        store = zarr.open_group(str(path), mode="r")
        sample_array = next(
            arr
            for arr in (store[key] for key in store.keys())
            if arr.attrs.get("gwexpy_row_index") == 0
        )
        assert sample_array.attrs.get("gwexpy_row_key") == json.dumps(10)
        assert sample_array.attrs.get("gwexpy_col_key") in (
            json.dumps("col0"),
            json.dumps(list(loaded.col_keys())[0]),
        )
        assert sample_array.attrs.get("gwexpy_key_format") == "json"
        assert sample_array.attrs.get("gwexpy_row_index") == 0
        assert sample_array.attrs.get("gwexpy_col_index") == 0

    def test_matrix_roundtrip_nested_tuple_keys(self, tmp_path):
        from gwexpy.types.metadata import MetaData, MetaDataDict

        row_key = (("H1", "X"), "raw")
        col_key = (("L1", "Y"), "cal")
        path = tmp_path / "matrix_nested_keys.zarr"
        data = np.arange(6, dtype=np.float64).reshape(1, 1, 6)
        matrix = TimeSeriesMatrix(data, t0=1000000000.0, sample_rate=16.0)
        matrix.rows = MetaDataDict(
            OrderedDict({row_key: MetaData()}),
            expected_size=1,
            key_prefix="row",
        )
        matrix.cols = MetaDataDict(
            OrderedDict({col_key: MetaData()}),
            expected_size=1,
            key_prefix="col",
        )

        matrix.write(str(path), format="zarr")

        loaded = TimeSeriesMatrix.read(str(path), format="zarr")
        assert list(loaded.row_keys()) == [row_key]
        assert list(loaded.col_keys()) == [col_key]
        np.testing.assert_allclose(loaded.value, data)

    def test_incomplete_matrix_schema_raises(self, tmp_path):
        path = tmp_path / "matrix_incomplete.zarr"
        store = zarr.open_group(str(path), mode="w")

        self._write_matrix_array(
            store,
            "missing_col",
            np.arange(6, dtype=np.float64),
            row_key=0,
            include_col_key=False,
        )

        with pytest.raises(ValueError, match="matrix|schema|malformed"):
            TimeSeriesMatrix.read(str(path), format="zarr")

    def test_duplicate_matrix_attributes_raises(self, tmp_path):
        path = tmp_path / "matrix_duplicate_attrs.zarr"
        store = zarr.open_group(str(path), mode="w")

        self._write_matrix_array(
            store,
            "cell00_a",
            np.arange(6, dtype=np.float64),
            row_key=0,
            col_key=0,
            row_index=0,
            col_index=0,
        )
        self._write_matrix_array(
            store,
            "cell00_b",
            np.arange(6, dtype=np.float64),
            row_key=0,
            col_key=0,
            row_index=0,
            col_index=0,
        )

        with pytest.raises(ValueError, match="duplicate|already|conflict"):
            TimeSeriesMatrix.read(str(path), format="zarr")

    def test_mismatched_sample_rate_raises(self, tmp_path):
        path = tmp_path / "matrix_mismatched_sample_rate.zarr"
        store = zarr.open_group(str(path), mode="w")

        self._write_matrix_array(
            store,
            "m00",
            np.arange(6, dtype=np.float64),
            row_key=0,
            col_key=0,
            row_index=0,
            col_index=0,
            sample_rate=16.0,
        )
        self._write_matrix_array(
            store,
            "m10",
            np.arange(6, dtype=np.float64) * 2,
            row_key=1,
            col_key=0,
            row_index=1,
            col_index=0,
            sample_rate=32.0,
        )

        with pytest.raises(ValueError, match="sample_rate values"):
            TimeSeriesMatrix.read(str(path), format="zarr")

    def test_mismatched_t0_raises(self, tmp_path):
        path = tmp_path / "matrix_mismatched_t0.zarr"
        store = zarr.open_group(str(path), mode="w")

        self._write_matrix_array(
            store,
            "m00",
            np.arange(6, dtype=np.float64),
            row_key=0,
            col_key=0,
            row_index=0,
            col_index=0,
            t0=0.0,
        )
        self._write_matrix_array(
            store,
            "m10",
            np.arange(6, dtype=np.float64),
            row_key=1,
            col_key=0,
            row_index=1,
            col_index=0,
            t0=1.0,
        )

        with pytest.raises(ValueError, match="matching t0 values"):
            TimeSeriesMatrix.read(str(path), format="zarr")

    def test_mismatched_unit_raises(self, tmp_path):
        path = tmp_path / "matrix_mismatched_unit.zarr"
        store = zarr.open_group(str(path), mode="w")

        self._write_matrix_array(
            store,
            "m00",
            np.arange(6, dtype=np.float64),
            row_key=0,
            col_key=0,
            row_index=0,
            col_index=0,
            unit="m",
        )
        self._write_matrix_array(
            store,
            "m10",
            np.arange(6, dtype=np.float64),
            row_key=1,
            col_key=0,
            row_index=1,
            col_index=0,
            unit="V",
        )

        with pytest.raises(ValueError, match="matching units"):
            TimeSeriesMatrix.read(str(path), format="zarr")

        with pytest.raises(ValueError, match="matching units"):
            TimeSeriesMatrix.read(str(path), format="zarr", unit="A")

    def test_unequal_sample_length_raises(self, tmp_path):
        path = tmp_path / "matrix_mismatched_length.zarr"
        store = zarr.open_group(str(path), mode="w")

        self._write_matrix_array(
            store,
            "m00",
            np.arange(6, dtype=np.float64),
            row_key=0,
            col_key=0,
            row_index=0,
            col_index=0,
        )
        self._write_matrix_array(
            store,
            "m10",
            np.arange(5, dtype=np.float64),
            row_key=1,
            col_key=0,
            row_index=1,
            col_index=0,
        )

        with pytest.raises(ValueError, match="matching sample counts"):
            TimeSeriesMatrix.read(str(path), format="zarr")

    def test_read_falls_back_to_dict_when_no_matrix_attrs(self, tmp_path):
        path = tmp_path / "matrix_dict_fallback.zarr"
        store = zarr.open_group(str(path), mode="w")
        creator = getattr(store, "create_array", None) or store.create_dataset
        for i in range(2):
            arr = creator(f"channel_{i}", data=np.ones(5, dtype=np.float64) * (i + 1))
            arr.attrs["sample_rate"] = 16.0
            arr.attrs["dt"] = 1.0 / 16.0
            arr.attrs["t0"] = 1000000000.0

        matrix = TimeSeriesMatrix.read(str(path), format="zarr")
        assert matrix.shape == (2, 1, 5)
        assert np.isclose(float(matrix.sample_rate.value), 16.0)
        row_values = sorted(float(row[0, 0]) for row in matrix.value)
        assert row_values == [1.0, 2.0]

    def test_matrix_roundtrip_preserves_integer_keys(self, tmp_path):
        from collections import OrderedDict

        from gwexpy.types.metadata import MetaData, MetaDataDict

        path = tmp_path / "matrix_int_keys.zarr"
        data = np.arange(24, dtype=np.float64).reshape(2, 2, 6)
        matrix = TimeSeriesMatrix(data, t0=1000000000.0, sample_rate=16.0)
        matrix.rows = MetaDataDict(
            OrderedDict({0: MetaData(), 1: MetaData()}),
            expected_size=2,
            key_prefix="row",
        )
        matrix.cols = MetaDataDict(
            OrderedDict({10: MetaData(), 20: MetaData()}),
            expected_size=2,
            key_prefix="col",
        )

        matrix.write(str(path), format="zarr")

        loaded = TimeSeriesMatrix.read(str(path), format="zarr")
        assert list(loaded.row_keys()) == [0, 1]
        assert list(loaded.col_keys()) == [10, 20]
        np.testing.assert_allclose(loaded.value, data)

    def test_matrix_multi_store_preserves_row_col_keys(self, tmp_path):
        """Reading a list of Zarr matrix stores must preserve gwexpy_row/col_key (#443)."""
        from collections import OrderedDict

        from gwexpy.types.metadata import MetaData, MetaDataDict

        seg1 = TimeSeriesMatrix(
            np.arange(12, dtype=np.float64).reshape(2, 1, 6),
            t0=1000000000.0,
            sample_rate=16.0,
        )
        seg2 = TimeSeriesMatrix(
            np.arange(12, 24, dtype=np.float64).reshape(2, 1, 6),
            t0=1000000000.0 + 6 / 16.0,
            sample_rate=16.0,
        )
        for seg in (seg1, seg2):
            seg.rows = MetaDataDict(
                OrderedDict({"H1": MetaData(), "L1": MetaData()}),
                expected_size=2,
                key_prefix="row",
            )

        path1 = tmp_path / "seg1.zarr"
        path2 = tmp_path / "seg2.zarr"
        seg1.write(str(path1), format="zarr")
        seg2.write(str(path2), format="zarr")

        merged = TimeSeriesMatrix.read([str(path1), str(path2)], format="zarr")

        assert list(merged.row_keys()) == ["H1", "L1"], (
            f"row keys lost after multi-store read: {list(merged.row_keys())}"
        )
        assert merged.shape[-1] == 12
