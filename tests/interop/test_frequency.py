"""Tests for gwexpy/interop/frequency.py."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from astropy import units as u
from astropy.time import Time

from gwexpy.frequencyseries import FrequencySeries
from gwexpy.interop.frequency import (
    from_hdf5_frequencyseries,
    from_pandas_frequencyseries,
    from_xarray_frequencyseries,
    to_hdf5_frequencyseries,
    to_pandas_frequencyseries,
    to_xarray_frequencyseries,
)


def _make_fs(n=10, unit="1/Hz", name="ch"):
    freqs = np.linspace(1.0, 10.0, n)
    vals = np.random.default_rng(0).uniform(0.1, 1.0, n)
    return FrequencySeries(vals, frequencies=freqs, unit=unit, name=name)


# ---------------------------------------------------------------------------
# pandas round-trip
# ---------------------------------------------------------------------------


class TestToPandasFrequencySeries:
    def test_basic(self):
        pytest.importorskip("pandas")
        fs = _make_fs()
        series = to_pandas_frequencyseries(fs)
        assert len(series) == len(fs)
        assert series.index.name == "frequency"

    def test_copy_flag(self):
        pytest.importorskip("pandas")
        fs = _make_fs()
        s_no_copy = to_pandas_frequencyseries(fs, copy=False)
        s_copy = to_pandas_frequencyseries(fs, copy=True)
        np.testing.assert_array_equal(s_no_copy.values, s_copy.values)

    def test_invalid_index_raises(self):
        pytest.importorskip("pandas")
        fs = _make_fs()
        with pytest.raises(ValueError, match="index must be"):
            to_pandas_frequencyseries(fs, index="time")

    def test_custom_name(self):
        pytest.importorskip("pandas")
        fs = _make_fs()
        s = to_pandas_frequencyseries(fs, name="myname")
        assert s.name == "myname"


class TestFromPandasFrequencySeries:
    def test_basic_roundtrip(self):
        pytest.importorskip("pandas")
        fs = _make_fs()
        series = to_pandas_frequencyseries(fs)
        fs2 = from_pandas_frequencyseries(FrequencySeries, series)
        np.testing.assert_array_almost_equal(fs2.value, fs.value)

    def test_with_explicit_frequencies(self):
        pytest.importorskip("pandas")
        fs = _make_fs()
        series = to_pandas_frequencyseries(fs)
        freqs = np.linspace(1, 10, 10)
        fs2 = from_pandas_frequencyseries(FrequencySeries, series, frequencies=freqs)
        np.testing.assert_array_equal(fs2.frequencies.value, freqs)

    def test_with_df_f0(self):
        pytest.importorskip("pandas")
        fs = _make_fs()
        series = to_pandas_frequencyseries(fs)
        fs2 = from_pandas_frequencyseries(FrequencySeries, series, df=1.0, f0=1.0)
        assert fs2.value is not None

    def test_with_unit(self):
        pytest.importorskip("pandas")
        fs = _make_fs()
        series = to_pandas_frequencyseries(fs)
        fs2 = from_pandas_frequencyseries(FrequencySeries, series, unit="m")
        assert str(fs2.unit) == "m"


# ---------------------------------------------------------------------------
# xarray round-trip
# ---------------------------------------------------------------------------


class TestToXarrayFrequencySeries:
    def test_basic(self):
        pytest.importorskip("xarray")
        fs = _make_fs()
        da = to_xarray_frequencyseries(fs)
        assert da.dims == ("frequency",)
        assert len(da) == len(fs)

    def test_freq_coord_hz(self):
        pytest.importorskip("xarray")
        fs = _make_fs()
        da = to_xarray_frequencyseries(fs, freq_coord="Hz")
        assert "frequency" in da.coords

    def test_freq_coord_index(self):
        pytest.importorskip("xarray")
        fs = _make_fs()
        da = to_xarray_frequencyseries(fs, freq_coord="index")
        # index mode → arange
        assert da.coords["frequency"].values[0] == 0

    def test_attrs_contain_unit(self):
        pytest.importorskip("xarray")
        fs = _make_fs(unit="1/Hz")
        da = to_xarray_frequencyseries(fs)
        assert "unit" in da.attrs


class TestFromXarrayFrequencySeries:
    def test_roundtrip(self):
        pytest.importorskip("xarray")
        fs = _make_fs()
        da = to_xarray_frequencyseries(fs)
        fs2 = from_xarray_frequencyseries(FrequencySeries, da)
        np.testing.assert_array_almost_equal(fs2.value, fs.value)

    def test_with_explicit_unit(self):
        pytest.importorskip("xarray")
        fs = _make_fs()
        da = to_xarray_frequencyseries(fs)
        fs2 = from_xarray_frequencyseries(FrequencySeries, da, unit="m")
        assert str(fs2.unit) == "m"

    def test_unset_channel_not_persisted_as_none_string(self):
        # An unset channel must not be written as the literal string "None"
        # (which would round-trip back into a bogus Channel("None")).
        pytest.importorskip("xarray")
        fs = _make_fs()
        da = to_xarray_frequencyseries(fs)
        assert da.attrs.get("channel") in (None,)
        fs2 = from_xarray_frequencyseries(FrequencySeries, da)
        assert fs2.channel is None

    def test_channel_roundtrip(self):
        pytest.importorskip("xarray")
        fs = FrequencySeries(
            np.arange(5.0), frequencies=np.arange(5.0), channel="X1:FS-CHAN"
        )
        da = to_xarray_frequencyseries(fs)
        assert da.attrs["channel"] == "X1:FS-CHAN"
        fs2 = from_xarray_frequencyseries(FrequencySeries, da)
        assert str(fs2.channel) == "X1:FS-CHAN"


# ---------------------------------------------------------------------------
# HDF5 round-trip
# ---------------------------------------------------------------------------


class TestHdf5FrequencySeries:
    def test_external_hdf5_dataset_frequency_axis_direct_entry_points(self, tmp_path):
        h5py = pytest.importorskip("h5py")
        fp = tmp_path / "external_frequency_axes.h5"
        with h5py.File(fp, "w") as h5f:
            data = np.array([5, 6, 7], dtype=np.int16)
            for key in ("wrapper", "helper"):
                dataset = h5f.create_dataset(key, data=data)
                dataset.attrs.update(
                    {
                        "unit": "mV",
                        "name": f"external-{key}",
                        "epoch": 1234567890.25,
                        "channel": "H1:EXTERNAL",
                        "frequency_unit": "kHz",
                    }
                )
            h5f.create_dataset("numeric_axis", data=np.array([8, 9, 10]))

        axis = np.array([1000.0, 1500.0, 4000.0]) * u.Hz
        with h5py.File(fp, "r") as h5f:
            wrapper = FrequencySeries.from_hdf5_dataset(
                h5f, "wrapper", frequencies=axis
            )
            helper = from_hdf5_frequencyseries(
                FrequencySeries, h5f, "helper", frequencies=axis
            )
            for result, name in ((wrapper, "wrapper"), (helper, "helper")):
                np.testing.assert_array_equal(result.value, [5, 6, 7])
                assert result.dtype == np.dtype(np.int16)
                assert result.unit == u.mV
                assert result.name == f"external-{name}"
                assert result.epoch.value == 1234567890.25
                assert str(result.channel) == "H1:EXTERNAL"
                assert result.frequencies.unit == u.kHz
                np.testing.assert_array_equal(result.frequencies.value, [1.0, 1.5, 4.0])
            numeric_with_unit = FrequencySeries.from_hdf5_dataset(
                h5f, "wrapper", frequencies=[1.0, 1.5, 4.0]
            )
            assert numeric_with_unit.frequencies.unit == u.kHz
            np.testing.assert_array_equal(
                numeric_with_unit.frequencies.value, [1.0, 1.5, 4.0]
            )
            np.testing.assert_array_equal(h5f["wrapper"][()], [5, 6, 7])
            assert "frequencies" not in h5f["wrapper"].attrs
            numeric = from_hdf5_frequencyseries(
                FrequencySeries, h5f, "numeric_axis", frequencies=[3.0, 5.0, 8.0]
            )
            np.testing.assert_array_equal(numeric.frequencies.value, [3.0, 5.0, 8.0])
            assert numeric.frequencies.unit == u.Hz

            with pytest.raises(ValueError, match="same length"):
                FrequencySeries.from_hdf5_dataset(
                    h5f, "wrapper", frequencies=[1.0, 2.0]
                )
            with pytest.raises(ValueError, match="one-dimensional"):
                from_hdf5_frequencyseries(
                    FrequencySeries,
                    h5f,
                    "helper",
                    frequencies=[[1.0, 2.0, 3.0]],
                )

    def test_external_frequency_unit_and_legacy_axis_precedence(self, tmp_path):
        h5py = pytest.importorskip("h5py")
        fp = tmp_path / "external_frequency_metadata.h5"
        with h5py.File(fp, "w") as h5f:
            for key, attrs in (
                ("missing", {}),
                ("invalid_unit", {"frequency_unit": "not_a_unit"}),
                ("non_frequency_unit", {"frequency_unit": "m"}),
                (
                    "explicit_wins",
                    {
                        "frequencies": [4.0, 6.0, 10.0],
                        "frequency_unit": "Hz",
                        "df": 2.0,
                        "f0": 0.0,
                    },
                ),
                (
                    "paired",
                    {"frequency_unit": "Hz", "df": 2.0, "f0": 10.0},
                ),
                ("conflict_explicit", {"frequencies": [0.0, 1.0, 2.0]}),
                ("conflict_paired", {"df": 1.0, "f0": 0.0}),
            ):
                dataset = h5f.create_dataset(key, data=np.array([2, 3, 4]))
                dataset.attrs.update(attrs)

        with h5py.File(fp, "r") as h5f:
            default = from_hdf5_frequencyseries(FrequencySeries, h5f, "missing")
            np.testing.assert_array_equal(default.frequencies.value, [0.0, 1.0, 2.0])
            assert default.frequencies.unit == u.Hz
            with pytest.raises(ValueError, match="not_a_unit"):
                FrequencySeries.from_hdf5_dataset(h5f, "invalid_unit")
            with pytest.raises(ValueError, match="not_a_unit"):
                FrequencySeries.from_hdf5_dataset(
                    h5f, "invalid_unit", frequencies=[0.0, 1.0, 2.0]
                )
            with pytest.raises(u.UnitConversionError, match="frequency"):
                from_hdf5_frequencyseries(FrequencySeries, h5f, "non_frequency_unit")

            explicit = FrequencySeries.from_hdf5_dataset(h5f, "explicit_wins")
            np.testing.assert_array_equal(
                explicit.frequencies.to_value(u.Hz), [4.0, 6.0, 10.0]
            )
            paired = from_hdf5_frequencyseries(FrequencySeries, h5f, "paired")
            np.testing.assert_array_equal(
                paired.frequencies.to_value(u.Hz), [10.0, 12.0, 14.0]
            )
            for key in ("conflict_explicit", "conflict_paired"):
                with pytest.raises(ValueError, match="stores coordinate metadata"):
                    FrequencySeries.from_hdf5_dataset(
                        h5f, key, frequencies=[0.0, 1.0, 2.0]
                    )

    def test_external_axis_rejects_partial_and_native_coordinate_metadata(
        self, tmp_path
    ):
        h5py = pytest.importorskip("h5py")
        fp = tmp_path / "coordinate_metadata.h5"
        attrs_by_name = {
            "partial_df": {"df": 2.0},
            "partial_f0": {"f0": 10.0},
            "partial_dx": {"dx": 2.0},
            "partial_x0": {"x0": 10.0},
            "native_xindex": {"xindex": [10.0, 11.0, 12.0], "xunit": "Hz"},
            "native_gwpy_layout": {
                "xindex": [10.0, 11.0, 12.0],
                "x0": 10.0,
                "dx": 1.0,
                "xunit": "Hz",
            },
        }
        with h5py.File(fp, "w") as h5f:
            for key, attrs in attrs_by_name.items():
                dataset = h5f.create_dataset(key, data=np.array([1, 2, 3]))
                dataset.attrs.update(attrs)

        with h5py.File(fp, "r") as h5f:
            for key in attrs_by_name:
                # The no-keyword legacy path keeps its constructor defaults,
                # including for native GWpy coordinate attributes.
                legacy = from_hdf5_frequencyseries(FrequencySeries, h5f, key)
                np.testing.assert_array_equal(legacy.frequencies.value, [0.0, 1.0, 2.0])
                with pytest.raises(ValueError, match="stores coordinate metadata"):
                    from_hdf5_frequencyseries(
                        FrequencySeries, h5f, key, frequencies=[0.0, 1.0, 2.0]
                    )
                with pytest.raises(ValueError, match="stores coordinate metadata"):
                    FrequencySeries.from_hdf5_dataset(
                        h5f, key, frequencies=[0.0, 1.0, 2.0]
                    )

    def test_external_quantity_dimensions_and_frequency_unit_edge_cases(self, tmp_path):
        h5py = pytest.importorskip("h5py")
        fp = tmp_path / "external_axis_unit_edges.h5"
        with h5py.File(fp, "w") as h5f:
            for key, unit in (
                ("missing_unit", None),
                ("empty_unit", ""),
                ("falsey_non_string_unit", 0),
            ):
                dataset = h5f.create_dataset(key, data=np.array([1, 2, 3]))
                if unit is not None:
                    dataset.attrs["frequency_unit"] = unit

        with h5py.File(fp, "r") as h5f:
            hz_axis = np.array([1000.0, 1500.0, 4000.0]) * u.Hz
            result = FrequencySeries.from_hdf5_dataset(
                h5f, "missing_unit", frequencies=hz_axis
            )
            assert result.frequencies.unit == u.Hz
            np.testing.assert_array_equal(result.frequencies.value, hz_axis.value)

            empty_unit = from_hdf5_frequencyseries(
                FrequencySeries, h5f, "empty_unit", frequencies=[1.0, 2.0, 3.0]
            )
            assert empty_unit.frequencies.unit == u.Hz
            np.testing.assert_array_equal(empty_unit.frequencies.value, [1.0, 2.0, 3.0])

            with pytest.raises(u.UnitConversionError, match="compatible with Hz"):
                FrequencySeries.from_hdf5_dataset(
                    h5f, "missing_unit", frequencies=np.array([1.0, 2.0, 3.0]) * u.m
                )
            with pytest.raises(ValueError, match="frequency_unit must be a string"):
                from_hdf5_frequencyseries(
                    FrequencySeries,
                    h5f,
                    "falsey_non_string_unit",
                    frequencies=[1.0, 2.0, 3.0],
                )
            # The malformed falsey unit remains ignored by the legacy path.
            legacy = FrequencySeries.from_hdf5_dataset(h5f, "falsey_non_string_unit")
            np.testing.assert_array_equal(legacy.frequencies.value, [0.0, 1.0, 2.0])

    def test_explicit_axis_units_under_spectral_equivalencies_and_fixed_bytes(
        self, tmp_path
    ):
        h5py = pytest.importorskip("h5py")
        fp = tmp_path / "explicit_axis_unit_encodings.h5"
        with h5py.File(fp, "w") as h5f:
            for key in (
                "quantity_without_unit",
                "stored_length_unit",
                "empty_bytes_unit",
                "khz_bytes_unit",
                "numeric_unit",
                "boolean_unit",
                "empty_array_unit",
            ):
                h5f.create_dataset(key, data=np.array([1, 2, 3]))
            h5f["stored_length_unit"].attrs["frequency_unit"] = "m"
            h5f["empty_bytes_unit"].attrs.create(
                "frequency_unit", np.bytes_(b""), dtype="S1"
            )
            h5f["khz_bytes_unit"].attrs.create(
                "frequency_unit", np.bytes_(b"kHz"), dtype="S3"
            )
            h5f["numeric_unit"].attrs["frequency_unit"] = 0
            h5f["boolean_unit"].attrs["frequency_unit"] = False
            h5f["empty_array_unit"].attrs["frequency_unit"] = np.array([], dtype="i4")

        with h5py.File(fp, "r") as h5f:
            readers = (
                lambda key, axis: FrequencySeries.from_hdf5_dataset(
                    h5f, key, frequencies=axis
                ),
                lambda key, axis: from_hdf5_frequencyseries(
                    FrequencySeries, h5f, key, frequencies=axis
                ),
            )
            with u.set_enabled_equivalencies(u.spectral()):
                for read in readers:
                    with pytest.raises(
                        u.UnitConversionError, match="compatible with Hz"
                    ):
                        read("quantity_without_unit", np.array([1.0, 2.0, 3.0]) * u.m)
                    with pytest.raises(
                        u.UnitConversionError, match="frequency dimensions"
                    ):
                        read("stored_length_unit", [1.0, 2.0, 3.0])

            for read in readers:
                default_unit = read("empty_bytes_unit", [1.0, 2.0, 3.0])
                assert default_unit.frequencies.unit == u.Hz
                np.testing.assert_array_equal(default_unit.frequencies.value, [1, 2, 3])

                converted = read("khz_bytes_unit", [1.0, 2.0, 3.0])
                assert converted.frequencies.unit == u.kHz
                np.testing.assert_array_equal(converted.frequencies.value, [1, 2, 3])

                for malformed in ("numeric_unit", "boolean_unit", "empty_array_unit"):
                    with pytest.raises(
                        ValueError, match="frequency_unit must be a string"
                    ):
                        read(malformed, [1.0, 2.0, 3.0])

    def test_roundtrip(self, tmp_path):
        h5py = pytest.importorskip("h5py")
        fs = _make_fs()
        fp = tmp_path / "fs.h5"
        with h5py.File(fp, "w") as h5f:
            to_hdf5_frequencyseries(fs, h5f, "channel")
            fs2 = from_hdf5_frequencyseries(FrequencySeries, h5f, "channel")
        np.testing.assert_array_almost_equal(fs2.value, fs.value)

    def test_hdf5_invalid_frequency_unit_raises(self, tmp_path):
        """An invalid nonempty frequency unit must not silently become Hz."""
        h5py = pytest.importorskip("h5py")
        fp = tmp_path / "bad_frequency_unit.h5"
        with h5py.File(fp, "w") as h5f:
            to_hdf5_frequencyseries(_make_fs(n=4), h5f, "ch")
            h5f["ch"].attrs["frequency_unit"] = "not_a_unit"
            with pytest.raises(ValueError, match="not_a_unit"):
                from_hdf5_frequencyseries(FrequencySeries, h5f, "ch")

    def test_hdf5_invalid_frequency_unit_without_axis_metadata_raises(self, tmp_path):
        """Invalid unit metadata is rejected even when no axis values exist."""
        h5py = pytest.importorskip("h5py")
        fp = tmp_path / "bad_frequency_unit_without_axis.h5"
        with h5py.File(fp, "w") as h5f:
            h5f.create_dataset("ch", data=np.arange(4))
            h5f["ch"].attrs["frequency_unit"] = "not_a_unit"
            with pytest.raises(ValueError, match="not_a_unit"):
                from_hdf5_frequencyseries(FrequencySeries, h5f, "ch")

    def test_hdf5_frequency_unit_must_have_frequency_dimensions(self, tmp_path):
        """A parseable non-frequency unit is invalid for a frequency axis."""
        h5py = pytest.importorskip("h5py")
        fp = tmp_path / "length_frequency_unit.h5"
        with h5py.File(fp, "w") as h5f:
            to_hdf5_frequencyseries(_make_fs(n=4), h5f, "ch")
            h5f["ch"].attrs["frequency_unit"] = "m"
            with pytest.raises(u.UnitConversionError, match="frequency"):
                from_hdf5_frequencyseries(FrequencySeries, h5f, "ch")

    def test_hdf5_khz_frequency_unit_converts_axis(self, tmp_path):
        """Valid non-Hz units retain their physical frequency values."""
        h5py = pytest.importorskip("h5py")
        fp = tmp_path / "khz_frequency_unit.h5"
        with h5py.File(fp, "w") as h5f:
            to_hdf5_frequencyseries(_make_fs(n=4), h5f, "ch")
            h5f["ch"].attrs["frequencies"] = [1.0, 2.0, 3.0, 4.0]
            h5f["ch"].attrs["frequency_unit"] = "kHz"
            result = from_hdf5_frequencyseries(FrequencySeries, h5f, "ch")
        np.testing.assert_allclose(
            result.frequencies.to_value("Hz"), [1000, 2000, 3000, 4000]
        )

    def test_hdf5_missing_frequency_unit_preserves_legacy_default(self, tmp_path):
        """Missing unit metadata retains the existing raw-frequency contract."""
        h5py = pytest.importorskip("h5py")
        fp = tmp_path / "missing_frequency_unit.h5"
        with h5py.File(fp, "w") as h5f:
            to_hdf5_frequencyseries(_make_fs(n=4), h5f, "ch")
            del h5f["ch"].attrs["frequency_unit"]
            result = from_hdf5_frequencyseries(FrequencySeries, h5f, "ch")
        np.testing.assert_allclose(
            result.frequencies.to_value("Hz"), np.linspace(1, 10, 4)
        )

    def test_overwrite_false_raises(self, tmp_path):
        h5py = pytest.importorskip("h5py")
        fs = _make_fs()
        fp = tmp_path / "fs.h5"
        with h5py.File(fp, "w") as h5f:
            to_hdf5_frequencyseries(fs, h5f, "ch")
            with pytest.raises(OSError, match="exists"):
                to_hdf5_frequencyseries(fs, h5f, "ch", overwrite=False)

    def test_overwrite_true_replaces(self, tmp_path):
        h5py = pytest.importorskip("h5py")
        fs = _make_fs()
        fp = tmp_path / "fs.h5"
        with h5py.File(fp, "w") as h5f:
            to_hdf5_frequencyseries(fs, h5f, "ch")
            to_hdf5_frequencyseries(fs, h5f, "ch", overwrite=True)  # should not raise
            fs2 = from_hdf5_frequencyseries(FrequencySeries, h5f, "ch")
        np.testing.assert_array_almost_equal(fs2.value, fs.value)

    def test_hdf5_from_df_f0_when_no_frequencies(self, tmp_path):
        """If frequencies attr absent but df/f0 present, reconstruct."""
        h5py = pytest.importorskip("h5py")
        fs = _make_fs(n=5)
        fp = tmp_path / "fs.h5"
        with h5py.File(fp, "w") as h5f:
            to_hdf5_frequencyseries(fs, h5f, "ch")
            # Remove frequencies attr to test fallback
            del h5f["ch"].attrs["frequencies"]
            h5f["ch"].attrs["df"] = 1.0
            h5f["ch"].attrs["f0"] = 0.0
            fs2 = from_hdf5_frequencyseries(FrequencySeries, h5f, "ch")
        assert fs2 is not None
        assert len(fs2) == 5


@pytest.mark.parametrize(
    ("epoch", "expected_gps"),
    [
        (0, 0.0),
        (5, 5.0),
        (100, 100.0),
        (1234567890.5, 1234567890.5),
        (Time(1234567890.25, format="gps"), 1234567890.25),
        (Time("2020-01-01T00:00:00", scale="utc"), 1261872018.0),
        (Time("2020-01-01T00:00:37", scale="tai"), 1261872018.0),
    ],
    ids=["zero", "small-5", "small-100", "float", "time-gps", "time-utc", "time-tai"],
)
def test_hdf5_epoch_roundtrip(tmp_path, epoch, expected_gps):
    h5py = pytest.importorskip("h5py")
    fs = FrequencySeries(
        [1.0, 2.0, 3.0],
        df=0.5,
        unit="m",
        name="n",
        channel="K1:TEST",
        epoch=epoch,
    )
    fp = tmp_path / "epoch.h5"
    with h5py.File(fp, "w") as h5f:
        fs.to_hdf5_dataset(h5f, "a")
    with h5py.File(fp, "r") as h5f:
        stored = h5f["a"].attrs["epoch"]
        result = FrequencySeries.from_hdf5_dataset(h5f, "a")

    assert isinstance(stored, np.float64)
    # float64 spacing near GPS 1.2e9 is about 2.4e-7 s.
    assert stored == pytest.approx(expected_gps, abs=2.4e-7, rel=0)
    assert result.epoch is not None
    assert result.epoch.gps == pytest.approx(expected_gps, abs=2.4e-7, rel=0)
    assert result.name == "n"
    assert str(result.channel) == "K1:TEST"
    assert result.unit == u.m
    np.testing.assert_array_equal(result.value, fs.value)
    np.testing.assert_array_equal(result.frequencies.value, fs.frequencies.value)


def test_hdf5_attributes_without_epoch_are_unchanged(tmp_path):
    h5py = pytest.importorskip("h5py")
    fs = FrequencySeries([1.0, 2.0], df=0.5, unit="m", name="n", channel="K1:TEST")
    with h5py.File(tmp_path / "no_epoch.h5", "w") as h5f:
        to_hdf5_frequencyseries(fs, h5f, "a")
        attrs = dict(h5f["a"].attrs)
        result = from_hdf5_frequencyseries(FrequencySeries, h5f, "a")

    np.testing.assert_array_equal(attrs.pop("frequencies"), [0.0, 0.5])
    assert attrs == {
        "unit": "m",
        "name": "n",
        "channel": "K1:TEST",
        "df": 0.5,
        "f0": 0.0,
        "frequency_unit": "Hz",
    }
    assert result.epoch is None


def test_hdf5_overwrite_replaces_epoch(tmp_path):
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "overwrite.h5", "w") as h5f:
        FrequencySeries([1.0], df=1, epoch=100).to_hdf5_dataset(h5f, "a")
        new = FrequencySeries([2.0], df=1, epoch=0)
        with pytest.raises(OSError, match="exists"):
            new.to_hdf5_dataset(h5f, "a")
        assert h5f["a"].attrs["epoch"] == pytest.approx(100.0, abs=1e-9, rel=0)

        new.to_hdf5_dataset(h5f, "a", overwrite=True)

        assert h5f["a"].attrs["epoch"] == 0.0
        np.testing.assert_array_equal(h5f["a"][()], [2.0])


@pytest.mark.parametrize("overwrite", [False, True])
def test_hdf5_unconvertible_epoch_leaves_group_untouched(tmp_path, overwrite):
    h5py = pytest.importorskip("h5py")
    bad = SimpleNamespace(value=np.array([2.0]), unit=u.m, epoch="not-a-time")
    with h5py.File(tmp_path / "bad_epoch.h5", "w") as h5f:
        if overwrite:
            h5f.create_dataset("a", data=[1.0])

        with pytest.raises(ValueError):
            to_hdf5_frequencyseries(bad, h5f, "a", overwrite=overwrite)

        if overwrite:
            np.testing.assert_array_equal(h5f["a"][()], [1.0])
        else:
            assert "a" not in h5f


# A frequency axis longer than 8182 bins does not fit in an HDF5 object header
# unless the dataset tracks attribute creation order.
_LONG_AXIS_SIZES = [8182, 8183, 100_000]


def _long_fs(n, *, regular):
    if regular:
        axis = {"df": 0.125, "f0": 10.0}
    else:
        axis = {"frequencies": np.cumsum(1.0 + (np.arange(n) % 3) * 0.25) * u.Hz}
    return FrequencySeries(
        np.arange(n, dtype=float),
        unit="m",
        name="n",
        channel="K1:TEST",
        epoch=1234567890.5,
        **axis,
    )


@pytest.mark.parametrize("compression", [None, "gzip"])
@pytest.mark.parametrize("regular", [True, False], ids=["regular", "irregular"])
@pytest.mark.parametrize("n", _LONG_AXIS_SIZES)
def test_hdf5_long_axis_roundtrip(tmp_path, n, regular, compression):
    h5py = pytest.importorskip("h5py")
    fs = _long_fs(n, regular=regular)
    fp = tmp_path / "long.h5"
    with h5py.File(fp, "w") as h5f:
        fs.to_hdf5_dataset(h5f, "a", compression=compression)
    with h5py.File(fp, "r") as h5f:
        assert h5f["a"].compression == compression
        result = FrequencySeries.from_hdf5_dataset(h5f, "a")

    np.testing.assert_array_equal(result.value, fs.value)
    np.testing.assert_array_equal(result.frequencies.value, fs.frequencies.value)
    assert result.frequencies.unit == u.Hz
    assert result.unit == u.m
    assert result.name == "n"
    assert str(result.channel) == "K1:TEST"
    assert result.epoch.gps == pytest.approx(1234567890.5, abs=2.4e-7, rel=0)


@pytest.mark.parametrize(
    ("libver", "n"),
    [(None, 5), (None, 8182), ("latest", 20_000)],
    ids=["short", "header-limit", "latest-long"],
)
def test_hdf5_layout_unchanged_where_writing_already_worked(tmp_path, libver, n):
    h5py = pytest.importorskip("h5py")
    kwargs = {} if libver is None else {"libver": libver}
    with h5py.File(tmp_path / "layout.h5", "w", **kwargs) as h5f:
        _long_fs(n, regular=False).to_hdf5_dataset(h5f, "a")
        order = h5f["a"].id.get_create_plist().get_attr_creation_order()

    assert order == 0


@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize(
    ("bad_kwargs", "bad_name", "error"),
    [
        ({"compression": "bogus"}, "n", ValueError),
        ({}, object(), TypeError),
    ],
    ids=["create-fails", "attribute-fails"],
)
def test_hdf5_failed_write_leaves_group_untouched(
    tmp_path, overwrite, bad_kwargs, bad_name, error
):
    h5py = pytest.importorskip("h5py")
    bad = SimpleNamespace(
        value=np.array([2.0]),
        unit=u.m,
        name=bad_name,
        frequencies=np.array([1.0]) * u.Hz,
    )
    fp = tmp_path / "failed.h5"
    with h5py.File(fp, "w") as h5f:
        if overwrite:
            h5f.create_dataset("a", data=[1.0])
        with pytest.raises(error):
            to_hdf5_frequencyseries(bad, h5f, "a", overwrite=overwrite, **bad_kwargs)

    with h5py.File(fp, "r") as h5f:
        assert list(h5f) == (["a"] if overwrite else [])
        if overwrite:
            np.testing.assert_array_equal(h5f["a"][()], [1.0])


def test_hdf5_writes_through_external_link_parent(tmp_path):
    h5py = pytest.importorskip("h5py")
    target = tmp_path / "target.h5"
    with h5py.File(target, "w") as h5f:
        h5f.create_group("g")
    with h5py.File(tmp_path / "source.h5", "w") as h5f:
        h5f["ext"] = h5py.ExternalLink(target.name, "/g")
        FrequencySeries([1.0, 2.0], df=1).to_hdf5_dataset(h5f, "ext/a")

    with h5py.File(target, "r") as h5f:
        np.testing.assert_array_equal(h5f["g/a"][()], [1.0, 2.0])


@pytest.mark.parametrize(
    "path", ["a", "group/a", "/group/a", b"group/a", "alias", "ext/a"]
)
def test_hdf5_rejected_overwrite_keeps_entry(tmp_path, path):
    h5py = pytest.importorskip("h5py")
    target = tmp_path / "target.h5"
    with h5py.File(target, "w") as h5f:
        h5f.create_group("g")
    bad = SimpleNamespace(
        value=np.array([2.0]),
        unit=u.m,
        name=object(),
        frequencies=np.array([1.0]) * u.Hz,
    )
    fp = tmp_path / "keep.h5"
    with h5py.File(fp, "w") as h5f:
        h5f.create_dataset("real", data=[0.0])
        h5f["alias"] = h5py.SoftLink("/real")
        h5f["ext"] = h5py.ExternalLink(target.name, "/g")
        if path != "alias":
            _long_fs(100_000, regular=False).to_hdf5_dataset(
                h5f, path, compression="gzip"
            )

        with pytest.raises(TypeError):
            to_hdf5_frequencyseries(bad, h5f, path, overwrite=True)

        if path == "alias":
            assert h5f.get(path, getlink=True).path == "/real"
        else:
            assert h5f[path].compression == "gzip"
            result = FrequencySeries.from_hdf5_dataset(h5f, path)
            expected = _long_fs(100_000, regular=False)
            np.testing.assert_array_equal(result.value, expected.value)
            np.testing.assert_array_equal(
                result.frequencies.value, expected.frequencies.value
            )
            assert str(result.channel) == "K1:TEST"


@pytest.mark.parametrize("path", [".", "/"])
def test_hdf5_overwrite_of_non_link_path_still_raises_keyerror(tmp_path, path):
    h5py = pytest.importorskip("h5py")
    fs = FrequencySeries([1.0, 2.0], df=1)
    with h5py.File(tmp_path / "root.h5", "w") as h5f:
        fs.to_hdf5_dataset(h5f, "a")
        with pytest.raises(KeyError):
            fs.to_hdf5_dataset(h5f, path, overwrite=True)
        assert list(h5f) == ["a"]


@pytest.mark.parametrize("libver", [None, "latest"])
def test_hdf5_overwrite_long_axis(tmp_path, libver):
    h5py = pytest.importorskip("h5py")
    kwargs = {} if libver is None else {"libver": libver}
    fp = tmp_path / "overwrite_long.h5"
    with h5py.File(fp, "w", **kwargs) as h5f:
        _long_fs(20_000, regular=False).to_hdf5_dataset(h5f, "a")
    new = _long_fs(30_000, regular=True)
    with h5py.File(fp, "a", **kwargs) as h5f:
        new.to_hdf5_dataset(h5f, "a", overwrite=True)

    with h5py.File(fp, "r") as h5f:
        assert list(h5f) == ["a"]
        result = FrequencySeries.from_hdf5_dataset(h5f, "a")
    np.testing.assert_array_equal(result.frequencies.value, new.frequencies.value)


def _corrupt_vlen(h5py, parent, name):
    # Reading this dataset fails: the stored chunk is not a gzip stream.
    dset = parent.create_dataset(
        name,
        shape=(10,),
        chunks=(10,),
        dtype=h5py.string_dtype(),
        compression="gzip",
    )
    dset.id.write_direct_chunk((0,), b"not-zlib-data" * 3, filter_mask=0)


def _unknown_filter_vlen(h5py, parent, name):
    dset = parent.create_dataset(
        name,
        shape=(10,),
        chunks=(10,),
        dtype=h5py.string_dtype(),
        compression=32015,
        allow_unknown_filter=True,
    )
    dset.id.write_direct_chunk((0,), b"x" * 40, filter_mask=0)


@pytest.mark.parametrize("in_group", [False, True], ids=["dataset", "group"])
@pytest.mark.parametrize("make", [_corrupt_vlen, _unknown_filter_vlen])
def test_hdf5_overwrite_does_not_read_the_old_entry(tmp_path, make, in_group):
    h5py = pytest.importorskip("h5py")
    fp = tmp_path / "unreadable.h5"
    with h5py.File(fp, "w") as h5f:
        if in_group:
            make(h5py, h5f.create_group("a"), "v")
        else:
            make(h5py, h5f, "a")
    with h5py.File(fp, "r+") as h5f:
        FrequencySeries([1.0, 2.0], df=1).to_hdf5_dataset(h5f, "a", overwrite=True)

    with h5py.File(fp, "r") as h5f:
        np.testing.assert_array_equal(h5f["a"][()], [1.0, 2.0])


def test_hdf5_rejected_overwrite_keeps_the_same_object(tmp_path):
    h5py = pytest.importorskip("h5py")
    bad = SimpleNamespace(
        value=np.array([2.0]),
        unit=u.m,
        name=object(),
        frequencies=np.array([1.0]) * u.Hz,
    )
    with h5py.File(tmp_path / "same.h5", "w") as h5f:
        h5f["a"] = [1.0]
        h5f["hard"] = h5f["a"]
        refs = h5f.create_dataset("refs", (1,), dtype=h5py.ref_dtype)
        refs[0] = h5f["a"].ref

        with pytest.raises(TypeError):
            to_hdf5_frequencyseries(bad, h5f, "a", overwrite=True)

        assert h5f["a"] == h5f["hard"]
        assert h5f[refs[0]] == h5f["a"]


@pytest.mark.parametrize(
    "options",
    [
        {"compression": "zzz"},
        {"compression": "gzip", "compression_opts": 99},
        {"compression": 32015},
        {"compression_opts": 3},
    ],
)
@pytest.mark.parametrize("n", [5, 20_000])
def test_hdf5_overwrite_with_bad_compression_keeps_entry(tmp_path, n, options):
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "compression.h5", "w") as h5f:
        h5f["a"] = [1.0]

        with pytest.raises((TypeError, ValueError)):
            _long_fs(n, regular=False).to_hdf5_dataset(
                h5f, "a", overwrite=True, **options
            )

        np.testing.assert_array_equal(h5f["a"][()], [1.0])


@pytest.mark.parametrize(
    ("libver", "n"),
    [(None, 5), (None, 4096), (None, 8182), ("latest", 5), ("latest", 20_000)],
)
def test_hdf5_overwrite_bytes_match_delete_then_create(tmp_path, libver, n):
    h5py = pytest.importorskip("h5py")
    kwargs = {} if libver is None else {"libver": libver}
    fs = _long_fs(n, regular=False)
    paths = [tmp_path / "actual.h5", tmp_path / "expected.h5"]
    for fp in paths:
        with h5py.File(fp, "w", **kwargs) as h5f:
            h5f["a"] = np.arange(100.0)

    with h5py.File(paths[0], "r+", **kwargs) as h5f:
        fs.to_hdf5_dataset(h5f, "a", overwrite=True)
    with h5py.File(paths[1], "r+", **kwargs) as h5f:
        del h5f["a"]
        dset = h5f.create_dataset("a", data=fs.value)
        dset.attrs["unit"] = "m"
        dset.attrs["name"] = "n"
        dset.attrs["channel"] = "K1:TEST"
        dset.attrs["epoch"] = 1234567890.5
        dset.attrs["f0"] = fs.frequencies.value[0]
        dset.attrs["frequencies"] = fs.frequencies.value.tolist()
        dset.attrs["frequency_unit"] = "Hz"

    assert paths[0].read_bytes() == paths[1].read_bytes()


@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize("n", [5, 100_000])
def test_hdf5_write_error_removes_partial_dataset(tmp_path, monkeypatch, n, overwrite):
    h5py = pytest.importorskip("h5py")
    fp = tmp_path / "io_error.h5"
    create_dataset = h5py.Group.create_dataset
    writes = []

    def failing_create_dataset(group, name, *args, **kwargs):
        dset = create_dataset(group, name, *args, **kwargs)
        if group.file.filename != str(fp):
            return dset
        writes.append(name)
        raise OSError("simulated write failure")

    with h5py.File(fp, "w") as h5f:
        if overwrite:
            h5f["a"] = [1.0]
        h5f["keep"] = [2.0]
        monkeypatch.setattr(h5py.Group, "create_dataset", failing_create_dataset)

        with pytest.raises(OSError, match="^simulated write failure$"):
            _long_fs(n, regular=False).to_hdf5_dataset(h5f, "a", overwrite=overwrite)

        assert writes == ["a"]
        assert list(h5f) == ["keep"]
