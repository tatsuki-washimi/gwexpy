"""Tests for ndscope HDF5 I/O (gwexpy.timeseries.io.ndscope_hdf5)."""

from __future__ import annotations

import io
import math
from pathlib import Path

import h5py
import numpy as np
import pytest
from astropy import units as u
from gwpy.time import LIGOTimeGPS

from gwexpy.timeseries import TimeSeries, TimeSeriesDict, TimeSeriesMatrix
from gwexpy.timeseries.io.ndscope_hdf5 import (
    identify_ndscope_hdf5,
    read_timeseriesdict_ndscope_hdf5,
)


def test_ndscope_writer_rejects_dataset_options_before_opening_target(
    monkeypatch, tmp_path
):
    """Unsupported kwargs must not be accepted-and-ignored (#590)."""
    import gwexpy.timeseries.io.ndscope_hdf5 as ndscope

    series = TimeSeries([1.0, 2.0], sample_rate=1.0, t0=0.0)
    source = TimeSeriesDict({"H1:TEST": series})

    def fail_if_opened(*args, **kwargs):
        raise AssertionError("target must not be opened for invalid options")

    monkeypatch.setattr(ndscope.h5py, "File", fail_if_opened)
    with pytest.raises(TypeError, match="a, z"):
        ndscope.write_timeseriesdict_ndscope_hdf5(
            source, tmp_path / "out.hdf5", z=True, a=False
        )


SAMPLE_HDF5 = Path(__file__).parent.parent / "fixtures" / "data" / "ndscope.h5"
LOCAL_NDSCOPE_HDF5 = (
    Path(__file__).parent.parent / "fixtures" / "data" / "test_seis_ndscope.h5"
)
_NDSCOPE_ACCEPTED_FORMATS = (
    "hdf.ndscope",
    "ndscope-hdf5",
    "ndscope_hdf5",
    "ndscopehdf5",
    "hdf5.ndscope",
)

# ---------------------------------------------------------------------------
# Helpers to create synthetic ndscope HDF5 files
# ---------------------------------------------------------------------------


def _make_ndscope_raw(path, channels=None):
    """Create a minimal ndscope HDF5 file with raw data."""
    if channels is None:
        channels = {"K1:TEST-CHANNEL": np.arange(256, dtype=np.float64)}
    with h5py.File(str(path), "w") as f:
        for ch_name, data in channels.items():
            grp = f.create_group(ch_name)
            grp.create_dataset("raw", data=data)
            grp.attrs["rate_hz"] = 256.0
            grp.attrs["gps_start"] = 1_000_000_000.0
            grp.attrs["unit"] = "m"


def _make_ndscope_with_sampling_attrs(path, *, rate_hz=None, sample_rate=None):
    """Create one raw NDScope channel with the requested rate attributes."""
    with h5py.File(str(path), "w") as f:
        grp = f.create_group("K1:TEST-CHANNEL")
        grp.create_dataset("raw", data=np.arange(256, dtype=np.float64))
        if rate_hz is not None:
            grp.attrs["rate_hz"] = rate_hz
        if sample_rate is not None:
            grp.attrs["sample_rate"] = sample_rate
        grp.attrs["gps_start"] = 1_000_000_000.0
        grp.attrs["unit"] = "m"


def _make_ndscope_mixed_rate_metadata(path):
    """Create a two-channel file where only one group carries a rate attribute."""
    with h5py.File(str(path), "w") as f:
        for ch_name, rate_hz in (("K1:CH_OK", 256.0), ("K1:MISSING", None)):
            grp = f.create_group(ch_name)
            grp.create_dataset("raw", data=np.arange(256, dtype=np.float64))
            if rate_hz is not None:
                grp.attrs["rate_hz"] = rate_hz
            grp.attrs["gps_start"] = 1_000_000_000.0
            grp.attrs["unit"] = "m"


def _make_ndscope_trend(path):
    """Create an ndscope HDF5 file with trend data (mean/min/max)."""
    n = 100
    with h5py.File(str(path), "w") as f:
        grp = f.create_group("K1:TREND-CHANNEL")
        grp.create_dataset("mean", data=np.ones(n))
        grp.create_dataset("min", data=np.zeros(n))
        grp.create_dataset("max", data=np.ones(n) * 2)
        grp.attrs["rate_hz"] = 1.0
        grp.attrs["gps_start"] = 1_000_000_000.0
        grp.attrs["unit"] = "ct"


def _make_gwpy_hdf5(path):
    """Create a gwpy-native HDF5 file (flat datasets, not groups)."""
    ts = TimeSeries(np.arange(10.0), sample_rate=1.0, t0=0, unit="m", name="test")
    ts.write(str(path), format="hdf5")


def _make_timeseriesmatrix_hdf5(path):
    """Create a native TimeSeriesMatrix HDF5 file, not an ndscope file."""
    matrix = TimeSeriesMatrix(
        np.arange(24.0).reshape(2, 3, 4),
        t0=10.0,
        dt=0.5,
    )
    matrix.write(path, format="hdf5")
    return matrix


# ---------------------------------------------------------------------------
# Identifier tests
# ---------------------------------------------------------------------------


class TestIdentify:
    def test_identifies_ndscope_raw(self, tmp_path):
        p = tmp_path / "ndscope_raw.hdf5"
        _make_ndscope_raw(p)
        assert identify_ndscope_hdf5(TimeSeriesDict, str(p), None) is True

    def test_identifies_ndscope_h5_extension(self, tmp_path):
        p = tmp_path / "ndscope_raw.h5"
        _make_ndscope_raw(p)
        assert identify_ndscope_hdf5(TimeSeriesDict, str(p), None) is True

    def test_identifies_sample_rate_metadata(self, tmp_path):
        p = tmp_path / "sample_rate.hdf5"
        _make_ndscope_with_sampling_attrs(p, sample_rate=256.0)

        assert identify_ndscope_hdf5(TimeSeriesDict, str(p), None) is True

    def test_identifies_file_without_sampling_rate_metadata(self, tmp_path):
        # Identification must not depend on the rate attribute. A file whose
        # groups all lack one is a malformed NDScope file, not a non-NDScope
        # file; de-selecting this reader for it would send the read to another
        # format instead of raising, re-hiding the dropped channel.
        p = tmp_path / "missing_rate.hdf5"
        _make_ndscope_with_sampling_attrs(p)

        assert identify_ndscope_hdf5(TimeSeriesDict, str(p), None) is True

    def test_rejects_gwpy_hdf5(self, tmp_path):
        p = tmp_path / "gwpy_native.hdf5"
        _make_gwpy_hdf5(p)
        assert identify_ndscope_hdf5(TimeSeriesDict, str(p), None) is False

    def test_rejects_non_hdf5(self, tmp_path):
        p = tmp_path / "not_hdf5.txt"
        p.write_text("hello")
        assert identify_ndscope_hdf5(TimeSeriesDict, str(p), None) is False

    def test_rejects_none_filepath(self):
        assert identify_ndscope_hdf5(TimeSeriesDict, None, None) is False

    def test_rejects_wrong_extension(self, tmp_path):
        p = tmp_path / "ndscope.dat"
        _make_ndscope_raw(tmp_path / "temp.hdf5")
        # copy with wrong extension
        import shutil

        shutil.copy(tmp_path / "temp.hdf5", p)
        assert identify_ndscope_hdf5(TimeSeriesDict, str(p), None) is False


# ---------------------------------------------------------------------------
# Reader tests
# ---------------------------------------------------------------------------


class TestRead:
    def test_read_raw(self, tmp_path):
        p = tmp_path / "raw.hdf5"
        data = np.arange(256, dtype=np.float64)
        _make_ndscope_raw(p, {"K1:TEST-CHANNEL": data})

        tsd = read_timeseriesdict_ndscope_hdf5(p)
        assert "K1:TEST-CHANNEL" in tsd
        ts = tsd["K1:TEST-CHANNEL"]
        np.testing.assert_allclose(ts.value, data)
        assert float(ts.sample_rate.value) == 256.0
        assert float(ts.t0.value) == 1_000_000_000.0

    def test_public_apis_read_sample_rate_metadata(self, tmp_path):
        p = tmp_path / "sample_rate.hdf5"
        _make_ndscope_with_sampling_attrs(p, sample_rate=256.0)

        direct = read_timeseriesdict_ndscope_hdf5(p)
        dict_explicit = TimeSeriesDict.read(p, format="hdf.ndscope")
        dict_auto = TimeSeriesDict.read(p)
        matrix_explicit = TimeSeriesMatrix.read(p, format="hdf.ndscope")
        matrix_auto = TimeSeriesMatrix.read(p)

        for tsd in (direct, dict_explicit, dict_auto):
            ts = tsd["K1:TEST-CHANNEL"]
            assert float(ts.sample_rate.value) == pytest.approx(256.0)
            np.testing.assert_allclose(ts.value, np.arange(256, dtype=np.float64))
        assert matrix_explicit.shape == matrix_auto.shape == (1, 1, 256)
        np.testing.assert_allclose(matrix_explicit.value, matrix_auto.value)

    def test_rejects_conflicting_sampling_rate_metadata(self, tmp_path):
        p = tmp_path / "conflicting_rate.hdf5"
        _make_ndscope_with_sampling_attrs(p, rate_hz=256.0, sample_rate=128.0)

        with pytest.raises(ValueError, match="conflicting sampling-rate"):
            read_timeseriesdict_ndscope_hdf5(p)

    @pytest.mark.parametrize("sample_rate", [0.0, -1.0, np.inf, np.nan])
    def test_rejects_invalid_sampling_rate_metadata(self, tmp_path, sample_rate):
        p = tmp_path / "invalid_rate.hdf5"
        _make_ndscope_with_sampling_attrs(p, sample_rate=sample_rate)

        with pytest.raises(ValueError, match="positive finite"):
            read_timeseriesdict_ndscope_hdf5(p)

    def test_rejects_missing_sampling_rate_metadata(self, tmp_path):
        p = tmp_path / "missing_rate.hdf5"
        _make_ndscope_with_sampling_attrs(p)

        with pytest.raises(ValueError, match="K1:TEST-CHANNEL") as excinfo:
            read_timeseriesdict_ndscope_hdf5(p)
        assert "rate_hz" in str(excinfo.value)
        assert "sample_rate" in str(excinfo.value)

    @pytest.mark.parametrize("reader", [TimeSeriesDict.read, TimeSeriesMatrix.read])
    def test_public_auto_read_rejects_missing_sampling_rate(self, tmp_path, reader):
        # The explicit error must be reachable through the auto-detected
        # public API, not only through the format-specific reader: that is the
        # path real callers use, and the one where a silent fall-through to
        # another format would hide the loss again.
        p = tmp_path / "missing_rate_auto.hdf5"
        _make_ndscope_with_sampling_attrs(p)

        with pytest.raises(ValueError, match="K1:TEST-CHANNEL"):
            reader(p)

    @pytest.mark.parametrize("reader", [TimeSeriesDict.read, TimeSeriesMatrix.read])
    def test_public_auto_read_rejects_partially_missing_sampling_rate(
        self, tmp_path, reader
    ):
        p = tmp_path / "mixed_rate_auto.hdf5"
        _make_ndscope_mixed_rate_metadata(p)

        with pytest.raises(ValueError, match="K1:MISSING"):
            reader(p)

    def test_mixed_valid_and_missing_rate_fails_whole_read(self, tmp_path):
        # A group without sampling-rate metadata must not be silently dropped:
        # that would return a partial TimeSeriesDict missing a channel the
        # caller asked for, with no indication anything went wrong.
        p = tmp_path / "mixed_rate.hdf5"
        _make_ndscope_mixed_rate_metadata(p)

        with pytest.raises(ValueError, match="K1:MISSING"):
            read_timeseriesdict_ndscope_hdf5(p)

    def test_channel_filter_excludes_group_without_sampling_rate(self, tmp_path):
        # Groups excluded by ``channels=`` are never read, so their missing
        # metadata is not an error for this call.
        p = tmp_path / "mixed_rate_filtered.hdf5"
        _make_ndscope_mixed_rate_metadata(p)

        tsd = read_timeseriesdict_ndscope_hdf5(p, channels=["K1:CH_OK"])
        assert list(tsd.keys()) == ["K1:CH_OK"]

    def test_skips_groups_that_are_not_ndscope_data(self, tmp_path):
        # A group with no ``gps_start`` is not an NDScope data group, and a
        # group with ``gps_start`` but no raw/mean/min/max dataset carries no
        # data. Neither is data-bearing, so a missing rate attribute on them
        # must stay a silent skip rather than becoming an error.
        p = tmp_path / "non_data_groups.hdf5"
        with h5py.File(str(p), "w") as f:
            valid = f.create_group("K1:CH_OK")
            valid.create_dataset("raw", data=np.arange(256, dtype=np.float64))
            valid.attrs["rate_hz"] = 256.0
            valid.attrs["gps_start"] = 1_000_000_000.0
            valid.attrs["unit"] = "m"

            f.create_group("K1:NO_GPS_START")

            empty = f.create_group("K1:EMPTY")
            empty.attrs["gps_start"] = 1_000_000_000.0

        tsd = read_timeseriesdict_ndscope_hdf5(p)
        assert list(tsd.keys()) == ["K1:CH_OK"]

    def test_read_trend(self, tmp_path):
        p = tmp_path / "trend.hdf5"
        _make_ndscope_trend(p)

        tsd = read_timeseriesdict_ndscope_hdf5(p)
        assert "K1:TREND-CHANNEL.max" in tsd
        assert "K1:TREND-CHANNEL.mean" in tsd
        assert "K1:TREND-CHANNEL.min" in tsd
        np.testing.assert_allclose(tsd["K1:TREND-CHANNEL.min"].value, 0.0)
        np.testing.assert_allclose(tsd["K1:TREND-CHANNEL.max"].value, 2.0)

    def test_read_multi_channel(self, tmp_path):
        p = tmp_path / "multi.hdf5"
        _make_ndscope_raw(
            p,
            {
                "K1:CH_A": np.ones(100),
                "K1:CH_B": np.zeros(100),
            },
        )
        tsd = read_timeseriesdict_ndscope_hdf5(p)
        assert len(tsd) == 2
        assert "K1:CH_A" in tsd
        assert "K1:CH_B" in tsd

    def test_read_channel_filter(self, tmp_path):
        p = tmp_path / "filter.hdf5"
        _make_ndscope_raw(
            p,
            {
                "K1:CH_A": np.ones(100),
                "K1:CH_B": np.zeros(100),
            },
        )
        tsd = read_timeseriesdict_ndscope_hdf5(p, channels=["K1:CH_A"])
        assert list(tsd.keys()) == ["K1:CH_A"]

    def test_read_with_crop(self, tmp_path):
        p = tmp_path / "crop.hdf5"
        n = 1024
        with h5py.File(str(p), "w") as f:
            grp = f.create_group("K1:TEST")
            grp.create_dataset("raw", data=np.arange(n, dtype=np.float64))
            grp.attrs["rate_hz"] = 256.0
            grp.attrs["gps_start"] = 1_000_000_000.0
            grp.attrs["unit"] = "m"

        # Full span: 1e9 to 1e9 + 1024/256 = 1e9 + 4.0
        tsd = read_timeseriesdict_ndscope_hdf5(
            p, start=1_000_000_001.0, end=1_000_000_003.0
        )
        ts = tsd["K1:TEST"]
        assert float(ts.t0.value) == pytest.approx(1_000_000_001.0)
        duration = float(ts.duration.value)
        assert duration == pytest.approx(2.0)

    def test_read_via_timeseriesdict(self, tmp_path):
        """Test that TimeSeriesDict.read auto-detects ndscope format."""
        p = tmp_path / "autodetect.hdf5"
        _make_ndscope_raw(p)
        tsd = TimeSeriesDict.read(str(p), format="hdf.ndscope")
        assert "K1:TEST-CHANNEL" in tsd

    @pytest.mark.parametrize("fmt", _NDSCOPE_ACCEPTED_FORMATS)
    def test_read_via_timeseriesdict_accepts_registered_aliases(self, tmp_path, fmt):
        """Accepted ndscope aliases should resolve to the same reader behavior."""
        p = tmp_path / f"{fmt}.hdf5"
        _make_ndscope_raw(p)

        tsd = TimeSeriesDict.read(str(p), format=fmt)

        assert list(tsd.keys()) == ["K1:TEST-CHANNEL"]
        np.testing.assert_allclose(
            tsd["K1:TEST-CHANNEL"].value, np.arange(256, dtype=np.float64)
        )

    @pytest.mark.parametrize("suffix", [".h5", ".hdf5"])
    def test_read_matrix_auto_detect_matches_explicit(self, tmp_path, suffix):
        p = tmp_path / f"auto_matrix{suffix}"
        channels = {
            "K1:TEST-CHANNEL-A": np.arange(256, dtype=np.float64),
            "K1:TEST-CHANNEL-B": np.arange(256, dtype=np.float64) + 1000.0,
        }
        _make_ndscope_raw(p, channels=channels)

        matrix_auto = TimeSeriesMatrix.read(str(p))
        matrix_format_none = TimeSeriesMatrix.read(str(p), format=None)
        matrix_explicit = TimeSeriesMatrix.read(str(p), format="hdf.ndscope")
        matrix_positional = TimeSeriesMatrix.read(str(p), "hdf.ndscope")
        matrix_from_dict = TimeSeriesDict.read(str(p), format="hdf.ndscope").to_matrix()

        assert matrix_auto.shape == matrix_explicit.shape == (2, 1, 256)
        np.testing.assert_allclose(matrix_auto.value, matrix_explicit.value)
        np.testing.assert_allclose(matrix_format_none.value, matrix_explicit.value)
        np.testing.assert_allclose(matrix_positional.value, matrix_explicit.value)
        np.testing.assert_allclose(matrix_from_dict.value, matrix_explicit.value)
        assert float(matrix_auto.sample_rate.value) == pytest.approx(
            float(matrix_explicit.sample_rate.value)
        )
        assert float(matrix_auto.t0.value) == pytest.approx(
            float(matrix_explicit.t0.value)
        )
        assert list(matrix_auto.channel_names) == [
            "K1:TEST-CHANNEL-A",
            "K1:TEST-CHANNEL-B",
        ]

    def test_read_matrix_auto_detect_channels_and_crop(self, tmp_path):
        p = tmp_path / "auto_matrix_channel.hdf5"
        channels = {
            "K1:CH_A": np.arange(400, dtype=np.float64),
            "K1:CH_B": np.arange(400, dtype=np.float64) + 2000.0,
        }
        _make_ndscope_raw(p, channels=channels)

        auto = TimeSeriesMatrix.read(
            str(p), channels=["K1:CH_B"], start=1_000_000_000.0, end=1_000_000_001.0
        )
        explicit = TimeSeriesMatrix.read(
            str(p),
            format="hdf.ndscope",
            channels=["K1:CH_B"],
            start=1_000_000_000.0,
            end=1_000_000_001.0,
        )

        assert auto.shape[0] == 1
        assert list(auto.channel_names) == ["K1:CH_B"]
        np.testing.assert_allclose(auto.value, explicit.value)
        assert float(auto.t0.value) == pytest.approx(float(explicit.t0.value))

    def test_read_matrix_non_ndscope_hdf5_does_not_auto_detect_ndscope(self, tmp_path):
        p = tmp_path / "native_matrix.hdf5"
        expected = _make_timeseriesmatrix_hdf5(p)

        assert identify_ndscope_hdf5(TimeSeriesDict, str(p), None) is False

        auto = TimeSeriesMatrix.read(str(p), format=None)
        explicit = TimeSeriesMatrix.read(str(p), format="hdf5")

        assert auto.shape == expected.shape == explicit.shape
        np.testing.assert_allclose(auto.value, explicit.value)
        np.testing.assert_allclose(auto.value, expected.value)

        with pytest.raises(ValueError):
            TimeSeriesMatrix.read(str(p), format="hdf.ndscope")

    def test_read_matrix_explicit_hdf5_does_not_invoke_ndscope_reader(self, tmp_path):
        p = tmp_path / "explicit_hdf5_ndscope.hdf5"
        _make_ndscope_raw(p)

        ndscope = TimeSeriesMatrix.read(str(p), format="hdf.ndscope")
        assert ndscope.shape == (1, 1, 256)

        with pytest.raises(KeyError, match="data"):
            TimeSeriesMatrix.read(str(p), format="hdf5")

    def test_read_via_timeseries(self, tmp_path):
        """Test that TimeSeries.read works with ndscope format."""
        p = tmp_path / "single.hdf5"
        _make_ndscope_raw(p)
        ts = TimeSeries.read(str(p), format="hdf.ndscope")
        assert ts.name == "K1:TEST-CHANNEL"
        assert len(ts) == 256

    @pytest.mark.parametrize("fmt", _NDSCOPE_ACCEPTED_FORMATS)
    def test_read_via_timeseries_accepts_registered_aliases(self, tmp_path, fmt):
        """Single-series reads should accept every registry alias exposed by Worker 1."""
        p = tmp_path / f"single_{fmt}.hdf5"
        _make_ndscope_raw(p)

        ts = TimeSeries.read(str(p), format=fmt)

        assert ts.name == "K1:TEST-CHANNEL"
        assert len(ts) == 256


# ---------------------------------------------------------------------------
# Writer tests
# ---------------------------------------------------------------------------


class TestWrite:
    def test_write_basic(self, tmp_path):
        p = tmp_path / "out.hdf5"
        ts = TimeSeries(
            np.arange(100, dtype=np.float64),
            sample_rate=100.0,
            t0=1_000_000_000.0,
            name="K1:WRITE-TEST",
            unit="m",
        )
        tsd = TimeSeriesDict({"K1:WRITE-TEST": ts})
        tsd.write(str(p), format="hdf.ndscope")

        # Verify HDF5 structure
        with h5py.File(str(p), "r") as f:
            assert "K1:WRITE-TEST" in f
            grp = f["K1:WRITE-TEST"]
            assert isinstance(grp, h5py.Group)
            assert "raw" in grp
            assert float(grp.attrs["rate_hz"]) == 100.0
            assert float(grp.attrs["gps_start"]) == 1_000_000_000.0
            assert grp.attrs["unit"] == "m"
            np.testing.assert_allclose(grp["raw"][:], np.arange(100, dtype=np.float64))

    @pytest.mark.parametrize("fmt", _NDSCOPE_ACCEPTED_FORMATS)
    def test_write_accepts_registered_aliases(self, tmp_path, fmt):
        """Writes should work through every accepted ndscope alias without new canonicals."""
        p = tmp_path / f"out_{fmt}.hdf5"
        ts = TimeSeries(
            np.arange(16, dtype=np.float64),
            sample_rate=8.0,
            t0=1_000_000_000.0,
            name="K1:WRITE-ALIAS",
            unit="m",
        )

        TimeSeriesDict({"K1:WRITE-ALIAS": ts}).write(str(p), format=fmt)

        reread = TimeSeriesDict.read(str(p), format="hdf.ndscope")
        assert list(reread.keys()) == ["K1:WRITE-ALIAS"]
        np.testing.assert_allclose(
            reread["K1:WRITE-ALIAS"].value, np.arange(16, dtype=np.float64)
        )

    def test_roundtrip(self, tmp_path):
        p = tmp_path / "roundtrip.hdf5"
        data = np.random.default_rng(42).standard_normal(512)
        ts = TimeSeries(
            data,
            sample_rate=256.0,
            t0=1_000_000_000.0,
            name="K1:ROUNDTRIP",
            unit="V",
        )
        tsd_orig = TimeSeriesDict({"K1:ROUNDTRIP": ts})
        tsd_orig.write(str(p), format="hdf.ndscope")

        tsd_read = TimeSeriesDict.read(str(p), format="hdf.ndscope")
        assert "K1:ROUNDTRIP" in tsd_read
        np.testing.assert_allclose(tsd_read["K1:ROUNDTRIP"].value, data)
        assert float(tsd_read["K1:ROUNDTRIP"].sample_rate.value) == 256.0
        assert float(tsd_read["K1:ROUNDTRIP"].t0.value) == 1_000_000_000.0

    def test_write_trend_roundtrip(self, tmp_path):
        """Trend-style keys (ch.mean, ch.min, ch.max) roundtrip correctly."""
        p = tmp_path / "trend_rt.hdf5"
        n = 60
        tsd = TimeSeriesDict(
            {
                "K1:CH.mean": TimeSeries(
                    np.ones(n), sample_rate=1.0, t0=1e9, name="K1:CH.mean", unit="ct"
                ),
                "K1:CH.min": TimeSeries(
                    np.zeros(n), sample_rate=1.0, t0=1e9, name="K1:CH.min", unit="ct"
                ),
                "K1:CH.max": TimeSeries(
                    np.ones(n) * 2,
                    sample_rate=1.0,
                    t0=1e9,
                    name="K1:CH.max",
                    unit="ct",
                ),
            }
        )
        tsd.write(str(p), format="hdf.ndscope")

        # Verify internal structure: single group with 3 datasets
        with h5py.File(str(p), "r") as f:
            assert "K1:CH" in f
            grp = f["K1:CH"]
            assert set(grp.keys()) == {"mean", "min", "max"}

        tsd2 = TimeSeriesDict.read(str(p), format="hdf.ndscope")
        assert set(tsd2.keys()) == {"K1:CH.max", "K1:CH.mean", "K1:CH.min"}
        np.testing.assert_allclose(tsd2["K1:CH.min"].value, 0.0)

    def test_write_inconsistent_rate_raises(self, tmp_path):
        """Writer must reject series with mismatched sample_rate in same group."""
        p = tmp_path / "bad_rate.hdf5"
        tsd = TimeSeriesDict(
            {
                "K1:CH.mean": TimeSeries(
                    np.ones(60), sample_rate=1.0, t0=1e9, name="K1:CH.mean", unit="ct"
                ),
                "K1:CH.min": TimeSeries(
                    np.zeros(120),
                    sample_rate=2.0,  # different!
                    t0=1e9,
                    name="K1:CH.min",
                    unit="ct",
                ),
            }
        )
        with pytest.raises(ValueError, match="sample_rate"):
            tsd.write(str(p), format="hdf.ndscope")

    def test_write_inconsistent_t0_raises(self, tmp_path):
        """Writer must reject series with mismatched gps_start in same group."""
        p = tmp_path / "bad_t0.hdf5"
        tsd = TimeSeriesDict(
            {
                "K1:CH.mean": TimeSeries(
                    np.ones(60), sample_rate=1.0, t0=1e9, name="K1:CH.mean", unit="ct"
                ),
                "K1:CH.min": TimeSeries(
                    np.zeros(60),
                    sample_rate=1.0,
                    t0=1e9 + 1,  # different!
                    name="K1:CH.min",
                    unit="ct",
                ),
            }
        )
        with pytest.raises(ValueError, match="gps_start"):
            tsd.write(str(p), format="hdf.ndscope")


# ---------------------------------------------------------------------------
# Regression tests (covering PR review findings)
# ---------------------------------------------------------------------------


class TestRegressions:
    def test_raw_always_uses_bare_channel_name(self, tmp_path):
        """raw dataset key must always be grp_name, even when mean/min/max co-exist."""
        p = tmp_path / "mixed.hdf5"
        n = 64
        with h5py.File(str(p), "w") as f:
            grp = f.create_group("K1:CH")
            grp.create_dataset("raw", data=np.ones(n))
            grp.create_dataset("mean", data=np.ones(n) * 0.5)
            grp.create_dataset("min", data=np.zeros(n))
            grp.create_dataset("max", data=np.ones(n) * 2)
            grp.attrs["rate_hz"] = 16.0
            grp.attrs["gps_start"] = 1e9
            grp.attrs["unit"] = "ct"

        tsd = read_timeseriesdict_ndscope_hdf5(p)

        # raw must always be accessible as the bare channel name
        assert "K1:CH" in tsd, "raw dataset must map to bare grp_name 'K1:CH'"
        # trend datasets must have suffixes
        assert "K1:CH.mean" in tsd
        assert "K1:CH.min" in tsd
        assert "K1:CH.max" in tsd
        # raw must NOT appear with a .raw suffix
        assert "K1:CH.raw" not in tsd, "raw must not be renamed to 'K1:CH.raw'"


# ---------------------------------------------------------------------------
# Bounded range reads (#584): only the requested samples leave the file
# ---------------------------------------------------------------------------

_RANGE_T0 = 1_000_000_000.0
_RANGE_N = 4096


def _make_range_file(
    path,
    *,
    rate_hz=256.0,
    n=_RANGE_N,
    dtype=np.float32,
    channels=("K1:RANGE_A",),
    datasets=("raw",),
    chunk=128,
    t0=_RANGE_T0,
    compression="gzip",
):
    """Write a chunked ndscope file with distinct samples (gzip by default)."""
    with h5py.File(str(path), "w") as f:
        for c_index, channel in enumerate(channels):
            grp = f.create_group(channel)
            grp.attrs["rate_hz"] = rate_hz
            grp.attrs["gps_start"] = t0
            grp.attrs["unit"] = "m"
            for d_index, ds_name in enumerate(datasets):
                values = (np.arange(n) % 251 + 1000 * c_index + 10 * d_index).astype(
                    dtype
                )
                grp.create_dataset(
                    ds_name,
                    data=values,
                    chunks=(min(chunk, n),),
                    compression=compression,
                    compression_opts=1 if compression else None,
                )


def _legacy_range_read(path, start, end, **kwargs):
    """The pre-#584 behaviour: read every sample, clamp, then ``crop()``."""
    out = {}
    for key, ts in read_timeseriesdict_ndscope_hdf5(path, **kwargs).items():
        if start is not None or end is not None:
            s = max(start, ts.span[0]) if start is not None else ts.span[0]
            e = min(end, ts.span[1]) if end is not None else ts.span[1]
            if not s < e:
                continue
            ts = ts.crop(s, e)
        out[key] = ts
    return out


def _assert_series_identical(got, want):
    assert type(got) is type(want)
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got.value, want.value)
    assert got.shape == want.shape
    assert got.unit == want.unit
    assert got.name == want.name
    assert str(got.channel) == str(want.channel)
    # Exact axis: bit-identical origin and spacing, not approximately equal.
    assert got.x0.unit == want.x0.unit
    assert float(got.x0.value).hex() == float(want.x0.value).hex()
    assert got.dx.unit == want.dx.unit
    assert float(got.dx.value).hex() == float(want.dx.value).hex()
    assert got.span == want.span
    assert hasattr(got, "_xindex") == hasattr(want, "_xindex")
    assert sorted(got.__dict__) == sorted(want.__dict__)


def _assert_dicts_identical(got, want):
    assert list(got.keys()) == list(want.keys())
    for key in want:
        _assert_series_identical(got[key], want[key])


def _boundary_windows(t0, dt, n):
    """Windows exercising sample grid, off-grid, edge and out-of-span cases."""

    def at(index):
        return t0 + index * dt

    lo, hi = at(0), at(n)
    up, down = math.inf, -math.inf
    return {
        "middle": (at(512), at(1024)),
        "short_10_samples": (at(512), at(522)),
        "one_sample": (at(512), at(513)),
        "start_on_grid_minus_ulp": (math.nextafter(at(512), down), at(520)),
        "start_on_grid_plus_ulp": (math.nextafter(at(512), up), at(520)),
        "end_on_grid_minus_ulp": (at(512), math.nextafter(at(520), down)),
        "end_on_grid_plus_ulp": (at(512), math.nextafter(at(520), up)),
        "half_sample_both": (at(512) + dt / 2, at(520) + dt / 2),
        "sub_sample_window": (at(512) + dt / 4, at(512) + 3 * dt / 4),
        "start_only": (at(3000), None),
        "end_only": (None, at(100)),
        "first_samples": (lo, at(8)),
        "last_samples": (at(n - 8), hi),
        "span_start_minus_ulp": (math.nextafter(lo, down), at(2)),
        "span_end_plus_ulp": (at(n - 2), math.nextafter(hi, up)),
        "span_end_minus_ulp": (at(n - 2), math.nextafter(hi, down)),
        "start_before_span": (lo - 10 * dt, at(4)),
        "end_after_span": (at(n - 4), hi + 10 * dt),
        "covers_whole_file": (lo - 10 * dt, hi + 10 * dt),
        "exact_span": (lo, hi),
        "entirely_before": (lo - 10 * dt, lo - 2 * dt),
        "entirely_after": (hi + 2 * dt, hi + 10 * dt),
        "end_at_span_start": (lo - 4 * dt, lo),
        "start_at_span_end": (hi, hi + 4 * dt),
        "inverted": (at(1024), at(512)),
        "empty_equal_bounds": (at(512), at(512)),
    }


_RANGE_RATES = (256.0, 100.0, 4096.0 / 3.0)
_RANGE_WINDOW_IDS = tuple(_boundary_windows(_RANGE_T0, 1 / 256.0, _RANGE_N))


class TestRangeRead:
    """A bounded read equals the full read cropped, without loading it all."""

    @pytest.mark.parametrize("rate_hz", _RANGE_RATES)
    @pytest.mark.parametrize("window", _RANGE_WINDOW_IDS)
    def test_matches_full_read_then_crop(self, tmp_path, rate_hz, window):
        p = tmp_path / "range.hdf5"
        _make_range_file(p, rate_hz=rate_hz)
        start, end = _boundary_windows(_RANGE_T0, 1.0 / rate_hz, _RANGE_N)[window]

        got = read_timeseriesdict_ndscope_hdf5(p, start=start, end=end)

        _assert_dicts_identical(got, _legacy_range_read(p, start, end))

    @pytest.mark.parametrize("rate_hz", _RANGE_RATES)
    def test_many_random_windows_match_full_read_then_crop(self, tmp_path, rate_hz):
        p = tmp_path / "random.hdf5"
        _make_range_file(p, rate_hz=rate_hz, n=1500, chunk=64)
        dt = 1.0 / rate_hz
        rng = np.random.default_rng(584)
        # Mix on-grid, off-grid and out-of-span bounds, all as plain floats.
        for _ in range(300):
            i0 = rng.integers(-40, 1540)
            i1 = rng.integers(-40, 1540)
            frac0, frac1 = rng.choice([0.0, 0.5, rng.random()], size=2)
            start = _RANGE_T0 + (i0 + frac0) * dt
            end = _RANGE_T0 + (i1 + frac1) * dt
            _assert_dicts_identical(
                read_timeseriesdict_ndscope_hdf5(p, start=start, end=end),
                _legacy_range_read(p, start, end),
            )

    def test_full_range_unchanged(self, tmp_path):
        p = tmp_path / "range.hdf5"
        _make_range_file(p)

        got = read_timeseriesdict_ndscope_hdf5(p)

        ts = got["K1:RANGE_A"]
        assert len(ts) == _RANGE_N
        assert ts.dtype == np.float32
        assert float(ts.t0.value) == _RANGE_T0

    def test_both_none_equals_full_range_bounds(self, tmp_path):
        p = tmp_path / "range.hdf5"
        _make_range_file(p)
        span_end = _RANGE_T0 + _RANGE_N / 256.0

        _assert_dicts_identical(
            read_timeseriesdict_ndscope_hdf5(p, start=_RANGE_T0, end=span_end),
            read_timeseriesdict_ndscope_hdf5(p),
        )

    def test_middle_window_values_and_axis(self, tmp_path):
        """Pin concrete numbers so the oracle itself cannot drift."""
        p = tmp_path / "range.hdf5"
        _make_range_file(p)
        start = _RANGE_T0 + 2.0  # sample 512
        end = _RANGE_T0 + 3.0  # sample 768, exclusive

        ts = read_timeseriesdict_ndscope_hdf5(p, start=start, end=end)["K1:RANGE_A"]

        np.testing.assert_array_equal(
            ts.value, (np.arange(512, 768) % 251 + 1000 * 0).astype(np.float32)
        )
        assert float(ts.t0.value) == start
        assert float(ts.dt.value) == 1.0 / 256.0
        assert ts.unit == u.m
        assert ts.name == "K1:RANGE_A"
        assert str(ts.channel) == "K1:RANGE_A"

    def test_window_outside_span_drops_channel(self, tmp_path):
        p = tmp_path / "range.hdf5"
        _make_range_file(p)

        got = read_timeseriesdict_ndscope_hdf5(
            p, start=_RANGE_T0 + 1e6, end=_RANGE_T0 + 1e6 + 1.0
        )

        assert list(got.keys()) == []

    def test_sub_sample_window_keeps_empty_series(self, tmp_path):
        p = tmp_path / "range.hdf5"
        _make_range_file(p)
        dt = 1.0 / 256.0
        start = _RANGE_T0 + 512 * dt + dt / 4
        end = _RANGE_T0 + 512 * dt + 3 * dt / 4

        got = read_timeseriesdict_ndscope_hdf5(p, start=start, end=end)

        assert len(got["K1:RANGE_A"]) == 0
        _assert_dicts_identical(got, _legacy_range_read(p, start, end))

    @pytest.mark.parametrize(
        "make_bound",
        [
            pytest.param(float, id="float"),
            pytest.param(int, id="int"),
            pytest.param(np.float64, id="np.float64"),
            pytest.param(np.int64, id="np.int64"),
            pytest.param(np.float32, id="np.float32"),
            pytest.param(LIGOTimeGPS, id="LIGOTimeGPS"),
        ],
    )
    def test_accepted_bound_types(self, tmp_path, make_bound):
        p = tmp_path / "range.hdf5"
        _make_range_file(p)
        # Whole seconds, so every type represents the instant exactly.
        # (float32 cannot hold a GPS second; compare against the same value.)
        start = make_bound(int(_RANGE_T0) + 2)
        end = make_bound(int(_RANGE_T0) + 3)

        got = read_timeseriesdict_ndscope_hdf5(p, start=start, end=end)

        _assert_dicts_identical(got, _legacy_range_read(p, start, end))
        if make_bound is not np.float32:
            assert len(got["K1:RANGE_A"]) == 256

    def test_ligotimegps_with_fractional_part(self, tmp_path):
        p = tmp_path / "range.hdf5"
        _make_range_file(p)
        start = LIGOTimeGPS(int(_RANGE_T0) + 2, 5_000_000)
        end = LIGOTimeGPS(int(_RANGE_T0) + 2, 505_000_000)

        got = read_timeseriesdict_ndscope_hdf5(p, start=start, end=end)

        _assert_dicts_identical(got, _legacy_range_read(p, start, end))

    @pytest.mark.parametrize(
        ("start", "end"),
        [
            pytest.param(
                u.Quantity(_RANGE_T0 + 2.0, "s"),
                u.Quantity(_RANGE_T0 + 3.0, "s"),
                id="Quantity",
            ),
            pytest.param(str(_RANGE_T0 + 2.0), str(_RANGE_T0 + 3.0), id="str"),
            pytest.param((2011, 9, 14), (2011, 9, 15), id="tuple"),
            pytest.param([_RANGE_T0 + 2.0], [_RANGE_T0 + 3.0], id="list"),
            pytest.param(True, False, id="bool"),
        ],
    )
    def test_unusual_bound_types_behave_as_before(self, tmp_path, start, end):
        """Bounds the fast path does not understand keep the legacy outcome."""
        p = tmp_path / "range.hdf5"
        _make_range_file(p)

        try:
            want = _legacy_range_read(p, start, end)
        except Exception as exc:  # noqa: BLE001 - the oracle records any outcome
            with pytest.raises(type(exc)):
                read_timeseriesdict_ndscope_hdf5(p, start=start, end=end)
        else:
            _assert_dicts_identical(
                read_timeseriesdict_ndscope_hdf5(p, start=start, end=end), want
            )

    @pytest.mark.parametrize(
        "dtype",
        [np.float32, np.float64, np.int16, np.int32, np.bool_, np.complex128],
    )
    def test_dtype_preserved(self, tmp_path, dtype):
        p = tmp_path / "range.hdf5"
        _make_range_file(p, dtype=dtype)

        got = read_timeseriesdict_ndscope_hdf5(
            p, start=_RANGE_T0 + 2.0, end=_RANGE_T0 + 3.0
        )

        assert got["K1:RANGE_A"].dtype == np.dtype(dtype)
        _assert_dicts_identical(
            got, _legacy_range_read(p, _RANGE_T0 + 2.0, _RANGE_T0 + 3.0)
        )

    def test_window_propagates_to_every_channel_and_dataset(self, tmp_path):
        p = tmp_path / "multi.hdf5"
        _make_range_file(
            p,
            channels=("K1:CH_A", "K1:CH_B", "K1:CH_C"),
            datasets=("raw", "mean", "min", "max"),
        )
        start, end = _RANGE_T0 + 2.0, _RANGE_T0 + 2.5

        got = read_timeseriesdict_ndscope_hdf5(p, start=start, end=end)

        assert len(got) == 12
        for ts in got.values():
            assert len(ts) == 128
            assert float(ts.t0.value) == start
        _assert_dicts_identical(got, _legacy_range_read(p, start, end))

    def test_window_with_channel_filter(self, tmp_path):
        p = tmp_path / "multi.hdf5"
        _make_range_file(p, channels=("K1:CH_A", "K1:CH_B"))
        start, end = _RANGE_T0 + 2.0, _RANGE_T0 + 2.5

        got = read_timeseriesdict_ndscope_hdf5(
            p, channels=["K1:CH_B"], start=start, end=end
        )

        assert list(got.keys()) == ["K1:CH_B"]
        _assert_dicts_identical(
            got, _legacy_range_read(p, start, end, channels=["K1:CH_B"])
        )

    def test_datasets_of_different_lengths_use_their_own_span(self, tmp_path):
        p = tmp_path / "ragged.hdf5"
        with h5py.File(str(p), "w") as f:
            grp = f.create_group("K1:RAGGED")
            grp.attrs["rate_hz"] = 256.0
            grp.attrs["gps_start"] = _RANGE_T0
            grp.attrs["unit"] = "ct"
            grp.create_dataset("raw", data=np.arange(2048, dtype=np.float64))
            grp.create_dataset("mean", data=np.arange(1024, dtype=np.float64))
        # 6 s lies inside raw (8 s) but beyond mean (4 s).
        windows = [
            (_RANGE_T0 + 1.0, _RANGE_T0 + 2.0),
            (_RANGE_T0 + 5.0, _RANGE_T0 + 6.0),
            (_RANGE_T0 + 3.0, _RANGE_T0 + 6.0),
        ]
        for start, end in windows:
            _assert_dicts_identical(
                read_timeseriesdict_ndscope_hdf5(p, start=start, end=end),
                _legacy_range_read(p, start, end),
            )

    def test_single_sample_dataset(self, tmp_path):
        p = tmp_path / "one.hdf5"
        _make_range_file(p, n=1)
        for start, end in [
            (_RANGE_T0, _RANGE_T0 + 1.0),
            (_RANGE_T0 - 1.0, _RANGE_T0 + 1.0),
            (_RANGE_T0, None),
            (None, _RANGE_T0 + 1.0 / 256.0),
        ]:
            _assert_dicts_identical(
                read_timeseriesdict_ndscope_hdf5(p, start=start, end=end),
                _legacy_range_read(p, start, end),
            )

    def test_empty_dataset_with_bounds_matches_legacy(self, tmp_path):
        p = tmp_path / "empty.hdf5"
        with h5py.File(str(p), "w") as f:
            grp = f.create_group("K1:EMPTY")
            grp.attrs["rate_hz"] = 256.0
            grp.attrs["gps_start"] = _RANGE_T0
            grp.create_dataset("raw", data=np.empty(0, dtype=np.float64))

        for start, end in [(_RANGE_T0, _RANGE_T0 + 1.0), (None, _RANGE_T0 + 1.0)]:
            _assert_dicts_identical(
                read_timeseriesdict_ndscope_hdf5(p, start=start, end=end),
                _legacy_range_read(p, start, end),
            )

    def test_caller_owned_file_is_not_closed(self, tmp_path):
        p = tmp_path / "range.hdf5"
        _make_range_file(p)
        with h5py.File(str(p), "r") as f:
            got = read_timeseriesdict_ndscope_hdf5(
                f, start=_RANGE_T0 + 2.0, end=_RANGE_T0 + 3.0
            )
            assert bool(f.id)
        assert len(got["K1:RANGE_A"]) == 256

    @pytest.mark.parametrize("fmt", ["hdf.ndscope", "ndscope-hdf5"])
    def test_public_read_matches_full_read_then_crop(self, tmp_path, fmt):
        p = tmp_path / "range.hdf5"
        _make_range_file(p, channels=("K1:CH_A", "K1:CH_B"))
        start, end = _RANGE_T0 + 2.0, _RANGE_T0 + 2.5

        got = TimeSeriesDict.read(p, format=fmt, start=start, end=end)
        want = TimeSeriesDict.read(p, format=fmt).crop(start, end)

        _assert_dicts_identical(got, want)

    def test_public_read_pad_and_gap_semantics_unchanged(self, tmp_path):
        p = tmp_path / "range.hdf5"
        _make_range_file(p, n=256)
        start, end = _RANGE_T0 - 0.5, _RANGE_T0 + 1.5

        with pytest.raises(ValueError):
            TimeSeriesDict.read(p, format="hdf.ndscope", start=start, end=end)
        padded = TimeSeriesDict.read(
            p, format="hdf.ndscope", start=start, end=end, pad=0.0
        )
        assert len(padded["K1:RANGE_A"]) == 512
        assert padded["K1:RANGE_A"].span == (start, end)

    def test_selected_corrupt_chunk_still_raises(self, tmp_path):
        p = tmp_path / "corrupt.hdf5"
        _make_range_file(p)
        with h5py.File(str(p), "r+") as f:
            node = f["K1:RANGE_A/raw"]
            node.id.write_direct_chunk((512,), b"invalid gzip chunk", filter_mask=0)

        with pytest.raises(OSError):
            read_timeseriesdict_ndscope_hdf5(
                p, start=_RANGE_T0 + 2.0, end=_RANGE_T0 + 2.5
            )

    def test_corrupt_chunk_outside_window_is_not_read(self, tmp_path):
        # Accepted change (#584): only the hyperslab crop() selects is read, so
        # damage elsewhere in the dataset no longer raises.  The result must
        # still equal the pre-#584 full read, span clamp and crop() on a file
        # that is intact.
        intact = tmp_path / "intact.hdf5"
        broken = tmp_path / "broken.hdf5"
        _make_range_file(intact)
        _make_range_file(broken)
        with h5py.File(str(broken), "r+") as f:
            node = f["K1:RANGE_A/raw"]
            node.id.write_direct_chunk((512,), b"invalid gzip chunk", filter_mask=0)
        start, end = _RANGE_T0 + 4.0, _RANGE_T0 + 4.5

        got = read_timeseriesdict_ndscope_hdf5(broken, start=start, end=end)

        assert len(got["K1:RANGE_A"]) == 128
        _assert_dicts_identical(got, _legacy_range_read(intact, start, end))
        with pytest.raises(OSError):
            read_timeseriesdict_ndscope_hdf5(broken)

    @pytest.mark.parametrize(
        ("start", "end"),
        [
            (_RANGE_T0 + 2.0, _RANGE_T0 + 3.0),
            (None, _RANGE_T0 + 3.0),
            (_RANGE_T0 + 3.0, None),
            (_RANGE_T0 + 100.0, _RANGE_T0 + 101.0),
            (_RANGE_T0 - 5.0, _RANGE_T0 - 4.0),
        ],
    )
    def test_non_numeric_dataset_with_bounds_keeps_type_error(
        self, tmp_path, start, end
    ):
        p = tmp_path / "strings.hdf5"
        with h5py.File(str(p), "w") as f:
            grp = f.create_group("K1:TEXT")
            grp.attrs["rate_hz"] = 256.0
            grp.attrs["gps_start"] = _RANGE_T0
            grp.create_dataset(
                "raw",
                data=np.array([f"s{i}" for i in range(1024)], dtype=object),
                dtype=h5py.string_dtype(),
            )

        with pytest.raises(TypeError, match="must be a valid Python or Numpy numeric"):
            read_timeseriesdict_ndscope_hdf5(p, start=start, end=end)
        with pytest.raises(TypeError, match="must be a valid Python or Numpy numeric"):
            read_timeseriesdict_ndscope_hdf5(p)

    @staticmethod
    def _write_dtype_file(path, data):
        with h5py.File(str(path), "w") as f:
            grp = f.create_group("K1:TEXT")
            grp.attrs["rate_hz"] = 256.0
            grp.attrs["gps_start"] = _RANGE_T0
            grp.create_dataset("raw", data=data)

    @pytest.mark.parametrize(
        ("start", "end"),
        [
            (_RANGE_T0 + 2.0, _RANGE_T0 + 3.0),
            (None, _RANGE_T0 + 3.0),
            (_RANGE_T0 + 3.0, None),
            (_RANGE_T0 + 100.0, _RANGE_T0 + 101.0),
            (_RANGE_T0 - 5.0, _RANGE_T0 - 4.0),
        ],
    )
    def test_fixed_bytes_dataset_with_bounds_matches_unbounded(
        self, tmp_path, start, end
    ):
        # Fixed-length bytes ("S8") is a non-numeric HDF5 dtype like the
        # variable-length string above: the bounds gate must not turn the
        # unbounded TypeError into a different outcome.
        p = tmp_path / "fixed_bytes.hdf5"
        self._write_dtype_file(
            p, np.array([b"s%d" % i for i in range(1024)], dtype="S8")
        )

        with pytest.raises(TypeError, match="must be a valid Python or Numpy numeric"):
            read_timeseriesdict_ndscope_hdf5(p)
        with pytest.raises(TypeError, match="must be a valid Python or Numpy numeric"):
            read_timeseriesdict_ndscope_hdf5(p, start=start, end=end)

    @pytest.mark.parametrize(
        ("start", "end"),
        [
            (_RANGE_T0 + 2.0, _RANGE_T0 + 3.0),
            (None, _RANGE_T0 + 3.0),
            (_RANGE_T0 + 3.0, None),
            (_RANGE_T0 + 100.0, _RANGE_T0 + 101.0),
            (_RANGE_T0 - 5.0, _RANGE_T0 - 4.0),
        ],
    )
    def test_compound_dataset_with_bounds_matches_unbounded(self, tmp_path, start, end):
        # Compound (structured) records are readable without bounds, so a
        # bounded read must succeed too and equal the unbounded read cropped to
        # the same window (the pre-#584 behaviour).
        dtype = np.dtype([("a", "<f8"), ("b", "<i4")])
        records = np.zeros(1024, dtype=dtype)
        records["a"] = np.arange(1024, dtype="<f8") * 0.5
        records["b"] = np.arange(1024, dtype="<i4")
        p = tmp_path / "compound.hdf5"
        self._write_dtype_file(p, records)

        unbounded = read_timeseriesdict_ndscope_hdf5(p)
        assert unbounded["K1:TEXT"].dtype == dtype
        assert len(unbounded["K1:TEXT"]) == 1024

        got = read_timeseriesdict_ndscope_hdf5(p, start=start, end=end)

        _assert_dicts_identical(got, _legacy_range_read(p, start, end))
        # Windows outside the span yield no channel; the others keep the
        # structured dtype and the selected records, not just a matching shape.
        in_span = start is None or start < _RANGE_T0 + 4.0
        in_span = in_span and (end is None or end > _RANGE_T0)
        if in_span:
            i0 = 0 if start is None else int(round((start - _RANGE_T0) * 256))
            i1 = 1024 if end is None else int(round((end - _RANGE_T0) * 256))
            i1 = min(i1, 1024)
            assert got["K1:TEXT"].dtype == dtype
            np.testing.assert_array_equal(got["K1:TEXT"].value, records[i0:i1])
        else:
            assert got == {}


class _CountingBytesIO(io.BytesIO):
    """In-memory file recording how many bytes HDF5 asked it to supply."""

    def __init__(self, data):
        super().__init__(data)
        self.bytes_read = 0

    def readinto(self, buffer):
        count = super().readinto(buffer)
        self.bytes_read += count or 0
        return count

    def read(self, size=-1):
        data = super().read(size)
        self.bytes_read += len(data)
        return data


class TestRangeReadDoesNotLoadWholeDataset:
    """Acceptance for #584: a short window must not read the whole dataset."""

    N = 1 << 20  # 1,048,576 samples = 4096 s at 256 Hz
    WINDOW = 256  # one second

    @pytest.fixture
    def big_file(self, tmp_path):
        # Uncompressed, so file size ~ payload size and byte counts are
        # directly comparable to the dataset size.
        p = tmp_path / "big.hdf5"
        _make_range_file(
            p,
            n=self.N,
            dtype=np.float64,
            chunk=4096,
            channels=("K1:BIG_A", "K1:BIG_B"),
            compression=None,
        )
        return p

    def test_dataset_reads_are_bounded_to_the_window(self, big_file, monkeypatch):
        elements = []
        original_get = h5py.Dataset.__getitem__
        original_array = h5py.Dataset.__array__

        def spy_get(self, key, *args, **kwargs):
            value = original_get(self, key, *args, **kwargs)
            elements.append(int(np.size(value)))
            return value

        def spy_array(self, *args, **kwargs):
            value = original_array(self, *args, **kwargs)
            elements.append(int(np.size(value)))
            return value

        monkeypatch.setattr(h5py.Dataset, "__getitem__", spy_get)
        monkeypatch.setattr(h5py.Dataset, "__array__", spy_array)

        got = read_timeseriesdict_ndscope_hdf5(
            big_file, start=_RANGE_T0 + 1000.0, end=_RANGE_T0 + 1001.0
        )

        assert sorted(got) == ["K1:BIG_A", "K1:BIG_B"]
        assert all(len(ts) == self.WINDOW for ts in got.values())
        assert elements, "the spy never observed a dataset read"
        assert max(elements) < self.N
        # Two channels, one window each; allow no more than the window itself.
        assert sum(elements) <= 2 * self.WINDOW

    def test_storage_bytes_read_scale_with_window_not_dataset(self, big_file):
        payload = self.N * 8 * 2  # float64, two channels
        counting = _CountingBytesIO(big_file.read_bytes())
        with h5py.File(counting, "r") as f:
            got = read_timeseriesdict_ndscope_hdf5(
                f, start=_RANGE_T0 + 1000.0, end=_RANGE_T0 + 1001.0
            )
        assert all(len(ts) == self.WINDOW for ts in got.values())
        # One-second windows cover two 4096-sample (32 KiB) chunks at most per
        # channel; the full payload is 16 MiB. Leave room for HDF5 metadata.
        assert counting.bytes_read < payload // 20

    def test_full_read_still_reads_everything(self, big_file):
        """Control: without bounds the byte counter does see the payload."""
        payload = self.N * 8 * 2
        counting = _CountingBytesIO(big_file.read_bytes())
        with h5py.File(counting, "r") as f:
            got = read_timeseriesdict_ndscope_hdf5(f)
        assert all(len(ts) == self.N for ts in got.values())
        assert counting.bytes_read >= payload


# ---------------------------------------------------------------------------
# Real-data tests using tests/sample-data/ndscope.hdf5
# ---------------------------------------------------------------------------

_REAL_CHANNELS = [
    "K1:PEM-SEIS_BS_GND_EW_IN1_DQ",
    "K1:PEM-SEIS_BS_GND_NS_IN1_DQ",
    "K1:PEM-SEIS_BS_GND_UD_IN1_DQ",
]
_REAL_RATE_HZ = 512.0
_REAL_GPS_START = 1457936560.2988281
_REAL_UNIT = "ct"
_REAL_N_SAMPLES = 48677


@pytest.mark.skipif(not SAMPLE_HDF5.exists(), reason="sample data not found")
class TestRealData:
    def test_identify_real_file(self):
        assert identify_ndscope_hdf5(TimeSeriesDict, str(SAMPLE_HDF5), None) is True

    def test_read_all_channels(self):
        tsd = read_timeseriesdict_ndscope_hdf5(SAMPLE_HDF5)
        assert len(tsd) == 3

    def test_matrix_auto_detect_real_file_matches_explicit(self):
        auto = TimeSeriesMatrix.read(SAMPLE_HDF5)
        positional_none = TimeSeriesMatrix.read(SAMPLE_HDF5, None)
        explicit = TimeSeriesMatrix.read(SAMPLE_HDF5, format="hdf.ndscope")
        from_dict = TimeSeriesDict.read(SAMPLE_HDF5, format="hdf.ndscope").to_matrix()

        assert (
            auto.shape == explicit.shape == from_dict.shape == (3, 1, _REAL_N_SAMPLES)
        )
        assert list(auto.channel_names) == _REAL_CHANNELS
        assert float(auto.sample_rate.value) == pytest.approx(_REAL_RATE_HZ)
        assert float(auto.t0.value) == pytest.approx(_REAL_GPS_START, rel=1e-9)
        np.testing.assert_allclose(auto.value, explicit.value)
        np.testing.assert_allclose(positional_none.value, explicit.value)
        np.testing.assert_allclose(auto.value, from_dict.value)

    def test_channel_names(self):
        tsd = read_timeseriesdict_ndscope_hdf5(SAMPLE_HDF5)
        assert set(tsd.keys()) == set(_REAL_CHANNELS)

    def test_metadata(self):
        tsd = read_timeseriesdict_ndscope_hdf5(SAMPLE_HDF5)
        for ch in _REAL_CHANNELS:
            ts = tsd[ch]
            assert float(ts.sample_rate.value) == pytest.approx(_REAL_RATE_HZ)
            assert float(ts.t0.value) == pytest.approx(_REAL_GPS_START, rel=1e-9)
            assert str(ts.unit) == _REAL_UNIT

    def test_data_length(self):
        tsd = read_timeseriesdict_ndscope_hdf5(SAMPLE_HDF5)
        for ch in _REAL_CHANNELS:
            assert len(tsd[ch]) == _REAL_N_SAMPLES

    def test_channel_filter(self):
        target = _REAL_CHANNELS[0]
        tsd = read_timeseriesdict_ndscope_hdf5(SAMPLE_HDF5, channels=[target])
        assert list(tsd.keys()) == [target]

    def test_time_crop(self):
        start = _REAL_GPS_START + 10.0
        end = _REAL_GPS_START + 20.0
        tsd = read_timeseriesdict_ndscope_hdf5(SAMPLE_HDF5, start=start, end=end)
        for ch in _REAL_CHANNELS:
            ts = tsd[ch]
            assert float(ts.t0.value) == pytest.approx(start)
            assert float(ts.duration.value) == pytest.approx(10.0)


_LOCAL_REAL_CHANNELS = [
    "K1:PEM-SEIS_EYV_GND_X_OUT_DQ",
    "K1:PEM-SEIS_EYV_GND_Y_OUT_DQ",
    "K1:PEM-SEIS_EYV_GND_Z_OUT_DQ",
]


@pytest.mark.skipif(
    not LOCAL_NDSCOPE_HDF5.exists(), reason="local NDScope sample data not found"
)
class TestLocalSampleRateData:
    """Regression coverage for the ignored external NDScope sample file."""

    def test_reads_sample_rate_metadata(self):
        tsd = TimeSeriesDict.read(LOCAL_NDSCOPE_HDF5)
        matrix = TimeSeriesMatrix.read(LOCAL_NDSCOPE_HDF5)

        assert set(tsd) == set(_LOCAL_REAL_CHANNELS)
        assert matrix.shape == (3, 1, 307201)
        assert set(matrix.channel_names) == set(_LOCAL_REAL_CHANNELS)
        for channel in _LOCAL_REAL_CHANNELS:
            ts = tsd[channel]
            assert float(ts.sample_rate.value) == pytest.approx(512.0)
            assert float(ts.t0.value) == pytest.approx(1469404818.0)
            assert str(ts.unit) == "um / s"
