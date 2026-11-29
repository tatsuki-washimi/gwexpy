"""Tests for the ``root.datadisplay`` reader (Virgo dataDisplay ROOT outputs)."""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest

pytest.importorskip("uproot")

from gwexpy.frequencyseries import FrequencySeries, FrequencySeriesDict
from gwexpy.interop.errors import IoNotImplementedError
from gwexpy.io.datadisplay_root import plot_gps, read_datadisplay_plots
from gwexpy.spectrogram import Spectrogram, SpectrogramDict
from gwexpy.timeseries import TimeSeries, TimeSeriesDict

from .datadisplay_fixture import Plot, write_canvas_file, write_histogram_file

FMT = "root.datadisplay"
RNG = np.random.default_rng(758)


def _time_plot(name="dy1", channel="V1:ENV_CEB_MIC", **kw):
    values = RNG.normal(size=400).astype(np.float32)
    return Plot(f"{channel}__TIME", values, (400, 0.0, 2.0), "Pa", name=name, **kw)


def _fft_plot(name="dy2", label="Pa/sqrt(Hz)", **kw):
    values = np.abs(RNG.normal(size=200)).astype(np.float32) * 1e-3
    opts = {
        "time_string": "1479832878.00 Nov27 2026 16:41:00 UTC dt:2s nAv:30",
        "time_utc": 1795797660.0,
        **kw,
    }
    return Plot(
        "V1:ENV_CEB_MIC__FFT", values, (200, 0.25, 100.25), label, name=name, **opts
    )


def _ffttime_plot(name="dy3", label="Pa/sqrt(Hz)", **kw):
    values = np.abs(RNG.normal(size=(10, 50))).astype(np.float32)
    opts = {
        "time_string": "1479832868.10 Nov27 2026 16:40:50 UTC dt:0.1s nAv:2",
        "time_utc": 1795797650.0999818,
        **kw,
    }
    return Plot(
        "V1:ENV_CEB_MIC__FFTTIME",
        values,
        (10, 0.0, 1.0),
        label,
        y=(50, 5.0, 505.0),
        name=name,
        **opts,
    )


@pytest.fixture
def canvas_file(tmp_path):
    path = tmp_path / "canvas.root"
    plots = [_time_plot(), _fft_plot(), _ffttime_plot()]
    write_canvas_file(path, plots)
    return path, plots


# -- form B (canvas) -------------------------------------------------------------


def test_canvas_time_plot_keeps_stored_axis_and_values(canvas_file):
    path, (time, _, _) = canvas_file
    tsd = TimeSeriesDict.read(path, format=FMT)

    assert list(tsd) == ["V1:ENV_CEB_MIC"]
    ts = tsd["V1:ENV_CEB_MIC"]
    np.testing.assert_array_equal(ts.value, time.values)
    assert ts.value.dtype == np.float32
    assert ts.unit == u.Pa
    assert ts.t0.value == pytest.approx(time.gps, abs=1e-6)
    assert ts.dt.value == pytest.approx(2.0 / 400, rel=1e-12)
    assert ts.channel.name == "V1:ENV_CEB_MIC"


def test_canvas_fft_plot_uses_bin_centers_and_end_epoch(canvas_file):
    path, (_, fft, _) = canvas_file
    fs = FrequencySeries.read(path, format=FMT)

    np.testing.assert_array_equal(fs.value, fft.values)
    assert fs.unit == u.Pa / u.Hz**0.5
    # Bin edges 0.25..100.25 Hz: centers start at 0.5 Hz; no DC bin is added.
    assert fs.f0.value == pytest.approx(0.5)
    assert fs.df.value == pytest.approx(0.5)
    assert len(fs) == 200
    assert fs.epoch.gps == pytest.approx(fft.gps, abs=1e-6)
    assert fs._gwexpy_io["epoch_reference"] == "end_of_latest_data"


def test_canvas_ffttime_plot_becomes_spectrogram(canvas_file):
    path, (_, _, spec_plot) = canvas_file
    sgd = SpectrogramDict().read(path, format=FMT)
    spec = sgd["V1:ENV_CEB_MIC"]

    assert isinstance(spec, Spectrogram)
    assert spec.shape == (10, 50)
    np.testing.assert_array_equal(spec.value, spec_plot.values)
    assert spec.t0.value == pytest.approx(spec_plot.gps, abs=1e-5)
    assert spec.dt.value == pytest.approx(0.1)
    assert spec.f0.value == pytest.approx(10.0)
    assert spec.df.value == pytest.approx(10.0)
    assert spec.unit == u.Pa / u.Hz**0.5


def test_second_object_of_a_class_is_found_through_class_reference(tmp_path):
    path = tmp_path / "two.root"
    first = _time_plot(name="dy1", channel="V1:A")
    second = _time_plot(name="dy4", channel="V1:B")
    write_canvas_file(path, [first, second])

    tsd = TimeSeriesDict.read(path, format=FMT)
    assert list(tsd) == ["V1:A", "V1:B"]
    np.testing.assert_array_equal(tsd["V1:B"].value, second.values)


def test_coincidental_class_reference_bytes_are_not_objects(tmp_path):
    path = tmp_path / "junk.root"
    plots = [_time_plot(name="dy1", channel="V1:A"), _time_plot(name="dy2")]
    write_canvas_file(path, plots, plant_ref=True)
    raw = path.read_bytes()
    assert raw.count(b"\xff\xff\xff\xffVDyPlot\x00") == 1
    plots_read = read_datadisplay_plots(path)
    assert [p.name for p in plots_read] == ["dy1", "dy2"]


# -- unit policy --------------------------------------------------------------------


def test_per_hz_spectrum_is_refused_by_default(tmp_path):
    path = tmp_path / "hz.root"
    write_canvas_file(path, [_fft_plot(label="nT/Hz")])

    with pytest.raises(ValueError, match="allow_unverified_normalization"):
        FrequencySeriesDict.read(path, format=FMT)


def test_per_hz_spectrum_opt_in_keeps_values_and_label(tmp_path):
    path = tmp_path / "hz.root"
    plot = _fft_plot(label="nT/Hz")
    write_canvas_file(path, [plot])

    with pytest.warns(UserWarning, match="not verified"):
        fsd = FrequencySeriesDict.read(
            path, format=FMT, allow_unverified_normalization=True
        )
    fs = fsd["V1:ENV_CEB_MIC"]
    np.testing.assert_array_equal(fs.value, plot.values)
    assert fs.unit == u.nT / u.Hz
    assert fs._gwexpy_io["normalization"] == "unverified"
    assert fs._gwexpy_io["unit_label"] == "nT/Hz"


def test_ffttime_provenance_records_unrecorded_hertz_option(canvas_file):
    path, _ = canvas_file
    spec = Spectrogram.read(path, format=FMT)
    assert spec._gwexpy_io["normalization"] == "label_only_hertz_option_unrecorded"


def test_normalization_flag_is_rejected_for_time_plots(canvas_file):
    path, _ = canvas_file
    with pytest.raises(TypeError, match="allow_unverified_normalization"):
        TimeSeriesDict.read(path, format=FMT, allow_unverified_normalization=True)


def test_spectrogramdict_rejects_positional_channels(canvas_file):
    path, _ = canvas_file
    with pytest.raises(TypeError, match="channels=..."):
        SpectrogramDict().read(path, ["V1:ENV_CEB_MIC"], format=FMT)


@pytest.mark.parametrize(
    "label", ["Pa dB/sqrt(Hz)", "no_units dB/Hz", "dBV/sqrt(Hz)", "db/sqrt(Hz)"]
)
def test_db_spectrum_is_refused_even_with_opt_in(tmp_path, label):
    path = tmp_path / "db.root"
    write_canvas_file(path, [_fft_plot(label=label)])

    with pytest.raises(ValueError, match="dB"):
        FrequencySeriesDict.read(path, format=FMT, allow_unverified_normalization=True)


def test_median_normalized_spectrogram_is_refused(tmp_path):
    path = tmp_path / "median.root"
    write_canvas_file(path, [_ffttime_plot(label="Normalized by median")])

    with pytest.raises(ValueError, match="median"):
        SpectrogramDict().read(path, format=FMT)


def test_no_units_marker_maps_to_dimensionless_numerator(tmp_path):
    path = tmp_path / "nounits.root"
    write_canvas_file(path, [_fft_plot(label="no_units/sqrt(Hz)")])

    fs = FrequencySeries.read(path, format=FMT)
    assert fs.unit == u.Hz**-0.5


# -- keys, selection, and API boundaries -----------------------------------------------


def test_plots_sharing_a_channel_are_not_overwritten(tmp_path):
    path = tmp_path / "dup.root"
    write_canvas_file(path, [_time_plot(name="dy1"), _time_plot(name="dy5")])

    with pytest.raises(ValueError, match="key='name'"):
        TimeSeriesDict.read(path, format=FMT)
    tsd = TimeSeriesDict.read(path, format=FMT, key="name")
    assert list(tsd) == ["dy1", "dy5"]


def test_single_series_read_requires_an_unambiguous_selection(tmp_path):
    path = tmp_path / "two.root"
    write_canvas_file(
        path, [_time_plot(name="dy1", channel="V1:A"), _time_plot(name="dy2")]
    )

    with pytest.raises(ValueError, match="exactly one"):
        TimeSeries.read(path, format=FMT)
    ts = TimeSeries.read(path, format=FMT, channels=["V1:A"])
    assert ts.channel.name == "V1:A"


def test_missing_channel_warns_and_partial_selection_is_kept(canvas_file):
    path, _ = canvas_file
    with pytest.warns(UserWarning, match="not found"):
        tsd = TimeSeriesDict.read(
            path, format=FMT, channels=["V1:ENV_CEB_MIC", "V1:NOPE"]
        )
    assert list(tsd) == ["V1:ENV_CEB_MIC"]


def test_no_matching_plot_is_an_error(canvas_file):
    path, _ = canvas_file
    with (
        pytest.warns(UserWarning, match="not found"),
        pytest.raises(ValueError, match="no TIME plot matched"),
    ):
        TimeSeriesDict.read(path, format=FMT, channels=["V1:NOPE"])


def test_time_selection_is_rejected(canvas_file):
    path, _ = canvas_file
    with pytest.raises(IoNotImplementedError):
        TimeSeriesDict.read(path, format=FMT, start=1479832877)


def test_unknown_keyword_is_rejected(canvas_file):
    path, _ = canvas_file
    with pytest.raises(TypeError, match="unexpected keyword"):
        TimeSeriesDict.read(path, format=FMT, sample_rate=256)


def test_variable_width_time_axis_is_refused(tmp_path):
    path = tmp_path / "var.root"
    plot = _time_plot()
    plot.x_edges = np.concatenate([[0.0], np.cumsum(np.full(400, 0.005))])
    plot.x_edges[-1] += 0.001
    write_canvas_file(path, [plot])

    with pytest.raises(ValueError, match="variable-width"):
        TimeSeriesDict.read(path, format=FMT)


# -- structural validation -----------------------------------------------------------


def test_unsupported_vdyplot_version_is_an_error(tmp_path):
    path = tmp_path / "v2.root"
    write_canvas_file(path, [_time_plot(version=2)])

    with pytest.raises(ValueError, match="unsupported VDyPlot class version 2"):
        TimeSeriesDict.read(path, format=FMT)


def test_inconsistent_time_metadata_is_an_error(tmp_path):
    path = tmp_path / "time.root"
    write_canvas_file(path, [_time_plot(time_string="1479832800.0000 wrong UTC")])

    with pytest.raises(ValueError, match="inconsistent time metadata"):
        TimeSeriesDict.read(path, format=FMT)


# -- form A (plain histograms written by RA_FileWrite) ---------------------------------


def test_histogram_copy_reads_with_integer_second_epoch(tmp_path):
    path = tmp_path / "formA.root"
    plots = [
        _time_plot(time_utc=1795797659.0),
        _fft_plot(time_utc=1795797660.0),
        _ffttime_plot(time_utc=1795797650.0),
    ]
    write_histogram_file(path, plots)

    with pytest.warns(UserWarning, match="integer UTC second"):
        tsd = TimeSeriesDict.read(path, format=FMT)
    with pytest.warns(UserWarning, match="integer UTC second"):
        fs = FrequencySeries.read(path, format=FMT)
    with pytest.warns(UserWarning, match="integer UTC second"):
        spec = Spectrogram.read(path, format=FMT)

    ts = tsd["V1:ENV_CEB_MIC"]
    np.testing.assert_array_equal(ts.value, plots[0].values)
    assert ts.t0.value == pytest.approx(plots[0].gps)
    np.testing.assert_array_equal(fs.value, plots[1].values)
    assert fs._gwexpy_io["storage"] == "histogram"
    assert fs.epoch.gps == pytest.approx(plots[1].gps)
    np.testing.assert_array_equal(spec.value, plots[2].values)


@pytest.mark.parametrize("name", ["dy1", "dy1_2"])
def test_histogram_without_utc_suffix_has_no_epoch(tmp_path, name):
    path = tmp_path / "nosuffix.root"
    write_histogram_file(path, [_time_plot(name=name)], suffix=False)

    [plot] = read_datadisplay_plots(path)
    assert plot.time_utc is None
    with pytest.raises(ValueError, match="no time origin"):
        plot_gps(plot)


# -- optional dependency ------------------------------------------------------------------


def test_missing_uproot_raises_install_hint(monkeypatch, canvas_file):
    path, _ = canvas_file
    monkeypatch.setitem(sys.modules, "uproot", None)
    with pytest.raises(ImportError, match=r"gwexpy\[root\]"):
        read_datadisplay_plots(path)


# -- real dataDisplay samples (kept outside the repository) -----------------------------

SAMPLES = os.environ.get("GWEXPY_DATADISPLAY_SAMPLES")


@pytest.mark.skipif(
    not SAMPLES, reason="set GWEXPY_DATADISPLAY_SAMPLES to the sample directory"
)
@pytest.mark.parametrize(
    ("filename", "channel", "time", "fft", "ffttime"),
    [
        (
            "MIC_sample.root",
            "ENV_CEB_MIC",
            (40000, 1479832877.0, 5e-05, "Pa"),
            (20000, 0.5, 0.5, 1479832878.0),
            ((100, 1000), 1479832868.1, 0.1, 10.0),
        ),
        (
            "gDDCanvas.root",
            "ENV_EXT_MAG_N",
            (16410, 1463705969.9445, 64.0 / 16410, "nT"),
            (8205, None, None, 1463706001.944),
            ((45, 1282), 1463702498.0, 80.0, 0.1),
        ),
    ],
)
def test_real_datadisplay_samples(filename, channel, time, fft, ffttime):
    path = Path(SAMPLES) / filename
    ts = TimeSeriesDict.read(path, format=FMT)[channel]
    assert ts.shape == (time[0],)
    assert ts.t0.value == pytest.approx(time[1], abs=1e-3)
    assert ts.dt.value == pytest.approx(time[2], rel=1e-6)
    assert ts.unit == u.Unit(time[3])
    assert np.all(np.isfinite(ts.value))

    if fft[1] is None:  # MAG spectrum is labelled nT/Hz (hertz mode)
        with pytest.raises(ValueError, match="allow_unverified_normalization"):
            FrequencySeriesDict.read(path, format=FMT)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            fs = FrequencySeriesDict.read(
                path, format=FMT, allow_unverified_normalization=True
            )[channel]
        assert fs.unit == u.nT / u.Hz
    else:
        fs = FrequencySeriesDict.read(path, format=FMT)[channel]
        assert fs.f0.value == pytest.approx(fft[1])
        assert fs.df.value == pytest.approx(fft[2])
    assert fs.shape == (fft[0],)
    assert fs.epoch.gps == pytest.approx(fft[3], abs=1e-3)

    spec = SpectrogramDict().read(path, format=FMT)[channel]
    assert spec.shape == ffttime[0]
    assert spec.t0.value == pytest.approx(ffttime[1], abs=1e-3)
    assert spec.dt.value == pytest.approx(ffttime[2], rel=1e-6)
    assert spec.df.value == pytest.approx(ffttime[3], rel=1e-6)
