"""Public contract tests for compressed audio direct I/O."""

from __future__ import annotations

import errno
import io
import shutil

import numpy as np
import pytest
from gwpy.io.registry import default_registry as io_registry

from gwexpy.timeseries import TimeSeries, TimeSeriesDict


def _make_tsd():
    return TimeSeriesDict(
        {
            "L": TimeSeries(
                np.array([0.0, 0.25, -0.25, 0.5], dtype=float), sample_rate=8, name="L"
            ),
            "R": TimeSeries(
                np.array([0.5, -0.5, 0.25, -0.25], dtype=float), sample_rate=8, name="R"
            ),
        }
    )


def _make_compressed_audio_tsd():
    samples = np.linspace(-0.5, 0.5, num=8000, dtype=float)
    return TimeSeriesDict(
        {
            "L": TimeSeries(samples, sample_rate=8000, name="L"),
            "R": TimeSeries(-samples, sample_rate=8000, name="R"),
        }
    )


def _has_audio_codec_backend() -> bool:
    return shutil.which("ffmpeg") is not None or shutil.which("avconv") is not None


@pytest.mark.parametrize("fmt", ["flac", "ogg", "mp3", "m4a"])
def test_compressed_audio_missing_pydub_raises_clean_importerror(
    monkeypatch, tmp_path, fmt
):
    from gwexpy.timeseries.io import audio as audio_io

    def _boom():
        raise ImportError(
            "pydub is required for reading audio files (MP3, FLAC, OGG, M4A). "
            "Install with `pip install pydub`."
        )

    monkeypatch.setattr(audio_io, "_import_pydub", _boom)
    path = tmp_path / f"sample.{fmt}"
    path.write_bytes(b"")

    with pytest.raises(ImportError, match="pydub is required"):
        TimeSeries.read(path, format=fmt)
    with pytest.raises(ImportError, match="pydub is required"):
        _make_tsd().write(path, format=fmt)


def test_compressed_audio_missing_codec_on_read_raises_clean_importerror(
    monkeypatch, tmp_path
):
    from gwexpy.timeseries.io import audio as audio_io

    class MissingCodecAudioSegment:
        @classmethod
        def from_file(cls, *args, **kwargs):
            raise FileNotFoundError(errno.ENOENT, "missing codec", "ffprobe")

    monkeypatch.setattr(audio_io, "_import_pydub", lambda: MissingCodecAudioSegment)
    path = tmp_path / "sample.mp3"
    path.write_bytes(b"not an audio payload")

    with pytest.raises(ImportError, match="ffmpeg or libav"):
        TimeSeriesDict.read(path, format="mp3")


def test_compressed_audio_missing_input_is_not_reported_as_missing_codec(
    monkeypatch, tmp_path
):
    from gwexpy.timeseries.io import audio as audio_io

    class MissingInputAudioSegment:
        @classmethod
        def from_file(cls, source, **kwargs):
            raise FileNotFoundError(errno.ENOENT, "missing input", source)

    monkeypatch.setattr(audio_io, "_import_pydub", lambda: MissingInputAudioSegment)
    path = tmp_path / "missing.mp3"

    with pytest.raises(FileNotFoundError, match="missing input"):
        audio_io.read_timeseriesdict_audio(path, format_hint="mp3")


@pytest.mark.parametrize("fmt", ["flac", "ogg", "mp3", "m4a"])
def test_compressed_audio_reader_passes_path_and_resolves_registry_file_input(
    monkeypatch, tmp_path, fmt
):
    from gwexpy.timeseries.io import audio as audio_io

    received = []

    class CapturingAudioSegment:
        channels = 1
        frame_rate = 8
        sample_width = 2

        @classmethod
        def from_file(cls, source, **kwargs):
            received.append(source)
            return cls()

        def get_array_of_samples(self):
            return [0, 1]

    monkeypatch.setattr(audio_io, "_import_pydub", lambda: CapturingAudioSegment)
    path = tmp_path / f"sample.{fmt}"
    path.write_bytes(b"audio")

    audio_io.read_timeseriesdict_audio(path, format_hint=fmt)
    TimeSeriesDict.read(path, format=fmt)

    assert received[0] is path
    assert received[1] == str(path)


def test_compressed_audio_reader_keeps_named_binary_stream(tmp_path):
    pytest.importorskip("pydub")
    if not _has_audio_codec_backend():
        pytest.skip("ffmpeg/libav is required for compressed audio round-trip")

    path = tmp_path / "sample.m4a"
    _make_compressed_audio_tsd().write(path, format="m4a")
    stream = io.BytesIO(path.read_bytes())
    stream.name = "not-a-real-path.m4a"

    from gwexpy.timeseries.io import audio as audio_io

    back = audio_io.read_timeseriesdict_audio(stream, format_hint="m4a")

    assert len(back) == 2


def test_compressed_audio_missing_codec_on_write_raises_clean_importerror(
    monkeypatch, tmp_path
):
    from gwexpy.timeseries.io import audio as audio_io

    class MissingCodecAudioSegment:
        def __init__(self, *args, **kwargs):
            pass

        def export(self, *args, **kwargs):
            raise FileNotFoundError(errno.ENOENT, "missing codec", "ffmpeg")

    monkeypatch.setattr(audio_io, "_import_pydub", lambda: MissingCodecAudioSegment)
    path = tmp_path / "sample.mp3"

    with pytest.raises(ImportError, match="ffmpeg or libav"):
        _make_tsd().write(path, format="mp3")


def test_m4a_writer_uses_ffmpeg_supported_muxer(monkeypatch, tmp_path):
    from gwexpy.timeseries.io import audio as audio_io

    exported = {}

    class CapturingAudioSegment:
        def __init__(self, *args, **kwargs):
            pass

        def export(self, target, *, format, **kwargs):
            exported["target"] = target
            exported["format"] = format

    monkeypatch.setattr(audio_io, "_import_pydub", lambda: CapturingAudioSegment)
    path = tmp_path / "sample.m4a"

    _make_tsd().write(path, format="m4a")

    assert exported == {"target": str(path), "format": "ipod"}


@pytest.mark.parametrize("fmt", ["flac", "ogg", "mp3", "m4a"])
def test_compressed_audio_public_extensions_auto_identify(tmp_path, fmt):
    path = tmp_path / f"sample.{fmt}"
    path.write_bytes(b"not an audio payload")

    assert fmt in io_registry.identify_format(
        "read", TimeSeriesDict, str(path), None, (), {}
    )
    assert fmt in io_registry.identify_format(
        "read", TimeSeries, str(path), None, (), {}
    )


@pytest.mark.parametrize("fmt", ["flac", "ogg", "mp3", "m4a"])
def test_compressed_audio_public_roundtrip_when_dependency_available(tmp_path, fmt):
    pytest.importorskip("pydub")
    if not _has_audio_codec_backend():
        pytest.skip("ffmpeg/libav is required for compressed audio round-trip")

    tsd = _make_compressed_audio_tsd()
    path = tmp_path / f"sample.{fmt}"

    tsd.write(path, format=fmt)
    back = TimeSeriesDict.read(path, format=fmt)

    assert len(back) == 2
    assert sorted(str(k) for k in back.keys()) == ["channel_0", "channel_1"]


def test_flac_public_read_preserves_samples_metadata_and_selection(tmp_path):
    from astropy import units as u

    audio_segment = pytest.importorskip("pydub").AudioSegment
    if not _has_audio_codec_backend():
        pytest.skip("ffmpeg/libav is required for FLAC round-trip")

    pcm = np.array([[32767, -32768], [123, -456], [-100, 200], [0, -1]], dtype="<i2")
    path = tmp_path / "stereo.flac"
    rate = 8000
    audio_segment(pcm.tobytes(), frame_rate=rate, sample_width=2, channels=2).export(
        path, format="flac"
    )

    both = TimeSeriesDict.read(path, channels=["channel_1", "channel_0"], format="flac")
    assert list(both) == ["channel_0", "channel_1"]
    for i, series in enumerate(both.values()):
        np.testing.assert_array_equal(series.value, pcm[:, i] / 32768.0)

    kwargs = dict(format="flac", channels=["channel_1"], epoch=1.0, unit="Pa")
    # Request bounds inside samples to avoid GPS nanosecond and float rounding
    # at a sample edge. The existing crop convention floors each bound.
    selected = TimeSeriesDict.read(
        path, start=1 + 1.5 / rate, end=1 + 3.5 / rate, **kwargs
    )
    assert list(selected) == ["channel_1"]
    result = selected["channel_1"]
    assert result.dtype == np.float64
    assert result.t0.to_value(u.s) == pytest.approx(1 + 1 / rate)
    assert result.dt == 1 / rate * u.s
    assert result.unit == u.Pa
    assert result.name == str(result.channel) == "channel_1"
    np.testing.assert_array_equal(result.value, pcm[1:3, 1] / 32768.0)
    first = TimeSeries.read(path, **kwargs)
    np.testing.assert_array_equal(first.value, pcm[:, 1] / 32768.0)
