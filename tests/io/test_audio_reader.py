"""Tests for audio format reader/writer (MP3, FLAC, OGG, M4A via pydub)."""

import numpy as np
import pytest

pydub = pytest.importorskip("pydub")
from pydub import AudioSegment

from gwexpy.timeseries import TimeSeries, TimeSeriesDict


@pytest.mark.parametrize("sample_width", [1, 2, 3, 4])
@pytest.mark.parametrize("channels", [1, 2])
def test_decoded_pcm_uses_buffer_with_exact_normalization(
    monkeypatch, sample_width, channels
):
    from gwexpy.timeseries.io.audio import read_timeseriesdict_audio

    scale = 1 << (8 * sample_width - 1)
    samples = [-scale, scale - 1, -123, 125, 0, -1]
    raw = b"".join(x.to_bytes(sample_width, "little", signed=True) for x in samples)
    segment = AudioSegment(
        raw, frame_rate=8000, sample_width=sample_width, channels=channels
    )
    # pydub promotes 24-bit input to 32-bit PCM. Use the decoded PCM as the
    # reference so the test also checks the reader's handling of that promotion.
    decoded = np.array(segment.get_array_of_samples()).reshape(-1, channels)
    expected = decoded.astype(np.float64) / (1 << (8 * segment.sample_width - 1))

    def unexpected_copy(self):
        pytest.fail("normalization copied the decoded PCM through array.array")

    monkeypatch.setattr(
        AudioSegment, "from_file", classmethod(lambda cls, *a, **kw: segment)
    )
    monkeypatch.setattr(AudioSegment, "get_array_of_samples", unexpected_copy)
    result = read_timeseriesdict_audio("synthetic", format_hint="flac")

    assert list(result) == [f"channel_{i}" for i in range(channels)]
    for i, series in enumerate(result.values()):
        assert series.dtype == np.float64
        np.testing.assert_array_equal(
            series.value.view(np.uint64), expected[:, i].view(np.uint64)
        )


@pytest.mark.parametrize(
    "selected",
    [
        ["channel_2"],
        ["channel_3", "channel_1"],  # request order must not reorder output
        ("channel_0", "channel_3"),
    ],
)
@pytest.mark.parametrize("sample_width", [2, 4])
def test_explicit_proper_subset_matches_full_normalization(
    monkeypatch, selected, sample_width
):
    from gwexpy.timeseries.io.audio import read_timeseriesdict_audio

    n_channels = 4
    scale = 1 << (8 * sample_width - 1)
    frames = np.array(
        [
            [-scale, scale - 1, -123, 125],
            [0, -1, 7, -scale],
            [scale - 1, -scale, 999, -999],
        ],
        dtype=np.int64,
    )
    segment = AudioSegment(
        frames.astype(f"<i{sample_width}").tobytes(),
        frame_rate=8000,
        sample_width=sample_width,
        channels=n_channels,
    )
    decoded = np.array(segment.get_array_of_samples()).reshape(-1, n_channels)
    expected = decoded.astype(np.float64) / (1 << (8 * segment.sample_width - 1))

    def unexpected_copy(self):
        pytest.fail("selected normalization copied PCM through array.array")

    monkeypatch.setattr(
        AudioSegment, "from_file", classmethod(lambda cls, *a, **kw: segment)
    )
    monkeypatch.setattr(AudioSegment, "get_array_of_samples", unexpected_copy)
    # .flac string source + exact float epoch + no unit override: this
    # exercises the eligible selected-channel branch, not the legacy path.
    result = read_timeseriesdict_audio(
        "synthetic.flac", format_hint="flac", channels=selected, epoch=10.0
    )

    expected_keys = [
        f"channel_{i}" for i in range(n_channels) if f"channel_{i}" in set(selected)
    ]
    assert list(result) == expected_keys
    for name in expected_keys:
        series = result[name]
        assert series.dtype == np.float64
        assert float(series.t0.value) == 10.0
        assert str(series.unit) == ""  # dimensionless: no unit override on fast path
        np.testing.assert_array_equal(
            series.value.view(np.uint64),
            expected[:, int(name.rsplit("_", 1)[1])].view(np.uint64),
        )


@pytest.mark.parametrize(
    "selected",
    [
        [],
        (),
        {"channel_1"},
        ["channel_1", "channel_1"],
        ["channel_0", "channel_1", "channel_2", "channel_3"],
    ],
)
def test_non_fast_path_channel_forms_keep_legacy_results(monkeypatch, selected):
    from gwexpy.timeseries.io.audio import read_timeseriesdict_audio

    frames = np.array([[100, -200, 300, -400], [1, 2, 3, 4]], dtype="<i2")
    segment = AudioSegment(
        frames.tobytes(), frame_rate=8000, sample_width=2, channels=4
    )
    monkeypatch.setattr(
        AudioSegment, "from_file", classmethod(lambda cls, *a, **kw: segment)
    )

    result = read_timeseriesdict_audio(
        "synthetic", format_hint="flac", channels=selected
    )

    if selected in ([], ()):
        expected_keys = [f"channel_{i}" for i in range(4)]
    elif isinstance(selected, set):
        expected_keys = ["channel_1"]
    elif selected == ["channel_1", "channel_1"]:
        expected_keys = ["channel_1"]
    else:  # full explicit list
        expected_keys = [f"channel_{i}" for i in range(4)]
    assert list(result) == expected_keys
    for name, series in result.items():
        i = int(name.rsplit("_", 1)[1])
        np.testing.assert_array_equal(
            series.value, frames[:, i].astype(float) / 32768.0
        )


def test_unknown_channel_list_keeps_legacy_failure(monkeypatch):
    from gwexpy.timeseries.io.audio import read_timeseriesdict_audio

    frames = np.array([[100, -200], [1, 2]], dtype="<i2")
    segment = AudioSegment(
        frames.tobytes(), frame_rate=8000, sample_width=2, channels=2
    )
    monkeypatch.setattr(
        AudioSegment, "from_file", classmethod(lambda cls, *a, **kw: segment)
    )

    # Legacy behaviour at this layer: an unknown name filters to an empty
    # dict (public TimeSeriesDict.read then fails on its empty span).
    result = read_timeseriesdict_audio(
        "synthetic", format_hint="flac", channels=["missing"]
    )
    assert len(result) == 0


class _UnhashableStr(str):
    __hash__ = None  # type: ignore[assignment]


class _ListSubclass(list):
    pass


def _counting_segment(monkeypatch):
    from gwexpy.timeseries.io import audio as audio_io

    frames = np.array([[100, -200, 300, -400], [1, 2, 3, 4]], dtype="<i2")
    segment = AudioSegment(
        frames.tobytes(), frame_rate=8000, sample_width=2, channels=4
    )
    monkeypatch.setattr(
        AudioSegment, "from_file", classmethod(lambda cls, *a, **kw: segment)
    )
    real = audio_io.TimeSeries
    calls = []

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(audio_io, "TimeSeries", counting)
    return calls


@pytest.mark.parametrize(
    "format_hint,source,channels,expected_constructions",
    [
        ("flac", "synthetic.flac", ["channel_1"], 1),  # exact types + FLAC path
        ("flac", "synthetic.flac", ("channel_1",), 1),
        ("flac", "synthetic.wav", ["channel_1"], 4),  # WAV suffix via FLAC: legacy
        ("wav", "synthetic.wav", ["channel_1"], 4),  # non-FLAC: legacy
        ("flac", "synthetic.flac", _ListSubclass(["channel_1"]), 4),  # subclass: legacy
        ("flac", "synthetic.flac", ["channel_1", "channel_2"], 2),
    ],
)
def test_fast_path_gate_exact_types_and_flac(
    monkeypatch, format_hint, source, channels, expected_constructions
):
    from gwexpy.timeseries.io.audio import read_timeseriesdict_audio

    calls = _counting_segment(monkeypatch)
    result = read_timeseriesdict_audio(
        source, format_hint=format_hint, channels=channels
    )
    assert len(calls) == expected_constructions
    assert list(result) == sorted(set(channels), key=lambda n: int(n.rsplit("_", 1)[1]))


def test_unit_override_stays_on_legacy_path(monkeypatch):
    """Unit overrides keep legacy per-channel construction/warning counts."""
    import warnings

    from astropy.units import UnitsWarning

    from gwexpy.timeseries.io.audio import read_timeseriesdict_audio

    calls = _counting_segment(monkeypatch)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        result = read_timeseriesdict_audio(
            "synthetic.flac",
            format_hint="flac",
            channels=["channel_1"],
            unit="m/s/kg",
        )
    assert len(calls) == 4  # legacy constructs every channel before filtering
    assert list(result) == ["channel_1"]
    assert str(result["channel_1"].unit) == "m / (kg s)"
    unit_warnings = [w for w in recorded if issubclass(w.category, UnitsWarning)]
    assert len(unit_warnings) == 4


class _MutatingFloat(float):
    def __new__(cls, channels):
        obj = super().__new__(cls, 10.0)
        obj._channels = channels
        return obj

    def __float__(self):
        self._channels.append("channel_2")
        return 10.0


def test_epoch_subclass_mutation_order_preserved(monkeypatch):
    """Callback-capable epoch subclasses stay legacy: mutation before filter."""
    from gwexpy.timeseries.io.audio import read_timeseriesdict_audio

    calls = _counting_segment(monkeypatch)
    channels = ["channel_1"]
    result = read_timeseriesdict_audio(
        "synthetic.flac",
        format_hint="flac",
        channels=channels,
        epoch=_MutatingFloat(channels),
    )
    assert len(calls) == 4
    assert channels == ["channel_1", "channel_2"]
    assert list(result) == [
        "channel_1",
        "channel_2",
    ]  # mutated list filters legacy result
    assert float(result["channel_1"].t0.value) == 10.0


def test_forced_pcm_fallback_stays_on_legacy_path(monkeypatch):
    """Without a frombuffer PCM view the fast path must not engage."""
    from gwexpy.timeseries.io.audio import read_timeseriesdict_audio

    frames = np.array([[100, -200, 300, -400], [1, 2, 3, 4]], dtype="<i2")

    class FallbackSegment:
        channels = 4
        frame_rate = 8000
        sample_width = 2
        # no raw_data/array_type: forces get_array_of_samples() fallback

        def get_array_of_samples(self):
            # int16 array: width matches sample_width, isolating the
            # frombuffer gate (pcm_from_buffer=False) as the only blocker.
            import array as _array

            return _array.array("h", frames.flatten().tolist())

    calls = _counting_segment(monkeypatch)
    monkeypatch.setattr(
        AudioSegment,
        "from_file",
        classmethod(lambda cls, *a, **kw: FallbackSegment()),
    )
    result = read_timeseriesdict_audio(
        "synthetic.flac", format_hint="flac", channels=["channel_1"]
    )
    assert len(calls) == 4
    assert list(result) == ["channel_1"]
    np.testing.assert_array_equal(
        result["channel_1"].value, frames[:, 1].astype(float) / 32768.0
    )


def test_subclass_selector_preserves_legacy_error_order(monkeypatch):
    """Unhashable str subclass must not fail before legacy epoch validation."""
    from gwexpy.timeseries.io.audio import read_timeseriesdict_audio

    _counting_segment(monkeypatch)
    channels = [_UnhashableStr("channel_1")]  # exact list, exact-type gate only
    with pytest.raises(TypeError, match="epoch must be float or datetime"):
        read_timeseriesdict_audio(
            "synthetic", format_hint="flac", channels=channels, epoch="bad"
        )


class _HintStr(str):
    eq_calls = 0

    def __eq__(self, other):
        type(self).eq_calls += 1
        return super().__eq__(other)

    def __hash__(self):
        return super().__hash__()


def test_format_hint_subclass_stays_legacy_without_eq(monkeypatch):
    """A str-subclass format_hint must not invoke __eq__ in the gate."""
    from gwexpy.timeseries.io.audio import read_timeseriesdict_audio

    _HintStr.eq_calls = 0
    calls = _counting_segment(monkeypatch)
    result = read_timeseriesdict_audio(
        "synthetic.flac", format_hint=_HintStr("flac"), channels=["channel_1"]
    )
    assert len(calls) == 4  # legacy: exact-type gate rejects subclass hint
    assert list(result) == ["channel_1"]
    assert _HintStr.eq_calls == 0


def test_fileio_name_codec_error_is_translated(tmp_path):
    """FileNotFoundError from the FileIO name accessor gets codec translation."""
    import errno
    from io import FileIO

    from gwexpy.timeseries.io.audio import read_timeseriesdict_audio

    class BadNameFileIO(FileIO):
        @property
        def name(self):  # noqa: D102
            if self.__dict__.get("_raise_name"):
                raise FileNotFoundError(errno.ENOENT, "missing codec", "ffmpeg")
            return self.__dict__.get("_stored_name")

        @name.setter
        def name(self, value):  # noqa: D102
            self.__dict__["_stored_name"] = value

    path = tmp_path / "input.flac"
    path.write_bytes(b"")
    stream = BadNameFileIO(path, "rb")
    stream.__dict__["_raise_name"] = True
    with stream:
        with pytest.raises(ImportError, match="ffmpeg or libav"):
            read_timeseriesdict_audio(stream, format_hint="flac")


def _make_audio_segment(n_samples=1000, rate=44100, channels=1):
    """Create a simple AudioSegment for testing."""
    data = (np.sin(np.linspace(0, 2 * np.pi, n_samples)) * 32767).astype(np.int16)
    if channels > 1:
        data = np.column_stack([data] * channels).flatten()
    raw = data.tobytes()
    return AudioSegment(raw, frame_rate=rate, sample_width=2, channels=channels)


class TestAudioReader:
    def test_wav_format_roundtrip(self, tmp_path):
        """Test read/write via audio.py using WAV (no ffmpeg needed)."""
        seg = _make_audio_segment(rate=22050)
        path = tmp_path / "test.wav"
        seg.export(str(path), format="wav")

        from gwexpy.timeseries.io.audio import read_timeseriesdict_audio

        tsd = read_timeseriesdict_audio(str(path), format_hint="wav")
        assert "channel_0" in tsd
        ts = tsd["channel_0"]
        assert np.isclose(ts.sample_rate.value, 22050)
        # Normalised to [-1, 1]
        assert np.all(np.abs(ts.value) <= 1.0 + 1e-6)

    def test_stereo_channels(self, tmp_path):
        seg = _make_audio_segment(channels=2)
        path = tmp_path / "stereo.wav"
        seg.export(str(path), format="wav")

        from gwexpy.timeseries.io.audio import read_timeseriesdict_audio

        tsd = read_timeseriesdict_audio(str(path), format_hint="wav")
        assert len(tsd) == 2
        assert "channel_0" in tsd
        assert "channel_1" in tsd

    def test_unit_override(self, tmp_path):
        seg = _make_audio_segment()
        path = tmp_path / "unit.wav"
        seg.export(str(path), format="wav")

        from gwexpy.timeseries.io.audio import read_timeseriesdict_audio

        tsd = read_timeseriesdict_audio(str(path), format_hint="wav", unit="Pa")
        assert str(tsd["channel_0"].unit) == "Pa"

    def test_t0_defaults_to_zero(self, tmp_path):
        seg = _make_audio_segment()
        path = tmp_path / "t0.wav"
        seg.export(str(path), format="wav")

        from gwexpy.timeseries.io.audio import read_timeseries_audio

        ts = read_timeseries_audio(str(path), format_hint="wav")
        assert float(ts.t0.value) == 0.0

    def test_write_read_roundtrip(self, tmp_path):
        """Write a TimeSeries via audio writer, read back, check approximate match."""
        from gwexpy.timeseries.io.audio import (
            read_timeseries_audio,
            write_timeseries_audio,
        )

        data = np.sin(np.linspace(0, 4 * np.pi, 500))
        ts = TimeSeries(data, t0=0, dt=1.0 / 44100, name="sig")
        path = tmp_path / "roundtrip.wav"
        write_timeseries_audio(ts, str(path), format_hint="wav")

        ts_back = read_timeseries_audio(str(path), format_hint="wav")
        # 16-bit quantization limits precision
        assert len(ts_back) == len(ts)
        # Correlation should be very high
        corr = np.corrcoef(ts.value, ts_back.value)[0, 1]
        assert corr > 0.99
