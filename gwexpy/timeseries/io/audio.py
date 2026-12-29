"""Audio format reader/writer for gwexpy (MP3, FLAC, OGG, M4A via pydub).

pydub requires ffmpeg or libav for most formats.
FLAC decoding may work without ffmpeg if the audioop module is available.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from io import FileIO
from os import PathLike, fspath

import numpy as np
from astropy import units as u

from gwexpy.io.time_selection import apply_time_selection, pop_time_selection
from gwexpy.io.utils import (
    _coerce_numeric_epoch,
    _is_numeric_epoch,
    _reject_timezone_reinterpretation,
    apply_unit,
    datetime_to_gps,
    ensure_dependency,
    extract_audio_metadata,
    filter_by_channels,
    set_provenance,
)

from .. import TimeSeries, TimeSeriesDict, TimeSeriesMatrix
from ._multi import reject_multi_source
from ._registration import register_timeseries_format


def _import_pydub():
    try:
        pydub = ensure_dependency("pydub", extra="audio")
        return pydub.AudioSegment
    except ImportError as exc:
        raise ImportError(
            "pydub is required for reading audio files (MP3, FLAC, OGG, M4A). "
            "Install with `pip install 'gwexpy[audio]'`. "
            "MP3/M4A encoding also requires ffmpeg (`apt install ffmpeg` or equivalent)."
        ) from exc


_CODEC_EXECUTABLES = frozenset({"ffmpeg", "avconv", "ffprobe", "avprobe"})
_FFMPEG_EXPORT_FORMATS = {"m4a": "ipod"}


def _is_missing_codec_executable(exc: FileNotFoundError) -> bool:
    """Return whether *exc* was raised while locating an audio codec tool."""
    try:
        filename = fspath(exc.filename)
    except TypeError:
        return False
    return filename.rsplit("/", 1)[-1] in _CODEC_EXECUTABLES


def _pydub_source(source):
    """Preserve streams while resolving GWpy's named ``FileIO`` objects."""
    if isinstance(source, (str, PathLike)):
        return source
    if isinstance(source, FileIO) and isinstance(source.name, (str, PathLike)):
        return source.name
    return source


def _format_audio_codec_error(exc: FileNotFoundError) -> ImportError:
    return ImportError(
        "ffmpeg or libav is required for compressed audio formats "
        "(MP3, FLAC, OGG, M4A). Install ffmpeg (`apt install ffmpeg`, "
        "`brew install ffmpeg`, or equivalent), or install libav and ensure "
        "the codec executable is on PATH."
    )


def read_timeseriesdict_audio(
    source,
    *,
    format_hint: str | None = None,
    channels: Iterable[str] | None = None,
    unit: str | u.Unit | None = None,
    epoch: float | datetime | None = None,
    extract_metadata: bool = False,
    **kwargs,
) -> TimeSeriesDict:
    """Read an audio file into a TimeSeriesDict via pydub.

    Parameters
    ----------
    source : str or path-like
        Path to the audio file.
    format_hint : str, optional
        Audio format hint passed to pydub (e.g. ``"mp3"``, ``"flac"``).
        If *None*, pydub infers from the file extension.
    channels : iterable of str, optional
        Channel names to keep (e.g. ``["channel_0"]``).
    unit : str, optional
        Physical unit override.
    epoch : float or datetime, optional
        Override the start time (GPS seconds or datetime).
        If not provided, defaults to 0.0 (audio files do not carry absolute timestamps).
    extract_metadata : bool, optional
        If True, attempt to extract audio metadata (title, artist, album, etc.)
        using tinytag. Metadata is stored in the provenance when available.
        Missing tinytag emits a warning and skips metadata extraction. Install
        with ``pip install 'gwexpy[audio]'`` or ``pip install "gwexpy[all]"``.
        Default: False (for backward compatibility).
    **kwargs
        Additional keyword arguments accepted for reader compatibility.

    """
    timezone = kwargs.pop("timezone", None)
    _reject_timezone_reinterpretation(format_hint or "audio", timezone, None)

    # An audio file is a self-contained (possibly multi-channel) recording
    # without absolute timestamps, so merging multiple files is not
    # meaningful; fail early with a clear error.
    reject_multi_source(source, format_hint or "audio")
    start, end = pop_time_selection(kwargs)

    AudioSegment = _import_pydub()

    seg_kwargs = {}
    if format_hint is not None:
        seg_kwargs["format"] = format_hint

    try:
        # Compute once inside the try so a FileIO name accessor raising a
        # codec-named FileNotFoundError gets the same translation as decode.
        pydub_source = _pydub_source(source)
        seg = AudioSegment.from_file(pydub_source, **seg_kwargs)
    except FileNotFoundError as exc:
        if _is_missing_codec_executable(exc):
            raise _format_audio_codec_error(exc) from exc
        raise

    n_channels = seg.channels
    sample_rate = seg.frame_rate
    sample_width = seg.sample_width  # bytes per sample

    # pydub's array_type is the native signed PCM layout also used by
    # get_array_of_samples(). View the decoded buffer without its extra copy.
    pcm_from_buffer = True
    try:
        raw = np.frombuffer(seg.raw_data, dtype=np.dtype(seg.array_type))
    except (AttributeError, KeyError, TypeError, ValueError):
        # Preserve the legacy reader and its errors when the backend cannot
        # expose this PCM layout or returns a malformed buffer.
        pcm_from_buffer = False
        raw = np.array(seg.get_array_of_samples())

    # pydub interleaves samples: [L0, R0, L1, R1, ...]
    if n_channels > 1:
        raw = raw.reshape(-1, n_channels)
    else:
        raw = raw.reshape(-1, 1)

    # Selected-channel fast path (#586 trial): only for FLAC with an exact
    # built-in list/tuple of exact built-in str names forming a validated
    # proper subset of standard signed PCM channels. Exact types exclude
    # subclasses whose iteration/equality/hash could raise or reorder
    # evaluation ahead of the legacy epoch/unit validation below.
    # Membership follows file order, matching filter_by_channels. Every
    # other selector (None, falsey, set/generator/str, subclasses,
    # duplicates, unknown or full selections) keeps the legacy path below.
    selected = None
    if (
        type(format_hint) is str
        and format_hint == "flac"
        and type(pydub_source) is str
        and pydub_source.endswith(".flac")
        and unit is None
        and (epoch is None or type(epoch) is int or type(epoch) is float)
        and pcm_from_buffer
        and raw.dtype.kind == "i"
        and raw.dtype.itemsize == sample_width
        and (type(channels) is list or type(channels) is tuple)
        and channels
        and all(type(name) is str for name in channels)
        and len(set(channels)) == len(channels)
    ):
        wanted = set(channels)
        names = [f"channel_{i}" for i in range(n_channels)]
        if wanted < set(names):
            selected = [i for i, name in enumerate(names) if name in wanted]

    # Normalise to float64 in [-1, 1]
    max_val = float(2 ** (8 * sample_width - 1))
    if selected is not None:
        data = raw[:, selected].astype(np.float64)
        channel_indices = selected
    else:
        data = raw.astype(np.float64)
        channel_indices = list(range(n_channels))
    data /= max_val

    tsd = TimeSeriesDict()
    dt = 1.0 / sample_rate

    # Epoch processing
    if epoch is not None:
        if _is_numeric_epoch(epoch):
            t0 = _coerce_numeric_epoch(epoch)
        elif isinstance(epoch, datetime):
            t0 = datetime_to_gps(epoch)
        else:
            raise TypeError(f"epoch must be float or datetime, got {type(epoch)}")
    else:
        t0 = 0.0  # audio files carry no absolute timestamp

    for col, i in enumerate(channel_indices):
        name = f"channel_{i}"
        ts = TimeSeries(
            data[:, col],
            t0=t0,
            dt=dt,
            name=name,
            channel=name,
        )
        ts = apply_unit(ts, unit) if unit else ts
        tsd[name] = ts

    if channels and selected is None:
        tsd = TimeSeriesDict(filter_by_channels(tsd, channels))

    # Build provenance metadata
    provenance = {
        "format": format_hint or "audio",
        "sample_rate": sample_rate,
        "sample_width_bytes": sample_width,
        "original_channels": n_channels,
        "epoch_source": "user" if epoch is not None else "default",
        "unit_source": "override" if unit else "normalised_float",
    }

    # Extract audio metadata if requested
    if extract_metadata:
        metadata = extract_audio_metadata(source)
        if metadata:
            provenance.update(metadata)

    set_provenance(tsd, provenance)
    return apply_time_selection(tsd, start, end)


def read_timeseries_audio(source, **kwargs) -> TimeSeries:
    """Read an audio file and return the first channel."""
    tsd = read_timeseriesdict_audio(source, **kwargs)
    if not tsd:
        raise ValueError("No data found in audio file")
    return tsd[next(iter(tsd.keys()))]


def read_timeseriesmatrix_audio(source, **kwargs) -> TimeSeriesMatrix:
    """Read an audio file and convert its channels to a matrix."""
    tsd = read_timeseriesdict_audio(source, **kwargs)
    return tsd.to_matrix()


# -- Writers -------------------------------------------------------------------


def write_timeseriesdict_audio(tsd, target, *, format_hint=None, **kwargs):
    """Write a TimeSeriesDict to an audio file via pydub.

    The data is rescaled from float to 16-bit PCM before export.

    Parameters
    ----------
    tsd : TimeSeriesDict
        Data to write.
    target : str or path-like
        Output file path.
    format_hint : str, optional
        Audio format (e.g. ``"mp3"``, ``"flac"``).  Inferred from
        extension if *None*.
    **kwargs
        Additional keyword arguments forwarded to ``AudioSegment.export``.

    """
    AudioSegment = _import_pydub()

    keys = list(tsd.keys())
    if not keys:
        raise ValueError("Cannot write empty TimeSeriesDict to audio")

    first = tsd[keys[0]]
    sample_rate = int(round(first.sample_rate.value))
    n_samples = first.shape[0]
    n_channels = len(keys)

    # Interleave channels into int16
    interleaved = np.empty(n_samples * n_channels, dtype=np.int16)
    for idx, key in enumerate(keys):
        arr = np.asarray(tsd[key].value, dtype=np.float64)
        peak = np.max(np.abs(arr)) or 1.0
        scaled = (arr / peak * 32767).astype(np.int16)
        interleaved[idx::n_channels] = scaled

    seg = AudioSegment(
        interleaved.tobytes(),
        frame_rate=sample_rate,
        sample_width=2,  # 16-bit
        channels=n_channels,
    )

    export_fmt = format_hint
    if export_fmt is None:
        ext = str(target).rsplit(".", 1)[-1].lower()
        export_fmt = ext
    export_fmt = _FFMPEG_EXPORT_FORMATS.get(export_fmt, export_fmt)

    try:
        seg.export(str(target), format=export_fmt, **kwargs)
    except FileNotFoundError as exc:
        if _is_missing_codec_executable(exc):
            raise _format_audio_codec_error(exc) from exc
        raise


def write_timeseries_audio(ts, target, **kwargs):
    """Write one ``TimeSeries`` to an audio file."""
    write_timeseriesdict_audio(
        TimeSeriesDict({ts.name or "channel_0": ts}), target, **kwargs
    )


# -- Registration --------------------------------------------------------------

_AUDIO_EXTENSIONS = {
    "mp3": ".mp3",
    "flac": ".flac",
    "ogg": ".ogg",
    "m4a": ".m4a",
}


def _register_audio_format(name, extension):
    def reader_dict(src, **kw):
        """Read audio data into a ``TimeSeriesDict``."""
        return read_timeseriesdict_audio(src, format_hint=name, **kw)

    def reader_single(src, **kw):
        """Read audio data into a ``TimeSeries``."""
        return read_timeseries_audio(src, format_hint=name, **kw)

    def reader_matrix(src, **kw):
        """Read audio data into a ``TimeSeriesMatrix``."""
        return read_timeseriesmatrix_audio(src, format_hint=name, **kw)

    def writer_dict(tsd, tgt, **kw):
        """Write a ``TimeSeriesDict`` to an audio file."""
        return write_timeseriesdict_audio(tsd, tgt, format_hint=name, **kw)

    def writer_single(ts, tgt, **kw):
        """Write a ``TimeSeries`` to an audio file."""
        return write_timeseries_audio(ts, tgt, format_hint=name, **kw)

    register_timeseries_format(
        name,
        reader_dict=reader_dict,
        reader_single=reader_single,
        reader_matrix=reader_matrix,
        writer_dict=writer_dict,
        writer_single=writer_single,
        extension=extension,
    )


for _fmt, _ext in _AUDIO_EXTENSIONS.items():
    _register_audio_format(_fmt, _ext)
