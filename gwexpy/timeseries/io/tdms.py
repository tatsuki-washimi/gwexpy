"""TDMS reader for National Instruments files."""

from __future__ import annotations

import datetime
import io
import os
import struct
from collections.abc import Iterable
from contextlib import contextmanager, nullcontext
from os import PathLike

import numpy as np
from astropy import units as u

from gwexpy.io.time_selection import apply_time_selection, pop_time_selection
from gwexpy.io.utils import (
    _coerce_numeric_epoch,
    _consume_timezone_routing_state,
    _is_numeric_epoch,
    _make_timezone_routing_state,
    _reject_timezone_reinterpretation,
    apply_unit,
    datetime_to_gps,
    ensure_datetime,
    ensure_dependency,
    set_provenance,
)

from .. import TimeSeries, TimeSeriesDict, TimeSeriesMatrix
from ._multi import expand_multi_source, read_multi_dict
from ._registration import register_timeseries_format

# Header of one TDMS segment: tag, flags, version, two 8-byte lengths.
_LEAD_IN_SIZE = 28
_KNOWN_VERSIONS = (4712, 4713)
_FLAG_BIG_ENDIAN = 1 << 6
_FLAGS_NOT_PLAIN = (1 << 5) | (1 << 7)  # interleaved, DAQmx


def _import_nptdms():
    try:
        nptdms = ensure_dependency("nptdms", extra="io")
        return nptdms.TdmsFile
    except ImportError as exc:
        raise ImportError(
            "npTDMS is required for reading TDMS files. "
            "Install with `pip install 'gwexpy[io]'`."
        ) from exc


def _channel_timing(full_name, props, root_properties, epoch, epoch_timezone):
    """Return ``(dt, t0)`` of one channel from its properties alone."""
    # Timing
    dt = props.get("wf_increment")
    is_boolean_increment = isinstance(dt, (bool, np.bool_))
    if not is_boolean_increment:
        try:
            dt = float(dt)
        except (TypeError, ValueError, OverflowError):
            dt = float("nan")
    if is_boolean_increment or not np.isfinite(dt) or dt <= 0:
        raise ValueError(
            f"TDMS channel {full_name!r} has a missing or invalid "
            "'wf_increment'; expected a positive, finite sample interval"
        )

    t0 = props.get("wf_start_time", 0.0)
    if (
        t0 == 0.0 or (isinstance(t0, np.datetime64) and np.isnat(t0))
    ) and "DateTime" in root_properties:
        t0 = root_properties["DateTime"]

    # Epoch override processing
    if epoch is not None:
        if _is_numeric_epoch(epoch):
            t0 = _coerce_numeric_epoch(epoch)
        elif isinstance(epoch, datetime.datetime):
            t0 = datetime_to_gps(ensure_datetime(epoch, tzinfo=epoch_timezone))
        else:
            raise TypeError(f"epoch must be float or datetime, got {type(epoch)}")
    # Convert numpy.datetime64 or datetime.datetime to GPS
    elif isinstance(t0, (np.datetime64, datetime.datetime)):
        if isinstance(t0, np.datetime64):
            if np.isnat(t0):
                t0 = 0.0
            else:
                # Convert to python datetime
                unix_epoch = np.datetime64("1970-01-01T00:00:00Z")
                seconds = (t0 - unix_epoch) / np.timedelta64(1, "s")
                dt_obj = datetime.datetime.fromtimestamp(
                    float(seconds), tz=datetime.UTC
                )
                t0 = datetime_to_gps(dt_obj)
        else:  # datetime.datetime
            if t0.tzinfo is None:
                t0 = t0.replace(tzinfo=datetime.UTC)
            t0 = datetime_to_gps(t0)
    return dt, t0


def _has_plain_segments(stream):
    """Whether every segment is complete and holds one block per channel.

    Only the segment headers are read. Cut, interleaved and DAQmx segments are
    not plain: reading one channel from them can differ from a full read.
    """
    size = stream.seek(0, os.SEEK_END)
    start = 0
    versions = set()
    while start < size:
        stream.seek(start)
        header = stream.read(_LEAD_IN_SIZE)
        if len(header) != _LEAD_IN_SIZE or header[:4] != b"TDSm":
            return False
        (flags,) = struct.unpack("<L", header[4:8])
        order = ">" if flags & _FLAG_BIG_ENDIAN else "<"
        version, length = struct.unpack(order + "LQ", header[8:20])
        versions.add(version)
        if len(versions) > 1 or version not in _KNOWN_VERSIONS:
            return False
        if flags & _FLAGS_NOT_PLAIN:
            return False
        start += _LEAD_IN_SIZE + length
    return start == size and size > 0


def _has_plain_numbers(tdms_file):
    """Whether every channel holds numbers stored without any scaling."""
    owners = [tdms_file]
    for group in tdms_file.groups():
        owners.extend([group, *group.channels()])
        for channel in group.channels():
            numpy_type = getattr(channel.data_type, "nptype", None)
            if numpy_type is None or numpy_type.kind not in "iufc":
                return False
    return not any(
        name.startswith(("NI_Scale", "NI_Number_Of_Scales"))
        for owner in owners
        for name in owner.properties
    )


@contextmanager
def _open_without_samples(TdmsFile, source):
    """Open a TDMS source reading properties only, or give None to read it all.

    A full read also checks the samples of the channels it does not return. Only
    files where that check cannot fail are opened here; see the helpers above.
    """
    if isinstance(source, (str, PathLike)):
        path = str(source)
        # npTDMS prefers an index file, which may not match the data.
        usable = os.path.isfile(path) and not os.path.isfile(path + "_index")
        if not usable or path.endswith(".tdms_index"):
            yield None
            return
        # npTDMS does not close a path it opened when the file is malformed.
        with open(path, "rb") as stream, _open_plain(TdmsFile, stream) as opened:
            yield opened
    elif type(source) is io.FileIO:
        # What the registry passes for a path. Other file objects may behave
        # differently when searched, so they get the full read.
        with _open_plain(TdmsFile, source) as opened:
            yield opened
    else:
        yield None


@contextmanager
def _open_plain(TdmsFile, stream):
    """Open a raw file, or put it back where it was and give None."""
    plain = False
    # Otherwise leave it alone; the full read raises its own error. Moving a
    # write-only file would make the caller's next write overwrite earlier bytes.
    if not stream.closed and stream.readable() and stream.seekable():
        position = stream.tell()
        try:
            plain = _has_plain_segments(stream)
        finally:
            stream.seek(position)
    if not plain:
        yield None
        return
    opened = TdmsFile.open(stream)
    if not _has_plain_numbers(opened):
        opened.close()
        stream.seek(position)
        yield None
        return
    try:
        yield opened
    finally:
        opened.close()
        # A full read stops at the end of the file.
        if not stream.closed:
            stream.seek(0, os.SEEK_END)


def read_timeseriesdict_tdms(
    source,
    *,
    channels: Iterable[str] | None = None,
    unit: str | u.Unit | None = None,
    epoch: float | datetime.datetime | None = None,
    timezone=None,
    **kwargs,
) -> TimeSeriesDict:
    """Read a TDMS file into a TimeSeriesDict.

    Parameters
    ----------
    source : str, Path, or list of str/Path
        Path to the TDMS file, or a list of paths.  When a list is
        given, channels found in several files are concatenated along
        the time axis and channels unique to one file are merged in.
    channels : iterable of str, optional
        Channel names to keep.
    unit : str or Unit, optional
        Physical unit override.
    epoch : float or datetime, optional
        Override the start time (GPS seconds or datetime).
        If not provided, uses the timestamp from the TDMS file properties.
    timezone : str or tzinfo, optional
        Localize a naive explicit ``epoch``. Source timestamps are absolute;
        numeric and aware epochs preserve their value and emit a warning.
    **kwargs
        Additional keyword arguments forwarded to the TDMS reader.  ``start``
        and ``end`` are honoured by cropping the result rather than ignored
        (issue #611).

    """
    # Set by the single-series reader, which returns only the first channel.
    first_only = kwargs.pop("_first_only", False)
    start, end = pop_time_selection(kwargs)
    timezone_checked, epoch_timezone = _consume_timezone_routing_state(kwargs)
    if not timezone_checked:
        epoch_timezone = _reject_timezone_reinterpretation(
            "tdms",
            timezone,
            epoch,
        )

    multi = expand_multi_source(source)
    if multi is not None:
        return apply_time_selection(
            read_multi_dict(
                read_timeseriesdict_tdms,
                multi,
                "tdms",
                channels=channels,
                unit=unit,
                epoch=epoch,
                timezone=None,
                _timezone_routing_state=_make_timezone_routing_state(epoch_timezone),
                **kwargs,
            ),
            start,
            end,
        )

    TdmsFile = _import_nptdms()
    # Only for one channel: reading many channels from a file opened without
    # samples rescans the file once per channel.
    maybe_opened = (
        _open_without_samples(TdmsFile, source) if first_only else nullcontext()
    )
    tsd = TimeSeriesDict()
    with maybe_opened as opened:
        tdms_file = TdmsFile.read(source) if opened is None else opened
        for group in tdms_file.groups():
            for channel in group.channels():
                full_name = f"{group.name}/{channel.name}"

                if (
                    channels
                    and full_name not in channels
                    and channel.name not in channels
                ):
                    continue

                dt, t0 = _channel_timing(
                    full_name,
                    channel.properties,
                    tdms_file.properties,
                    epoch,
                    epoch_timezone,
                )
                # Skip a later channel unless building it could raise, or it
                # would replace the first one under the same name.
                if (
                    opened is not None
                    and tsd
                    and full_name not in tsd
                    and isinstance(t0, (int, float, np.number))
                    and np.isfinite(t0)
                ):
                    continue

                ts = TimeSeries(
                    channel.read_data(),
                    dt=dt,
                    t0=t0,
                    name=full_name,
                    channel=full_name,
                )
                tsd[full_name] = apply_unit(ts, unit)

    set_provenance(
        tsd,
        {
            "format": "tdms",
            "channels": list(tsd.keys()),
            "epoch_source": "user" if epoch is not None else "tdms_properties",
            "timezone": (str(epoch_timezone) if epoch_timezone is not None else None),
            "unit_source": "override" if unit else "tdms",
        },
    )
    return apply_time_selection(tsd, start, end)


def read_timeseries_tdms(*args, channels=None, **kwargs) -> TimeSeries:
    """Read a TDMS source and return the first selected channel.

    In a file that holds only plain numbers (no text, scaling, interleaved or
    cut data, and no index file), samples of other channels are not loaded. Any
    other file is loaded in full. The timing properties of every selected
    channel are checked either way.
    """
    tsd = read_timeseriesdict_tdms(*args, channels=channels, _first_only=True, **kwargs)
    if not tsd:
        raise ValueError("No channels found in TDMS file")
    return tsd[next(iter(tsd.keys()))]


def read_timeseriesmatrix_tdms(*args, channels=None, **kwargs) -> TimeSeriesMatrix:
    """Read a TDMS source and convert the result to a matrix."""
    tsd = read_timeseriesdict_tdms(*args, channels=channels, **kwargs)
    return tsd.to_matrix()


# -- Registration

register_timeseries_format(
    "tdms",
    reader_dict=read_timeseriesdict_tdms,
    reader_single=read_timeseries_tdms,
    reader_matrix=read_timeseriesmatrix_tdms,
    extension="tdms",
)
