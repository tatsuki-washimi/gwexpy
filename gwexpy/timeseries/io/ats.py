"""Read Metronix ATS files for gwexpy."""

from __future__ import annotations

import datetime
import struct
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from astropy import units as u
from gwpy.io.registry import default_registry as io_registry
from gwpy.time import to_gps

from gwexpy.io.time_selection import (
    apply_time_selection,
    pop_time_selection,
    reject_time_selection,
)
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

from .. import TimeSeries, TimeSeriesDict
from ._multi import expand_multi_source, read_multi_dict
from ._registration import register_timeseries_format

_ATS_HEADER_MIN_SIZE = 1024
ATS_SUPPORTED_VERSIONS = frozenset({80, 81, 1080})  # Metronix ATS header versions


def identify_ats(origin, filepath, fileobj, *args, **kwargs):
    """Identify ATS file by Metronix header signature.

    ATS files have a distinctive binary header:
    - Bytes 0-2: header_size (little-endian uint16, always >= 1024)
    - Bytes 2-4: header_vers (little-endian int16, in {80, 81, 1080})

    Parameters
    ----------
    origin : type
        Data class (TimeSeries, TimeSeriesDict, etc.)
    filepath : str, Path, or None
        File path to check
    fileobj : file-like or None
        File object (not used)
    *args, **kwargs
        Additional arguments (ignored)

    Returns
    -------
    bool
        True if file matches ATS format, False otherwise.

    Notes
    -----
    Reliability: Medium-High (★★) - False positive rate < 1%

    Supported header versions:
    - 80: Standard ATS format
    - 81: Extended ATS format
    - 1080: CEA/sliced header (not yet supported for reading)

    If you encounter a new version, please report it as an issue.

    """
    if filepath is None:
        return False
    try:
        with open(filepath, "rb") as f:
            header = f.read(4)
            if len(header) < 4:
                return False

            header_size = struct.unpack("<H", header[0:2])[0]
            header_vers = struct.unpack("<h", header[2:4])[0]

            # Metronix ATS header is always >= 1024 bytes
            # Version must be in supported list
            return header_size >= 1024 and header_vers in ATS_SUPPORTED_VERSIONS
    except (OSError, struct.error):
        return False


def _decode_fixed_ascii(raw: bytes) -> str:
    # ATS fixed-size fields are not NUL-terminated (per Metronix programmer notes).
    return raw.decode("utf-8", errors="ignore").strip().strip("\x00").strip()


def _read_ats_header(fh) -> dict[str, Any]:
    """Read the ATS binary header.

    Notes
    -----
    Metronix "ATSHeader_80" (and related) fields are stored in Intel byte order
    (little endian). LSB is stored in mV/count.

    """
    header_len_bytes = fh.read(2)
    if len(header_len_bytes) != 2:
        raise ValueError("ATS file too short (missing header length)")

    header_length = int(np.frombuffer(header_len_bytes, dtype="<u2")[0])
    if header_length < _ATS_HEADER_MIN_SIZE:
        raise ValueError(f"ATS header length too small: {header_length}")

    fh.seek(0)
    header_bytes = fh.read(header_length)
    if len(header_bytes) != header_length:
        raise ValueError("ATS file too short (incomplete header)")

    header_vers = int(np.frombuffer(header_bytes[0x02:0x04], dtype="<i2")[0])
    if header_vers == 1080:
        # CEA/sliced header: data start and per-slice packing are different (see Metronix docs).
        raise NotImplementedError(
            "ATS CEA/sliced header (version 1080) is not supported yet"
        )
    if header_vers not in (80, 81):
        raise ValueError(f"Unsupported ATS header version: {header_vers}")

    ui_samples = int(np.frombuffer(header_bytes[0x04:0x08], dtype="<u4")[0])
    ui_samples64 = int(np.frombuffer(header_bytes[0xF0:0xF8], dtype="<u8")[0])
    total_samples = ui_samples64 if ui_samples == 0xFFFFFFFF else ui_samples

    sample_freq = float(np.frombuffer(header_bytes[0x08:0x0C], dtype="<f4")[0])
    start_time_unix = int(np.frombuffer(header_bytes[0x0C:0x10], dtype="<u4")[0])
    lsb_mV = float(np.frombuffer(header_bytes[0x10:0x18], dtype="<f8")[0])

    adu_serial = int(np.frombuffer(header_bytes[0x20:0x22], dtype="<u2")[0])
    # system / ADC board serial exists at 0x22..0x24 but currently unused
    chan_type = _decode_fixed_ascii(header_bytes[0x26:0x28])
    sensor_type = _decode_fixed_ascii(header_bytes[0x28:0x2E])
    sensor_serial = int(np.frombuffer(header_bytes[0x2E:0x30], dtype="<i2")[0])
    system_type = _decode_fixed_ascii(header_bytes[0x84:0x90])

    bit_indicator = int(np.frombuffer(header_bytes[0xAA:0xAC], dtype="<i2")[0])
    if bit_indicator not in (0, 1):
        raise ValueError(f"Unsupported ATS bit_indicator: {bit_indicator}")

    data_dtype = np.dtype("<i8" if bit_indicator == 1 else "<i4")

    return {
        "header_length": header_length,
        "header_vers": header_vers,
        "total_samples": total_samples,
        "sample_freq": sample_freq,
        "start_time_unix": start_time_unix,
        "lsb_mV": lsb_mV,
        "adu_serial": adu_serial,
        "chan_type": chan_type,
        "sensor_type": sensor_type,
        "sensor_serial": sensor_serial,
        "system_type": system_type,
        "data_dtype": data_dtype,
    }


def read_timeseriesdict_ats(
    source,
    *,
    epoch=None,
    timezone=None,
    **kwargs,
):
    """Read one or more Metronix ATS files into a ``TimeSeriesDict``.

    Each ATS file holds a single channel; a list of paths therefore
    yields one entry per distinct channel, with files for the same
    channel concatenated along the time axis.

    ``start``/``end`` are honoured by cropping the result rather than ignored
    (issue #611).
    """
    start, end = pop_time_selection(kwargs)
    timezone_checked, epoch_timezone = _consume_timezone_routing_state(kwargs)
    if not timezone_checked:
        epoch_timezone = _reject_timezone_reinterpretation(
            "ats",
            timezone,
            epoch,
        )

    multi = expand_multi_source(source)
    if multi is not None:
        return apply_time_selection(
            read_multi_dict(
                read_timeseriesdict_ats,
                multi,
                "ats",
                epoch=epoch,
                timezone=None,
                _timezone_routing_state=_make_timezone_routing_state(epoch_timezone),
                **kwargs,
            ),
            start,
            end,
        )
    ts = read_timeseries_ats(
        source,
        epoch=epoch,
        timezone=None,
        _timezone_routing_state=_make_timezone_routing_state(epoch_timezone),
        **kwargs,
    )
    return apply_time_selection(TimeSeriesDict({ts.name: ts}), start, end)


def read_timeseries_ats(
    source: str | Path,
    *,
    unit: str | u.Unit | None = None,
    epoch: float | datetime.datetime | None = None,
    timezone=None,
    **kwargs,
):
    """Read a Metronix ATS file into a TimeSeries.

    Parameters
    ----------
    source : str, Path, binary file, or list of str/Path
        Path to the ATS file, a file on disk opened with ``open(path, "rb")``,
        or a list of paths (segments of the same channel are concatenated
        along time). In-memory streams (``BytesIO``) are not supported.
        Compressed files are not decompressed: decompress them first. A
        ``.gz``, ``.bz2`` or ``.xz`` path, or a ``gzip``, ``bz2`` or ``lzma``
        file object, gives wrong samples with only a size-mismatch warning,
        or an error.
    unit : str or Unit, optional
        Physical unit override (default: V).
    epoch : float or datetime, optional
        Override the start time (GPS seconds or datetime).
        If not provided, uses the timestamp from the ATS header.
    timezone : str or tzinfo, optional
        Localize a naive explicit ``epoch``. Source timestamps are absolute;
        numeric and aware epochs preserve their value and emit a warning.
    **kwargs
        Additional keyword arguments.  ``start`` and ``end`` are honoured by
        cropping the result rather than ignored (issue #611).

    """
    start, end = pop_time_selection(kwargs)
    timezone_checked, epoch_timezone = _consume_timezone_routing_state(kwargs)
    if not timezone_checked:
        epoch_timezone = _reject_timezone_reinterpretation(
            "ats",
            timezone,
            epoch,
        )

    multi = expand_multi_source(source)
    if multi is not None:
        tsd = read_timeseriesdict_ats(
            multi,
            unit=unit,
            epoch=epoch,
            timezone=None,
            _timezone_routing_state=_make_timezone_routing_state(epoch_timezone),
            **kwargs,
        )
        if not tsd:
            raise ValueError("No data found in ATS files")
        return apply_time_selection(tsd[next(iter(tsd.keys()))], start, end)

    if hasattr(source, "read"):
        series = _read_timeseries_ats_file(
            source,
            unit=unit,
            epoch=epoch,
            epoch_timezone=epoch_timezone,
            **kwargs,
        )
        return apply_time_selection(series, start, end)

    with open(source, mode="rb") as f:
        series = _read_timeseries_ats_file(
            f,
            unit=unit,
            epoch=epoch,
            epoch_timezone=epoch_timezone,
            **kwargs,
        )
    return apply_time_selection(series, start, end)


def _read_timeseries_ats_file(
    f,
    *,
    unit=None,
    epoch=None,
    epoch_timezone=None,
    **kwargs,
):
    hdr = _read_ats_header(f)

    sample_freq = float(hdr["sample_freq"])
    start_time_unix = int(hdr["start_time_unix"])
    lsb_mV = float(hdr["lsb_mV"])
    header_length = int(hdr["header_length"])
    total_samples = int(hdr["total_samples"])
    data_dtype = hdr["data_dtype"]

    system_type = str(hdr["system_type"])
    adu_serial = int(hdr["adu_serial"])
    channel_type = str(hdr["chan_type"])
    sensor_type = str(hdr["sensor_type"])
    sensor_serial = int(hdr["sensor_serial"])

    # Construct Channel Name (stable, filename-independent)
    chname = f"Metronix_{system_type}_{adu_serial:03}_{channel_type}_{sensor_type}_{sensor_serial:04}"

    # Calculate t0
    if epoch is not None:
        # Epoch override
        if _is_numeric_epoch(epoch):
            t0 = _coerce_numeric_epoch(epoch)
        elif isinstance(epoch, datetime.datetime):
            t0 = datetime_to_gps(ensure_datetime(epoch, tzinfo=epoch_timezone))
        else:
            raise TypeError(f"epoch must be float or datetime, got {type(epoch)}")
        epoch_source = "user"
    else:
        # Retrieve from header (existing behavior)
        dt_obj = datetime.datetime.fromtimestamp(start_time_unix, tz=datetime.UTC)
        t0 = to_gps(dt_obj)
        epoch_source = "ats_header"

    # Read Data
    f.seek(header_length)
    data_raw = np.fromfile(f, dtype=data_dtype, count=total_samples)
    if data_raw.size != total_samples:
        warnings.warn(
            f"ATS data block size mismatch: got {data_raw.size} samples, "
            f"expected {total_samples} (header). Using actual data size.",
            UserWarning,
            stacklevel=2,
        )

    # Scale Data
    # Per Metronix programmer notes: dblLSBMV * counts -> mV (gains already included).
    # Convert to V.
    # The ATS payload is signed int32 or int64.  Place the cast-and-scale
    # result directly into its final float64 buffer: the two ufuncs retain
    # the original multiply-then-divide rounding and NumPy error order.
    data_scaled = np.empty(data_raw.shape, dtype=np.float64)
    np.multiply(data_raw, lsb_mV, out=data_scaled)
    np.divide(data_scaled, 1000.0, out=data_scaled)

    ts = TimeSeries(
        data_scaled,
        sample_rate=sample_freq,
        t0=t0,
        name=chname,
        channel=chname,
        unit="V",  # 'Volt'
    )

    # Apply unit
    if unit is not None:
        ts = apply_unit(ts, unit)

    # Record provenance
    set_provenance(
        ts,
        {
            "format": "ats",
            "epoch_source": epoch_source,
            "timezone": str(epoch_timezone) if epoch_timezone is not None else None,
            "unit_source": "override" if unit else "ats_header",
        },
    )

    return ts


def _format_ats_mth5_import_error(mth5: Any | None = None) -> ImportError:
    version = (
        "not installed" if mth5 is None else getattr(mth5, "__version__", "unknown")
    )
    return ImportError(
        "format 'ats.mth5' requires mth5>=0.6.8 with the top-level "
        "mth5.read_file API. "
        f"Installed mth5 version: {version}. "
        "Install gwexpy with the 'seismic' extra for a compatible mth5 "
        "release and its Metronix reader dependencies, "
        "or use format='ats' for gwexpy's native ATS reader."
    )


_MTH5_COMPONENT_UNITS = {
    "ex": (u.mV / u.km, {"mv/km", "millivolt/kilometer", "millivoltperkilometer"}),
    "ey": (u.mV / u.km, {"mv/km", "millivolt/kilometer", "millivoltperkilometer"}),
    "hx": (u.nT, {"nt", "nanotesla"}),
    "hy": (u.nT, {"nt", "nanotesla"}),
    "hz": (u.nT, {"nt", "nanotesla"}),
}


def _normalize_mth5_unit(value: object) -> str:
    """Normalize the limited Metronix unit spellings accepted by this route."""
    return str(value).strip().lower().replace(" ", "")


def read_timeseries_ats_mth5(source, **kwargs):
    """Read Metronix ATS/ATSS file using mth5 library.

    This function uses ``mth5.read_file(..., file_type="metronix")``.
    MTH5 enforces the Metronix ATSS filename and companion-JSON conventions.
    Use ``format="ats"`` for gwexpy's native binary ATS reader.

    ``start``/``end`` are rejected rather than ignored (issue #611).
    """
    reject_time_selection("ats.mth5", kwargs)
    pop_time_selection(kwargs)
    timezone = kwargs.pop("timezone", None)
    epoch = kwargs.pop("epoch", None)
    _reject_timezone_reinterpretation("ats.mth5", timezone, None)
    if epoch is not None:
        raise ValueError("ats.mth5 does not support an epoch override")
    if kwargs:
        names = ", ".join(sorted(kwargs))
        raise TypeError(f"ats.mth5 does not support reader argument(s): {names}")

    try:
        mth5 = ensure_dependency("mth5")
    except ImportError as exc:
        raise _format_ats_mth5_import_error() from exc

    read_file = getattr(mth5, "read_file", None)
    if not callable(read_file):
        raise _format_ats_mth5_import_error(mth5)

    source_name = (
        source if isinstance(source, (str, Path)) else getattr(source, "name", source)
    )
    try:
        channel_ts = read_file(str(source_name), file_type="metronix")
    except ImportError as exc:
        raise _format_ats_mth5_import_error(mth5) from exc

    raw_data = getattr(channel_ts, "ts", None)
    if raw_data is None:
        raise ValueError("ats.mth5 channel ts data is required")
    data = np.asarray(raw_data)
    if data.ndim != 1:
        raise ValueError("ats.mth5 channel data must be one-dimensional")
    if data.size == 0:
        raise ValueError("ats.mth5 channel data must be non-empty")

    raw_sample_rate = getattr(channel_ts, "sample_rate", None)
    if raw_sample_rate is None or isinstance(raw_sample_rate, (bool, np.bool_)):
        raise ValueError("ats.mth5 sample_rate must be finite and positive")
    try:
        sample_rate = float(raw_sample_rate)
    except (TypeError, ValueError) as exc:
        raise ValueError("ats.mth5 sample_rate must be finite and positive") from exc
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("ats.mth5 sample_rate must be finite and positive")

    raw_start = getattr(channel_ts, "start", None)
    if raw_start is None or (isinstance(raw_start, str) and not raw_start.strip()):
        raise ValueError("ats.mth5 start metadata is required")
    if isinstance(raw_start, datetime.datetime):
        start = raw_start
        if start.tzinfo is None:
            start = start.replace(tzinfo=datetime.UTC)
    else:
        try:
            start = ensure_datetime(str(raw_start), datetime.UTC)
        except (TypeError, ValueError) as exc:
            raise ValueError("ats.mth5 start metadata is invalid") from exc
    t0 = datetime_to_gps(start)

    raw_component = getattr(channel_ts, "component", None)
    if not isinstance(raw_component, str) or not raw_component.strip():
        raise ValueError("ats.mth5 component metadata is required")
    component = raw_component.strip().lower()
    try:
        unit, accepted_units = _MTH5_COMPONENT_UNITS[component]
    except KeyError as exc:
        raise ValueError(f"unsupported ats.mth5 component: {raw_component!r}") from exc

    channel_metadata = getattr(channel_ts, "channel_metadata", None)
    raw_unit = getattr(channel_metadata, "units", None)
    if raw_unit is None or not str(raw_unit).strip():
        raise ValueError("ats.mth5 unit metadata is required")
    if _normalize_mth5_unit(raw_unit) not in accepted_units:
        raise ValueError(
            f"ats.mth5 unit {raw_unit!r} is invalid for component {component!r}"
        )

    return TimeSeries(
        data,
        t0=t0,
        sample_rate=sample_rate,
        name=component,
        channel=component,
        unit=unit,
    )


# -- Registration

register_timeseries_format(
    "ats",
    reader_dict=read_timeseriesdict_ats,
    reader_single=read_timeseries_ats,
    magic_identifier=identify_ats,
    extension="ats",
)

# Register mth5 variant
io_registry.register_reader("ats.mth5", TimeSeries, read_timeseries_ats_mth5)
