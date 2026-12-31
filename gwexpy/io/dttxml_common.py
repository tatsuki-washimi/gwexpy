"""Shared utilities for parsing DTT XML (Diag GUI XML) files."""

from __future__ import annotations

import base64
import binascii
import gzip
import re
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Literal, TypedDict, cast

import numpy as np


class ChannelInfo(TypedDict):
    """Channel name and enabled state extracted from a DTT XML file."""

    name: str
    active: bool


def _open_dttxml_source(source: str):
    """Open XML or GZip-compressed XML files."""
    path = Path(source)
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rb")
    return open(path, "rb")


def _parse_dttxml_xml(source: str) -> Any:
    if str(source).lower().endswith(".gz"):
        with _open_dttxml_source(source) as handle:
            return ET.parse(handle)  # nosec B314
    return ET.parse(source)  # nosec B314


def extract_xml_channels(filename: str) -> list[ChannelInfo]:
    """Parse DTT XML and extract channel names with active flags.

    Returns a list of dictionaries with ``name`` and ``active`` keys.
    """
    channels: list[ChannelInfo] = []
    try:
        tree = _parse_dttxml_xml(filename)
    except (ET.ParseError, OSError) as exc:
        warnings.warn(f"XML parsing error in {filename}: {exc}")
        return channels

    root = cast(Any, tree.getroot())

    # DTT XML typically stores parameters in <Param Name="MeasChn[i]" ...> and <Param Name="MeasActive[i]" ...>
    # or similar structure within <LIGO_LW Name="TestParameters">

    # We need to find the definition of channels.
    # Structure is usually flattened arrays in Params or Columns in Table.
    # But DTT 'restore' logic reads Params.

    # Let's search for flattened params first.
    # In DTT XML, keys are like "MeasChn[0]", "MeasActive[0]" etc.

    params: dict[str, str | None] = {}
    for param in root.findall(".//Param"):
        name_attr = param.get("Name")
        if name_attr:
            # Value is text content, or sometimes Type attribute + content
            # DTT XML params usually have text content for value.
            val = param.text
            if val:
                val = val.strip()
            params[name_attr] = val

    # Now reconstruct the list
    # We look for MeasChn[i]
    i = 0
    while True:
        key_name = f"MeasChn[{i}]"
        # Note: Sometimes DTT uses specific formatting or nested params.
        # But mostly it follows simple object serialization.
        # Let's check simply.

        # Alternative: in LIGO_LW, it might be separate.
        # Let's try to match keys.

        if key_name not in params:
            # Check if we exhausted sequential
            # But maybe there are gaps? Usually not for arrays.
            # Let's try up to 96 (max channels)
            if i > 96:
                break
            i += 1
            continue

        name = params[key_name]
        # Clean generic formatting if needed (sometimes "H1:..." sometimes just name)

        # Active status
        key_active = f"MeasActive[{i}]"
        active = True  # Default
        if key_active in params:
            v = params[key_active]
            # XML boolean might be 'true', '1', 'false', '0'
            if v is not None and v.lower() in ["false", "0"]:
                active = False

        if name:  # Only add if name is not empty
            channels.append({"name": name, "active": active})

        i += 1

    # If the loop yields nothing, maybe the format is different (e.g. Table based)
    # But for 'TestParameters' restore, it is Param based.

    return channels


def _decode_dtt_stream(
    stream_text: str,
    encoding: str,
    dtype_str: str,
    *,
    strict_base64: bool = False,
) -> np.ndarray:
    """Decode a DTT XML <Stream> element directly.

    This function provides a fallback for cases where dttxml package
    may incorrectly parse complex data (e.g., subtype 6 issue where
    .real is taken, discarding phase information).

    Parameters
    ----------
    stream_text : str
        Base64-encoded content of the <Stream> element.
    encoding : str
        Encoding specification (e.g., "LittleEndian,base64").
    dtype_str : str
        Array type (e.g., "float", "floatComplex", "double").
    strict_base64 : bool, optional
        If True, ignore XML whitespace and reject non-base64 characters and
        malformed padding. The default preserves the existing decoder behavior.

    Returns
    -------
    np.ndarray
        Decoded array with correct dtype (complex for floatComplex).

    Notes
    -----
    DTT XML complex format:
    - "floatComplex": interleaved float32 pairs (real, imag)
    - "doubleComplex": interleaved float64 pairs (real, imag)

    """
    # Parse encoding
    encoding_parts = [e.strip().lower() for e in encoding.split(",")]
    is_base64 = "base64" in encoding_parts
    is_little = "littleendian" in encoding_parts
    is_big = "bigendian" in encoding_parts

    if not is_base64:
        raise ValueError(f"Unsupported encoding: {encoding}. Only base64 supported.")
    if is_little == is_big or len(encoding_parts) != 2:
        raise ValueError(f"Unsupported byte order in encoding: {encoding}")

    # Decode base64. TimeSeries uses strict validation because base64.b64decode's
    # default silently discards invalid characters; other product routes retain
    # their established permissive behavior.
    if strict_base64:
        stream_text = "".join(stream_text.split())
    raw_bytes = base64.b64decode(stream_text.strip(), validate=strict_base64)

    # Determine dtype
    dtype_lower = dtype_str.lower()
    np_dtype: type[np.floating[Any] | np.complexfloating[Any, Any]]

    if dtype_lower == "float":
        np_dtype = np.float32
    elif dtype_lower == "double":
        np_dtype = np.float64
    elif dtype_lower == "floatcomplex":
        np_dtype = np.complex64
    elif dtype_lower == "doublecomplex":
        np_dtype = np.complex128
    else:
        # Fallback to float32
        np_dtype = np.float32

    # Handle byte order
    byte_order: Literal["<", ">"]
    if is_little:
        byte_order = "<"
    else:
        byte_order = ">"

    # For complex types, numpy interprets as interleaved real/imag automatically
    dt = np.dtype(np_dtype).newbyteorder(byte_order)
    return np.frombuffer(raw_bytes, dtype=dt)


def _uniform_frequency_step(frequencies) -> float | None:
    """Return a candidate bin spacing for an approximately uniform axis.

    Callers that compress an embedded serialized axis into ``f0``/``df`` must
    still verify the frequencies produced by the real ``FrequencySeries``
    constructor against the original axis. This helper only identifies a
    possible step; its tolerance is not permission to discard serialized bins.
    """
    axis = np.asarray(frequencies)
    if axis.size < 2:
        return None
    if not np.issubdtype(axis.dtype, np.floating):
        axis = np.asarray(axis, dtype=float)
    if not np.all(np.isfinite(axis)):
        return None
    step = float(axis[1] - axis[0])
    expected = float(axis[0]) + np.arange(axis.size) * step
    # Compare each value against its local storage precision. A tolerance based
    # on the largest frequency can span multiple ULPs at smaller values, while
    # even one full ULP at a bin can encode a real serialized-axis difference.
    tolerance = np.abs(np.spacing(axis))
    if np.all(np.abs(axis.astype(float) - expected) < tolerance):
        return step
    return None


def _validate_external_fft_array_types(source: str) -> None:
    """Reject uncharacterized raw precision for Spectrum FFT layouts."""
    tree = _parse_dttxml_xml(source)
    root = cast(Any, tree.getroot())
    for result_elem in root.iter("LIGO_LW"):
        if result_elem.get("Type") != "Spectrum":
            continue
        params = {
            param.get("Name"): (param.text or "").strip()
            for param in result_elem.findall("Param")
            if param.get("Name")
        }
        try:
            subtype = int(params.get("Subtype", ""))
        except ValueError:
            continue
        if subtype not in (0, 4):
            continue
        array_elem = result_elem.find("Array")
        array_type = array_elem.get("Type") if array_elem is not None else None
        if array_type != "floatComplex":
            result_name = result_elem.get("Name", "")
            raise ValueError(
                f"Unsupported Array Type {array_type!r} for FFT result "
                f"{result_name}; only floatComplex is characterized"
            )


def _stf_error(result_name: str, detail: str) -> ValueError:
    return ValueError(f"Invalid STF layout for {result_name}: {detail}")


def _indexed_stf_channels_b(result_elem, result_name: str) -> list[str]:
    """Return validated ChannelB labels in their serialized index order."""
    indexed: dict[int, str] = {}
    for param in result_elem.findall("Param"):
        name = param.get("Name", "")
        if name == "ChannelB":
            raise _stf_error(result_name, "ChannelB must use indexed labels")
        if not name.startswith("ChannelB["):
            continue
        match = re.fullmatch(r"ChannelB\[(\d+)\]", name)
        if match is None:
            raise _stf_error(result_name, f"malformed indexed label {name!r}")
        index = int(match.group(1))
        label = (param.text or "").strip()
        if index in indexed:
            raise _stf_error(result_name, f"duplicate ChannelB index {index}")
        if not label:
            raise _stf_error(result_name, f"ChannelB[{index}] is empty")
        indexed[index] = label

    if sorted(indexed) != list(range(len(indexed))):
        raise _stf_error(result_name, "ChannelB indices must be contiguous from zero")
    labels = [indexed[index] for index in range(len(indexed))]
    if len(labels) != len(set(labels)):
        raise _stf_error(result_name, "ChannelB labels must be unique")
    return labels


def _external_stf_layouts(source: str) -> dict[str, dict[str, Any]]:
    """Validate characterized raw STF blocks before consulting dttxml fields.

    dttxml 1.1.8 exposes subtype 4 frequency words as real values, so the raw
    stream must be checked before its finite but potentially wrong FHz axis is
    trusted.
    """
    tree = _parse_dttxml_xml(source)
    root = cast(Any, tree.getroot())
    layouts: dict[str, dict[str, Any]] = {}
    for result_elem in root.iter("LIGO_LW"):
        if (
            result_elem.get("Type") != "TransferFunction"
            or re.fullmatch(r"Result\[\d+\]", result_elem.get("Name", "")) is None
        ):
            continue
        params = {
            param.get("Name"): (param.text or "").strip()
            for param in result_elem.findall("Param")
            if param.get("Name")
        }
        try:
            subtype = int(params.get("Subtype", ""))
        except ValueError:
            continue
        if subtype not in (1, 4):
            continue
        result_name = result_elem.get("Name", "")
        try:
            n_points = int(params.get("N", ""))
            n_rows = int(params.get("M", ""))
        except ValueError as exc:
            raise _stf_error(result_name, f"invalid dimensions: {exc}") from exc
        if subtype == 1:
            try:
                f0 = float(params.get("f0", ""))
                df = float(params.get("df", ""))
            except ValueError as exc:
                raise _stf_error(
                    result_name, f"invalid linear-axis metadata: {exc}"
                ) from exc
            if not np.isfinite(f0) or not np.isfinite(df):
                raise _stf_error(result_name, "f0 and df must be finite")
        channel_a = params.get("ChannelA", "")
        if not channel_a:
            raise _stf_error(result_name, "missing ChannelA")
        if n_points <= 0 or n_rows <= 0:
            raise _stf_error(
                result_name, f"M and N must be positive; got M={n_rows}, N={n_points}"
            )
        channels_b = _indexed_stf_channels_b(result_elem, result_name)
        if len(channels_b) != n_rows:
            raise _stf_error(
                result_name,
                f"row count M={n_rows} disagrees with ChannelB count {len(channels_b)}",
            )
        array_elem = result_elem.find("Array")
        if array_elem is None or array_elem.get("Type") != "floatComplex":
            array_type = array_elem.get("Type") if array_elem is not None else None
            raise _stf_error(
                result_name,
                f"unsupported Array Type {array_type!r}; only floatComplex is characterized",
            )
        try:
            dims = [int(dim.text) for dim in array_elem.findall("Dim")]
        except (TypeError, ValueError) as exc:
            raise _stf_error(result_name, f"invalid Array dimensions: {exc}") from exc
        expected_dims = [n_rows + int(subtype == 4), n_points]
        if dims != expected_dims:
            raise _stf_error(
                result_name, f"Array dimensions {dims} do not match {expected_dims}"
            )
        stream_elem = array_elem.find("Stream")
        if stream_elem is None or stream_elem.text is None:
            raise _stf_error(result_name, "missing Array Stream")
        try:
            words = _decode_dtt_stream(
                stream_elem.text,
                stream_elem.get("Encoding", "LittleEndian,base64"),
                "floatComplex",
            )
        except (TypeError, ValueError) as exc:
            raise _stf_error(
                result_name, f"could not decode Array Stream: {exc}"
            ) from exc
        expected_words = (n_rows + int(subtype == 4)) * n_points
        if words.size != expected_words:
            raise _stf_error(
                result_name,
                f"stream has {words.size} words; expected {expected_words}",
            )
        if subtype == 4:
            embedded = words[:n_points]
            if np.any(np.imag(embedded) != 0):
                raise _stf_error(
                    result_name,
                    "embedded frequency axis contains nonzero imaginary values",
                )
            frequencies = np.real(embedded)
            response = words[n_points:].reshape(n_rows, n_points)
        else:
            frequencies = f0 + np.arange(n_points) * df
            response = words.reshape(n_rows, n_points)
        if frequencies.size != n_points or not np.all(np.isfinite(frequencies)):
            raise _stf_error(result_name, "frequency axis is not finite and length N")
        if channel_a in layouts:
            raise _stf_error(result_name, f"duplicate ChannelA key {channel_a!r}")
        time_elem = result_elem.find("Time[@Name='t0']")
        try:
            epoch = float(time_elem.text) if time_elem is not None else 0.0
        except (TypeError, ValueError) as exc:
            raise _stf_error(result_name, f"invalid t0: {exc}") from exc
        if not np.isfinite(epoch):
            raise _stf_error(result_name, "t0 must be finite")
        layouts[channel_a] = {
            "result_name": result_name,
            "subtype": subtype,
            "n_rows": n_rows,
            "n_points": n_points,
            "df": df if subtype == 1 else None,
            "channel_b": channels_b,
            "frequencies": frequencies,
            "response": response,
            "epoch": epoch,
        }
    return layouts


def _tf6_raw_layouts(source: str) -> dict[tuple[str, str], dict[str, Any]]:
    """Decode unique, characterized TransferFunction/6 XML blocks.

    The characterized single-row stream is little-endian float64 frequencies
    followed by N interleaved complex64 samples. Other row counts fail closed.
    This validates the whole serialized block before it can repair an external
    parser result.
    """
    tree = _parse_dttxml_xml(source)
    root = cast(Any, tree.getroot())
    layouts: dict[tuple[str, str], dict[str, Any]] = {}
    tf_pairs: dict[tuple[str, str], set[int]] = {}
    tf6_pair_counts: dict[tuple[str, str], int] = {}
    tf6_names: set[str] = set()
    transfer_channel_counts: dict[str, int] = {}
    result_blocks = [
        elem
        for elem in root.iter("LIGO_LW")
        if elem.get("Type") == "TransferFunction"
        and re.fullmatch(r"Result\[\d+\]", elem.get("Name", "")) is not None
    ]

    def is_tf6_result(elem: Any) -> bool:
        try:
            return int((elem.findtext("Param[@Name='Subtype']") or "").strip()) == 6
        except ValueError:
            return False

    has_tf6 = any(is_tf6_result(elem) for elem in result_blocks)
    if not has_tf6:
        return layouts

    for result_elem in result_blocks:
        if result_elem.get("Type") != "TransferFunction":
            continue
        result_name = result_elem.get("Name", "")
        params = {
            param.get("Name"): (param.text or "").strip()
            for param in result_elem.findall("Param")
            if param.get("Name")
        }
        try:
            subtype = int(params.get("Subtype", ""))
        except ValueError:
            continue
        if subtype not in (0, 3, 6):
            continue
        if subtype == 6 and result_name in tf6_names:
            raise ValueError(f"Duplicate TF/6 result identity {result_name!r}")
        if subtype == 6:
            tf6_names.add(result_name)
        channel_a = params.get("ChannelA", "")
        if not channel_a:
            if subtype != 6:
                continue
            raise ValueError(
                f"Invalid TF/{subtype} result {result_name}: missing ChannelA"
            )
        transfer_channel_counts[channel_a] = (
            transfer_channel_counts.get(channel_a, 0) + 1
        )
        if subtype == 6:
            channels_b = _indexed_stf_channels_b(result_elem, result_name)
        else:
            indexed_b = []
            for name, channel in params.items():
                if name == "ChannelB":
                    indexed_b.append((0, channel))
                elif name.startswith("ChannelB[") and name.endswith("]"):
                    try:
                        indexed_b.append((int(name[9:-1]), channel))
                    except ValueError:
                        continue
            channels_b = [channel for _, channel in sorted(indexed_b) if channel]
        for channel_b in channels_b:
            pair = (channel_b, channel_a)
            tf_pairs.setdefault(pair, set()).add(subtype)
            if subtype == 6:
                tf6_pair_counts[pair] = tf6_pair_counts.get(pair, 0) + 1
        if subtype != 6:
            continue

        try:
            n_points = int(params.get("N", ""))
            n_rows = int(params.get("M", ""))
        except ValueError as exc:
            raise ValueError(
                f"Invalid TF/6 dimensions for {result_name}: {exc}"
            ) from exc
        if n_points <= 0 or n_rows <= 0 or len(channels_b) != n_rows:
            raise ValueError(
                f"Invalid TF/6 dimensions or channel identity for {result_name}: "
                f"M={n_rows}, N={n_points}, ChannelB={len(channels_b)}"
            )
        if n_rows != 1:
            raise ValueError(
                f"Unsupported TF/6 row count M={n_rows} for {result_name}; "
                "only the characterized single-row layout is supported"
            )
        array_elem = result_elem.find("Array")
        if array_elem is None or array_elem.get("Type") != "floatComplex":
            array_type = array_elem.get("Type") if array_elem is not None else None
            raise ValueError(
                f"Unsupported TF/6 Array Type {array_type!r} for {result_name}"
            )
        try:
            dims = [int(dim.text) for dim in array_elem.findall("Dim")]
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid TF/6 dimensions for {result_name}: {exc}"
            ) from exc
        if dims != [n_rows + 1, n_points]:
            raise ValueError(
                f"Invalid TF/6 Array dimensions {dims} for {result_name}; "
                f"expected {[n_rows + 1, n_points]}"
            )
        stream_elem = array_elem.find("Stream")
        if stream_elem is None or stream_elem.text is None:
            raise ValueError(f"Missing TF/6 Array Stream for {result_name}")
        encoding = stream_elem.get("Encoding", "LittleEndian,base64")
        if [part.strip().lower() for part in encoding.split(",")] != [
            "littleendian",
            "base64",
        ]:
            raise ValueError(
                f"Unsupported TF/6 encoding {encoding!r} for {result_name}; "
                "only LittleEndian,base64 is characterized"
            )
        try:
            raw = base64.b64decode("".join(stream_elem.text.split()), validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(
                f"Invalid TF/6 base64 stream for {result_name}: {exc}"
            ) from exc
        expected_size = 8 * n_points + 8 * n_rows * n_points
        if len(raw) != expected_size:
            raise ValueError(
                f"Invalid TF/6 stream size for {result_name}: {len(raw)} bytes; "
                f"expected {expected_size}"
            )
        frequency_size = 8 * n_points
        frequencies = np.frombuffer(raw[:frequency_size], dtype="<f8").copy()
        data = (
            np.frombuffer(raw[frequency_size:], dtype="<c8")
            .copy()
            .reshape(n_rows, n_points)
        )
        if not np.all(np.isfinite(frequencies)):
            raise ValueError(f"Nonfinite TF/6 frequency axis for {result_name}")
        time_elem = result_elem.find("Time[@Name='t0']")
        try:
            epoch = float(time_elem.text) if time_elem is not None else 0.0
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid TF/6 epoch for {result_name}: {exc}") from exc
        if not np.isfinite(epoch):
            raise ValueError(f"Nonfinite TF/6 epoch for {result_name}")
        for row, channel_b in enumerate(channels_b):
            pair = (channel_b, channel_a)
            if pair in layouts:
                raise ValueError(
                    f"Duplicate TF/6 raw candidate for channel pair {pair!r}"
                )
            layouts[pair] = {
                "result_name": result_name,
                "channel_a": channel_a,
                "channel_b": channel_b,
                "frequencies": frequencies,
                "data": data[row],
                "epoch": epoch,
                "n_points": n_points,
                "n_rows": n_rows,
            }

    collisions = [
        pair
        for pair, subtypes in tf_pairs.items()
        if 6 in subtypes and len(subtypes) > 1
    ]
    if collisions:
        raise ValueError(
            f"Ambiguous TF subtype collision involving subtype 6 for channel pair "
            f"{collisions[0]!r}"
        )
    duplicates = [pair for pair, count in tf6_pair_counts.items() if count > 1]
    if duplicates:
        raise ValueError(
            f"Duplicate TF/6 raw candidates for channel pair {duplicates[0]!r}"
        )
    ambiguous_channel_a = [
        channel_a
        for channel_a, count in transfer_channel_counts.items()
        if count > 1 and any(key[1] == channel_a for key in layouts)
    ]
    if ambiguous_channel_a:
        raise ValueError(
            f"Ambiguous TF/6 parser identity for ChannelA {ambiguous_channel_a[0]!r}"
        )
    return layouts


_NATIVE_PSD_STREAM_MAX_POINTS = 16_384
# The two XML passes cost more than the original tree path on the frozen
# 100,838-byte small-input fixture. Keep small files on that route.
_NATIVE_PSD_STREAM_MIN_FILE_BYTES = 1_048_576


def _native_psd_selected_channels(
    source: Any, products: str | None, channels: Any
) -> frozenset[str] | None:
    """Limit the streaming route to stable paths and ordinary PSD selectors."""
    if (
        not isinstance(products, str)
        or products.upper() != "PSD"
        or type(source) not in (str, type(Path()))
        or type(channels) not in (list, tuple, set, frozenset)
        or not channels
        or not all(type(channel) is str for channel in channels)
    ):
        return None
    try:
        path = Path(source)
        if (
            not path.is_file()
            or path.stat().st_size < _NATIVE_PSD_STREAM_MIN_FILE_BYTES
        ):
            return None
    except OSError:
        return None
    return frozenset(channels)


def _preflight_native_psd_xml(source: str | Path) -> bool:
    """Check the entire XML before decoding and reject non-flat layouts."""
    root = None
    depth = 0
    flat = True
    with _open_dttxml_source(str(source)) as handle:
        for event, element in ET.iterparse(handle, events=("start", "end")):
            if event == "start":
                depth += 1
                if depth == 1:
                    root = element
                    flat = element.tag == "LIGO_LW" and element.get("Type") is None
                elif depth > 2 and element.tag == "LIGO_LW":
                    flat = False
            else:
                element.clear()
                if depth == 2 and root is not None:
                    root.clear()
                depth -= 1
    return flat


def _iter_native_psd_results(source: str | Path):
    """Yield one complete top-level result, then release it from the tree."""
    root = None
    depth = 0
    with _open_dttxml_source(str(source)) as handle:
        for event, element in ET.iterparse(handle, events=("start", "end")):
            if event == "start":
                depth += 1
                if depth == 1:
                    root = element
            else:
                if depth == 2:
                    if element.tag == "LIGO_LW":
                        yield element
                    element.clear()
                    if root is not None:
                        root.clear()
                depth -= 1


def load_dttxml_native(
    source: str, *, products: str | None = None, channels: Any = None
) -> dict:
    """Parse DTT XML file directly without using dttxml package.

    This function provides an alternative parser that correctly handles
    complex data types (floatComplex, doubleComplex) which may be
    incorrectly parsed by the dttxml package (e.g., subtype 6 phase loss).

    Parameters
    ----------
    source : str
        Path to the DTT XML file.
    products : str, optional
        Normalize only this product. If omitted, parse all supported products.
    channels : sequence of str, optional
        Select native PSD channels before decoding for a regular path. Other
        inputs retain the established parser.

    Returns
    -------
    dict
        Normalized mapping of products:
        - "TS": {channel: {"data": ndarray, "dt": float, "epoch": float, ...}}
        - "FFT": {channel: {"data": ndarray, "frequencies": ndarray, ...}}
        - "TF": {(chB, chA): {"data": ndarray, "frequencies": ndarray, ...}}
        - "STF": {(chB, chA): {"data": ndarray, "frequencies": ndarray, ...}}
        - "PSD"/"ASD": {channel: {"data": ndarray, "frequencies": ndarray, ...}}
        - "CSD": {(chB, chA): {"data": ndarray, "frequencies": ndarray, ...}}
        - "COH": {(chB, chA): {"data": ndarray, "frequencies": ndarray, ...}}

    Notes
    -----
    DTT assigns product meanings using both the ``LIGO_LW`` Type and Subtype.
    A TransferFunction subtype 6 stream contains float64 frequencies followed
    by complex64 values; decoding the entire stream as one dtype loses phase.
    Characterized STF layouts are TransferFunction subtypes 1 and 4 with
    ``floatComplex`` storage. Their ChannelB rows are keyed with the serialized
    ChannelA identity; this mapping does not assign physical pair direction,
    units, or normalization.

    """
    selected_channels = _native_psd_selected_channels(source, products, channels)
    try:
        stream_psd = selected_channels is not None and _preflight_native_psd_xml(source)
        if stream_psd:
            result_elements = _iter_native_psd_results(source)
        else:
            tree = _parse_dttxml_xml(source)
            root = cast(Any, tree.getroot())
            result_elements = root.iter("LIGO_LW")
    except (ET.ParseError, OSError) as exc:
        warnings.warn(f"Failed to parse DTT XML: {source!r}: {exc}")
        return {}

    normalized: dict = {}
    selected_products = {products.upper()} if products is not None else None
    if selected_products is None or "TF" in selected_products:
        _tf6_raw_layouts(source)

    # Product semantics and storage precision are independent. The Array Type
    # selects the decoder dtype after the Type/Subtype pair selects the product.
    # Tuple fields: (product, complex samples, explicit frequency column,
    # normalized key mode).
    spectrum_layouts = {
        0: ("FFT", True, False, "channel"),
        1: ("PSD", False, False, "channel"),
        2: ("CSD", True, False, "pair"),
        3: ("COH", False, False, "pair"),
        4: ("FFT", True, True, "channel"),
    }
    transfer_layouts = {
        0: ("TF", True, False, "pair"),
        1: ("STF", True, False, "pair"),
        2: ("COH", False, False, "pair"),
        3: ("TF", True, True, "pair"),
        4: ("STF", True, True, "pair"),
        5: ("COH", False, True, "pair"),
        6: ("TF", True, True, "pair"),
    }

    for result_elem in result_elements:
        result_type = result_elem.get("Type")
        if result_type == "TimeSeries":
            if selected_products is not None and "TS" not in selected_products:
                continue
            result_name = result_elem.get("Name", "")
            params = {
                param.get("Name"): (param.text or "").strip()
                for param in result_elem.findall("Param")
                if param.get("Name")
            }
            try:
                subtype = int(params.get("Subtype", ""))
                n_points = int(params.get("N", ""))
                dt = float(params.get("dt", ""))
                time_elem = result_elem.find("Time[@Name='t0']")
                epoch = float(time_elem.text) if time_elem is not None else float("nan")
            except (TypeError, ValueError) as exc:
                warnings.warn(
                    f"Invalid time-series metadata for {result_name}: {exc}",
                    stacklevel=2,
                )
                continue
            channel = params.get("Channel", "")
            if subtype != 0 or n_points <= 0 or not channel:
                warnings.warn(
                    f"Unsupported or invalid time-series metadata for {result_name}",
                    stacklevel=2,
                )
                continue
            if not np.isfinite(dt) or dt <= 0 or not np.isfinite(epoch):
                warnings.warn(
                    f"Invalid dt or t0 for time series {result_name}", stacklevel=2
                )
                continue
            ts_products = normalized.get("TS", {})
            if channel in ts_products:
                raise ValueError(
                    f"Duplicate TimeSeries channel {channel!r}; refusing to overwrite"
                )
            array_elem = result_elem.find("Array")
            stream_elem = array_elem.find("Stream") if array_elem is not None else None
            if (
                array_elem is None
                or array_elem.get("Type") != "float"
                or stream_elem is None
                or stream_elem.text is None
            ):
                warnings.warn(
                    f"Unsupported time-series array for {result_name}", stacklevel=2
                )
                continue
            try:
                dims = [int(dim.text) for dim in array_elem.findall("Dim")]
            except (TypeError, ValueError) as exc:
                warnings.warn(
                    f"Invalid dimensions for time series {result_name}: {exc}",
                    stacklevel=2,
                )
                continue
            if dims != [n_points]:
                warnings.warn(
                    f"Invalid dimensions for time series {result_name}: {dims}",
                    stacklevel=2,
                )
                continue
            try:
                data = _decode_dtt_stream(
                    stream_elem.text,
                    stream_elem.get("Encoding", ""),
                    "float",
                    strict_base64=True,
                )
            except (TypeError, ValueError) as exc:
                warnings.warn(
                    f"Failed to decode time series {result_name}: {exc}",
                    stacklevel=2,
                )
                continue
            if data.size != n_points:
                warnings.warn(
                    f"Invalid data length for time series {result_name}",
                    stacklevel=2,
                )
                continue
            normalized.setdefault("TS", {})[channel] = {
                "data": data,
                "dt": dt,
                "epoch": epoch,
                "unit": None,
            }
            continue
        if result_type not in ("Spectrum", "TransferFunction"):
            continue
        result_name = result_elem.get("Name", "")
        params = {
            param.get("Name"): (param.text or "").strip()
            for param in result_elem.findall("Param")
            if param.get("Name")
        }
        try:
            subtype = int(params.get("Subtype", ""))
            n_points = int(params.get("N", ""))
            f0 = float(params.get("f0", 0.0))
            df = float(params.get("df", 1.0))
            n_rows = int(params["M"]) if "M" in params else None
        except (TypeError, ValueError) as exc:
            warnings.warn(
                f"Invalid frequency metadata for {result_name}: {exc}", stacklevel=2
            )
            continue
        layouts = spectrum_layouts if result_type == "Spectrum" else transfer_layouts
        if subtype not in layouts:
            warnings.warn(
                f"Unsupported {result_type} subtype {subtype} for {result_name}",
                stacklevel=2,
            )
            continue
        product, complex_samples, embedded_frequencies, key_mode = layouts[subtype]
        if (
            selected_products is not None
            and product not in selected_products
            and not (product == "PSD" and "ASD" in selected_products)
        ):
            continue
        if n_points <= 0:
            if product == "STF":
                raise _stf_error(result_name, f"N must be positive; got {n_points}")
            warnings.warn(f"Invalid N for {result_name}: {n_points}", stacklevel=2)
            continue
        if product == "STF" and n_rows is None:
            raise _stf_error(result_name, "missing M row count")
        array_elem = result_elem.find("Array")
        stream_elem = array_elem.find("Stream") if array_elem is not None else None
        if stream_elem is None or stream_elem.text is None:
            if product == "STF":
                missing = "Array/Stream" if array_elem is not None else "Array"
                raise _stf_error(result_name, f"missing {missing}")
            continue
        array_type = array_elem.get("Type")
        allowed_types: tuple[str, ...] = (
            ("floatComplex", "doubleComplex")
            if complex_samples
            else ("float", "double")
        )
        if product == "FFT":
            allowed_types = ("floatComplex",)
        if product == "STF":
            allowed_types = ("floatComplex",)
        if result_type == "TransferFunction" and subtype == 6:
            # This mixed layout stores float64 frequencies and complex64 data.
            # A doubleComplex variant needs a separately verified byte layout.
            allowed_types = ("floatComplex",)
        if array_type not in allowed_types:
            if product in ("FFT", "STF"):
                product_label = "FFT" if product == "FFT" else "STF"
                raise ValueError(
                    f"Unsupported Array Type {array_type!r} for {product_label} result "
                    f"{result_name}; only floatComplex is characterized"
                )
            warnings.warn(
                f"Unsupported Array Type {array_type!r} for "
                f"{result_type} subtype {subtype} in {result_name}",
                stacklevel=2,
            )
            continue
        try:
            dims = [int(dim.text) for dim in array_elem.findall("Dim")]
        except (TypeError, ValueError) as exc:
            if product == "STF":
                raise _stf_error(
                    result_name, f"invalid Array dimensions: {exc}"
                ) from exc
            warnings.warn(f"Invalid dimensions for {result_name}: {exc}", stacklevel=2)
            continue
        if any(dim <= 0 for dim in dims):
            if product == "STF":
                raise _stf_error(
                    result_name, f"Array dimensions must be positive: {dims}"
                )
            warnings.warn(f"Invalid dimensions for {result_name}: {dims}", stacklevel=2)
            continue
        encoding = stream_elem.get("Encoding", "LittleEndian,base64")
        if (
            stream_psd
            and selected_channels is not None
            and result_type == "Spectrum"
            and subtype == 1
            and n_points <= _NATIVE_PSD_STREAM_MAX_POINTS
            and n_rows == 1
            and dims == [1, n_points]
            and np.isfinite(f0)
            and f0 >= 0
            and np.isfinite(df)
            and df > 0
            and df <= 0.5 * (np.finfo(float).max - f0) / max(n_points - 1, 1)
            and encoding == "LittleEndian,base64"
            and np.geterr()["under"] == "ignore"
            and not params.get("BUnit")
        ):
            # Only the canonical PSD layout can skip a payload. Malformed or
            # ambiguous metadata stays on the old route so its diagnostic
            # order remains unchanged.
            channel_a = params.get("ChannelA", "")
            reference = re.fullmatch(r"Reference\[(\d+)\]", result_name)
            if reference is not None:
                channel_a = f"{channel_a}(REF{reference.group(1)})"
            if channel_a and channel_a not in selected_channels:
                time_elem = result_elem.find("Time[@Name='t0']")
                try:
                    epoch = (
                        float(time_elem.text)
                        if time_elem is not None and time_elem.text
                        else 0.0
                    )
                except (TypeError, ValueError):
                    pass
                else:
                    if np.isfinite(epoch):
                        continue
        try:
            if result_type == "TransferFunction" and subtype == 6:
                # The first N eight-byte words are float64 frequencies; the
                # remaining words are complex64 values. dttxml 1.1.8 takes
                # .real of the entire complex view and discards TF phase.
                words = _decode_dtt_stream(stream_elem.text, encoding, "floatComplex")
                frequencies = _decode_dtt_stream(stream_elem.text, encoding, "double")[
                    :n_points
                ]
                data = words[n_points:]
            else:
                words = _decode_dtt_stream(stream_elem.text, encoding, array_type)
                if embedded_frequencies:
                    frequencies = words[:n_points]
                    data = words[n_points:]
                else:
                    frequencies = f0 + np.arange(n_points) * df
                    data = words
        except (TypeError, ValueError) as exc:
            if product == "STF":
                raise _stf_error(
                    result_name, f"could not decode Array Stream: {exc}"
                ) from exc
            warnings.warn(
                f"Failed to decode stream for {result_name}: {exc}", stacklevel=2
            )
            continue
        if embedded_frequencies and np.iscomplexobj(frequencies):
            if product in ("FFT", "STF") and np.any(np.imag(frequencies) != 0):
                product_label = "FFT" if product == "FFT" else "STF"
                raise ValueError(
                    f"Embedded {product_label} frequency axis for {result_name} contains "
                    "nonzero imaginary values"
                )
            frequencies = np.real(frequencies)
        if data.size % n_points:
            message = f"Invalid data length for {result_name}"
            if product == "STF":
                raise _stf_error(result_name, message)
            if product == "FFT":
                raise ValueError(message)
            warnings.warn(message, stacklevel=2)
            continue
        actual_rows = data.size // n_points
        if not actual_rows or (n_rows is not None and n_rows != actual_rows):
            if product == "STF":
                raise _stf_error(
                    result_name,
                    f"row count M={n_rows} does not match data rows={actual_rows}",
                )
            message = f"Invalid row count for {result_name}: expected {n_rows}, got {actual_rows}"
            if product == "FFT":
                raise ValueError(message)
            warnings.warn(message, stacklevel=2)
            continue
        if product == "FFT" and key_mode == "channel" and actual_rows != 1:
            raise ValueError(
                f"FFT result {result_name} has {actual_rows} data rows; "
                "only an unambiguous one-row FFT layout is supported"
            )
        if product == "STF":
            expected_dims = [actual_rows + int(embedded_frequencies), n_points]
            if dims != expected_dims:
                raise _stf_error(
                    result_name,
                    f"Array dimensions {dims} do not match expected {expected_dims}",
                )
        elif len(dims) == 2:
            expected_dims = [actual_rows + int(embedded_frequencies), n_points]
            if dims != expected_dims:
                message = (
                    f"Dimensions {dims} disagree with expected {expected_dims} "
                    f"for {result_name}"
                )
                if product == "STF":
                    raise _stf_error(result_name, message)
                if product == "FFT":
                    raise ValueError(message)
                warnings.warn(message, stacklevel=2)
                continue
        elif dims and int(np.prod(dims)) not in (
            words.size,
            data.size if embedded_frequencies else words.size,
        ):
            message = f"Dimensions {dims} disagree with stream size for {result_name}"
            if product == "STF":
                raise _stf_error(result_name, message)
            if product == "FFT":
                raise ValueError(message)
            warnings.warn(message, stacklevel=2)
            continue
        data = data.reshape(actual_rows, n_points)
        frequencies = np.asarray(frequencies, dtype=float)
        if frequencies.size != n_points:
            if product == "STF":
                raise _stf_error(
                    result_name,
                    f"frequency axis has {frequencies.size} values; expected N={n_points}",
                )
            continue
        if product == "STF" and not np.all(np.isfinite(frequencies)):
            raise _stf_error(result_name, "frequency axis contains nonfinite values")
        f0 = float(frequencies[0])
        axis_df = (
            _uniform_frequency_step(frequencies)
            if embedded_frequencies and n_points > 1
            else df
        )

        channel_a = params.get("ChannelA", "")
        if not channel_a:
            if product == "STF":
                raise _stf_error(result_name, "missing ChannelA")
            if product == "FFT":
                raise ValueError(f"FFT result {result_name} is missing ChannelA")
            continue
        reference = re.fullmatch(r"Reference\[(\d+)\]", result_name)
        if reference is not None:
            channel_a = f"{channel_a}(REF{reference.group(1)})"
        if product == "STF":
            channels_b = _indexed_stf_channels_b(result_elem, result_name)
        else:
            indexed_b = []
            for name, channel in params.items():
                if name == "ChannelB":
                    indexed_b.append((0, channel))
                elif name.startswith("ChannelB[") and name.endswith("]"):
                    try:
                        indexed_b.append((int(name[9:-1]), channel))
                    except ValueError:
                        continue
            channels_b = [channel for _, channel in sorted(indexed_b) if channel]
        time_elem = result_elem.find("Time[@Name='t0']")
        epoch = (
            float(time_elem.text) if time_elem is not None and time_elem.text else 0.0
        )
        info = {
            "frequencies": frequencies,
            "f0": f0,
            "df": axis_df,
            "epoch": epoch,
            "unit": None
            if product in ("COH", "FFT", "STF")
            else params.get("BUnit") or None,
            "subtype": subtype,
            "channel_a": channel_a,
            "channels_b": channels_b,
        }
        if key_mode == "channel":
            channel_products = normalized.setdefault(product, {})
            if product == "FFT" and channel_a in channel_products:
                raise ValueError(
                    f"Duplicate {product} channel {channel_a!r}; refusing to overwrite"
                )
            payload = {**info, "data": data[0]}
            channel_products[channel_a] = payload
        else:
            if len(channels_b) != actual_rows:
                message = f"ChannelB count disagrees with data rows for {result_name}"
                if product == "STF":
                    raise _stf_error(result_name, message)
                if product == "FFT":
                    raise ValueError(message)
                warnings.warn(message, stacklevel=2)
                continue
            for row, channel_b in enumerate(channels_b):
                pair = (channel_b, channel_a)
                product_entries = normalized.setdefault(product, {})
                if product == "STF" and pair in product_entries:
                    raise _stf_error(result_name, f"duplicate channel pair {pair!r}")
                product_entries[pair] = {
                    **info,
                    "data": data[row],
                }

        if product == "PSD":
            payload = channel_products[channel_a]
            # DTT labels this trace PSD; the existing ASD alias exposes
            # the same stored samples without a numerical conversion.
            normalized.setdefault("ASD", {})[channel_a] = payload

    return normalized


try:
    import dttxml

    HAS_DTTXML = True
except ImportError:
    dttxml = None
    HAS_DTTXML = False

SUPPORTED_TS = {"TS"}
SUPPORTED_FREQ = {"PSD", "ASD", "FFT"}
SUPPORTED_MATRIX = {"TF", "STF", "CSD", "COH"}


def load_dttxml_products(source, *, native: bool = False, products: str | None = None):
    """Load products from a dttxml file into a normalized mapping.

    Parameters
    ----------
    source : str
        Path to the DTT XML file.
    products : str, optional
        If provided, normalize only this product. The default normalizes all
        products for callers that need a complete inventory.
    native : bool, optional
        If True, use gwexpy's native XML parser instead of the dttxml package.
        This correctly handles complex data types (floatComplex) that may be
        incorrectly parsed by dttxml (e.g., subtype 6 phase loss issue).
        Default is False for backward compatibility.

    Returns
    -------
    dict
        Mapping of products (FFT, TF, STF, PSD, ASD, CSD, COH, TS). With the
        installed ``dttxml`` package and ``native=False``, frequency entries are
        ``FrequencySeries`` objects. Native frequency entries are dictionaries.
        FFT and STF entries retain raw values and do not infer a normalization
        or unit.
        Time-series entries, when present, remain dictionaries.

    Notes
    -----
    The external dttxml 1.1.8 parser exposes characterized TransferFunction
    subtype 6 values as real-only. This loader restores phase only when one
    serialized ``Result[n]`` block matches the parser's subtype, channel pair,
    frequency axis, epoch, and real-valued sample projection. The supported raw
    layout is one response row with little-endian float64 frequencies followed
    by complex64 samples. Ambiguous, malformed, unsupported, or Reference
    subtype 6 layouts raise ``ValueError`` rather than returning lossy values.
    The native parser decodes the same supported layout directly.

    Examples
    --------
    >>> # Use native parser to correctly handle complex TF data
    >>> products = load_dttxml_products("measurement.xml", native=True)

    """
    # Use native parser if requested or if dttxml is not available
    if native or dttxml is None:
        if native and dttxml is not None:
            # User explicitly requested native parser
            pass
        elif dttxml is None and not native:
            warnings.warn(
                "dttxml package not available, falling back to native parser. "
                "Install dttxml for full functionality: pip install dttxml",
                UserWarning,
            )
        return load_dttxml_native(source, products=products)

    selected_products = {products.upper()} if products is not None else None
    tf6_layouts = (
        _tf6_raw_layouts(str(source))
        if (selected_products is None or "TF" in selected_products)
        and Path(str(source)).is_file()
        else {}
    )

    try:
        results = dttxml.DiagAccess(source).results
    except (OSError, RuntimeError, ValueError) as e:
        warnings.warn(f"Failed to parse dttxml file: {e}")
        return {}

    normalized = {}

    def frequency_series(data, info, name, *, unit=None, strict_axis=False):
        """Preserve the native=False loader's observable FrequencySeries values."""
        from gwexpy.interop._registry import ConverterRegistry

        FrequencySeries = ConverterRegistry.get_constructor("FrequencySeries")
        axis = info.FHz
        if strict_axis:
            axis = np.asarray(axis)
            if np.iscomplexobj(axis):
                if np.any(np.imag(axis) != 0):
                    raise ValueError(
                        f"Embedded frequency axis for {name!r} contains "
                        "nonzero imaginary values"
                    )
                axis = np.real(axis)
            values = np.asarray(data)
            if axis.size != values.size:
                raise ValueError(
                    f"Frequency axis for {name!r} has {axis.size} values, "
                    f"but the product has {values.size} samples"
                )
        try:
            if axis is not None and len(axis) > 1:
                subtype = getattr(info, "subtype", "")
                subtype_raw = getattr(info, "subtype_raw", None)
                has_embedded_axis = subtype_raw in (3, 4, 5, 6, 7) or (
                    isinstance(subtype, str) and "format (f," in subtype.lower()
                )
                if has_embedded_axis:
                    step = _uniform_frequency_step(axis)
                    if step is not None:
                        candidate = FrequencySeries(
                            data,
                            df=step,
                            f0=axis[0],
                            epoch=info.gps_second,
                            name=name,
                            unit=unit,
                        )
                        if np.array_equal(
                            np.asarray(candidate.frequencies.value),
                            np.asarray(axis),
                        ):
                            return candidate
                    return FrequencySeries(
                        data,
                        frequencies=axis,
                        epoch=info.gps_second,
                        name=name,
                        unit=unit,
                    )
                return FrequencySeries(
                    data,
                    df=axis[1] - axis[0],
                    f0=axis[0],
                    epoch=info.gps_second,
                    name=name,
                    unit=unit,
                )
            if strict_axis and axis is not None and len(axis) == 1:
                return FrequencySeries(
                    data,
                    frequencies=axis,
                    epoch=info.gps_second,
                    name=name,
                    unit=unit,
                )
            return FrequencySeries(
                data, df=1, f0=0, epoch=info.gps_second, name=name, unit=unit
            )
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Failed to create gwexpy freq series for {name!r}: {exc}"
            ) from exc

    # 1. Time Series (TS)
    # Return raw dicts (not TimeSeries objects) so that read_timeseriesdict_dttxml
    # can call info.get("epoch") / info.get("dt") / info.get("data") uniformly.
    # Returning TimeSeries objects here caused AttributeError because TimeSeries.get()
    # is the NDS data-fetch method, not dict.get().
    if (selected_products is None or "TS" in selected_products) and hasattr(
        results, "TS"
    ):
        ts_dict = {}
        for ch, info in results.TS.items():
            ts_dict[ch] = {
                "data": info.timeseries,
                "dt": info.dt,
                "epoch": info.gps_second,
                "unit": None,
            }
        normalized["TS"] = ts_dict

    # 2. Raw FFT output is indexed by ChannelA in the installed parser. The
    # surveyed Spectrum/0 and /4 layouts each carry exactly one FFT row.
    if (selected_products is None or "FFT" in selected_products) and hasattr(
        results, "FFT"
    ):
        _validate_external_fft_array_types(str(source))
        fft_dict = {}
        for channel, info in results.FFT.items():
            fft_data = np.asarray(info.FFT)
            if fft_data.ndim != 2 or fft_data.shape[0] != 1:
                raise ValueError(
                    f"FFT result for {channel!r} has shape {fft_data.shape}; "
                    "only an unambiguous one-row FFT layout is supported"
                )
            fft_dict[channel] = frequency_series(
                fft_data[0], info, channel, strict_axis=True
            )
        normalized["FFT"] = fft_dict

    # 3. DTT's PSD result is also exposed under the existing ASD alias.
    if (selected_products is None or selected_products & {"PSD", "ASD"}) and hasattr(
        results, "PSD"
    ):
        psd_dict = {}
        for ch, info in results.PSD.items():
            psd_dict[ch] = frequency_series(
                info.PSD[0], info, ch, unit=getattr(info, "BUnit", None)
            )
        normalized["ASD"] = psd_dict
        normalized["PSD"] = psd_dict

    # 4. Coherence (COH)
    if (selected_products is None or "COH" in selected_products) and hasattr(
        results, "COH"
    ):
        coh_dict = {}
        for chA, info in results.COH.items():
            for i, chB in enumerate(info.channelB):
                key = (chB, chA)
                coh_dict[key] = frequency_series(info.coherence[i], info, str(key))
        normalized["COH"] = coh_dict

    # 5. Transfer Function (TF)
    tf_source = getattr(results, "TF", None)
    if tf_source is None and hasattr(results, "_mydict") and "TF" in results._mydict:
        tf_source = results._mydict["TF"]
    if tf6_layouts and not tf_source:
        raise ValueError("dttxml omitted serialized TF/6 Result blocks")
    if (selected_products is None or "TF" in selected_products) and tf_source:
        tf_dict = {}
        matched_tf6_pairs: set[tuple[str, str]] = set()
        phase_loss_warned = False
        for chA, info in tf_source.items():
            for i, chB in enumerate(info.channelB):
                key = (chB, chA)
                xfer_data = info.xfer[i]
                tf6_layout = tf6_layouts.get(key)
                subtype = getattr(info, "subtype_raw", None)
                if tf6_layout is not None and subtype is None:
                    raise ValueError(
                        f"Cannot authorize TF/6 phase recovery for {key!r}: "
                        "external subtype identity is missing"
                    )
                if subtype == 6:
                    if tf6_layout is None:
                        if re.fullmatch(r".+\(REF\d+\)", chA) is not None:
                            raise ValueError(
                                f"TF/6 Reference result {key!r} has no characterized "
                                "phase-preserving decoder"
                            )
                        raise ValueError(
                            f"Cannot match external TF/6 result {key!r} to a unique raw XML block"
                        )
                    external_channel_a = getattr(info, "channelA", chA)
                    if (
                        tf6_layout["channel_a"] != chA
                        or tf6_layout["channel_b"] != str(chB)
                        or external_channel_a != chA
                    ):
                        raise ValueError(
                            f"External TF/6 identity {key!r} disagrees with raw XML"
                        )
                    try:
                        external_axis = np.asarray(info.FHz)
                        external_epoch = float(info.gps_second)
                        external_data = np.asarray(xfer_data)
                    except (AttributeError, TypeError, ValueError) as exc:
                        raise ValueError(
                            f"Incomplete external TF/6 identity for {key!r}: {exc}"
                        ) from exc
                    raw_data = tf6_layout["data"]
                    if (
                        external_axis.shape != tf6_layout["frequencies"].shape
                        or not np.array_equal(external_axis, tf6_layout["frequencies"])
                        or external_epoch != tf6_layout["epoch"]
                    ):
                        raise ValueError(
                            f"External TF/6 axis or epoch for {key!r} disagrees with raw XML"
                        )
                    if np.iscomplexobj(external_data):
                        agrees = np.array_equal(external_data, raw_data, equal_nan=True)
                    else:
                        agrees = np.array_equal(
                            external_data, raw_data.real, equal_nan=True
                        )
                    if not agrees:
                        raise ValueError(
                            f"External TF/6 samples for {key!r} disagree with raw XML"
                        )
                    from gwexpy.interop._registry import ConverterRegistry

                    FrequencySeries = ConverterRegistry.get_constructor(
                        "FrequencySeries"
                    )
                    tf_dict[key] = FrequencySeries(
                        raw_data,
                        frequencies=tf6_layout["frequencies"],
                        epoch=tf6_layout["epoch"],
                        name=str(key),
                    )
                    matched_tf6_pairs.add(key)
                    continue

                # Check for potential phase loss: if TF data is real but expected complex
                # dttxml may strip imaginary part for subtype 6
                if not np.iscomplexobj(xfer_data) and not phase_loss_warned:
                    # Transfer functions should typically be complex
                    # Real-only TF may indicate phase information was lost
                    if subtype in (3, 4, 6) or subtype is None:
                        warnings.warn(
                            f"Transfer function data for {key} appears to be real-only. "
                            f"Phase information may have been lost during parsing. "
                            f"This is a known issue with dttxml subtype handling. "
                            f"If phase information is critical, consider re-exporting from DTT "
                            f"or using a different format.",
                            UserWarning,
                        )
                        phase_loss_warned = True

                tf_dict[key] = frequency_series(xfer_data, info, str(key))
        normalized["TF"] = tf_dict
        missing_tf6_pairs = set(tf6_layouts) - matched_tf6_pairs
        if missing_tf6_pairs:
            raise ValueError(
                "dttxml omitted serialized TF/6 channel pairs "
                f"{sorted(missing_tf6_pairs)!r}"
            )

    # The characterized external STF object is keyed by ChannelA and stores
    # an MxN complex64 response. Pair keys below follow serialized ChannelB
    # labels and ChannelA identity; they do not assert physical direction.
    stf_source = getattr(results, "STF", None)
    if stf_source is None and hasattr(results, "_mydict"):
        stf_source = results._mydict.get("STF")
    # Limit the extra raw XML pass to files for which dttxml exposed STF.
    # This keeps unrelated product routes on their existing path.
    stf_requested = selected_products is None or "STF" in selected_products
    stf_layouts = (
        _external_stf_layouts(str(source)) if stf_requested and stf_source else {}
    )
    if stf_layouts:
        if stf_source is None:
            raise _stf_error(
                "<file>", "dttxml did not expose the characterized STF results"
            )
        stf_dict = {}
        for channel_a, layout in stf_layouts.items():
            result_name = layout["result_name"]
            if channel_a not in stf_source:
                raise _stf_error(
                    result_name, f"missing external result key {channel_a!r}"
                )
            info = stf_source[channel_a]
            subtype = getattr(info, "subtype_raw", None)
            if subtype != layout["subtype"]:
                raise _stf_error(
                    result_name,
                    f"external subtype {subtype!r} disagrees with XML subtype {layout['subtype']}",
                )
            response = np.asarray(getattr(info, "response", None))
            expected_shape = (layout["n_rows"], layout["n_points"])
            if (
                response.dtype != np.dtype("complex64")
                or response.shape != expected_shape
            ):
                raise _stf_error(
                    result_name,
                    f"external response has dtype {response.dtype} and shape {response.shape}; "
                    f"expected complex64 {expected_shape}",
                )
            if not np.array_equal(response, layout["response"], equal_nan=True):
                raise _stf_error(
                    result_name,
                    "external response disagrees with raw complex64 stream",
                )
            if getattr(info, "channelA", None) != channel_a:
                raise _stf_error(
                    result_name, "external ChannelA identity disagrees with XML"
                )
            try:
                external_channels_b = [
                    str(channel) for channel in np.asarray(info.channelB)
                ]
                external_axis = np.asarray(info.FHz)
                external_epoch = float(info.gps_second)
            except (AttributeError, TypeError, ValueError) as exc:
                raise _stf_error(
                    result_name, f"incomplete external STF fields: {exc}"
                ) from exc
            if external_channels_b != layout["channel_b"]:
                raise _stf_error(
                    result_name,
                    "external ChannelB ordering disagrees with indexed XML labels",
                )
            if np.iscomplexobj(external_axis):
                if np.any(np.imag(external_axis) != 0):
                    raise _stf_error(result_name, "external frequency axis is complex")
                external_axis = np.real(external_axis)
            if external_axis.shape != layout["frequencies"].shape or not np.array_equal(
                external_axis, layout["frequencies"]
            ):
                raise _stf_error(
                    result_name,
                    "external frequency axis disagrees with the characterized XML axis",
                )
            if not np.isfinite(external_epoch) or external_epoch != layout["epoch"]:
                raise _stf_error(result_name, "external epoch disagrees with XML t0")
            axis = layout["frequencies"]
            axis_df = (
                float(layout["df"])
                if layout["subtype"] == 1
                else _uniform_frequency_step(axis)
                if layout["n_points"] > 1
                else None
            )
            for row, channel_b in enumerate(layout["channel_b"]):
                pair = (channel_b, channel_a)
                if pair in stf_dict:
                    raise _stf_error(result_name, f"duplicate channel pair {pair!r}")
                stf_dict[pair] = {
                    "data": response[row],
                    "frequencies": axis,
                    "f0": float(axis[0]),
                    "df": axis_df,
                    "epoch": external_epoch,
                    "unit": None,
                    "subtype": layout["subtype"],
                    "channel_a": channel_a,
                    "channels_b": layout["channel_b"],
                }
        normalized["STF"] = stf_dict

    # 6. CSD
    if (selected_products is None or "CSD" in selected_products) and hasattr(
        results, "CSD"
    ):
        csd_dict = {}
        for chA, info in results.CSD.items():
            for i, chB in enumerate(info.channelB):
                key = (chB, chA)
                csd_dict[key] = frequency_series(info.CSD[i], info, str(key))
        normalized["CSD"] = csd_dict

    return normalized


# Handle I/O registration in specialized modules (timeseries.io and frequencyseries.io)
# to avoid duplicate registration errors.
