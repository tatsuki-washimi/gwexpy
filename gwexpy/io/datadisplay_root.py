"""Decoder for Virgo dataDisplay ROOT outputs (``format="root.datadisplay"``).

dataDisplay stores its plots in two layouts:

* **canvas** (form B): a ``TCanvas`` (normally ``gDDCanvas``) whose pads hold
  ``VDyPlot`` (a ``TH1F`` subclass) and ``VDyPlot2`` (a ``TH2F`` subclass)
  objects.  The files carry no StreamerInfo for these two classes, so neither
  PyROOT nor uproot can read them directly.
* **histogram** (form A): plain ``TH1F``/``TH2F`` copies written as top-level
  keys named ``<plot>_<integer UTC second>``.

For form B this module locates each ``VDyPlot``/``VDyPlot2`` object by its ROOT
class tag (or class reference) inside the decompressed canvas payload,
validates the surrounding byte counts and versions, and reads the ``TH1F``/
``TH2F`` base with the model uproot builds from the file's own StreamerInfo.
The own members ``mTimeString`` and ``mTimeUTC`` are then read directly.

This module is a clean-room implementation based on the observed on-disk
layout. It contains no dataDisplay source code.

The decoder returns stored values and axes unchanged. It does not resample,
add DC bins, or renormalize spectra. Unit labels are taken from the axis
titles. Plots whose normalization cannot be confirmed from the file are
rejected by default (see :func:`plot_value_unit`).
"""

from __future__ import annotations

import re
import struct
import warnings
from dataclasses import dataclass
from os import PathLike, fspath
from typing import Any

import numpy as np

__all__ = [
    "DATADISPLAY_FORMAT",
    "DataDisplayAxis",
    "BIN_RMS_ASSUMPTION",
    "DataDisplayPlot",
    "bin_rms_to_asd",
    "is_unverified_normalization",
    "plot_gps",
    "plot_value_unit",
    "read_datadisplay_plots",
    "select_plots",
]

DATADISPLAY_FORMAT = "root.datadisplay"
SUPPORTED_PLOT_TYPES = ("TIME", "FFT", "FFTTIME")

_K_BYTECOUNT_MASK = 0x40000000
_K_CLASS_MASK = 0x80000000
_K_NEW_CLASSTAG = 0xFFFFFFFF
_K_MAP_OFFSET = 2
_SUPPORTED_VDYPLOT_VERSIONS = (1,)
_CLASS_BASES = {"VDyPlot": "TH1F", "VDyPlot2": "TH2F"}
# RA_FileWrite appends "_%d" of the UTC second; require at least 9 digits
# (after 1973) so that short numeric suffixes are not mistaken for a time.
_FORM_A_NAME = re.compile(r"^(?P<plot>.+)_(?P<utc>\d{9,})$")
_GPS_IN_TIME_STRING = re.compile(r"^\s*(?P<gps>\d+(?:\.\d*)?)\s")
# Tolerance between the GPS value printed in mTimeString (2 or 4 decimals) and
# the GPS value derived from mTimeUTC.
_TIME_STRING_TOLERANCE = 0.0051
_INSTALL_HINT = (
    "uproot is required for format='root.datadisplay'. "
    "Install it with: pip install gwexpy[root]"
)


class DataDisplayFormatError(ValueError):
    """Raised when a candidate object does not have the expected layout."""


@dataclass(frozen=True)
class DataDisplayAxis:
    """One stored histogram axis (bin edges are exactly as written)."""

    nbins: int
    low: float
    high: float
    edges: np.ndarray | None
    title: str

    @property
    def is_regular(self) -> bool:
        """Return True when the axis has no explicit variable bin edges."""
        return self.edges is None

    @property
    def width(self) -> float:
        """Bin width of a regular axis."""
        return (self.high - self.low) / self.nbins

    def bin_edges(self) -> np.ndarray:
        """Return the stored bin edges (``nbins + 1`` values)."""
        if self.edges is not None:
            return np.asarray(self.edges, dtype=float)
        return np.linspace(self.low, self.high, self.nbins + 1)

    def bin_centers(self) -> np.ndarray:
        """Return the bin centers computed from the stored edges."""
        edges = self.bin_edges()
        return 0.5 * (edges[:-1] + edges[1:])


@dataclass(frozen=True)
class DataDisplayPlot:
    """One decoded dataDisplay plot."""

    name: str
    title: str
    channel: str | None
    plot_type: str | None
    storage: str
    root_class: str
    values: np.ndarray
    x: DataDisplayAxis
    y: DataDisplayAxis | None
    value_label: str
    time_utc: float | None
    time_string: str | None


def _require_uproot():
    try:
        import uproot
    except (ImportError, ModuleNotFoundError) as exc:
        raise ImportError(_INSTALL_HINT) from exc
    return uproot


def _split_title(title: str) -> tuple[str | None, str | None]:
    """Split ``<channel>__<PLOTTYPE>`` (dataDisplay's own convention)."""
    if "__" not in title:
        return None, None
    channel, plot_type = title.rsplit("__", 1)
    if not channel or not plot_type:
        return None, None
    return channel, plot_type


def _axis(model: Any) -> DataDisplayAxis:
    edges = np.asarray(model.member("fXbins"), dtype=float)
    return DataDisplayAxis(
        nbins=int(model.member("fNbins")),
        low=float(model.member("fXmin")),
        high=float(model.member("fXmax")),
        edges=edges.copy() if edges.size else None,
        title=str(model.member("fTitle")),
    )


def _plot_from_hist(hist, *, name, storage, root_class, time_utc, time_string):
    title = str(hist.member("fTitle"))
    channel, plot_type = _split_title(title)
    two_d = root_class in ("TH2F", "VDyPlot2")
    values = np.array(hist.values(flow=False), copy=True)
    x = _axis(hist.member("fXaxis"))
    y_axis = _axis(hist.member("fYaxis"))
    y: DataDisplayAxis | None
    expected: tuple[int, ...]
    if two_d:
        value_label = str(hist.member("fZaxis").member("fTitle"))
        expected = (x.nbins, y_axis.nbins)
        y = y_axis
    else:
        value_label = y_axis.title
        expected = (x.nbins,)
        y = None
    if values.shape != expected:
        raise DataDisplayFormatError(
            f"plot {name!r}: value array shape {values.shape} does not match "
            f"the axis bin counts {expected}"
        )
    return DataDisplayPlot(
        name=name,
        title=title,
        channel=channel,
        plot_type=plot_type,
        storage=storage,
        root_class=root_class,
        values=values,
        x=x,
        y=y,
        value_label=value_label,
        time_utc=time_utc,
        time_string=time_string,
    )


# -- form B (canvas) ---------------------------------------------------------


def _u32(raw: bytes, pos: int) -> int:
    if pos < 0 or pos + 4 > len(raw):
        raise DataDisplayFormatError(f"read past end of buffer at offset {pos}")
    return struct.unpack(">I", raw[pos : pos + 4])[0]


def _candidates(raw: bytes, keylen: int) -> list[tuple[int, int, str]]:
    """Return ``(tag_start, tag_length, class_name)`` for every class marker."""
    found = []
    for cname in _CLASS_BASES:
        tag = struct.pack(">I", _K_NEW_CLASSTAG) + cname.encode() + b"\x00"
        pos = raw.find(tag)
        while pos >= 0:
            found.append((pos, len(tag), cname))
            ref = struct.pack(">I", _K_CLASS_MASK | (pos + keylen + _K_MAP_OFFSET))
            rpos = raw.find(ref)
            while rpos >= 0:
                found.append((rpos, 4, cname))
                rpos = raw.find(ref, rpos + 1)
            pos = raw.find(tag, pos + 1)
    return sorted(found)


def _read_tstring(raw: bytes, pos: int, end: int) -> tuple[str, int]:
    if pos >= end:
        raise DataDisplayFormatError("TString runs past the object end")
    length = raw[pos]
    pos += 1
    if length == 255:
        length = struct.unpack(">i", raw[pos : pos + 4])[0]
        pos += 4
    if length < 0 or pos + length > end:
        raise DataDisplayFormatError("TString runs past the object end")
    return raw[pos : pos + length].decode("latin-1"), pos + length


def _object_end(raw: bytes, tag_start: int, tag_len: int) -> int | None:
    """Return the object end if the byte counts around a class marker agree.

    A class marker whose surrounding byte counts do not agree is a coincidental
    byte match (for example inside histogram contents), not an object.
    """
    if tag_start < 4 or tag_start + tag_len + 4 > len(raw):
        return None
    outer = _u32(raw, tag_start - 4)
    inner = _u32(raw, tag_start + tag_len)
    if not (outer & _K_BYTECOUNT_MASK and inner & _K_BYTECOUNT_MASK):
        return None
    inner_count = inner & ~_K_BYTECOUNT_MASK
    if (outer & ~_K_BYTECOUNT_MASK) != tag_len + 4 + inner_count:
        return None
    end = tag_start + tag_len + 4 + inner_count
    return end if end <= len(raw) else None


def _decode_canvas_object(file, chunk, key, raw, tag_start, tag_len, cname, end):
    """Validate and decode one VDyPlot/VDyPlot2 object (``end`` from header)."""
    from uproot.source.cursor import Cursor

    keylen = key.fKeylen
    start = tag_start + tag_len
    version = struct.unpack(">H", raw[start + 4 : start + 6])[0]
    if version not in _SUPPORTED_VDYPLOT_VERSIONS:
        raise DataDisplayFormatError(f"unsupported {cname} class version {version}")

    body = start + 6
    base_word = _u32(raw, body)
    if not base_word & _K_BYTECOUNT_MASK:
        raise DataDisplayFormatError("missing base-class byte count")
    base_end = body + 4 + (base_word & ~_K_BYTECOUNT_MASK)
    if base_end > end:
        raise DataDisplayFormatError("base class runs past the object end")
    base_version = struct.unpack(">H", raw[body + 4 : body + 6])[0]
    base_name = _CLASS_BASES[cname]
    try:
        model = file.class_named(base_name, base_version)
    except (KeyError, ValueError, TypeError, AttributeError) as exc:
        raise DataDisplayFormatError(
            f"no StreamerInfo for {base_name} version {base_version}"
        ) from exc
    cursor = Cursor(body, origin=-keylen)
    context = {"breadcrumbs": (), "TKey": key}
    hist = model.read(chunk, cursor, context, file, file, None)
    if cursor.index != base_end:
        raise DataDisplayFormatError(
            f"{base_name} base ended at {cursor.index}, expected {base_end}"
        )

    pos = base_end + 4  # mTimeFlag
    time_string, pos = _read_tstring(raw, pos, end)
    pave = _u32(raw, pos)  # mTimePave: null, object reference, or new object
    pos += 4 + (pave & ~_K_BYTECOUNT_MASK if pave & _K_BYTECOUNT_MASK else 0)
    if pos + 8 > end:
        raise DataDisplayFormatError("mTimeUTC runs past the object end")
    time_utc = struct.unpack(">d", raw[pos : pos + 8])[0]
    if not np.isfinite(time_utc):
        raise DataDisplayFormatError("mTimeUTC is not finite")

    plot = _plot_from_hist(
        hist,
        name=str(hist.member("fName")),
        storage="canvas",
        root_class=cname,
        time_utc=time_utc if time_utc > 0 else None,
        time_string=time_string or None,
    )
    return plot


def _decode_canvas(file, key) -> list[DataDisplayPlot]:
    chunk, _ = key.get_uncompressed_chunk_cursor()
    raw = bytes(chunk.raw_data)
    plots: list[DataDisplayPlot] = []
    last_end = -1
    for tag_start, tag_len, cname in _candidates(raw, key.fKeylen):
        if tag_start < last_end:
            continue  # inside an object already decoded: data bytes
        end = _object_end(raw, tag_start, tag_len)
        if end is None:
            continue  # coincidental byte match, not an object header
        plots.append(
            _decode_canvas_object(file, chunk, key, raw, tag_start, tag_len, cname, end)
        )
        last_end = end
    return plots


# -- form A (plain histograms) -----------------------------------------------


def _decode_histogram(key, obj, classname: str) -> DataDisplayPlot:
    name = str(key.fName)
    match = _FORM_A_NAME.match(name)
    time_utc = float(match.group("utc")) if match else None
    return _plot_from_hist(
        obj,
        name=name,
        storage="histogram",
        root_class=classname,
        time_utc=time_utc,
        time_string=None,
    )


# -- public API ----------------------------------------------------------------


def _source_path(source) -> str:
    if hasattr(source, "name") and not isinstance(source, (str, PathLike)):
        source = source.name
    if not isinstance(source, (str, PathLike)):
        raise TypeError(
            "format='root.datadisplay' reads one file path; "
            f"got {type(source).__name__}"
        )
    return fspath(source)


def read_datadisplay_plots(source) -> list[DataDisplayPlot]:
    """Decode every dataDisplay plot stored in a ROOT file.

    Parameters
    ----------
    source : str or path-like
        Path to a ROOT file written by dataDisplay.

    Returns
    -------
    list of DataDisplayPlot
        All ``VDyPlot``/``VDyPlot2`` objects found in ``TCanvas`` keys
        (form B) and all top-level ``TH1F``/``TH2F`` keys (form A), in file
        order.

    Raises
    ------
    ImportError
        If uproot is not installed.
    ValueError
        If a located object does not have the expected structure.

    """
    uproot = _require_uproot()
    path = _source_path(source)
    plots: list[DataDisplayPlot] = []
    with uproot.open(path) as rfile:
        for keyname, classname in rfile.classnames(recursive=False).items():
            key = rfile.key(keyname)
            if classname == "TCanvas":
                plots.extend(_decode_canvas(rfile.file, key))
            elif classname in ("TH1F", "TH2F"):
                plots.append(_decode_histogram(key, rfile[keyname], classname))
    return plots


def select_plots(
    plots: list[DataDisplayPlot],
    plot_type: str,
    *,
    channels=None,
    key: str = "channel",
) -> dict[str, DataDisplayPlot]:
    """Select plots of one type and key them without overwriting.

    Parameters
    ----------
    plots : list of DataDisplayPlot
        Output of :func:`read_datadisplay_plots`.
    plot_type : {"TIME", "FFT", "FFTTIME"}
        dataDisplay plot type taken from the ``<channel>__<TYPE>`` title.
    channels : iterable of str, optional
        Keep only these channels (or histogram names when ``key="name"``).
    key : {"channel", "name"}
        Dictionary key: the channel name from the plot title, or the stored
        histogram name (unique within a file).

    Raises
    ------
    ValueError
        If two selected plots would share one key.

    """
    if plot_type not in SUPPORTED_PLOT_TYPES:
        raise ValueError(f"unsupported dataDisplay plot type {plot_type!r}")
    if key not in ("channel", "name"):
        raise ValueError("key must be 'channel' or 'name'")
    wanted = None if channels is None else set(channels)
    selected: dict[str, DataDisplayPlot] = {}
    for plot in plots:
        if plot.plot_type != plot_type:
            continue
        label = plot.channel if key == "channel" else plot.name
        if label is None:
            continue
        if wanted is not None and label not in wanted:
            continue
        if label in selected:
            raise ValueError(
                f"root.datadisplay: several {plot_type} plots share the key "
                f"{label!r} (histograms {selected[label].name!r} and "
                f"{plot.name!r}); read with key='name' to keep both"
            )
        selected[label] = plot
    if wanted is not None:
        missing = sorted(wanted - set(selected))
        if missing:
            warnings.warn(
                f"Requested root.datadisplay {plot_type} plots not found: {missing}",
                UserWarning,
                stacklevel=3,
            )
    return selected


def plot_gps(plot: DataDisplayPlot) -> float:
    """Return the GPS time of the plot origin stored by dataDisplay.

    ``mTimeUTC`` (Unix seconds) is converted to GPS. For form B the result is
    checked against the GPS value printed at the start of ``mTimeString``.
    For form A dataDisplay keeps only the integer UTC second in the key name,
    so the fractional part of the origin is lost and a warning is issued.
    """
    from astropy.time import Time

    if plot.time_utc is None:
        raise ValueError(
            f"root.datadisplay: plot {plot.name!r} carries no time origin "
            "(form A histograms need a '<name>_<UTC second>' key name)"
        )
    gps = float(Time(plot.time_utc, format="unix", scale="utc").gps)
    if plot.storage == "histogram":
        warnings.warn(
            f"root.datadisplay: plot {plot.name!r} is a plain histogram copy; "
            "dataDisplay truncated its time origin to the integer UTC second",
            UserWarning,
            stacklevel=3,
        )
        return gps
    match = _GPS_IN_TIME_STRING.match(plot.time_string or "")
    if match is not None:
        printed = float(match.group("gps"))
        if abs(printed - gps) > _TIME_STRING_TOLERANCE:
            raise ValueError(
                f"root.datadisplay: plot {plot.name!r} has inconsistent time "
                f"metadata (mTimeUTC gives GPS {gps:.4f}, mTimeString prints "
                f"{printed})"
            )
    return gps


def is_unverified_normalization(plot: DataDisplayPlot) -> bool:
    """Return True for spectral values labelled ``<unit>/Hz`` (``hertz`` mode)."""
    label = plot.value_label.strip()
    return (
        plot.plot_type in ("FFT", "FFTTIME")
        and re.search(r"/\s*Hz\s*$", label) is not None
        and "sqrt" not in label
    )


BIN_RMS_ASSUMPTION = (
    "values labelled '<unit>/Hz' are assumed to be RMS amplitudes per frequency "
    "bin (ASD x sqrt(df)); this was checked on one real sample only and is not "
    "confirmed from the dataDisplay or Frv source"
)


def bin_rms_to_asd(plot: DataDisplayPlot) -> tuple[np.ndarray, dict[str, Any]]:
    """Convert ``<unit>/Hz``-labelled FFT values to an ASD by dividing by sqrt(df).

    This is an explicit, assumption-based conversion (see
    :data:`BIN_RMS_ASSUMPTION`): the stored values are taken to be the RMS
    amplitude per frequency bin, so ``ASD = value / sqrt(df)`` with ``df`` the
    stored bin width. The result is float64; no other correction (window,
    one-sided factor, averaging) is applied.

    Returns
    -------
    values : numpy.ndarray
        Converted values in ``<unit>/sqrt(Hz)``.
    info : dict
        Provenance of the conversion: kind, assumption, original unit label,
        ``df_hz`` and ``divisor`` (``sqrt(df)``).

    """
    if plot.plot_type != "FFT" or not plot.x.is_regular:
        raise ValueError(
            f"root.datadisplay: plot {plot.name!r} cannot be converted: only "
            "FFT plots with a regular frequency axis support "
            "assume_bin_rms_amplitude"
        )
    df = float(plot.x.width)
    divisor = float(np.sqrt(df))
    values = np.asarray(plot.values, dtype=np.float64) / divisor
    info = {
        "kind": "divide_by_sqrt_df",
        "assumption": BIN_RMS_ASSUMPTION,
        "original_unit_label": plot.value_label,
        "df_hz": df,
        "divisor": divisor,
    }
    return values, info


def plot_value_unit(
    plot: DataDisplayPlot,
    *,
    allow_unverified_normalization=False,
    assume_bin_rms_amplitude=False,
):
    """Return the unit of the stored values from the value-axis title.

    Rules (no conversion between ASD and PSD is ever applied):

    * ``dB`` labels are rejected: the values are logarithmic.
    * ``Normalized by median`` (median-normalized spectrograms) is rejected.
    * Spectral values labelled ``<unit>/Hz`` are rejected unless
      ``allow_unverified_normalization=True``. dataDisplay writes this label
      when its ``hertz`` option is on, and the normalization of that mode is
      not confirmed. With the flag the stored numbers and the label are kept
      unchanged and a warning is issued.
    * With ``assume_bin_rms_amplitude=True`` a ``<unit>/Hz`` label is instead
      interpreted under :data:`BIN_RMS_ASSUMPTION` and the returned unit is
      ``<unit>/sqrt(Hz)``; the caller must convert the values with
      :func:`bin_rms_to_asd`. The two flags are mutually exclusive.
    * ``no_units`` (dataDisplay's marker for a channel without units) maps to
      a dimensionless numerator.
    """
    import astropy.units as u
    from gwpy.detector.units import parse_unit

    if allow_unverified_normalization and assume_bin_rms_amplitude:
        raise ValueError(
            "allow_unverified_normalization and assume_bin_rms_amplitude are "
            "mutually exclusive: keep the stored label, or convert under the "
            "bin-RMS assumption"
        )

    label = plot.value_label.strip()
    # dB, dBm, dBV, ... in any case: logarithmic values.
    if re.search(r"(?i)(?<![a-z])db[a-z]{0,2}(?![a-z])", label):
        raise ValueError(
            f"root.datadisplay: plot {plot.name!r} is in dB ({label!r}); "
            "reading dB plots as linear data is not supported"
        )
    if label.lower().startswith("normalized"):
        raise ValueError(
            f"root.datadisplay: plot {plot.name!r} is normalized by its median "
            f"spectrum ({label!r}); this mode is not supported"
        )
    unverified = is_unverified_normalization(plot)
    if unverified and not assume_bin_rms_amplitude:
        if not allow_unverified_normalization:
            raise ValueError(
                f"root.datadisplay: plot {plot.name!r} is labelled {label!r}. "
                "dataDisplay uses this label for its 'hertz' mode, whose "
                "normalization is not confirmed. Pass "
                "allow_unverified_normalization=True to keep the stored "
                "values and label unchanged, or assume_bin_rms_amplitude=True "
                "to convert them to an ASD under the bin-RMS assumption"
            )
        warnings.warn(
            f"root.datadisplay: plot {plot.name!r} keeps the stored values and "
            f"the label {label!r}; their normalization is not verified",
            UserWarning,
            stacklevel=3,
        )
    if not label:
        return parse_unit("")
    expression = re.sub(r"(?<![A-Za-z_])no_units(?![A-Za-z_])", "1", label)
    unit = parse_unit(expression, parse_strict="warn")
    if unverified and assume_bin_rms_amplitude:
        unit = unit * u.Hz**0.5  # <unit>/Hz -> <unit>/sqrt(Hz)
    return unit
