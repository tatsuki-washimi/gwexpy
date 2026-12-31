"""Synthetic dataDisplay ROOT files for ``root.datadisplay`` tests.

The files are generated from scratch with uproot and contain no Virgo bytes.

* Form A follows dataDisplay's ``RA_FileWrite``: plain ``TH1F``/``TH2F``
  copies whose key name is ``<plot>_<integer UTC second>`` and whose titles
  are kept unchanged.
* Form B reproduces the observed canvas layout: a ``TCanvas`` key whose
  payload holds ``VDyPlot``/``VDyPlot2`` objects (class version 1) streamed as
  ``[byte count][class tag or reference][byte count|version][TH1F/TH2F]``
  followed by ``mTimeFlag``, ``mTimeString``, ``mTimePave`` and ``mTimeUTC``.
  As in real files, no StreamerInfo is written for the two classes. The
  canvas header itself is replaced by filler bytes, because the reader only
  relies on the plot objects.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np
import uproot
from uproot.writing.identify import to_TAxis, to_TH1x, to_TH2x

BYTECOUNT = 0x40000000
CLASS_MASK = 0x80000000
NEW_CLASSTAG = 0xFFFFFFFF
UNIX_TO_GPS = 315964800 - 18  # valid for 2017-2026 (18 leap seconds)


@dataclass
class Plot:
    """One synthetic plot."""

    title: str
    values: np.ndarray
    x: tuple[int, float, float]
    value_label: str = ""
    y: tuple[int, float, float] | None = None
    name: str = "dy1"
    time_utc: float = 1795797659.0
    time_string: str | None = None
    x_edges: np.ndarray | None = None
    version: int = 1
    extra: dict = field(default_factory=dict)

    @property
    def gps(self) -> float:
        return self.time_utc - UNIX_TO_GPS

    def default_time_string(self) -> str:
        return f"{self.gps:13.4f} Nov27 2026 16:40:59 UTC"


def _axis(name, title, spec, edges=None):
    nbins, low, high = spec
    return to_TAxis(
        fName=name,
        fTitle=title,
        fNbins=nbins,
        fXmin=low,
        fXmax=high,
        fXbins=None if edges is None else np.asarray(edges, dtype=">f8"),
    )


def _hist(plot: Plot, name: str):
    values = np.asarray(plot.values, dtype=np.float32)
    total = float(values.sum())
    if plot.y is None:
        data = np.zeros(values.size + 2, dtype=">f4")
        data[1:-1] = values
        return to_TH1x(
            fName=name,
            fTitle=plot.title,
            data=data,
            fEntries=float(values.size),
            fTsumw=total,
            fTsumw2=float((values**2).sum()),
            fTsumwx=0.0,
            fTsumwx2=0.0,
            fSumw2=None,
            fXaxis=_axis("xaxis", "", plot.x, plot.x_edges),
            fYaxis=_axis("yaxis", plot.value_label, (1, 0.0, 1.0)),
        )
    nx, ny = values.shape
    full = np.zeros((nx + 2, ny + 2), dtype=">f4")
    full[1:-1, 1:-1] = values
    return to_TH2x(
        fName=name,
        fTitle=plot.title,
        data=full.T.ravel(),
        fEntries=float(values.size),
        fTsumw=total,
        fTsumw2=float((values**2).sum()),
        fTsumwx=0.0,
        fTsumwx2=0.0,
        fTsumwy=0.0,
        fTsumwy2=0.0,
        fTsumwxy=0.0,
        fSumw2=None,
        fXaxis=_axis("xaxis", "", plot.x, plot.x_edges),
        fYaxis=_axis("yaxis", "Hz", plot.y),
        fZaxis=_axis("zaxis", plot.value_label, (1, 0.0, 1.0)),
    )


def _tstring(text: str) -> bytes:
    raw = text.encode("latin-1")
    if len(raw) < 255:
        return bytes([len(raw)]) + raw
    return b"\xff" + struct.pack(">i", len(raw)) + raw


def _object_body(plot: Plot) -> bytes:
    base = _hist(plot, plot.name).serialize(name=plot.name)
    time_string = plot.time_string
    if time_string is None:
        time_string = plot.default_time_string()
    own = (
        struct.pack(">i", 1)  # mTimeFlag
        + _tstring(time_string)
        + struct.pack(">I", 0)  # mTimePave: null pointer
        + struct.pack(">d", plot.time_utc)
        + struct.pack(">4d", 0.02, 0.01, 0.98, 0.13)  # mTimeX1..Y2
        + struct.pack(">i", 0)  # empty mIndicator
    )
    payload = struct.pack(">H", plot.version) + base + own
    return struct.pack(">I", BYTECOUNT | len(payload)) + payload


def _canvas_payload(plots: list[Plot], keylen: int, plant_ref: bool) -> bytes:
    out = bytearray(b"\x00" * 64)
    if plant_ref:
        # 12 filler bytes that contain exactly the class reference the first
        # VDyPlot will receive (its tag starts at 64 + 12 + 4 = 80), but with no
        # valid byte counts around it.
        ref = struct.pack(">I", CLASS_MASK | (80 + keylen + 2))
        out += b"\x00" * 4 + ref + b"\x00" * 4
    tags: dict[str, int] = {}
    for plot in plots:
        cname = "VDyPlot" if plot.y is None else "VDyPlot2"
        if cname in tags:
            tag = struct.pack(">I", CLASS_MASK | (tags[cname] + keylen + 2))
        else:
            tags[cname] = len(out) + 4
            tag = struct.pack(">I", NEW_CLASSTAG) + cname.encode() + b"\x00"
        body = _object_body(plot)
        out += struct.pack(">I", BYTECOUNT | (len(tag) + len(body)))
        out += tag + body
        out += b"\x00" * 16  # stand-in for the pad's other primitives
    return bytes(out)


def write_canvas_file(path, plots: list[Plot], *, plant_ref: bool = False) -> None:
    """Write a form B (canvas) file holding ``plots``."""
    with uproot.recreate(path) as rfile:
        # Writing one TH1F and one TH2F stores their StreamerInfo, exactly the
        # classes real dataDisplay files describe; the seeds are then removed.
        rfile["seed1"] = _hist(Plot("seed", np.zeros(2), (2, 0.0, 1.0)), "seed1")
        rfile["seed2"] = _hist(
            Plot("seed", np.zeros((2, 2)), (2, 0.0, 1.0), y=(2, 0.0, 1.0)), "seed2"
        )
        del rfile["seed1"]
        del rfile["seed2"]
        name, title, classname = "gDDCanvas", "gDDCanvas", "TCanvas"
        keylen = uproot.reading._key_format_small.size + sum(
            1 + len(text) for text in (classname, name, title)
        )
        payload = _canvas_payload(plots, keylen, plant_ref)
        rfile._cascading.add_object(
            rfile._file.sink, classname, name, title, payload, len(payload)
        )
    with uproot.open(path) as check:  # guard the keylen assumption above
        assert check.key("gDDCanvas").fKeylen == keylen


def write_histogram_file(path, plots: list[Plot], *, suffix: bool = True) -> None:
    """Write a form A file: ``TH1F``/``TH2F`` keys named like ``RA_FileWrite``."""
    with uproot.recreate(path) as rfile:
        for plot in plots:
            name = f"{plot.name}_{int(plot.time_utc)}" if suffix else plot.name
            rfile[name] = _hist(plot, name)
