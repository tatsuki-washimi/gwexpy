"""Operations that read and write files.

Read operations use files written by plain GWpy, which is the situation of a
user who replaces the import and keeps existing data.

A comma-separated string of GWF paths is left out on purpose: it can end the
process with a segmentation fault.
"""

from __future__ import annotations

import gzip
import io
import shutil
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from astropy import units as u
from scipy.io import wavfile

from tests.compatibility._dropin_describe import decode, describe_array
from tests.compatibility._dropin_ops_calc import GPS, noise, series
from tests.compatibility._dropin_table import (
    ByReader,
    Raises,
    Returns,
    always,
    case,
    differs,
)

# What astropy says when no format is found for a path.
_NO_FORMAT = Raises("IORegistryError", "Format could not be identified")

# GWF file names follow the frame convention, which GWpy uses to pick files.
FIRST = f"X-FIRST-{GPS}-4.gwf"
SECOND = f"X-SECOND-{GPS + 4}-4.gwf"
AFTER_GAP = f"X-GAP-{GPS + 6}-4.gwf"
DICT = f"X-DICT-{GPS}-4.gwf"


def _channel(ns: Any, name: str, start: float = GPS, seed: int = 1) -> Any:
    return series(ns, noise(400, seed), t0=start, name=name, channel=name)


def make_inputs(ns: Any, folder: Path, gwf: bool) -> None:
    """Write the shared input files with plain GWpy."""
    data = _channel(ns, "X1:A")
    data.write(folder / "a.h5", format="hdf5", path="X1:A")
    pair = ns.TimeSeriesDict()
    pair["X1:A"] = data
    pair["X1:B"] = _channel(ns, "X1:B", seed=2)
    pair.write(folder / "dict.h5", format="hdf5")
    data.write(folder / "a.csv", format="csv")
    data.write(folder / "a.txt", format="txt")
    (folder / "a.csv.gz").write_bytes(
        gzip.compress((folder / "a.csv").read_bytes(), mtime=0)
    )
    samples = (noise(400) * 1000).astype("int16")
    wavfile.write(folder / "mono.wav", 100, samples)
    data.asd(1).write(folder / "asd.h5", format="hdf5", path="asd")
    data.spectrogram(1).write(folder / "sg.h5", format="hdf5", path="sg")
    flag = ns.DataQualityFlag("X1:FLAG:1", active=[(1, 2)], known=[(0, 3)])
    flag.write(folder / "flag.h5", path="flag")
    if not gwf:
        return
    data.write(folder / FIRST, format="gwf")
    _channel(ns, "X1:A", GPS + 4, 3).write(folder / SECOND, format="gwf")
    _channel(ns, "X1:A", GPS + 6, 4).write(folder / AFTER_GAP, format="gwf")
    pair.write(folder / DICT, format="gwf")
    lines = [
        f"X X1 {GPS + 4 * index} 4 file://localhost{folder / name}\n"
        for index, name in enumerate((FIRST, SECOND))
    ]
    (folder / "two.cache").write_text("".join(lines))


def _read(filename: str, *args: Any, **kwargs: Any) -> Any:
    def operation(ns: Any, ctx: Any) -> Any:
        return ns.TimeSeries.read(ctx.inputs / filename, *args, **kwargs)

    return operation


def _register(name: str, func: Any, **options: Any) -> None:
    case(name, **options)(func)


_WINDOWS: dict[str, dict[str, Any]] = {
    "all": {},
    "window": {"start": GPS + 1, "end": GPS + 2},
    "off-grid": {"start": GPS + 1.0033, "end": GPS + 2.0071},
    "start-only": {"start": GPS + 3},
    "end-only": {"end": GPS + 1},
    "beyond-pad": {"start": GPS + 3, "end": GPS + 6, "pad": 0},
    "before-pad": {"start": GPS - 1, "end": GPS + 1, "pad": -1},
    "end-before-data": {"end": GPS - 1},
}
for _label, _window in _WINDOWS.items():
    _register(f"hdf5-{_label}", _read("a.h5", "X1:A", **_window))
    if _label in ("all", "window", "beyond-pad"):
        _register(f"csv-{_label}", _read("a.csv", **_window))
_register("hdf5-format", _read("a.h5", "X1:A", format="hdf5"))
_register("csv-gzip", _read("a.csv.gz", format="csv"))
_register("txt-format", _read("a.txt", format="txt"))
_register(
    "txt-no-format",
    _read("a.txt"),
    known="reading txt without format= raises",
    expect=_NO_FORMAT,
)


def _dict_read(filename: str, **kwargs: Any) -> Any:
    def operation(ns: Any, ctx: Any) -> Any:
        return ns.TimeSeriesDict.read(ctx.inputs / filename, **kwargs)

    return operation


_register("dict-hdf5-all", _dict_read("dict.h5"))
_register("dict-hdf5-window", _dict_read("dict.h5", start=GPS + 1, end=GPS + 2))
_register("dict-hdf5-one-name", _dict_read("dict.h5", names=["X1:B"]))
_EMPTY = describe_array(np.array([], dtype="float64"))
_register(
    "dict-hdf5-end-before-data",
    _dict_read("dict.h5", end=GPS - 1),
    known="a window ending before the data is empty, unlike GWpy's samples",
    expect=differs(
        {
            f"result[{name!r}].{field}": always(value)
            for name in ("X1:A", "X1:B")
            for field, value in (
                ("value", _EMPTY),
                ("xindex", ("quantity", "Index", _EMPTY, "s")),
            )
        }
    ),
)
_register(
    "dict-hdf5-pad-format",
    _dict_read("dict.h5", format="hdf5", start=GPS + 1, end=GPS + 6, pad=0),
)
_register(
    "dict-hdf5-pad-no-format",
    _dict_read("dict.h5", start=GPS + 1, end=GPS + 6, pad=0),
    known="pad= is not passed on when format= is omitted, so reading past the "
    "end of the data raises",
    expect=Raises("ValueError", "does not cover requested interval"),
)


@case("wav-values")
def _wav_values(ns, ctx):
    data = ns.TimeSeries.read(ctx.inputs / "mono.wav")
    return [data.value, data.t0, data.dt, data.unit]


_register(
    "wav-read",
    _read("mono.wav"),
    known="a mono WAV gets the name and channel 'channel_0'",
    expect=differs(
        {
            "result.name": always("channel_0"),
            "result.channel": always("channel_0"),
        }
    ),
)


# Values only, so that the channel name difference above cannot keep this xfail.
@case(
    "wav-window-before-data",
    known="a WAV window ending before the data is empty, unlike GWpy's samples",
    expect=Returns(lambda: [np.array([], dtype="<i2"), u.dimensionless_unscaled]),
)
def _wav_before(ns, ctx):
    data = ns.TimeSeries.read(ctx.inputs / "mono.wav", end=-1)
    return [data.value, data.unit]


@case("frequencyseries-read-hdf5")
def _frequency_read(ns, ctx):
    return ns.FrequencySeries.read(ctx.inputs / "asd.h5", "asd")


@case("spectrogram-read-hdf5")
def _spectrogram_read(ns, ctx):
    return ns.Spectrogram.read(ctx.inputs / "sg.h5", "sg")


@case(
    "spectrogram-read-bytesio",
    known="reading a Spectrogram from BytesIO raises a lock error",
    expect=Raises("CrossProcessHDF5LockError", "has no filesystem pathname"),
)
def _spectrogram_bytes(ns, ctx):
    handle = io.BytesIO((ctx.inputs / "sg.h5").read_bytes())
    return ns.Spectrogram.read(handle, "sg", format="hdf5")


@case(
    "spectrogram-read-read-only-folder",
    needs="unprivileged",
    known="reading a Spectrogram needs a lock file beside the data",
    expect=Raises("CrossProcessHDF5LockError", "provenance lock unavailable"),
)
def _spectrogram_read_only(ns, ctx):
    shutil.copy(ctx.inputs / "sg.h5", ctx.out / "sg.h5")
    ctx.out.chmod(0o500)
    try:
        return ns.Spectrogram.read(ctx.out / "sg.h5", "sg")
    finally:
        ctx.out.chmod(0o700)


@case("flag-read-hdf5")
def _flag_read(ns, ctx):
    return ns.DataQualityFlag.read(ctx.inputs / "flag.h5", "flag")


# -- GWF ----------------------------------------------------------------------


def _gwf(source: Any, **kwargs: Any) -> Any:
    def operation(ns: Any, ctx: Any) -> Any:
        if isinstance(source, list):
            paths = [ctx.inputs / name for name in source]
        else:
            paths = str(ctx.inputs / source)
        options = {"format": "gwf", **kwargs}
        if "series_class" in options:
            options["series_class"] = ns.TimeSeries
        return ns.TimeSeries.read(paths, "X1:A", **options)

    return operation


def _one_more_value(gwpy: tuple[Any, ...]) -> tuple[Any, ...]:
    """GWpy's samples followed by one pad value."""
    return describe_array(np.append(decode(gwpy), -1.0))


def _one_more_time(gwpy: tuple[Any, ...]) -> tuple[Any, ...]:
    """GWpy's coordinates followed by the time of the extra sample."""
    times = np.append(decode(gwpy[2]), 1_000_000_001.999999)
    return ("quantity", "Index", describe_array(times), "s")


def _pad_first_value(gwpy: tuple[Any, ...]) -> tuple[Any, ...]:
    """One pad value followed by GWpy's samples."""
    return describe_array(np.insert(decode(gwpy), 0, -1.0))


def _pad_first_time(gwpy: tuple[Any, ...]) -> tuple[Any, ...]:
    """The time of the extra sample followed by GWpy's coordinates."""
    times = np.insert(decode(gwpy[2]), 0, GPS + 1.0)
    return ("quantity", "Index", describe_array(times), "s")


# With an off-grid window and pad=, the readers disagree on the first sample of
# GWpy's own result, and so on the side where GWexpy adds its pad value.
_PAD_AFTER = differs({"result.value": _one_more_value, "result.xindex": _one_more_time})
_PAD_BEFORE_START = describe_array(np.float64(GPS + 1.0))
_PAD_BEFORE = differs(
    {
        "result.value": _pad_first_value,
        "result.xindex": _pad_first_time,
        "result.x0": always(("quantity", "Quantity", _PAD_BEFORE_START, "s")),
        "result.epoch": always(("epoch", _PAD_BEFORE_START)),
    }
)


def _nan_for_zero(gwpy: tuple[Any, ...]) -> tuple[Any, ...]:
    """GWpy's samples with NaN where it filled the gap with zero."""
    values = decode(gwpy)
    return describe_array(np.where(values == 0, np.nan, values))


_TWO = [FIRST, SECOND]
_GAPPED = [FIRST, AFTER_GAP]
_GWF_CASES: dict[str, tuple[Any, dict[str, Any]]] = {
    "all": (_gwf(FIRST), {}),
    "window": (_gwf(FIRST, start=GPS + 1, end=GPS + 2), {}),
    "off-grid": (
        _gwf(FIRST, start=GPS + 1, end=GPS + 2.005),
        {
            "known": "an off-grid window is reported as not covered",
            "expect": Raises("ValueError", "does not cover requested interval"),
        },
    ),
    "off-grid-pad": (
        _gwf(FIRST, start=GPS + 1.0033, end=GPS + 2.0071, pad=-1),
        {
            "known": "pad= with an off-grid window returns 101 samples, GWpy 100",
            "expect": ByReader(
                {
                    "framecpp": _PAD_AFTER,
                    "framel": _PAD_AFTER,
                    "lalframe": _PAD_BEFORE,
                }
            ),
        },
    ),
    "two-files": (_gwf(_TWO), {}),
    "two-files-across": (_gwf(_TWO, start=GPS + 3, end=GPS + 5), {}),
    "two-files-inside-first": (
        _gwf(_TWO, start=GPS + 1, end=GPS + 3),
        {
            "known": "a window inside one file of a list raises",
            # GWexpy raises with every reader, in the words of that reader.
            "expect": ByReader(
                {
                    "framecpp": Raises("ValueError", "failed to read 'X1:A' from"),
                    "framel": Raises("ValueError", "cannot read data for 'X1:A' from"),
                    "lalframe": Raises(
                        "ValueError",
                        f"cannot read data ending at {GPS + 3}, "
                        f"stream starts at {GPS + 4}",
                    ),
                }
            ),
        },
    ),
    "gap-raise": (_gwf(_GAPPED), {"gwpy_raises": "ValueError"}),
    "gap-pad": (
        _gwf(_GAPPED, gap="pad"),
        {
            "known": "gap='pad' fills NaN, GWpy fills 0",
            "expect": differs({"result.value": _nan_for_zero}),
        },
    ),
    "gap-pad-value": (_gwf(_GAPPED, gap="pad", pad=5), {}),
    "verbose": (
        _gwf(FIRST, verbose=False),
        {
            "before_reader": True,
            "known": "verbose= is rejected",
            "expect": Raises("ValueError", "keyword argument 'verbose'"),
        },
    ),
    "series-class": (
        _gwf(FIRST, series_class=None),
        {
            "before_reader": True,
            "known": "series_class= is rejected",
            "expect": Raises("ValueError", "keyword argument 'series_class'"),
        },
    ),
    "parallel-one-file": (
        _gwf(FIRST, parallel=2),
        {
            "before_reader": True,
            "known": "parallel= with a single path raises",
            "expect": Raises("_GWFParallelContractError", "require a list or tuple"),
        },
    ),
    # Without a window, GWpy 4.0.2 cannot read a LAL cache file itself.
    "cache-file-window": (
        _gwf("two.cache", start=GPS + 1, end=GPS + 3),
        {
            "known": "a windowed read of a cache file raises: its file:// URL is "
            "parsed as a file name",
            "expect": Raises("ValueError", "cannot parse file name"),
        },
    ),
}
for _label, (_operation, _options) in _GWF_CASES.items():
    _register(f"gwf-{_label}", _operation, needs="gwf", **_options)


@case(
    "gwf-empty-list",
    needs="gwf",
    before_reader=True,
    known="an empty list of files raises",
    expect=Raises("ValueError", "must be non-empty"),
)
def _gwf_empty(ns, ctx):
    return ns.TimeSeries.read([], "X1:A", format="gwf")


@case("gwf-dict", needs="gwf")
def _gwf_dict(ns, ctx):
    return ns.TimeSeriesDict.read(
        str(ctx.inputs / DICT), ["X1:A", "X1:B"], format="gwf"
    )


# -- writing ------------------------------------------------------------------


def _hdf5_content(path: Path) -> list[Any]:
    """List datasets and attributes, without the ones GWexpy adds."""
    found: list[Any] = []

    def visit(name: str, node: Any) -> None:
        attributes = sorted(
            (key, str(value))
            for key, value in node.attrs.items()
            if "gwexpy" not in key
        )
        data = node[()] if isinstance(node, h5py.Dataset) else None
        found.append([name, data, str(attributes)])

    with h5py.File(path, "r") as handle:
        handle.visititems(visit)
    return found


@case("write-hdf5")
def _write_hdf5(ns, ctx):
    path = ctx.out / "w.h5"
    _channel(ns, "X1:A").write(path, format="hdf5", path="X1:A")
    return [_hdf5_content(path), ns.TimeSeries.read(path, "X1:A")]


@case(
    "write-hdf5-write-only-handle",
    known="writing HDF5 to a handle opened with 'wb' raises",
    expect=Raises("UnsupportedOperation", "read"),
)
def _write_handle(ns, ctx):
    path = ctx.out / "w.h5"
    with path.open("wb") as handle:
        _channel(ns, "X1:A").write(handle, format="hdf5", path="X1:A")
    return ns.TimeSeries.read(path, "X1:A")


def _write_text(filename: str, **kwargs: Any) -> Any:
    def operation(ns: Any, ctx: Any) -> Any:
        _channel(ns, "X1:A").write(ctx.out / filename, **kwargs)
        return (ctx.out / filename).read_bytes()

    return operation


_register("write-csv", _write_text("w.csv", format="csv"))
_register("write-txt", _write_text("w.txt", format="txt"))
_register(
    "write-txt-no-format",
    _write_text("w.txt"),
    known="writing txt without format= raises",
    expect=_NO_FORMAT,
)


@case("write-wav")
def _write_wav(ns, ctx):
    data = series(ns, (noise(400) * 1000).astype("int16"))
    data.write(ctx.out / "w.wav")
    return (ctx.out / "w.wav").read_bytes()


@case("write-gwf", needs="gwf")
def _write_gwf(ns, ctx):
    path = str(ctx.out / "w.gwf")
    _channel(ns, "X1:A").write(path, format="gwf")
    return ns.TimeSeries.read(path, "X1:A", format="gwf")


@case(
    "write-gwf-no-format",
    needs="gwf",
    before_reader=True,
    known="writing gwf without format= raises",
    expect=_NO_FORMAT,
)
def _write_gwf_auto(ns, ctx):
    path = str(ctx.out / "w.gwf")
    _channel(ns, "X1:A").write(path)
    return ns.TimeSeries.read(path, "X1:A", format="gwf")


@case("write-dict-hdf5")
def _write_dict(ns, ctx):
    data = ns.TimeSeriesDict()
    data["X1:A"] = _channel(ns, "X1:A")
    data["X1:B"] = _channel(ns, "X1:B", seed=2)
    path = ctx.out / "w.h5"
    data.write(path)
    return [_hdf5_content(path), ns.TimeSeriesDict.read(path)]


@case("write-frequencyseries-hdf5")
def _write_frequency(ns, ctx):
    path = ctx.out / "w.h5"
    _channel(ns, "X1:A").asd(1).write(path, path="asd")
    return ns.FrequencySeries.read(path, "asd")


@case(
    "write-frequencyseries-txt-no-format",
    known="writing a spectrum to txt without format= raises",
    expect=_NO_FORMAT,
)
def _write_frequency_txt(ns, ctx):
    path = ctx.out / "w.txt"
    _channel(ns, "X1:A").asd(1).write(path)
    return path.read_bytes()


@case("write-spectrogram-hdf5")
def _write_spectrogram(ns, ctx):
    path = ctx.out / "w.h5"
    _channel(ns, "X1:A").spectrogram(1).write(path, path="sg")
    return ns.Spectrogram.read(path, "sg")


@case(
    "write-spectrogram-csv-no-format",
    known="writing a spectrogram to csv without format= raises",
    expect=_NO_FORMAT,
)
def _write_spectrogram_csv(ns, ctx):
    path = ctx.out / "w.csv"
    _channel(ns, "X1:A").spectrogram(1).write(path)
    return path.read_bytes()
