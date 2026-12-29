"""FrameL copies array memory as is, so GWexpy has to hand it a plain array."""

from __future__ import annotations

import os
import subprocess
import sys
from inspect import Parameter, signature
from pathlib import Path

import numpy as np
import pytest
from gwpy.io.registry import default_registry

import gwexpy
from gwexpy.timeseries import TimeSeries, TimeSeriesDict

framel = pytest.importorskip("framel")

T0 = 1300000000
FS = 64.0
N = 256

SUPPORTED = (
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float32",
    "float64",
    "complex64",
    "complex128",
)


def _series(data, name="X1:A"):
    """Zero-copy series, so that the layout of ``data`` reaches the writer."""
    return TimeSeries(
        data, t0=T0, sample_rate=FS, name=name, channel=name, unit="V", copy=False
    )


def _ramp(dtype="f8"):
    return (np.arange(N) % 100 + 1).astype(dtype)


def _strided(dtype="f8"):
    wide = np.zeros(2 * N, dtype)
    wide[::2] = _ramp(dtype)
    return wide[::2]


def _column():
    wide = np.zeros((N, 3))
    wide[:, 1] = _ramp()
    return wide[:, 1]


def _read_only(array):
    array.flags.writeable = False
    return array


LAYOUTS = {
    "strided": _strided,
    "column": _column,
    "big-endian": lambda: _ramp(">f8"),
    "big-endian-int32": lambda: _ramp(">i4"),
    "reversed": lambda: _ramp()[::-1],
    "complex-real": lambda: (_ramp() * (1 + 2j)).real,
    "complex-strided": lambda: _strided("c16"),
    "big-endian-complex": lambda: (_ramp() * (1 + 2j)).astype(">c8"),
    "read-only-strided": lambda: _read_only(_strided()),
    "read-only-big-endian": lambda: np.frombuffer(_ramp(">f8").tobytes(), ">f8"),
}

DTYPE_LAYOUTS = {
    "strided": _strided,
    "swapped": lambda dtype: _ramp(np.dtype(dtype).newbyteorder("S")),
    "reversed": lambda dtype: _ramp(dtype)[::-1],
}

ENTRIES = {
    "TimeSeries.write": lambda s, p: s.write(p, format="gwf"),
    "TimeSeriesDict.write": lambda s, p: TimeSeriesDict({s.name: s}).write(
        p, format="gwf"
    ),
    "registry.write(series)": lambda s, p: default_registry.write(s, p, format="gwf"),
    "registry.write(dict)": lambda s, p: default_registry.write(
        TimeSeriesDict({s.name: s}), p, format="gwf"
    ),
}


def _native(array):
    return np.array(array, dtype=array.dtype.newbyteorder("="))


def _check_file(path, want, name="X1:A"):
    out = TimeSeries.read(path, name, format="gwf.framel")
    assert out.dtype == want.dtype
    assert out.t0.value == T0
    assert out.dt.value == 1 / FS
    np.testing.assert_array_equal(out.value, want)


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_values_survive_any_layout(tmp_path, layout, entry):
    series = _series(LAYOUTS[layout]())
    want = _native(series.value)
    path = tmp_path / "out.gwf"

    ENTRIES[entry](series, path)

    _check_file(path, want)


@pytest.mark.parametrize("layout", DTYPE_LAYOUTS)
@pytest.mark.parametrize("dtype", SUPPORTED)
def test_every_supported_dtype(tmp_path, dtype, layout):
    series = _series(DTYPE_LAYOUTS[layout](dtype))
    want = _native(series.value)
    path = tmp_path / "out.gwf"

    series.write(path, format="gwf")

    _check_file(path, want)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"format": "gwf.framel"},
        {"format": "framel"},
        {"format": "frame"},
        {"format": "gwf", "backend": "FrameL"},
        {"format": "gwf.lalframe", "backend": "FrameL"},
    ],
)
def test_every_route_to_framel(tmp_path, kwargs):
    series = _series(_strided())
    path = tmp_path / "out.gwf"

    series.write(path, **kwargs)

    _check_file(path, _ramp())


def _positional(backend):
    """Writer arguments up to ``backend``, which GWpy releases place differently."""
    from gwpy.timeseries.io.gwf import core

    parameters = list(signature(core.write_timeseries).parameters.values())[2:]
    names = [p.name for p in parameters if p.kind is Parameter.POSITIONAL_OR_KEYWORD]
    args = [0 if name == "run" else None for name in names]
    args[names.index("backend")] = backend
    return args


def test_backend_passed_by_position(tmp_path):
    path = tmp_path / "out.gwf"

    _series(_strided()).write(path, *_positional("FrameL"), format="gwf")

    _check_file(path, _ramp())


def test_other_backend_passed_by_position(tmp_path):
    """``int8`` is refused only if the wrapper takes this for a FrameL write."""
    pytest.importorskip("lalframe")

    with pytest.raises(ValueError, match="LAL type"):
        _series(_ramp("int8")).write(
            tmp_path / "out.gwf", *_positional("LALFrame"), format="gwf"
        )


def test_cropped_write_of_strided_series(tmp_path):
    path = tmp_path / "out.gwf"

    _series(_strided()).write(path, format="gwf", start=T0 + 1, end=T0 + 3)

    out = TimeSeries.read(path, "X1:A", format="gwf")
    np.testing.assert_array_equal(out.value, _ramp()[64:192])


def test_filtered_series(tmp_path):
    """``bandpass`` returns a reversed view (negative stride)."""
    noise = np.random.default_rng(1).normal(size=1024)
    series = TimeSeries(noise, t0=T0, sample_rate=256, name="X1:A").bandpass(10, 50)
    want = np.array(series.value)
    path = tmp_path / "out.gwf"

    series.write(path, format="gwf")

    np.testing.assert_array_equal(
        TimeSeries.read(path, "X1:A", format="gwf").value, want
    )


def test_dict_with_only_some_channels_affected(tmp_path):
    group = TimeSeriesDict(
        {
            "X1:A": _series(_ramp()),
            "X1:B": _series(_strided(), "X1:B"),
            "X1:C": _series(_ramp(">i4"), "X1:C"),
        }
    )
    path = tmp_path / "out.gwf"

    group.write(path, format="gwf")

    _check_file(path, _ramp())
    _check_file(path, _ramp(), "X1:B")
    _check_file(path, _ramp("i4"), "X1:C")


@pytest.mark.parametrize("layout", ["strided", "big-endian"])
def test_callers_data_is_not_changed(tmp_path, layout):
    series = _series(LAYOUTS[layout]())
    other = _series(_ramp(), "X1:B")
    group = TimeSeriesDict({"X1:A": series, "X1:B": other})
    before = series.value.copy()

    def state():
        return (
            series.value.ctypes.data,
            series.value.strides,
            series.dtype.str,
            series.t0,
            series.dt,
            series.unit,
            series.name,
            series.channel,
        )

    expected = state()

    group.write(tmp_path / "out.gwf", format="gwf")

    assert list(group) == ["X1:A", "X1:B"]
    assert group["X1:A"] is series and group["X1:B"] is other
    assert state() == expected
    np.testing.assert_array_equal(series.value, before)


@pytest.fixture
def channels_given_to_framel(monkeypatch):
    seen = []
    original = framel.frputvect

    def spy(path, channels, *args, **kwargs):
        seen.append(channels)
        return original(path, channels, *args, **kwargs)

    monkeypatch.setattr(framel, "frputvect", spy)
    return seen


def test_plain_arrays_are_not_copied(tmp_path, channels_given_to_framel):
    series = _series(_ramp())

    series.write(tmp_path / "out.gwf", format="gwf")

    assert (
        channels_given_to_framel[0][0]["data"].ctypes.data == series.value.ctypes.data
    )


@pytest.mark.parametrize("window", [{}, {"start": T0 + 1, "end": T0 + 3}])
def test_metadata_given_to_framel_is_unchanged(
    tmp_path, channels_given_to_framel, window
):
    """The copy must differ from a contiguous series in nothing but its layout."""

    def make(data):
        series = TimeSeries(
            data,
            t0=T0 + 0.125,
            sample_rate=FS,
            name="X1:A",
            channel="X1:A",
            unit="m",
            copy=False,
        )
        series.channel._ctype = "adc"
        return series

    make(_ramp()).write(tmp_path / "plain.gwf", format="gwf", **window)
    make(_strided()).write(tmp_path / "strided.gwf", format="gwf", **window)

    plain, strided = (channels[0] for channels in channels_given_to_framel)
    np.testing.assert_array_equal(strided.pop("data"), plain.pop("data"))
    assert strided == plain
    assert strided["y_unit"] == "m"


UNSUPPORTED = {
    "int8": "int16",
    "bool": "int16",
    "float16": "float32",
    "longdouble": "float64",
    "clongdouble": "complex128",
}


@pytest.fixture
def writer_must_not_run(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("framel.frputvect was reached")

    monkeypatch.setattr(framel, "frputvect", fail)


@pytest.mark.parametrize("dtype", UNSUPPORTED)
def test_unsupported_dtype_keeps_existing_file(tmp_path, writer_must_not_run, dtype):
    path = tmp_path / "out.gwf"
    path.write_bytes(b"previous contents")
    # FrameL does not have to support the platform's ``longdouble``.
    name = np.dtype(dtype).name
    if name == "float64":
        pytest.skip("longdouble is float64 on this platform")
    group = TimeSeriesDict(
        {"X1:A": _series(_ramp()), "X1:B": _series(_ramp(dtype), "X1:B")}
    )

    with pytest.raises(TypeError, match=rf"X1:B.*astype\('{UNSUPPORTED[dtype]}'\)"):
        group.write(path, format="gwf", overwrite=True)
    with pytest.raises(TypeError, match=name):
        group["X1:B"].write(path, format="gwf", overwrite=True)

    assert path.read_bytes() == b"previous contents"


@pytest.mark.parametrize("dtype", ["datetime64[s]", "timedelta64[s]", "object"])
def test_non_numeric_dtype_is_rejected(tmp_path, writer_must_not_run, dtype):
    series = _series(np.arange(N).astype(dtype))

    with pytest.raises(TypeError, match=series.dtype.name.split("[")[0]):
        default_registry.write(series, tmp_path / "out.gwf", format="gwf")


def _assert_not_stored(path, name="X1:A"):
    with pytest.raises((KeyError, ValueError)):
        TimeSeries.read(path, name, format="gwf.framel")


#: GWpy stores no channel for a kind that is not PROC, ADC or SIM, whatever the
#: dtype, and returns without an error.
NO_CHANNEL_WRITES = {
    "keyword": lambda s, p: s.write(p, format="gwf", type="foo"),
    "position": lambda s, p: s.write(p, None, None, "foo", format="gwf"),
    "dict": lambda s, p: TimeSeriesDict({s.name: s}).write(p, format="gwf", type="foo"),
    "dict-position": lambda s, p: TimeSeriesDict({s.name: s}).write(
        p, None, None, "foo", format="gwf"
    ),
    "registry": lambda s, p: default_registry.write(s, p, format="gwf", type="foo"),
}


@pytest.mark.parametrize("dtype", ["bool", "int8", "float16"])
@pytest.mark.parametrize("entry", NO_CHANNEL_WRITES)
def test_type_without_frame_vector_is_left_to_gwpy(tmp_path, entry, dtype):
    path = tmp_path / "out.gwf"

    NO_CHANNEL_WRITES[entry](_series(_ramp(dtype)), path)

    _assert_not_stored(path)


@pytest.mark.parametrize("dtype", ["bool", "float64"])
def test_channel_type_without_frame_vector_is_left_to_gwpy(tmp_path, dtype):
    series = _series(_ramp(dtype)[::-1])
    series.channel._ctype = "foo"
    path = tmp_path / "out.gwf"

    series.write(path, format="gwf")

    _assert_not_stored(path)


def test_dict_with_a_channel_that_is_not_stored(tmp_path):
    skipped = _series(_ramp("bool"), "X1:B")
    skipped.channel._ctype = "foo"
    group = TimeSeriesDict({"X1:A": _series(_strided()), "X1:B": skipped})
    path = tmp_path / "out.gwf"

    group.write(path, format="gwf")

    _check_file(path, _ramp())
    _assert_not_stored(path, "X1:B")


@pytest.mark.parametrize("dtype", ["bool", "int8", "float16"])
def test_unsupported_dtype_after_a_channel_that_is_not_stored(
    tmp_path, writer_must_not_run, dtype
):
    """GWpy writes the values of the first channel under the second name."""
    skipped = _series(_ramp())
    skipped.channel._ctype = "foo"
    group = TimeSeriesDict({"X1:A": skipped, "X1:B": _series(_ramp(dtype), "X1:B")})

    with pytest.raises(TypeError, match=dtype):
        group.write(tmp_path / "out.gwf", format="gwf")


@pytest.mark.parametrize("kind", ["", "proc", "Proc", "adc", "ADC", "sim"])
def test_stored_types_are_checked_in_any_case(tmp_path, writer_must_not_run, kind):
    with pytest.raises(TypeError, match="bool"):
        _series(_ramp("bool")).write(tmp_path / "out.gwf", format="gwf", type=kind)


def test_type_argument_overrides_channel_type(tmp_path, writer_must_not_run):
    series = _series(_ramp("bool"))
    series.channel._ctype = "foo"

    with pytest.raises(TypeError, match="bool"):
        series.write(tmp_path / "out.gwf", format="gwf", type="proc")


def test_lalframe_still_reports_its_own_errors(tmp_path):
    pytest.importorskip("lalframe")

    with pytest.raises(ValueError, match="LAL type"):
        _series(_ramp("int8")).write(tmp_path / "out.gwf", format="gwf.lalframe")


def test_registry_write_before_any_other_gwexpy_io(tmp_path):
    """The writers must be in place on import, not on the first ``write``."""
    code = """
import sys
from pathlib import Path

import numpy as np
from gwpy.io.registry import default_registry

import gwexpy
from gwexpy.timeseries import TimeSeries

assert Path(gwexpy.__file__).resolve().parents[1] == Path(sys.argv[1]), gwexpy.__file__
data = np.arange(512.0)[::2]
series = TimeSeries(data, t0=1300000000, sample_rate=64, name="X1:A", copy=False)
default_registry.write(series, sys.argv[2], format="gwf")
out = TimeSeries.read(sys.argv[2], "X1:A", format="gwf")
np.testing.assert_array_equal(out.value, data)
"""
    root = str(Path(gwexpy.__file__).resolve().parents[1])
    env = os.environ | {
        "PYTHONPATH": os.pathsep.join(
            filter(None, [root, os.environ.get("PYTHONPATH")])
        )
    }

    result = subprocess.run(
        [sys.executable, "-c", code, root, str(tmp_path / "out.gwf")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_plain_gwpy_writers_are_left_alone():
    from gwpy.timeseries import StateVector
    from gwpy.timeseries import TimeSeries as GwpyTimeSeries
    from gwpy.timeseries import TimeSeriesDict as GwpyTimeSeriesDict
    from gwpy.timeseries.io.gwf import core
    from gwpy.timeseries.io.gwf import framel as gwpy_framel

    assert default_registry.get_writer("gwf", GwpyTimeSeries) is core.write_timeseries
    assert default_registry.get_writer("gwf", StateVector) is core.write_timeseries
    assert (
        default_registry.get_writer("gwf", GwpyTimeSeriesDict)
        is core.write_timeseriesdict
    )
    assert gwpy_framel._channel_data_to_write.__module__ == gwpy_framel.__name__
