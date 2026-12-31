"""``TimeSeries.read`` on a TDMS file loads only the channel it returns (#583)."""

from __future__ import annotations

import gc
import io
import warnings
from unittest import mock

import numpy as np
import pytest

from gwexpy.timeseries import TimeSeries, TimeSeriesDict, TimeSeriesMatrix
from gwexpy.timeseries.io.tdms import (
    read_timeseries_tdms,
    read_timeseriesdict_tdms,
)

nptdms = pytest.importorskip("nptdms")

_START = np.datetime64("2024-01-01T00:00:00")
_GOOD = {"wf_increment": 0.25, "wf_start_time": _START}


def _write(target, channels, *, segments=1):
    from nptdms import ChannelObject, RootObject, TdmsWriter

    with TdmsWriter(target) as writer:
        for _ in range(segments):
            writer.write_segment(
                [RootObject()]
                + [
                    ChannelObject(group, name, data, properties=props)
                    for group, name, data, props in channels
                ]
            )


@pytest.fixture
def path(tmp_path):
    target = tmp_path / "many.tdms"
    _write(
        str(target),
        [
            ("G", "b", np.arange(8, dtype=np.int16), _GOOD),
            ("G", "a", np.arange(8.0) + 10, _GOOD),
            ("H", "a", np.arange(8.0) + 20, _GOOD),
        ],
        segments=2,
    )
    return target


@pytest.fixture
def loaded():
    """Record which channels have their samples read, eagerly or lazily."""
    names = []
    lazy = nptdms.TdmsChannel.read_data

    def spy(self, *args, **kwargs):
        names.append(f"{self.group_name}/{self.name}")
        return lazy(self, *args, **kwargs)

    with (
        mock.patch.object(nptdms.TdmsChannel, "read_data", spy),
        mock.patch.object(
            nptdms.TdmsFile, "read", side_effect=AssertionError("eager full read")
        ),
    ):
        yield names


@pytest.mark.parametrize(
    ("selector", "expected"),
    [
        (None, "G/b"),
        (["G/a"], "G/a"),
        (["a"], "G/a"),
        (["H/a"], "H/a"),
        (["H/a", "G/a"], "G/a"),
    ],
)
def test_single_read_loads_only_the_returned_channel(path, loaded, selector, expected):
    kwargs = {} if selector is None else {"channels": selector}
    result = TimeSeries.read(path, format="tdms", **kwargs)

    assert loaded == [expected]
    assert result.name == expected


@pytest.mark.parametrize("window", [{}, {"start": 1388102418.0, "end": 1388102419.0}])
@pytest.mark.parametrize("selector", [None, ["a"], ["H/a"]])
def test_single_read_equals_first_dict_entry(path, selector, window):
    kwargs = dict(window) if selector is None else {"channels": selector, **window}
    single = TimeSeries.read(path, format="tdms", **kwargs)
    reference = next(iter(TimeSeriesDict.read(path, format="tdms", **kwargs).values()))

    assert single.value.dtype == reference.value.dtype
    np.testing.assert_array_equal(single.value, reference.value)
    for attribute in ("name", "channel", "unit", "t0", "dt"):
        assert getattr(single, attribute) == getattr(reference, attribute)


def test_single_read_accepts_an_open_file_and_leaves_it_open(path):
    stream = io.BytesIO(path.read_bytes())
    result = read_timeseries_tdms(stream)

    np.testing.assert_array_equal(result.value, np.tile(np.arange(8), 2))
    assert not stream.closed


def test_single_read_closes_the_file_it_opened(path):
    with mock.patch.object(
        nptdms.TdmsFile, "close", autospec=True, side_effect=nptdms.TdmsFile.close
    ) as close:
        TimeSeries.read(path, format="tdms")
    assert close.call_count == 1


def test_single_read_closes_the_file_after_an_error(tmp_path):
    target = tmp_path / "bad.tdms"
    _write(str(target), [("G", "a", np.arange(4.0), {"wf_increment": -1.0})])
    with mock.patch.object(
        nptdms.TdmsFile, "close", autospec=True, side_effect=nptdms.TdmsFile.close
    ) as close:
        with pytest.raises(ValueError, match="wf_increment"):
            TimeSeries.read(target, format="tdms")
    assert close.call_count == 1


def test_invalid_increment_of_another_channel_is_still_an_error(tmp_path):
    target = tmp_path / "bad.tdms"
    _write(
        str(target),
        [
            ("G", "a", np.arange(4.0), _GOOD),
            ("G", "b", np.arange(4.0), {**_GOOD, "wf_increment": -1.0}),
        ],
    )
    with pytest.raises(ValueError, match="'G/b'.*wf_increment"):
        TimeSeries.read(target, format="tdms")
    assert TimeSeries.read(target, format="tdms", channels=["a"]).name == "G/a"


def test_text_samples_of_another_channel_are_still_an_error(tmp_path):
    target = tmp_path / "text.tdms"
    _write(
        str(target),
        [("G", "a", np.arange(4.0), _GOOD), ("G", "b", ["x", "y"], _GOOD)],
    )
    with pytest.raises(TypeError, match="numeric"):
        TimeSeries.read(target, format="tdms")
    assert TimeSeries.read(target, format="tdms", channels=["a"]).name == "G/a"


def test_channels_sharing_one_name_keep_the_last_samples(tmp_path):
    target = tmp_path / "same.tdms"
    _write(
        str(target),
        [("G", "x/y", np.arange(4.0), _GOOD), ("G/x", "y", np.arange(4.0) + 50, _GOOD)],
    )
    result = TimeSeries.read(target, format="tdms")
    reference = TimeSeriesDict.read(target, format="tdms")["G/x/y"]
    np.testing.assert_array_equal(result.value, reference.value)
    np.testing.assert_array_equal(result.value, np.arange(4.0) + 50)


def test_generator_selector_returns_the_same_channel_as_before(path):
    result = TimeSeries.read(path, format="tdms", channels=(n for n in ["G/b"]))
    reference = TimeSeriesDict.read(path, format="tdms", channels=(n for n in ["G/b"]))
    assert result.name == next(iter(reference)) == "G/b"


@pytest.mark.parametrize("as_stream", [False, True])
def test_unreadable_sample_type_falls_back_to_the_full_read(path, as_stream):
    """npTDMS rejects such types only while loading, so nothing is skipped."""
    source = io.FileIO(path) if as_stream else path
    expected = NotImplementedError("Unsupported data type to read")
    with (
        mock.patch.object(
            nptdms.TdmsChannel,
            "data_type",
            create=True,
            new_callable=mock.PropertyMock,
            return_value=nptdms.types.Void,
        ),
        mock.patch.object(nptdms.TdmsFile, "read", side_effect=expected) as read,
        pytest.raises(NotImplementedError, match="Unsupported data type"),
    ):
        read_timeseries_tdms(source)
    read.assert_called_once_with(source)
    if as_stream:
        assert source.tell() == 0
        source.close()


def test_missing_channel_is_an_error(path):
    with pytest.raises(ValueError, match="No channels found in TDMS file"):
        TimeSeries.read(path, format="tdms", channels=["absent"])


@pytest.mark.parametrize("container", [TimeSeriesDict, TimeSeriesMatrix])
def test_container_reads_still_return_every_channel(path, container):
    result = container.read(path, format="tdms")
    count = len(result) if container is TimeSeriesDict else result.shape[0]
    assert count == 3


def test_file_list_still_joins_the_first_channel(tmp_path):
    first, second = tmp_path / "1.tdms", tmp_path / "2.tdms"
    later = {**_GOOD, "wf_start_time": _START + np.timedelta64(1, "s")}
    _write(str(first), [("G", "a", np.arange(4.0), _GOOD)])
    _write(str(second), [("G", "a", np.arange(4.0, 8.0), later)])

    result = TimeSeries.read([str(first), str(second)], format="tdms")
    np.testing.assert_array_equal(result.value, np.arange(8.0))


# -- Files the short path must leave to the full read


_FLOATS = np.arange(4.0)
_STAMPS = np.array(["2024-01-01"] * 4, dtype="datetime64[us]")
_ONE_SCALE = {**_GOOD, "NI_Number_Of_Scales": np.uint32(1)}


def _scaled(kind, **extra):
    return {
        **_ONE_SCALE,
        "NI_Scale[0]_Scale_Type": kind,
        **{f"NI_Scale[0]_{key}": value for key, value in extra.items()},
    }


_LINEAR = _scaled("Linear", Linear_Slope=2.0, Linear_Y_Intercept=1.0)
_ODD_SECOND_CHANNEL = {
    "advanced-api-timestamp": (_STAMPS, _scaled("AdvancedAPI")),
    "advanced-api-text": (["x", "y"], _scaled("AdvancedAPI")),
    "linear-without-intercept": (_FLOATS, _scaled("Linear", Linear_Slope=2.0)),
    "scale-without-type": (_FLOATS, _ONE_SCALE),
    "unknown-scale": (_FLOATS, _scaled("CustomUnknownScale")),
    "linear-on-text": (["x", "y"], _LINEAR),
    "linear": (_FLOATS, _LINEAR),
    "strain-bad-configuration": (
        _FLOATS,
        _scaled("Strain", Strain_Configuration=np.uint32(99999)),
    ),
    "text": (["x", "y"], _GOOD),
    "timestamp": (_STAMPS, _GOOD),
    "boolean": (np.array([True, False]), _GOOD),
    "empty": (np.array([], dtype=float), _GOOD),
}


def _outcome(reader, source):
    """Everything a caller can see: the values, or the error."""
    try:
        result = reader(source)
    except Exception as error:  # noqa: BLE001 - the error itself is compared
        return type(error), str(error)
    if not isinstance(result, TimeSeries):
        if not result:
            return ValueError, "No channels found in TDMS file"
        result = next(iter(result.values()))
    return (
        result.value.dtype,
        result.value.tolist(),
        result.name,
        result.unit,
        result.t0,
        result.dt,
    )


def _assert_same_as_full_read(source, **kwargs):
    """The dictionary reader always loads the whole file."""
    single = _outcome(lambda s: read_timeseries_tdms(s, **kwargs), source)
    full = _outcome(lambda s: read_timeseriesdict_tdms(s, **kwargs), source)
    assert single == full


@pytest.mark.parametrize("as_stream", [False, True])
@pytest.mark.parametrize("selector", [{}, {"channels": ["G/a"]}])
@pytest.mark.parametrize("case", sorted(_ODD_SECOND_CHANNEL))
def test_odd_second_channel_gives_the_full_read_result(
    tmp_path, case, selector, as_stream
):
    data, props = _ODD_SECOND_CHANNEL[case]
    target = tmp_path / "odd.tdms"
    _write(str(target), [("G", "a", _FLOATS, _GOOD), ("G", "b", data, props)])
    if not as_stream:
        _assert_same_as_full_read(target, **selector)
        return
    raw = target.read_bytes()
    single = _outcome(lambda s: read_timeseries_tdms(s, **selector), io.BytesIO(raw))
    full = _outcome(lambda s: read_timeseriesdict_tdms(s, **selector), io.BytesIO(raw))
    assert single == full


@pytest.mark.parametrize("owner", ["file", "group"])
def test_scaling_inherited_by_a_channel_is_still_applied(tmp_path, owner):
    from nptdms import ChannelObject, GroupObject, RootObject, TdmsWriter

    target = tmp_path / "inherited.tdms"
    scale = {key: value for key, value in _LINEAR.items() if key.startswith("NI_")}
    with TdmsWriter(str(target)) as writer:
        writer.write_segment(
            [
                RootObject(scale if owner == "file" else {}),
                GroupObject("G", scale if owner == "group" else {}),
                ChannelObject("G", "a", _FLOATS, properties=_GOOD),
            ]
        )
    _assert_same_as_full_read(target)
    np.testing.assert_array_equal(
        read_timeseries_tdms(target).value, _FLOATS * 2.0 + 1.0
    )


def _patch(raw, *, toc=0, unknown_length=False, tail=b""):
    """Edit the first segment's lead-in: extra flag bits, or no known length."""
    edited = bytearray(raw)
    edited[4:8] = (int.from_bytes(edited[4:8], "little") | toc).to_bytes(4, "little")
    if unknown_length:
        edited[12:20] = b"\xff" * 8
    return bytes(edited) + tail


@pytest.mark.parametrize(
    ("second", "patch"),
    [
        (["ab"], {"unknown_length": True, "tail": b"\0" * 10}),
        (_FLOATS, {"unknown_length": True, "tail": b"\0" * 12}),
        (_FLOATS, {"tail": b"XXXX" * 8}),
        (_FLOATS, {"tail": b"TDSm"}),
        (np.arange(3.0), {"toc": 1 << 5}),
        (_FLOATS, {"toc": 1 << 5}),
        (_FLOATS, {"toc": 1 << 7}),
    ],
    ids=[
        "cut-after-text",
        "cut-after-numbers",
        "bad-second-segment",
        "partial-second-segment",
        "interleaved-unequal",
        "interleaved",
        "daqmx-flag",
    ],
)
@pytest.mark.parametrize("selector", [{}, {"channels": ["G/a"]}])
def test_unusual_layout_gives_the_full_read_result(tmp_path, second, patch, selector):
    target = tmp_path / "layout.tdms"
    _write(str(target), [("G", "b", second, _GOOD), ("G", "a", _FLOATS, _GOOD)])
    target.write_bytes(_patch(target.read_bytes(), **patch))
    _assert_same_as_full_read(target, **selector)


def test_index_file_beside_the_data_gives_the_full_read_result(tmp_path):
    from nptdms import ChannelObject, TdmsWriter

    target = tmp_path / "indexed.tdms"
    with TdmsWriter(str(target), index_file=True) as writer:
        for name in "ab":
            writer.write_segment([ChannelObject("G", name, _FLOATS, properties=_GOOD)])
    raw = bytearray(target.read_bytes())
    second = raw.index(b"TDSm", 4)
    raw[second : second + 4] = b"XXXX"
    target.write_bytes(raw)
    _assert_same_as_full_read(target)
    _assert_same_as_full_read(tmp_path / "indexed.tdms_index")


class _Stream:
    """A file object with only the methods npTDMS needs to check the first bytes."""

    def __init__(self, raw):
        inner = io.BytesIO(raw)
        self.read = inner.read
        self.seek = inner.seek


class _NoTell(_Stream):
    def tell(self):
        raise io.UnsupportedOperation("tell")


@pytest.mark.parametrize("kind", [_Stream, _NoTell, io.BytesIO])
@pytest.mark.parametrize("raw", [b"NOT_A_TDMS_FILE", b"", b"TDSh"])
def test_bad_stream_gives_the_full_read_error(kind, raw):
    single = _outcome(read_timeseries_tdms, kind(raw))
    full = _outcome(read_timeseriesdict_tdms, kind(raw))
    assert isinstance(single[0], type)
    assert single == full


class _BrokenTell(_Stream):
    def tell(self):
        raise RuntimeError("unexpected tell error")


class _NoneTell(_Stream):
    def tell(self):
        return None


@pytest.mark.parametrize("kind", [_BrokenTell, _NoneTell])
def test_unusual_stream_gives_the_full_read_error(kind):
    single = _outcome(read_timeseries_tdms, kind(b"NOT_A_TDMS_FILE"))
    assert single == _outcome(read_timeseriesdict_tdms, kind(b"NOT_A_TDMS_FILE"))


@pytest.mark.parametrize("raw_file", [False, True], ids=["BytesIO", "FileIO"])
def test_stream_position_after_the_read_matches_the_full_read(tmp_path, raw_file):
    target = tmp_path / "two.tdms"
    _write(str(target), [("G", "a", _FLOATS, _GOOD)])
    other = tmp_path / "other.tdms"
    _write(str(other), [("G", "b", _FLOATS, _GOOD)])
    target.write_bytes(target.read_bytes() + other.read_bytes())

    def position_after(reader):
        stream = io.FileIO(target) if raw_file else io.BytesIO(target.read_bytes())
        with stream:
            reader(stream)
            return stream.tell()

    assert position_after(read_timeseries_tdms) == position_after(
        read_timeseriesdict_tdms
    )


@pytest.mark.parametrize("mode", ["wb", "ab"])
def test_write_only_file_keeps_its_position(path, mode):
    """Moving it would make the caller's next write overwrite earlier bytes."""
    raw = path.read_bytes()
    with io.FileIO(path, mode) as stream:
        if mode == "wb":
            stream.write(raw)
        with pytest.raises(io.UnsupportedOperation):
            read_timeseries_tdms(stream)
        assert stream.tell() == len(raw)
    assert path.read_bytes() == raw


def test_error_while_reading_a_file_that_gets_closed_is_not_replaced(path):
    with io.FileIO(path) as stream:

        def fail(*args, **kwargs):
            stream.close()
            raise OSError("device disconnected")

        with (
            mock.patch.object(nptdms.TdmsChannel, "read_data", fail),
            pytest.raises(OSError, match="device disconnected"),
        ):
            read_timeseries_tdms(stream)


def test_mixed_versions_are_reported_once(tmp_path, caplog):
    target = tmp_path / "mixed.tdms"
    flags = np.array([True, False])
    _write(str(target), [("G", "a", _FLOATS, _GOOD), ("G", "b", flags, _GOOD)])
    second = bytearray(target.read_bytes())
    version = int.from_bytes(second[8:12], "little")
    second[8:12] = (4712 if version == 4713 else 4713).to_bytes(4, "little")
    target.write_bytes(target.read_bytes() + second)
    read_timeseries_tdms(target)
    assert caplog.text.count("Segment version mismatch") == 1


@pytest.mark.parametrize("source", [b"/no/such.tdms", 12345, None, "/no/such.tdms"])
def test_bad_source_gives_the_full_read_error(source):
    _assert_same_as_full_read(source)


@pytest.mark.parametrize("as_path", [str, lambda p: p], ids=["str", "Path"])
def test_path_is_closed_after_success_and_after_errors(tmp_path, path, as_path):
    cut = tmp_path / "cut.tdms"
    cut.write_bytes(path.read_bytes()[:200])
    second = tmp_path / "second.tdms"
    second.write_bytes(path.read_bytes() + b"XXXX" * 8)
    increment = tmp_path / "increment.tdms"
    _write(str(increment), [("G", "a", _FLOATS, {"wf_increment": -1.0})])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        for target in (path, cut, second, increment):
            _outcome(read_timeseries_tdms, as_path(target))
        gc.collect()
    assert [w for w in caught if issubclass(w.category, ResourceWarning)] == []


def test_direct_path_reads_one_channel(path, loaded):
    result = read_timeseries_tdms(path)
    assert loaded == ["G/b"]
    np.testing.assert_array_equal(result.value, np.tile(np.arange(8), 2))


def test_file_list_reads_one_channel_per_file(path, tmp_path, loaded):
    """The registry calls the single reader once for each file of a list."""
    later = tmp_path / "later.tdms"
    start = {**_GOOD, "wf_start_time": _START + np.timedelta64(4, "s")}
    _write(str(later), [("G", n, np.arange(4, dtype=np.int16), start) for n in "bc"])
    TimeSeries.read([str(path), str(later)], format="tdms")
    assert loaded == ["G/b", "G/b"]
