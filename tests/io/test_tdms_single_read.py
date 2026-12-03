"""``TimeSeries.read`` on a TDMS file loads only the channel it returns (#583)."""

from __future__ import annotations

import io
from unittest import mock

import numpy as np
import pytest

from gwexpy.timeseries import TimeSeries, TimeSeriesDict, TimeSeriesMatrix
from gwexpy.timeseries.io.tdms import read_timeseries_tdms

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
    source = io.BytesIO(path.read_bytes()) if as_stream else path
    expected = NotImplementedError("Unsupported data type to read")
    with (
        mock.patch.object(
            nptdms.TdmsChannel,
            "dtype",
            new_callable=mock.PropertyMock,
            return_value=np.dtype("V8"),
        ),
        mock.patch.object(nptdms.TdmsFile, "read", side_effect=expected) as read,
        pytest.raises(NotImplementedError, match="Unsupported data type"),
    ):
        read_timeseries_tdms(source)
    read.assert_called_once_with(source)
    if as_stream:
        assert source.tell() == 0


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
