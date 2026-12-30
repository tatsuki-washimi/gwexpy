"""``append=True`` keeps what an HDF5 file already holds, and stays readable."""

from __future__ import annotations

import json
from functools import partial

import h5py
import numpy as np
import pytest

from gwexpy.frequencyseries import (
    FrequencySeries,
    FrequencySeriesDict,
    FrequencySeriesList,
)
from gwexpy.histogram import Histogram, HistogramDict, HistogramList
from gwexpy.spectrogram import Spectrogram, SpectrogramDict, SpectrogramList
from gwexpy.timeseries import TimeSeries, TimeSeriesDict, TimeSeriesList


def _ts(value):
    return TimeSeries(np.full(4, float(value)), sample_rate=2.0, t0=3.0, unit="m")


def _fs(value):
    return FrequencySeries(np.full(4, float(value)), df=0.5, unit="m")


def _spec(value):
    return Spectrogram(np.full((3, 2), float(value)), dt=1.0, df=1.0, unit="m")


def _hist(value):
    return Histogram(np.full(3, float(value)), np.arange(4.0), unit="m")


DICTS = [
    pytest.param(TimeSeriesDict, _ts, id="TimeSeriesDict"),
    pytest.param(FrequencySeriesDict, _fs, id="FrequencySeriesDict"),
    pytest.param(SpectrogramDict, _spec, id="SpectrogramDict"),
    pytest.param(HistogramDict, _hist, id="HistogramDict"),
]
LISTS = [
    pytest.param(TimeSeriesList, _ts, id="TimeSeriesList"),
    pytest.param(FrequencySeriesList, _fs, id="FrequencySeriesList"),
    pytest.param(SpectrogramList, _spec, id="SpectrogramList"),
    pytest.param(HistogramList, _hist, id="HistogramList"),
]
LAYOUTS = ["dataset", "group"]
KEEPING = [
    pytest.param({"append": True}, id="append"),
    pytest.param({"append": True, "overwrite": False}, id="append-no-overwrite"),
    pytest.param({"append": True, "overwrite": True}, id="append-overwrite"),
    pytest.param({"mode": "a"}, id="mode-a"),
    pytest.param({"mode": "r+"}, id="mode-r+"),
]


def _value(item):
    data = item.values if isinstance(item, Histogram) else item
    return float(np.unique(np.asarray(getattr(data, "value", data))).item())


def _list(cls, make, *values):
    items = [make(value) for value in values]
    return cls(*items) if cls is TimeSeriesList else cls(items)


def _read(cls, path):
    if cls in (SpectrogramDict, SpectrogramList):
        return cls().read(path, format="hdf5")
    return cls.read(path, format="hdf5")


def _dict_values(cls, path):
    return {key: _value(item) for key, item in _read(cls, path).items()}


def _list_values(cls, path):
    return [_value(item) for item in _read(cls, path)]


def _add_unrelated(path):
    with h5py.File(path, "a") as h5f:
        h5f["unrelated_data"] = [1, 2]
        h5f["unrelated_group/data"] = [3, 4]


def _assert_unrelated(path):
    with h5py.File(path, "r") as h5f:
        np.testing.assert_array_equal(h5f["unrelated_data"], [1, 2])
        np.testing.assert_array_equal(h5f["unrelated_group/data"], [3, 4])


@pytest.mark.parametrize("kwargs", KEEPING)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(("cls", "make"), DICTS)
def test_dict_keeps_and_reads_back_everything(tmp_path, cls, make, layout, kwargs):
    path = str(tmp_path / "data.h5")
    cls({"a/x": make(1), "b": make(2)}).write(path, format="hdf5", layout=layout)
    _add_unrelated(path)

    cls({"c": make(3)}).write(path, format="hdf5", layout=layout, **kwargs)
    cls({"d": make(4)}).write(path, format="hdf5", **kwargs)

    assert _dict_values(cls, path) == {"a/x": 1.0, "b": 2.0, "c": 3.0, "d": 4.0}
    _assert_unrelated(path)


@pytest.mark.parametrize("kwargs", KEEPING)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(("cls", "make"), LISTS)
def test_list_extends_the_stored_list(tmp_path, cls, make, layout, kwargs):
    path = str(tmp_path / "data.h5")
    _list(cls, make, 1, 2).write(path, format="hdf5", layout=layout)
    _add_unrelated(path)

    _list(cls, make, 3).write(path, format="hdf5", layout=layout, **kwargs)
    _list(cls, make, 4, 5).write(path, format="hdf5", **kwargs)

    assert _list_values(cls, path) == [1.0, 2.0, 3.0, 4.0, 5.0]
    _assert_unrelated(path)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(("cls", "make"), [p for p in DICTS if p.id[:5] != "TimeS"])
def test_dict_rejects_an_existing_key_before_writing(tmp_path, cls, make, layout):
    path = tmp_path / "data.h5"
    cls({"a": make(1)}).write(str(path), format="hdf5", layout=layout)

    with pytest.raises(ValueError, match="logical key already exists: 'a'"):
        cls({"new": make(2), "a": make(3)}).write(
            str(path), format="hdf5", layout=layout, append=True
        )

    with h5py.File(path, "r") as h5f:
        assert list(h5f) == ["a"]
    assert _dict_values(cls, str(path)) == {"a": 1.0}


@pytest.mark.parametrize("kwargs", KEEPING)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(("cls", "make"), DICTS)
def test_dict_entry_can_be_deleted_and_written_again(
    tmp_path, cls, make, layout, kwargs
):
    path = str(tmp_path / "data.h5")
    cls({"x": make(1), "y": make(2)}).write(path, format="hdf5", layout=layout)
    with h5py.File(path, "a") as h5f:
        del h5f["x"]

    cls({"z": make(3)}).write(path, format="hdf5", **kwargs)
    assert _dict_values(cls, path) == {"y": 2.0, "z": 3.0}
    cls({"x": make(4)}).write(path, format="hdf5", **kwargs)
    assert _dict_values(cls, path) == {"y": 2.0, "z": 3.0, "x": 4.0}


@pytest.mark.parametrize("keep", [0, 1])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(("cls", "make"), LISTS)
def test_list_can_be_extended_after_deleting_entries(tmp_path, cls, make, layout, keep):
    path = str(tmp_path / "data.h5")
    _list(cls, make, 1, 2).write(path, format="hdf5", layout=layout)
    with h5py.File(path, "a") as h5f:
        for name in ["0", "1"][: 2 - keep]:
            del h5f[name]

    _list(cls, make, 3, 4).write(path, format="hdf5", layout=layout, append=True)
    assert _list_values(cls, path) == [2.0][:keep] + [3.0, 4.0]


def _delete_listed_but_keep_an_unlisted_entry(cls, make, path, layout):
    """Leave a manifest whose entries are all gone, and one hidden entry."""
    cls({"hidden": make(1)}).write(path, format="hdf5", layout=layout)
    with h5py.File(path, "a") as h5f:
        h5f.attrs["gwexpy_order"] = json.dumps(["listed"])
        h5f.attrs["gwexpy_keymap"] = json.dumps({"listed": "listed"})


@pytest.mark.parametrize("kwargs", KEEPING)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(("cls", "make"), DICTS[1:])
def test_hidden_entry_stays_unlisted_when_all_listed_ones_are_deleted(
    tmp_path, cls, make, layout, kwargs
):
    path = str(tmp_path / "data.h5")
    _delete_listed_but_keep_an_unlisted_entry(cls, make, path, layout)

    cls({"new": make(2)}).write(path, format="hdf5", layout=layout, **kwargs)

    assert _dict_values(cls, path) == {"new": 2.0}
    with h5py.File(path, "r") as h5f:
        assert "hidden" in h5f


def test_manifest_checks_hold_when_all_listed_entries_are_deleted(tmp_path):
    path = str(tmp_path / "data.h5")
    _delete_listed_but_keep_an_unlisted_entry(FrequencySeriesDict, _fs, path, "group")
    before = (tmp_path / "data.h5").read_bytes()

    with pytest.raises(ValueError, match="layout does not match"):
        FrequencySeriesDict({"new": _fs(2)}).write(
            path, format="hdf5", layout="dataset", append=True
        )
    with pytest.raises(ValueError, match="cannot append a HistogramDict"):
        HistogramDict({"new": _hist(2)}).write(path, format="hdf5", append=True)
    assert (tmp_path / "data.h5").read_bytes() == before

    FrequencySeriesDict({"new": _fs(2)}).write(path, format="hdf5", append=True)
    with h5py.File(path, "r") as h5f:
        assert "data" in h5f["new"]


@pytest.mark.parametrize("kwargs", KEEPING)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(("cls", "make"), DICTS[1:] + LISTS)
def test_name_of_an_unlisted_object_is_not_reused(tmp_path, cls, make, layout, kwargs):
    path = tmp_path / "data.h5"
    is_dict = issubclass(cls, dict) or cls is SpectrogramDict
    build = (lambda v: cls({"1": make(v)})) if is_dict else partial(_list, cls, make)
    first = cls({"a": make(1)}) if is_dict else _list(cls, make, 1)
    first.write(str(path), format="hdf5", layout=layout)
    with h5py.File(path, "a") as h5f:
        h5f["1"] = [5]
    before = path.read_bytes()

    with pytest.raises(ValueError, match="HDF5 name already exists.*'1'"):
        build(2).write(str(path), format="hdf5", layout=layout, **kwargs)
    assert path.read_bytes() == before


@pytest.mark.parametrize("mode", ["a", "r+"])
def test_other_kind_with_a_shared_name_is_rejected_with_mode(tmp_path, mode):
    lists, dicts = str(tmp_path / "list.h5"), str(tmp_path / "dict.h5")
    FrequencySeriesList([_fs(1)]).write(lists, format="hdf5")
    FrequencySeriesDict({"x": _fs(1)}).write(dicts, format="hdf5")

    with pytest.raises(ValueError, match="HDF5 name already exists"):
        TimeSeriesList(_ts(2)).write(lists, format="hdf5", mode=mode)
    with pytest.raises(ValueError, match="HDF5 name already exists"):
        HistogramDict({"x": _hist(2)}).write(dicts, format="hdf5", mode=mode)

    assert _list_values(FrequencySeriesList, lists) == [1.0]
    assert _dict_values(FrequencySeriesDict, dicts) == {"x": 1.0}


@pytest.mark.parametrize(("cls", "make"), DICTS[1:] + LISTS)
def test_append_creates_a_missing_file(tmp_path, cls, make):
    path = str(tmp_path / "new.h5")
    is_dict = issubclass(cls, dict) or cls is SpectrogramDict
    data = cls({"a": make(1)}) if is_dict else _list(cls, make, 1)
    data.write(path, format="hdf5", append=True)
    assert len(_read(cls, path)) == 1


@pytest.mark.parametrize(("cls", "make"), DICTS[1:] + LISTS)
def test_append_rejects_a_creating_mode(tmp_path, cls, make):
    path = tmp_path / "data.h5"
    with h5py.File(path, "w") as h5f:
        h5f["keep"] = [1]
    is_dict = issubclass(cls, dict) or cls is SpectrogramDict
    data = cls({"a": make(1)}) if is_dict else _list(cls, make, 1)
    with pytest.raises(ValueError, match="append=True is incompatible"):
        data.write(str(path), format="hdf5", append=True, mode="w")
    with h5py.File(path, "r") as h5f:
        assert list(h5f) == ["keep"]


def test_append_rejects_another_kind_of_collection(tmp_path):
    path = str(tmp_path / "data.h5")
    TimeSeriesList(_ts(1)).write(path, format="hdf5")
    with pytest.raises(ValueError, match="cannot append a FrequencySeriesDict"):
        FrequencySeriesDict({"a": _fs(2)}).write(path, format="hdf5", append=True)
    assert _list_values(TimeSeriesList, path) == [1.0]


@pytest.mark.parametrize(("cls", "make"), DICTS[1:])
def test_append_rejects_another_layout(tmp_path, cls, make):
    path = str(tmp_path / "data.h5")
    cls({"a": make(1)}).write(path, format="hdf5", layout="group")
    with pytest.raises(ValueError, match="layout does not match"):
        cls({"b": make(2)}).write(path, format="hdf5", layout="dataset", append=True)
    assert _dict_values(cls, path) == {"a": 1.0}


@pytest.mark.parametrize(("cls", "make"), DICTS[1:])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_append_keeps_entries_of_a_file_without_manifest(tmp_path, cls, make, layout):
    path = str(tmp_path / "data.h5")
    cls({"a": make(1)}).write(path, format="hdf5", layout=layout)
    with h5py.File(path, "a") as h5f:
        for name in list(h5f.attrs):
            del h5f.attrs[name]
    _add_unrelated(path)

    cls({"b": make(2)}).write(path, format="hdf5", append=True)

    assert _dict_values(cls, path) == {"a": 1.0, "b": 2.0}
    _assert_unrelated(path)


@pytest.mark.parametrize(("dict_param", "list_param"), zip(DICTS, LISTS))
def test_list_items_do_not_replace_keys_of_a_stored_mapping(
    tmp_path, dict_param, list_param
):
    path = str(tmp_path / "data.h5")
    (dict_cls, make), (list_cls, _) = dict_param.values, list_param.values
    dict_cls({"1": make(1)}).write(path, format="hdf5", layout="dataset")
    _list(list_cls, make, 2, 3).write(path, format="hdf5", append=True)
    assert _list_values(list_cls, path) == [1.0, 2.0, 3.0]
    assert sorted(_dict_values(dict_cls, path).values()) == [1.0, 2.0, 3.0]


@pytest.mark.parametrize("kwargs", KEEPING)
@pytest.mark.parametrize(("cls", "make"), DICTS[1:3] + LISTS[:3])
def test_series_written_one_by_one_into_groups_stay_readable(
    tmp_path, cls, make, kwargs
):
    path = str(tmp_path / "data.h5")
    make(1).write(path, format="hdf5", path="H1/psd")
    # Only time series are found below a second group.
    second = "L1/run/psd" if make is _ts else "L1/psd"
    make(2).write(path, format="hdf5", path=second, append=True)
    is_dict = issubclass(cls, dict) or cls is SpectrogramDict
    if is_dict:
        assert _dict_values(cls, path) == {"H1": 1.0, "L1": 2.0}
        cls({}).write(path, format="hdf5", **kwargs)
        assert _dict_values(cls, path) == {"H1": 1.0, "L1": 2.0}
        with pytest.raises(ValueError, match="logical key already exists"):
            cls({"H1": make(3)}).write(path, format="hdf5", **kwargs)
        cls({"V1": make(3)}).write(path, format="hdf5", **kwargs)
        cls({"K1": make(4)}).write(path, format="hdf5", **kwargs)
        assert _dict_values(cls, path) == {"H1": 1.0, "L1": 2.0, "V1": 3.0, "K1": 4.0}
    else:
        assert _list_values(cls, path) == [1.0, 2.0]
        _list(cls, make).write(path, format="hdf5", **kwargs)
        assert _list_values(cls, path) == [1.0, 2.0]
        _list(cls, make, 3).write(path, format="hdf5", **kwargs)
        _list(cls, make, 4).write(path, format="hdf5", **kwargs)
        assert _list_values(cls, path) == [1.0, 2.0, 3.0, 4.0]
    with h5py.File(path, "r") as h5f:
        assert set(h5f["H1"]) == {"psd"}
        assert isinstance(h5f[second], h5py.Dataset)


@pytest.mark.parametrize("kwargs", KEEPING)
@pytest.mark.parametrize(("cls", "make"), DICTS[1:] + LISTS)
def test_entry_behind_a_soft_link_stays_listed(tmp_path, cls, make, kwargs):
    path = str(tmp_path / "data.h5")
    make(1).write(path, format="hdf5", path="a")
    with h5py.File(path, "a") as h5f:
        h5f["b"] = h5py.SoftLink("/a")
    if issubclass(cls, dict) or cls is SpectrogramDict:
        cls({"c": make(2)}).write(path, format="hdf5", **kwargs)
        assert _dict_values(cls, path) == {"a": 1.0, "b": 1.0, "c": 2.0}
    else:
        _list(cls, make, 2).write(path, format="hdf5", **kwargs)
        assert _list_values(cls, path) == [1.0, 1.0, 2.0]


@pytest.mark.parametrize("kwargs", KEEPING)
@pytest.mark.parametrize(("cls", "make"), DICTS[1:3] + LISTS[:3])
def test_other_layout_without_a_manifest_is_rejected(tmp_path, cls, make, kwargs):
    path = tmp_path / "data.h5"
    make(1).write(str(path), format="hdf5", path="a")
    before = path.read_bytes()
    is_dict = issubclass(cls, dict) or cls is SpectrogramDict
    data = cls({"b": make(2)}) if is_dict else _list(cls, make, 2)
    with pytest.raises(ValueError, match="layout does not match"):
        data.write(str(path), format="hdf5", layout="group", **kwargs)
    assert path.read_bytes() == before


@pytest.mark.parametrize(("dict_param", "list_param"), zip(DICTS, LISTS))
def test_list_item_does_not_take_the_key_of_a_renamed_entry(
    tmp_path, dict_param, list_param
):
    path = str(tmp_path / "data.h5")
    (dict_cls, make), (list_cls, _) = dict_param.values, list_param.values
    dict_cls({"1": make(1)}).write(path, format="hdf5", layout="dataset")
    with h5py.File(path, "a") as h5f:
        h5f.move("1", "x")
        h5f.attrs["gwexpy_order"] = json.dumps(["x"])
        h5f.attrs["gwexpy_keymap"] = json.dumps({"x": "1"})
    _list(list_cls, make, 2).write(path, format="hdf5", append=True)
    assert _list_values(list_cls, path) == [1.0, 2.0]
    assert sorted(_dict_values(dict_cls, path).values()) == [1.0, 2.0]


def test_mapping_keeps_grouped_entries_listed_by_a_list(tmp_path):
    path = str(tmp_path / "data.h5")
    TimeSeriesDict({"c/z": _ts(1), "b": _ts(2)}).write(path, format="hdf5")
    TimeSeriesList(_ts(3)).write(path, format="hdf5", append=True)
    TimeSeriesDict({"d": _ts(4)}).write(path, format="hdf5", append=True)
    assert sorted(_list_values(TimeSeriesList, path)) == [1.0, 2.0, 3.0, 4.0]
    assert sorted(_dict_values(TimeSeriesDict, path).values()) == [1.0, 2.0, 3.0, 4.0]


@pytest.mark.parametrize("kwargs", KEEPING)
def test_list_extends_a_native_mapping_with_a_slash_in_a_key(tmp_path, kwargs):
    path = str(tmp_path / "data.h5")
    TimeSeriesDict({"a/x": _ts(1), "b": _ts(2)}).write(path, format="hdf5")
    assert _list_values(TimeSeriesList, path) == [1.0, 2.0]
    TimeSeriesList(_ts(3)).write(path, format="hdf5", **kwargs)
    assert _list_values(TimeSeriesList, path) == [1.0, 2.0, 3.0]


@pytest.mark.parametrize(("cls", "make"), DICTS[1:] + LISTS)
def test_default_write_still_replaces_the_file(tmp_path, cls, make):
    path = tmp_path / "data.h5"
    with h5py.File(path, "w") as h5f:
        h5f["old"] = [1]
    is_dict = issubclass(cls, dict) or cls is SpectrogramDict
    data = cls({"a": make(1)}) if is_dict else _list(cls, make, 1)
    data.write(str(path), format="hdf5")
    with h5py.File(path, "r") as h5f:
        assert "old" not in h5f


def test_histogram_append_keeps_the_file(tmp_path):
    path = str(tmp_path / "data.h5")
    _hist(1).write(path, format="hdf5", path="first")
    _add_unrelated(path)
    _hist(2).write(path, format="hdf5", path="second", append=True)

    assert _value(Histogram.read(path, format="hdf5", path="first")) == 1.0
    assert _value(Histogram.read(path, format="hdf5", path="second")) == 2.0
    _assert_unrelated(path)
    with pytest.raises(ValueError, match="exists"):
        _hist(3).write(path, format="hdf5", path="first", append=True)
    assert _value(Histogram.read(path, format="hdf5", path="first")) == 1.0
