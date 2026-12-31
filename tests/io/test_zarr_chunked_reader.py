"""Focused tests for the additive bounded Zarr iterator."""

import os

import numpy as np
import pytest

zarr = pytest.importorskip("zarr")
if os.environ.get("GWEXPY_ALLOW_ZARR", "") != "1":
    pytest.skip("zarr tests require GWEXPY_ALLOW_ZARR=1", allow_module_level=True)

from gwexpy.timeseries.io import zarr_ as zarr_io


def _chunked_store(path):
    group = zarr.open_group(str(path), mode="w")
    creator = getattr(group, "create_array", None) or group.create_dataset
    for name, values, unit in (
        ("A", np.arange(9, dtype=np.float64), "m"),
        ("B", np.arange(9, dtype=np.float32) + 20, "V"),
    ):
        array = creator(name, data=values, chunks=(3,))
        array.attrs.update(
            {
                "t0": 100.0,
                "sample_rate": 4.0,
                "unit": unit,
                "gwexpy_time_reference": "relative",
            }
        )
    return path


def _one_channel_store(path, values, attrs):
    group = zarr.open_group(str(path), mode="w")
    creator = getattr(group, "create_array", None) or group.create_dataset
    array = creator("A", data=np.asarray(values), chunks=(2,))
    array.attrs.update(attrs)
    return path


def test_iterator_preflights_metadata_and_closes_after_early_stop(
    tmp_path, monkeypatch
):
    path = _chunked_store(tmp_path / "channels.zarr")
    reads = []
    closed = []
    read_chunk = zarr_io._read_zarr_chunk
    close_store = zarr_io._close_zarr_store

    def recording_read(array, start, stop):
        reads.append((array.name, start, stop))
        return read_chunk(array, start, stop)

    def recording_close(store):
        closed.append(True)
        close_store(store)

    monkeypatch.setattr(zarr_io, "_read_zarr_chunk", recording_read)
    monkeypatch.setattr(zarr_io, "_close_zarr_store", recording_close)

    iterator = zarr_io.iter_timeseriesdict_zarr(
        path, channels=["B", "A"], max_payload_bytes=40
    )
    assert reads == []  # Opening and metadata preflight did not fetch values.
    first = next(iterator)
    assert list(first) == ["B", "A"]
    np.testing.assert_array_equal(first["B"].value, [20.0, 21.0])
    np.testing.assert_array_equal(first["A"].value, [0.0, 1.0])
    assert first["B"].value.dtype == np.dtype(np.float64)
    assert first["B"].t0.value == 100.0
    assert first["A"].dt.value == 0.25
    assert str(first["B"].unit) == "V"
    assert str(first["A"].unit) == "m"
    assert zarr_io.get_time_reference(first["A"]) == "relative"
    assert sum(series.value.nbytes for series in first.values()) <= 40
    assert [(start, stop) for _, start, stop in reads] == [(0, 2), (0, 2)]

    iterator.close()
    assert len(reads) == 2
    assert closed == [True]


def test_iterator_rejects_budget_before_any_value_read(tmp_path, monkeypatch):
    path = _chunked_store(tmp_path / "too-small.zarr")
    reads = []
    closed = []
    monkeypatch.setattr(
        zarr_io,
        "_read_zarr_chunk",
        lambda array, start, stop: reads.append((array.name, start, stop)),
    )
    close_store = zarr_io._close_zarr_store

    def recording_close(store):
        closed.append(True)
        close_store(store)

    monkeypatch.setattr(zarr_io, "_close_zarr_store", recording_close)
    with pytest.raises(ValueError, match="too small"):
        zarr_io.iter_timeseriesdict_zarr(
            path, channels=["A", "B"], max_payload_bytes=15
        )
    assert reads == []
    assert closed == [True]


def test_iterator_preserves_each_chunk_time_axis_separately_from_values(tmp_path):
    path = _chunked_store(tmp_path / "segments.zarr")
    chunks = []
    with zarr_io.iter_timeseriesdict_zarr(
        path, channels=["A", "B"], max_payload_bytes=40
    ) as iterator:
        chunks.extend(iterator)

    values_a = np.concatenate([chunk["A"].value for chunk in chunks])
    values_b = np.concatenate([chunk["B"].value for chunk in chunks])
    times_a = np.concatenate([chunk["A"].times.value for chunk in chunks])
    times_b = np.concatenate([chunk["B"].times.value for chunk in chunks])
    np.testing.assert_array_equal(values_a, np.arange(9, dtype=np.float64))
    np.testing.assert_array_equal(values_b, np.arange(9, dtype=np.float64) + 20)
    np.testing.assert_array_equal(times_a, 100.0 + np.arange(9) / 4.0)
    np.testing.assert_array_equal(times_b, 100.0 + np.arange(9) / 4.0)


def test_chunk_axes_follow_one_fixed_gps_grid_and_keep_declared_dt(tmp_path):
    t0 = 1_400_000_000.0
    rate = 10.0
    values = np.arange(13, dtype=np.float64)
    path = _one_channel_store(
        tmp_path / "gps-grid.zarr",
        values,
        {"t0": t0, "sample_rate": rate, "unit": "V"},
    )
    chunks = []
    with zarr_io.iter_timeseriesdict_zarr(
        path, channels=["A"], max_payload_bytes=24
    ) as iterator:
        chunks.extend(iterator)

    assert len(chunks) > 2
    observed = np.concatenate([chunk["A"].times.value for chunk in chunks])
    expected = t0 + np.arange(len(values), dtype=np.float64) / rate
    np.testing.assert_array_equal(observed, expected)
    assert all(chunk["A"].dt.value == 1.0 / rate for chunk in chunks)
    np.testing.assert_array_equal(
        np.concatenate([chunk["A"].value for chunk in chunks]), values
    )


def test_single_sample_high_epoch_has_one_time_coordinate_and_keeps_dt(tmp_path):
    t0 = 1_000_000_000.0
    rate = 1_000_000_000.0
    path = _one_channel_store(
        tmp_path / "singleton-gps.zarr",
        np.array([3.5], dtype=np.float64),
        {"t0": t0, "sample_rate": rate, "unit": "V"},
    )
    with zarr_io.iter_timeseriesdict_zarr(
        path, channels=["A"], max_payload_bytes=8
    ) as iterator:
        chunk = next(iterator)

    assert len(chunk["A"].times) == 1
    assert chunk["A"].times.value[0] == t0
    assert chunk["A"].dt.value == 1.0 / rate


def test_iterator_rejects_nonlocal_or_multiple_sources():
    with pytest.raises(TypeError, match="one local store path"):
        zarr_io.iter_timeseriesdict_zarr(
            ["a.zarr", "b.zarr"], channels=["A"], max_payload_bytes=64
        )


@pytest.mark.parametrize(
    ("attrs", "message"),
    [
        ({"t0": np.inf, "sample_rate": 4.0}, "non-finite"),
        ({"t0": 100.0, "sample_rate": np.inf}, "non-finite"),
        ({"t0": 100.0, "dt": np.nan}, "non-finite"),
        ({"t0": 100.0, "dt": np.inf}, "non-finite"),
        ({"t0": 100.0, "sample_rate": 4.0, "dt": np.nan}, "non-finite"),
        ({"t0": 100.0, "sample_rate": 0.0}, "positive"),
        ({"t0": 1e9, "sample_rate": 1e10}, "distinct float64 GPS ticks"),
        (
            {"t0": float(2**53 - 1), "sample_rate": 1.0},
            "distinct float64 GPS ticks",
        ),
    ],
    ids=[
        "infinite-t0",
        "infinite-rate",
        "nan-dt",
        "infinite-dt",
        "nan-dt-with-rate",
        "zero-rate",
        "start-tick",
        "terminal-tick",
    ],
)
def test_iterator_rejects_unrepresentable_axis_before_payload(
    tmp_path, monkeypatch, attrs, message
):
    path = _one_channel_store(
        tmp_path / "invalid-axis.zarr", np.arange(4, dtype=np.float64), attrs
    )
    reads = []
    closed = []
    monkeypatch.setattr(
        zarr_io,
        "_read_zarr_chunk",
        lambda array, start, stop: reads.append((array.name, start, stop)),
    )
    close_store = zarr_io._close_zarr_store

    def recording_close(store):
        closed.append(True)
        close_store(store)

    monkeypatch.setattr(zarr_io, "_close_zarr_store", recording_close)
    with pytest.raises(ValueError, match=message):
        zarr_io.iter_timeseriesdict_zarr(path, channels=["A"], max_payload_bytes=64)
    assert reads == []
    assert closed == [True]


def test_iterator_rejects_binade_boundary_duplicate_before_payload(
    tmp_path, monkeypatch
):
    boundary = float(2**30)
    dt = 2**-22
    t0 = boundary - dt / 2
    values = np.arange(5, dtype=np.float64)
    ticks = t0 + np.arange(5, dtype=np.float64) / (1 / dt)
    np.testing.assert_array_equal((ticks - boundary) / dt, [-0.5, 0.0, 2.0, 2.0, 4.0])
    path = _one_channel_store(
        tmp_path / "binade-duplicate.zarr",
        values,
        {"t0": t0, "sample_rate": 1 / dt, "unit": "V"},
    )
    reads = []
    monkeypatch.setattr(
        zarr_io,
        "_read_zarr_chunk",
        lambda array, start, stop: reads.append((array.name, start, stop)),
    )
    with pytest.raises(ValueError, match="distinct float64 GPS ticks"):
        zarr_io.iter_timeseriesdict_zarr(path, channels=["A"], max_payload_bytes=64)
    assert reads == []


def test_infinite_dt_override_returns_value_error_before_payload(tmp_path, monkeypatch):
    path = _one_channel_store(
        tmp_path / "infinite-dt-override.zarr",
        np.arange(4, dtype=np.float64),
        {"t0": 100.0},
    )
    reads = []
    monkeypatch.setattr(
        zarr_io,
        "_read_zarr_chunk",
        lambda array, start, stop: reads.append((array.name, start, stop)),
    )
    with pytest.raises(ValueError, match="sample rate"):
        zarr_io.iter_timeseriesdict_zarr(
            path, channels=["A"], dt_override=np.inf, max_payload_bytes=64
        )
    assert reads == []


@pytest.mark.parametrize("problem", ["mixed-time-reference", "invalid-unit"])
def test_iterator_rejects_reference_or_unit_metadata_before_payload(
    tmp_path, monkeypatch, problem
):
    path = tmp_path / "invalid-metadata.zarr"
    group = zarr.open_group(str(path), mode="w")
    creator = getattr(group, "create_array", None) or group.create_dataset
    first = creator("A", data=np.arange(4, dtype=np.float64), chunks=(2,))
    second = creator("B", data=np.arange(4, dtype=np.float64), chunks=(2,))
    common = {"t0": 100.0, "sample_rate": 4.0, "unit": "V"}
    first.attrs.update({**common, "gwexpy_time_reference": "relative"})
    second_attrs = dict(common)
    if problem == "invalid-unit":
        second_attrs["unit"] = "not-a-valid-astropy-unit!"
        second_attrs["gwexpy_time_reference"] = "relative"
    second.attrs.update(second_attrs)

    reads = []
    closed = []
    monkeypatch.setattr(
        zarr_io,
        "_read_zarr_chunk",
        lambda array, start, stop: reads.append((array.name, start, stop)),
    )
    close_store = zarr_io._close_zarr_store

    def recording_close(store):
        closed.append(True)
        close_store(store)

    monkeypatch.setattr(zarr_io, "_close_zarr_store", recording_close)
    expected = (
        "same time reference" if problem == "mixed-time-reference" else "invalid unit"
    )
    with pytest.raises(ValueError, match=expected):
        zarr_io.iter_timeseriesdict_zarr(
            path, channels=["A", "B"], max_payload_bytes=64
        )
    assert reads == []
    assert closed == [True]


@pytest.mark.parametrize(
    ("values", "expected_dtype"),
    [
        (np.array([3, -2, 17, 8], dtype=np.int16), np.dtype(np.float64)),
        (np.array([1.25, -2.5, 9.0, 4.5], dtype=np.float32), np.dtype(np.float64)),
        (
            np.array([2**53 + 3, -(2**53) - 5, 17, 9], dtype=np.int64),
            np.dtype(np.int64),
        ),
        (
            np.array([1 + 2j, -3 + 4j, 5 - 6j, 7 + 8j], dtype=np.complex64),
            np.dtype(np.complex64),
        ),
        (
            np.array([1.5 + 2.5j, -3.5 + 4.5j, 5.5 - 6.5j, 7.5 + 8.5j]),
            np.dtype(np.complex128),
        ),
    ],
    ids=[
        "int16-to-float64",
        "float32-to-float64",
        "int64-lossless",
        "complex64",
        "complex128",
    ],
)
def test_iterator_budget_uses_normalized_payload_dtype(
    tmp_path, values, expected_dtype
):
    path = _one_channel_store(
        tmp_path / "dtype.zarr",
        values,
        {"t0": 100.0, "sample_rate": 4.0, "unit": "V"},
    )
    chunks = []
    with zarr_io.iter_timeseriesdict_zarr(
        path, channels=["A"], max_payload_bytes=expected_dtype.itemsize
    ) as iterator:
        chunks.extend(iterator)

    assert len(chunks) == len(values)
    output = np.concatenate([chunk["A"].value for chunk in chunks])
    assert output.dtype == expected_dtype
    np.testing.assert_array_equal(output, values.astype(expected_dtype))
    assert all(chunk["A"].value.nbytes <= expected_dtype.itemsize for chunk in chunks)


def test_iterator_keeps_payload_error_when_store_close_also_fails(
    tmp_path, monkeypatch
):
    path = _chunked_store(tmp_path / "close-error.zarr")
    monkeypatch.setattr(
        zarr_io,
        "_read_zarr_chunk",
        lambda array, start, stop: (_ for _ in ()).throw(ValueError("payload failure")),
    )
    closes = []

    def failing_close(store):
        closes.append(True)
        raise RuntimeError("close failure")

    monkeypatch.setattr(zarr_io, "_close_zarr_store", failing_close)
    iterator = zarr_io.iter_timeseriesdict_zarr(
        path, channels=["A"], max_payload_bytes=16
    )
    with pytest.raises(ValueError, match="payload failure") as error:
        next(iterator)
    assert closes == [True]
    assert any("close failure" in note for note in error.value.__notes__)
