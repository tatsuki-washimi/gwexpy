"""Field HDF5 writes into an already open ``h5py.File`` / ``h5py.Group``.

A group holds one Field or one ``FieldDict``. A write that is rejected because
the group already holds one, or because a required name is taken, must leave
the target exactly as it was.
"""

from __future__ import annotations

import io
from collections.abc import Callable
from typing import Any

import h5py
import numpy as np
import pytest
from astropy import units as u

from gwexpy.fields import FieldDict, ScalarField, TensorField, VectorField

_SHAPE = (4, 2, 2, 2)
_KINDS = ["scalar", "vector", "tensor", "dict"]


def _scalar(value: float, unit: u.UnitBase, name: str) -> ScalarField:
    return ScalarField(np.full(_SHAPE, value), unit=unit, name=name)


def _field(kind: str, value: float, unit: u.UnitBase, name: str) -> Any:
    component = _scalar(value, unit, name)
    if kind == "scalar":
        return component
    if kind == "vector":
        return VectorField({"x": component, "y": component.copy()})
    if kind == "tensor":
        return TensorField({(0, 0): component, (1, 1): component.copy()}, rank=2)
    return FieldDict({name: component})


def _read_component(kind: str, target: h5py.Group) -> ScalarField:
    if kind == "scalar":
        return ScalarField.read(target, format="hdf5")
    if kind == "vector":
        return VectorField.read(target, format="hdf5")["x"]
    if kind == "tensor":
        return TensorField.read(target, format="hdf5")[(0, 0)]
    return FieldDict.read(target, ["pressure"], format="hdf5")["pressure"]


def _plain(value: Any) -> Any:
    array = np.asarray(value)
    return (str(array.dtype), array.shape, array.tolist())


def _snapshot(group: h5py.Group) -> dict[str, Any]:
    """Return every attribute, dataset, group, and link below *group*."""
    contents: dict[str, Any] = {
        group.name: {key: _plain(value) for key, value in group.attrs.items()}
    }
    for name in group:
        link = group.get(name, getlink=True)
        path = f"{group.name.rstrip('/')}/{name}"
        if not isinstance(link, h5py.HardLink):
            contents[path] = type(link).__name__
            continue
        child = group[name]
        if isinstance(child, h5py.Group):
            contents.update(_snapshot(child))
        else:
            contents[path] = (
                _plain(child[()]),
                {key: _plain(value) for key, value in child.attrs.items()},
            )
    return contents


def _target(handle: h5py.File, target_kind: str) -> h5py.Group:
    return handle if target_kind == "file" else handle.create_group("station")


@pytest.mark.parametrize("target_kind", ["file", "group"])
@pytest.mark.parametrize("write_kwargs", [{}, {"overwrite": False}])
@pytest.mark.parametrize("second_kind", _KINDS)
@pytest.mark.parametrize("first_kind", _KINDS)
def test_rejected_second_write_leaves_open_target_unchanged(
    tmp_path, first_kind, second_kind, write_kwargs, target_kind
):
    path = tmp_path / "twice.h5"
    with h5py.File(path, "w") as handle:
        target = _target(handle, target_kind)
        _field(first_kind, 1.0, u.Pa, "pressure").write(target, format="hdf5")
        before = _snapshot(handle)

        second = _field(second_kind, 2.0, u.K, "temperature")
        with pytest.raises(ValueError) as excinfo:
            second.write(target, format="hdf5", **write_kwargs)

        assert _snapshot(handle) == before
        excinfo.match("already contains .*FieldDict")
        first = _read_component(first_kind, target)
        np.testing.assert_array_equal(first.value, np.full(_SHAPE, 1.0))
        assert first.unit == u.Pa
        assert first.name == "pressure"


def _with_provenance_array() -> ScalarField:
    field = _scalar(1.0, u.Pa, "pressure")
    field._gwex_mask = np.array([True, False])
    return field


def _user_dataset(name: str) -> Callable[[h5py.Group], None]:
    def setup(target: h5py.Group) -> None:
        target.create_dataset(name, data=[7])

    return setup


def _dangling_link(name: str) -> Callable[[h5py.Group], None]:
    def setup(target: h5py.Group) -> None:
        target[name] = h5py.SoftLink("/nowhere")

    return setup


@pytest.mark.parametrize("target_kind", ["file", "group"])
@pytest.mark.parametrize(
    ("setup", "make_field"),
    [
        (_user_dataset("data"), lambda: _field("scalar", 1.0, u.Pa, "pressure")),
        (_user_dataset("axes"), lambda: _field("scalar", 1.0, u.Pa, "pressure")),
        (_dangling_link("data"), lambda: _field("scalar", 1.0, u.Pa, "pressure")),
        (_user_dataset("provenance_arrays"), _with_provenance_array),
        (_user_dataset("components"), lambda: _field("vector", 1.0, u.Pa, "p")),
        (_user_dataset("components"), lambda: _field("tensor", 1.0, u.Pa, "p")),
        (_user_dataset("fields"), lambda: _field("dict", 1.0, u.Pa, "p")),
    ],
    ids=[
        "scalar-data",
        "scalar-axes",
        "scalar-dangling-data",
        "scalar-provenance_arrays",
        "vector-components",
        "tensor-components",
        "dict-fields",
    ],
)
def test_write_over_a_taken_name_changes_nothing(
    tmp_path, setup, make_field, target_kind
):
    with h5py.File(tmp_path / "taken.h5", "w") as handle:
        target = _target(handle, target_kind)
        setup(target)
        before = _snapshot(handle)

        with pytest.raises(ValueError) as excinfo:
            make_field().write(target, format="hdf5")

        assert _snapshot(handle) == before
        excinfo.match("already contains")


@pytest.mark.parametrize("target_kind", ["file", "group"])
@pytest.mark.parametrize("kind", ["scalar", "vector", "tensor", "dict"])
def test_write_beside_unrelated_content_still_succeeds(tmp_path, kind, target_kind):
    with h5py.File(tmp_path / "beside.h5", "w") as handle:
        target = _target(handle, target_kind)
        target.attrs["user_note"] = "keep"
        target.create_dataset("user_data", data=[1, 2, 3])

        _field(kind, 1.0, u.Pa, "pressure").write(target, format="hdf5")

        assert target.attrs["user_note"] == "keep"
        np.testing.assert_array_equal(target["user_data"][()], [1, 2, 3])
        loaded = _read_component(kind, target)
        np.testing.assert_array_equal(loaded.value, np.full(_SHAPE, 1.0))
        assert loaded.unit == u.Pa
        assert loaded.name == "pressure"


@pytest.mark.parametrize("kind", ["scalar", "vector", "tensor", "dict"])
def test_writes_to_separate_groups_still_succeed(tmp_path, kind):
    with h5py.File(tmp_path / "groups.h5", "w") as handle:
        first_group = handle.create_group("first")
        second_group = handle.create_group("second")
        _field(kind, 1.0, u.Pa, "pressure").write(first_group, format="hdf5")
        _field(kind, 2.0, u.K, "pressure").write(second_group, format="hdf5")

        assert _read_component(kind, first_group).unit == u.Pa
        assert _read_component(kind, second_group).unit == u.K


def test_unused_provenance_arrays_name_does_not_block_a_write(tmp_path):
    with h5py.File(tmp_path / "unused.h5", "w") as handle:
        handle.create_dataset("provenance_arrays", data=[7])

        _scalar(1.0, u.Pa, "pressure").write(handle, format="hdf5")

        assert ScalarField.read(handle, format="hdf5").unit == u.Pa
        np.testing.assert_array_equal(handle["provenance_arrays"][()], [7])


@pytest.mark.parametrize("second_kind", _KINDS)
@pytest.mark.parametrize("first_kind", _KINDS)
def test_second_write_to_a_file_like_object_is_rejected(first_kind, second_kind):
    buffer = io.BytesIO()
    _field(first_kind, 1.0, u.Pa, "pressure").write(buffer, format="hdf5")
    with h5py.File(buffer, "r") as handle:
        before = _snapshot(handle)

    with pytest.raises(ValueError, match="already contains .*FieldDict"):
        _field(second_kind, 2.0, u.K, "temperature").write(buffer, format="hdf5")

    with h5py.File(buffer, "r") as handle:
        assert _snapshot(handle) == before


@pytest.mark.parametrize("second_kind", _KINDS)
@pytest.mark.parametrize("first_kind", ["scalar", "dict"])
def test_unversioned_field_layout_is_not_mixed(tmp_path, first_kind, second_kind):
    """Fields stored before the schema attributes existed are protected too."""
    with h5py.File(tmp_path / "legacy.h5", "w") as handle:
        _field(first_kind, 1.0, u.Pa, "pressure").write(handle, format="hdf5")
        for name in list(handle.attrs):
            del handle.attrs[name]
        before = _snapshot(handle)

        with pytest.raises(ValueError, match="already contains .*FieldDict"):
            _field(second_kind, 2.0, u.K, "temperature").write(handle, format="hdf5")

        assert _snapshot(handle) == before


@pytest.mark.parametrize("kind", _KINDS)
def test_child_group_of_a_field_group_is_a_separate_target(tmp_path, kind):
    with h5py.File(tmp_path / "nested.h5", "w") as handle:
        _field("scalar", 1.0, u.Pa, "pressure").write(handle, format="hdf5")
        child = handle.create_group("station")

        _field(kind, 2.0, u.K, "pressure").write(child, format="hdf5")

        assert _read_component("scalar", handle).unit == u.Pa
        assert _read_component(kind, child).unit == u.K


@pytest.mark.parametrize("versioned", [True, False])
@pytest.mark.parametrize("second_kind", _KINDS)
@pytest.mark.parametrize("member_kind", ["scalar", "vector", "tensor"])
def test_member_group_of_a_field_dict_is_not_mixed(
    tmp_path, member_kind, second_kind, versioned
):
    """Member groups carry no schema attributes but hold a Field."""
    member = _field(member_kind, 1.0, u.Pa, "pressure")
    with h5py.File(tmp_path / "member.h5", "w") as handle:
        FieldDict({"pressure": member}).write(handle, format="hdf5")
        if not versioned:
            for name in list(handle.attrs):
                del handle.attrs[name]
        before = _snapshot(handle)

        with pytest.raises(ValueError, match="already contains .*FieldDict"):
            _field(second_kind, 2.0, u.K, "temperature").write(
                handle["fields/field_0"], format="hdf5"
            )

        assert _snapshot(handle) == before


def test_retry_after_unsupported_provenance_still_succeeds(tmp_path):
    """A write that stored no data yet does not make the group occupied."""
    field = _scalar(1.0, u.Pa, "pressure")
    field._gwex_handle = object()
    with h5py.File(tmp_path / "retry.h5", "w") as handle:
        with pytest.raises(TypeError):
            field.write(handle, format="hdf5")

        field.write(handle, format="hdf5", skip_unsupported_provenance=True)

        assert ScalarField.read(handle, format="hdf5").unit == u.Pa


@pytest.mark.parametrize("points_to_itself", [False, True])
@pytest.mark.parametrize("name", ["data", "fields"])
@pytest.mark.parametrize("kind", ["vector", "tensor"])
def test_unrelated_broken_link_does_not_block_a_write(
    tmp_path, kind, name, points_to_itself
):
    with h5py.File(tmp_path / "broken.h5", "w") as handle:
        handle[name] = h5py.SoftLink(f"/{name}" if points_to_itself else "/nowhere")

        _field(kind, 1.0, u.Pa, "pressure").write(handle, format="hdf5")

        assert "components" in handle
