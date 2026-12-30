from __future__ import annotations

import json
import re
import warnings
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import h5py

KEYMAP_ATTR = "gwexpy_keymap"
ORDER_ATTR = "gwexpy_order"
KIND_ATTR = "gwexpy_kind"
LAYOUT_ATTR = "gwexpy_layout"
VERSION_ATTR = "gwexpy_layout_version"
COLLECTION_MANIFEST_ATTRS = frozenset(
    {KEYMAP_ATTR, ORDER_ATTR, KIND_ATTR, LAYOUT_ATTR, VERSION_ATTR}
)
LAYOUT_DATASET = "dataset-per-entry"
LAYOUT_GROUP = "group-per-entry"

_SAFE_KEY_RE = re.compile(r"[^A-Za-z0-9._-]+")

# Number of per-entry failures spelled out in a diagnostic message.
_MAX_REPORTED_FAILURES = 10


class SkippedHDF5Entries:
    """Per-entry read failures of one manifest-free HDF5 collection read.

    A manifest-free file is read by discovery: every top-level entry is a
    candidate, and a candidate that cannot be decoded is skipped.  This
    records those skips for one ``read()`` call so that the omission is
    reported instead of being silent.

    Parameters
    ----------
    kind : str
        Name of the collection class being read.
    source : object
        The file being read, used in messages only.
    total : int
        Number of candidate entries discovered by this call.

    """

    def __init__(self, kind: str, source: Any, total: int) -> None:
        self.kind = kind
        self.source = source
        self.total = total
        self.failures: list[tuple[str, BaseException, BaseException | None]] = []

    def record(
        self,
        name: str,
        exc: BaseException,
        first: BaseException | None = None,
    ) -> None:
        """Record that candidate entry ``name`` failed to read with ``exc``.

        ``first`` is the failure of an earlier read attempt on the same entry
        (the group layout tries its ``data`` member before the group itself).
        """
        self.failures.append((str(name), exc, first))

    @staticmethod
    def _describe_one(
        name: str, exc: BaseException, first: BaseException | None
    ) -> str:
        text = f"{name!r}: {type(exc).__name__}: {exc}"
        if first is not None and str(first) != str(exc):
            text += f" (first attempt: {type(first).__name__}: {first})"
        return text

    def _describe(self) -> str:
        shown = self.failures[:_MAX_REPORTED_FAILURES]
        detail = "; ".join(self._describe_one(*failure) for failure in shown)
        hidden = len(self.failures) - len(shown)
        if hidden > 0:
            detail += f"; and {hidden} more"
        return detail

    def report(self, *, stacklevel: int = 3) -> None:
        """Warn about a partial read, or raise if no candidate could be read.

        Does nothing when every candidate was read, including the case of a
        file with no candidate entries (a genuinely empty collection).

        Raises
        ------
        ValueError
            If candidate entries exist and none of them could be read.  The
            first underlying failure is attached as ``__cause__``.

        """
        if not self.failures:
            return
        if len(self.failures) >= self.total:
            msg = (
                f"{self.kind}.read: none of the {self.total} HDF5 entries in "
                f"{self.source!r} could be read: {self._describe()}"
            )
            raise ValueError(msg) from self.failures[0][1]
        warnings.warn(
            f"{self.kind}.read: {len(self.failures)} of {self.total} HDF5 "
            f"entries in {self.source!r} could not be read and were omitted "
            f"from the result: {self._describe()}",
            UserWarning,
            stacklevel=stacklevel,
        )


def safe_hdf5_key(text: str, *, default: str = "item") -> str:
    """Return an HDF5-safe key derived from arbitrary text."""
    raw = (text or "").strip()
    raw = raw.replace("/", "_").replace("\\", "_")
    key = _SAFE_KEY_RE.sub("_", raw).strip("._-")
    return key or default


def unique_hdf5_key(key: str, *, used: set[str]) -> str:
    """Return a unique HDF5 key name within the provided used-set."""
    for i in range(10_000):  # pragma: no cover - defensive upper bound
        suffix = "" if i == 0 else f"__{i}"
        candidate = f"{key}{suffix}"
        if candidate in used:
            continue
        used.add(candidate)
        return candidate
    raise RuntimeError("Could not generate unique HDF5 key")


def detect_hdf5_layout(h5f: h5py.File) -> str | None:
    """Detect whether an HDF5 file stores entries as datasets or groups.

    A root holding both kinds, such as a collection stored next to unrelated
    objects, is resolved by the collection manifest if there is one.
    """
    if not h5f.keys():
        return None
    kinds = {type(h5f[k]).__name__ for k in h5f.keys()}
    if kinds == {"Dataset"}:
        return LAYOUT_DATASET
    stored = _stored_hdf5_layout(h5f)
    if kinds == {"Group"}:
        # A manifest can list datasets inside groups by their path.
        nested = any("/" in name for name in read_hdf5_order(h5f))
        return LAYOUT_DATASET if nested and stored == LAYOUT_DATASET else LAYOUT_GROUP
    return stored if stored in {LAYOUT_DATASET, LAYOUT_GROUP} else None


def _stored_hdf5_layout(h5f: h5py.File) -> str | None:
    """Return the layout recorded in the collection manifest, if any."""
    raw = h5f.attrs.get(LAYOUT_ATTR)
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "replace")
    return None if raw is None else str(raw)


def has_hdf5_collection_manifest(h5f: h5py.Group | h5py.File) -> bool:
    """Return whether an HDF5 container has collection manifest metadata."""
    return any(attr in h5f.attrs for attr in COLLECTION_MANIFEST_ATTRS)


def write_hdf5_manifest(
    h5f: h5py.File,
    *,
    kind: str,
    layout: str,
    keymap: dict[str, str],
    order: Iterable[str],
) -> None:
    """Write GWexpy collection layout metadata into HDF5 attributes."""
    h5f.attrs[KIND_ATTR] = kind
    h5f.attrs[LAYOUT_ATTR] = layout
    h5f.attrs[VERSION_ATTR] = 1
    h5f.attrs[KEYMAP_ATTR] = json.dumps(keymap, sort_keys=True)
    h5f.attrs[ORDER_ATTR] = json.dumps(list(order))


def read_hdf5_keymap(h5f: h5py.File) -> dict[str, str]:
    """Read the logical-to-physical HDF5 key map from file attributes."""
    raw = h5f.attrs.get(KEYMAP_ATTR)
    if raw is None:
        return {}
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items()}
    except (TypeError, ValueError):
        pass
    return {}


def read_hdf5_order(h5f: h5py.File) -> list[str]:
    """Read the stored iteration order for HDF5 collection entries."""
    raw = h5f.attrs.get(ORDER_ATTR)
    if raw is None:
        return []
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return [str(x) for x in data]
    except (TypeError, ValueError):
        pass
    return []


def ensure_hdf5_file(
    target: str | Path, *, mode: str | None = None, overwrite: bool = False
) -> h5py.File:
    """Open an HDF5 file using overwrite-aware GWexpy defaults."""
    if mode is None:
        mode = "w"
    if overwrite:
        mode = "w"
    return h5py.File(target, mode)


def resolve_hdf5_write_mode(
    mode: str | None, *, append: bool, overwrite: bool
) -> tuple[str | None, bool]:
    """Combine ``mode``, ``append`` and ``overwrite`` into ``(mode, overwrite)``.

    ``append=True`` always keeps the existing file, also with
    ``overwrite=True``, as `~gwexpy.timeseries.TimeSeriesDict` does.

    Raises
    ------
    ValueError
        If ``append=True`` is combined with a mode that creates a new file.

    """
    if not append:
        return mode, overwrite
    if mode is None:
        mode = "a"
    if mode not in {"a", "r+"}:
        raise ValueError(f"append=True is incompatible with HDF5 mode {mode!r}")
    return mode, False


def is_hdf5_array_entry(obj: Any, *, ndim: int, axes: tuple[str, ...]) -> bool:
    """Return whether ``obj`` is a dataset with ``ndim`` axes and axis units."""
    return (
        isinstance(obj, h5py.Dataset)
        and obj.ndim == ndim
        and all(axis in obj.attrs for axis in axes)
    )


def _hdf5_entries(
    h5f: h5py.File, layout: str, is_entry: Callable[[Any], bool]
) -> list[str]:
    """Return the paths of the entries of a root without a manifest.

    With the dataset layout, a group that holds only one dataset, as written
    with ``path="H1/psd"``, is an entry too.  A read finds it by the name of
    the group only if the root holds nothing but groups, so the path of the
    dataset is returned.
    """
    paths = []
    for name in h5f.keys():
        # These are rollback copies of the transactional writers.
        if name.startswith("__gwexpy_"):
            continue
        obj = h5f.get(name)
        if layout == LAYOUT_GROUP:
            if isinstance(obj, h5py.Group) and is_entry(obj.get("data")):
                paths.append(name)
        elif is_entry(obj):
            paths.append(name)
        else:
            path = name
            while isinstance(obj, h5py.Group) and len(obj) == 1:
                (member,) = obj
                path = f"{path}/{member}"
                obj = obj.get(member)
            # "<name>/data" is an entry of the group layout.
            if (
                path != f"{name}/data"
                and isinstance(obj, h5py.Dataset)
                and is_entry(obj)
            ):
                paths.append(path)
    return paths


def prepare_hdf5_collection(
    h5f: h5py.File,
    *,
    kind: str,
    layout: str | None,
    mode: str | None,
    append: bool,
    is_entry: Callable[[Any], bool],
    keys: Iterable[Any] | None = None,
    count: int = 0,
) -> tuple[str, set[str], dict[str, str], list[str]]:
    """Return ``(layout, used, keymap, order)`` to start a collection write with.

    A new file starts empty.  A file opened with ``"a"`` or ``"r+"`` starts
    with the entries that it already holds, so that the manifest written
    afterwards still lists them.  Nothing is written here: a request that
    cannot be merged fails while the file is still unchanged.

    Parameters
    ----------
    h5f : h5py.File
        The open target file.
    kind : str
        Name of the collection class being written.
    layout : str or None
        Layout requested by the user; None follows the existing entries.
    mode : str or None
        Mode with which ``h5f`` was opened.
    append : bool
        Whether the user passed ``append=True``.  A file whose manifest lists
        entries of another kind is then rejected.  With only ``mode="a"``, it
        is written to as before, and the new manifest lists only the new
        entries.
    is_entry : callable
        Tells whether an HDF5 object is an entry of this kind of collection.
    keys : iterable, optional
        Keys about to be written, for a mapping.
    count : int, optional
        Number of items about to be written, for a list.

    Raises
    ------
    ValueError
        If a key already exists, if its name in the file is taken by an object
        that the new manifest would not list, or if the existing entries have
        another layout or, with ``append=True``, another kind.

    """
    requested = normalize_layout(layout)
    if mode not in {"a", "r+"}:
        return requested, set(), {}, []

    used = set(h5f.keys())
    keys = None if keys is None else [str(key) for key in keys]

    def reject_taken_names(order: list[str]) -> None:
        # Writing under another name would hide the object without an error.
        names = range(len(order), len(order) + count) if keys is None else keys
        roots = {path.split("/")[0] for path in order}
        for name in (safe_hdf5_key(str(name)) for name in names):
            if name in used and name not in roots:
                raise ValueError(
                    f"HDF5 name already exists and is not an entry of this "
                    f"collection: {name!r}"
                )

    listed = read_hdf5_order(h5f)
    # An entry deleted from the file is still listed in the manifest.
    order = [name for name in listed if name in h5f]
    if listed:
        stored = normalize_layout(_stored_hdf5_layout(h5f))
        family = re.sub("(Dict|List)$", "", kind)
        stored_kind = h5f.attrs.get(KIND_ATTR)
        if isinstance(stored_kind, bytes):
            stored_kind = stored_kind.decode("utf-8", "replace")
        same_kind = re.sub("(Dict|List)$", "", str(stored_kind)) == family
        if not same_kind and order:
            same_kind = set(order) <= set(_hdf5_entries(h5f, stored, is_entry))
        if not same_kind:
            if append:
                raise ValueError(
                    f"cannot append a {kind} to an HDF5 file that holds a "
                    f"{stored_kind}; write it to another file"
                )
            reject_taken_names([])
            return requested, used, {}, []
    else:
        # Nothing is listed: keep the entries that a read would discover.
        stored = requested
        order = _hdf5_entries(h5f, requested, is_entry)
        other = LAYOUT_GROUP if requested == LAYOUT_DATASET else LAYOUT_DATASET
        other_order = _hdf5_entries(h5f, other, is_entry)
        if order and other_order:
            raise ValueError(
                "cannot append to HDF5 entries stored with different layouts"
            )
        if other_order:
            stored, order = other, other_order
    if layout is not None and requested != stored:
        raise ValueError(
            "HDF5 merge layout does not match the existing entries: "
            f"{requested!r} != {stored!r}"
        )

    stored_keymap = read_hdf5_keymap(h5f)
    keymap = {name: stored_keymap.get(name, name.split("/")[0]) for name in order}
    if keys is not None:
        seen = set(keymap.values())
        for key in keys:
            if key in seen:
                raise ValueError(f"HDF5 merge logical key already exists: {key!r}")
            seen.add(key)
    reject_taken_names(order)
    if keys is None:
        # A list item is read by its name when the file is read as a mapping.
        used |= set(keymap.values())
    return stored, used, keymap, order


def normalize_layout(layout: str | None) -> str:
    """Normalize a user-facing HDF5 layout name to an internal constant."""
    if layout is None:
        return LAYOUT_DATASET
    key = str(layout).lower()
    if key in {"gwpy", "dataset", "dataset-per-entry"}:
        return LAYOUT_DATASET
    if key in {"group", "group-per-entry", "legacy"}:
        return LAYOUT_GROUP
    raise ValueError(f"Unknown HDF5 layout: {layout!r}")
