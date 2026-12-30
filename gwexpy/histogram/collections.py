from __future__ import annotations

import logging
from collections import OrderedDict
from collections.abc import Iterable
from typing import Any, SupportsIndex, TypeVar, cast

from gwexpy.io.hdf5_collection import (
    LAYOUT_DATASET,
    LAYOUT_GROUP,
    SkippedHDF5Entries,
    detect_hdf5_layout,
    ensure_hdf5_file,
    has_hdf5_collection_manifest,
    prepare_hdf5_collection,
    read_hdf5_keymap,
    read_hdf5_order,
    resolve_hdf5_write_mode,
    safe_hdf5_key,
    unique_hdf5_key,
    write_hdf5_manifest,
)
from gwexpy.types.mixin._collection_mixin import (
    DictMapMixin,
    ListMapMixin,
    _make_dict_map_method,
    _make_dict_plain_method,
    _make_list_map_method,
    _make_list_plain_method,
)
from gwexpy.types.mixin._plot_mixin import PlotMixin

from .histogram import Histogram

_H = TypeVar("_H", bound=Histogram)
logger = logging.getLogger(__name__)


def _is_histogram_hdf5_group(obj: Any) -> bool:
    """Return whether an HDF5 object is a stored Histogram."""
    import h5py

    return isinstance(obj, h5py.Group) and "values" in obj and "edges" in obj


class HistogramBaseDict(OrderedDict[str, _H]):
    """Ordered mapping container for `Histogram` objects."""

    EntryClass = Histogram

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__()
        if args or kwargs:
            self.update(*args, **kwargs)

    def __setitem__(self, key: str, value: _H) -> None:
        if not isinstance(value, self.EntryClass):
            raise TypeError(
                f"Cannot set key '{key}' to type '{type(value).__name__}' in {type(self).__name__}"
            )
        super().__setitem__(key, value)

    def setdefault(self, key: str, default: _H | None = None) -> _H:
        """Return the stored histogram for ``key`` or insert ``default``."""
        if key in self:
            return self[key]
        if default is None:
            raise TypeError(
                f"Cannot set default None for {type(self).__name__}; expected {self.EntryClass.__name__}"
            )
        if not isinstance(default, self.EntryClass):
            raise TypeError(
                f"Cannot set default type '{type(default).__name__}' in {type(self).__name__}"
            )
        self[key] = default
        return default

    def copy(self) -> HistogramBaseDict[_H]:
        """Return a deep copy of the histogram mapping."""
        new = self.__class__()
        for key, val in self.items():
            new[key] = val.copy()
        return new

    def plot(
        self,
        label: str = "key",
        method: str = "plot",
        figsize: Any | None = None,
        **kwargs: Any,
    ) -> Any:
        """Plot data."""
        from gwexpy.interop._registry import ConverterRegistry

        Plot = ConverterRegistry.get_constructor("Plot")

        kwargs = dict(kwargs)
        if figsize is not None:
            kwargs.setdefault("figsize", figsize)
        kwargs.update({"label": label, "method": method})

        plot = Plot(self, **kwargs)

        artmap = {"plot": "lines", "scatter": "collections", "step": "lines"}
        artists = [
            artist
            for ax in plot.axes
            for artist in getattr(ax, artmap.get(method, "lines"))
        ]

        label_key = label.lower()
        for key, artist in zip(self, artists):
            if label_key == "name":
                lab = self[key].name
            elif label_key == "key":
                lab = key
            else:
                lab = label
            artist.set_label(lab)

        return plot

    def plot_all(self, *args: Any, **kwargs: Any) -> Any:
        """Alias for plot(). Plots all histograms in the dict."""
        return self.plot(*args, **kwargs)

    @classmethod
    def read(cls, source: Any, *args: Any, **kwargs: Any) -> Any:
        """Read data into a HistogramDict."""
        fmt = kwargs.get("format")
        if fmt in ("hdf5", "h5", "hdf"):
            import h5py

            with h5py.File(source, "r") as h5f:
                manifest_backed = has_hdf5_collection_manifest(h5f)
                manifest_layout = h5f.attrs.get("gwexpy_layout")
                if isinstance(manifest_layout, bytes):
                    manifest_layout = manifest_layout.decode("utf-8")
                layout = detect_hdf5_layout(h5f)
                keymap = read_hdf5_keymap(h5f)
                order = read_hdf5_order(h5f)
                keys = order or list(h5f.keys())
                skipped = SkippedHDF5Entries(cls.__name__, source, len(keys))
                out = cls()
                if layout == LAYOUT_DATASET or layout is None:
                    for ds_name in keys:
                        try:
                            h = cast(
                                _H, Histogram.read(h5f, format="hdf5", path=ds_name)
                            )
                        except (KeyError, ValueError, TypeError, OSError) as e:
                            if manifest_backed:
                                raise
                            skipped.record(ds_name, e)
                            continue
                        orig_key = keymap.get(ds_name, ds_name)
                        out[orig_key] = h
                    skipped.report()
                    return out
                if layout == LAYOUT_GROUP:
                    for grp_name in keys:
                        grp = h5f[grp_name]
                        if manifest_backed:
                            if manifest_layout == LAYOUT_DATASET:
                                h = cast(
                                    _H,
                                    Histogram.read(h5f, format="hdf5", path=grp_name),
                                )
                            elif manifest_layout == LAYOUT_GROUP:
                                if "data" not in grp:
                                    raise KeyError(
                                        f"Manifest-listed histogram group "
                                        f"{grp_name!r} is missing its data group"
                                    )
                                h = cast(
                                    _H,
                                    Histogram.read(grp, format="hdf5", path="data"),
                                )
                            else:
                                raise ValueError(
                                    "Manifest-backed histogram collection has an "
                                    f"unknown layout: {manifest_layout!r}"
                                )
                        else:
                            try:
                                h = cast(
                                    _H,
                                    Histogram.read(grp, format="hdf5", path="data"),
                                )
                            except (KeyError, ValueError, TypeError, OSError) as e1:
                                try:
                                    h = cast(
                                        _H,
                                        Histogram.read(grp, format="hdf5", path=None),
                                    )
                                except (KeyError, ValueError, TypeError, OSError) as e:
                                    skipped.record(grp_name, e, e1)
                                    continue
                        orig_key = keymap.get(grp_name, grp_name)
                        out[orig_key] = h
                    skipped.report()
                    return out
        from astropy.io import registry

        return cast(Any, registry.read(cls, source, *args, **kwargs))

    def write(self, target: Any, *args: Any, **kwargs: Any) -> Any:
        """Write dict to file (HDF5, ROOT, etc.)."""
        fmt = kwargs.get("format")

        if fmt == "root" or (isinstance(target, str) and target.endswith(".root")):
            from gwexpy.interop.root_ import write_root_file

            return write_root_file(self, target, **kwargs)

        if fmt in ("hdf5", "h5", "hdf"):
            append = bool(kwargs.pop("append", False))
            mode, overwrite = resolve_hdf5_write_mode(
                kwargs.pop("mode", None),
                append=append,
                overwrite=bool(kwargs.pop("overwrite", False)),
            )
            requested_layout = kwargs.pop("layout", None)
            with ensure_hdf5_file(target, mode=mode, overwrite=overwrite) as h5f:
                layout, used, keymap, order = prepare_hdf5_collection(
                    h5f,
                    kind=type(self).__name__,
                    layout=requested_layout,
                    mode=mode,
                    append=append,
                    is_entry=_is_histogram_hdf5_group,
                    keys=self,
                )
                for key, h in self.items():
                    safe = safe_hdf5_key(str(key))
                    name = unique_hdf5_key(safe, used=used)
                    if layout == LAYOUT_DATASET:
                        h.write(h5f, format="hdf5", path=name)
                    else:
                        grp = h5f.require_group(name)
                        h.write(grp, format="hdf5", path="data")
                    keymap[name] = str(key)
                    order.append(name)
                write_hdf5_manifest(
                    h5f,
                    kind=type(self).__name__,
                    layout=layout,
                    keymap=keymap,
                    order=order,
                )
            return target
        from astropy.io import registry

        return registry.write(self, target, *args, **kwargs)


class HistogramDict(DictMapMixin, HistogramBaseDict[Histogram]):
    """A dictionary of Histogram objects, indexed by label.

    `HistogramDict` provides a convenient container for multiple
    histograms, allowing batch operations like `fill`, `rebin`, and
    statistical summaries.

    Parameters
    ----------
    *args, **kwargs
        Passed to `OrderedDict` and `update`.

    Notes
    -----
    Key mapping methods:

    .. autosummary::

       ~HistogramDict.fill
       ~HistogramDict.rebin
       ~HistogramDict.mean
       ~HistogramDict.std

    Examples
    --------
    >>> from gwexpy.histogram import Histogram, HistogramDict
    >>> h = Histogram([1, 2], [0, 1, 2])
    >>> hd = HistogramDict()
    >>> hd['H1'] = h
    >>> hd
    HistogramDict([('H1', <Histogram (nbins=2, unit=)>)])

    """

    EntryClass = Histogram

    rebin = _make_dict_map_method(
        "rebin", doc="Rebin each Histogram in the dict. Returns a HistogramDict."
    )
    fill = _make_dict_map_method(
        "fill", doc="Fill each Histogram in the dict with new data."
    )
    integral = _make_dict_plain_method(
        "integral",
        doc="Compute integral of each Histogram in the dict. Returns a dict of Quantities.",
    )
    to_density = _make_dict_plain_method(
        "to_density",
        doc="Convert each Histogram to density representation. Returns a dict of Quantities.",
    )
    mean = _make_dict_plain_method(
        "mean",
        doc="Compute weighted mean of each Histogram. Returns a dict of Quantities.",
    )
    var = _make_dict_plain_method(
        "var",
        doc="Compute weighted variance of each Histogram. Returns a dict of Quantities.",
    )
    std = _make_dict_plain_method(
        "std",
        doc="Compute weighted standard deviation of each Histogram. Returns a dict of Quantities.",
    )
    median = _make_dict_plain_method(
        "median", doc="Compute median of each Histogram. Returns a dict of Quantities."
    )
    quantile = _make_dict_plain_method(
        "quantile",
        doc="Compute quantile of each Histogram. Returns a dict of Quantities.",
    )
    min = _make_dict_plain_method(
        "min",
        doc="Compute lower edge of first non-zero bin for each Histogram. Returns a dict of Quantities.",
    )
    max = _make_dict_plain_method(
        "max",
        doc="Compute upper edge of last non-zero bin for each Histogram. Returns a dict of Quantities.",
    )


class HistogramBaseList(PlotMixin, list[_H]):
    """List container for `Histogram` objects with type enforcement."""

    EntryClass = Histogram

    def __init__(self, *items: _H | Iterable[_H]):
        super().__init__()
        if len(items) == 1 and isinstance(items[0], (list, tuple)):
            for item in items[0]:
                self.append(cast(_H, item))
        else:
            for item in items:
                self.append(cast(_H, item))

    def _validate(self, item: Any, *, op: str) -> None:
        if not isinstance(item, self.EntryClass):
            raise TypeError(
                f"Cannot {op} type '{type(item).__name__}' to {type(self).__name__}"
            )

    def append(self, item: _H) -> HistogramBaseList[_H]:  # type: ignore[override]
        """Append one histogram and return ``self``."""
        self._validate(item, op="append")
        super().append(item)
        return self

    def extend(self, items: Iterable[_H]) -> None:
        """Extend the list with validated histogram items."""
        validated = self.__class__(*items)
        super().extend(validated)

    def insert(self, index: SupportsIndex, item: _H) -> None:
        """Insert one validated histogram at ``index``."""
        self._validate(item, op="insert")
        super().insert(index, item)

    def __setitem__(self, index: Any, item: Any) -> None:
        if isinstance(index, slice):
            validated = self.__class__(*item)
            super().__setitem__(index, validated)
            return
        self._validate(item, op="set")
        super().__setitem__(index, item)

    def __getitem__(self, index: Any) -> Any:
        if isinstance(index, slice):
            return self.__class__(*super().__getitem__(index))
        return super().__getitem__(index)

    def copy(self) -> HistogramBaseList[_H]:
        """Return a deep copy of the histogram list."""
        return self.__class__(*(item.copy() for item in self))

    def plot(self, **kwargs: Any) -> Any:
        """Plot this collection using gwexpy Plot."""
        from gwexpy.interop._registry import ConverterRegistry

        Plot = ConverterRegistry.get_constructor("Plot")
        return Plot(self, **kwargs)

    def plot_all(self, *args: Any, **kwargs: Any) -> Any:
        """Alias for plot(). Plots all histograms."""
        return self.plot(*args, **kwargs)

    @classmethod
    def read(cls, source: Any, *args: Any, **kwargs: Any) -> Any:
        """Read data into a HistogramList."""
        fmt = kwargs.get("format")
        if fmt in ("hdf5", "h5", "hdf"):
            import h5py

            with h5py.File(source, "r") as h5f:
                manifest_backed = has_hdf5_collection_manifest(h5f)
                manifest_layout = h5f.attrs.get("gwexpy_layout")
                if isinstance(manifest_layout, bytes):
                    manifest_layout = manifest_layout.decode("utf-8")
                layout = detect_hdf5_layout(h5f)
                order = read_hdf5_order(h5f) or list(h5f.keys())
                skipped = SkippedHDF5Entries(cls.__name__, source, len(order))
                out_items: list[Histogram] = []
                if layout == LAYOUT_DATASET or layout is None:
                    for ds_name in order:
                        try:
                            h = Histogram.read(h5f, format="hdf5", path=ds_name)
                        except (KeyError, ValueError, TypeError, OSError) as e:
                            if manifest_backed:
                                raise
                            skipped.record(ds_name, e)
                            continue
                        out_items.append(h)
                    skipped.report()
                    return cast(Any, cls)(out_items)
                if layout == LAYOUT_GROUP:
                    for grp_name in order:
                        grp = h5f[grp_name]
                        if manifest_backed:
                            if manifest_layout == LAYOUT_DATASET:
                                h = Histogram.read(h5f, format="hdf5", path=grp_name)
                            elif manifest_layout == LAYOUT_GROUP:
                                if "data" not in grp:
                                    raise KeyError(
                                        f"Manifest-listed histogram group "
                                        f"{grp_name!r} is missing its data group"
                                    )
                                h = Histogram.read(grp, format="hdf5", path="data")
                            else:
                                raise ValueError(
                                    "Manifest-backed histogram collection has an "
                                    f"unknown layout: {manifest_layout!r}"
                                )
                        else:
                            try:
                                h = Histogram.read(grp, format="hdf5", path="data")
                            except (KeyError, ValueError, TypeError, OSError) as e1:
                                try:
                                    h = Histogram.read(grp, format="hdf5", path=None)
                                except (KeyError, ValueError, TypeError, OSError) as e:
                                    skipped.record(grp_name, e, e1)
                                    continue
                        out_items.append(h)
                    skipped.report()
                    return cast(Any, cls)(out_items)
        from astropy.io import registry

        return cast(Any, registry.read(cls, source, *args, **kwargs))

    def write(self, target: Any, *args: Any, **kwargs: Any) -> Any:
        """Write the histogram list to a supported target format."""
        fmt = kwargs.get("format")

        if fmt == "root" or (isinstance(target, str) and target.endswith(".root")):
            from gwexpy.interop.root_ import write_root_file

            return write_root_file(self, target, **kwargs)

        if fmt in ("hdf5", "h5", "hdf"):
            append = bool(kwargs.pop("append", False))
            mode, overwrite = resolve_hdf5_write_mode(
                kwargs.pop("mode", None),
                append=append,
                overwrite=bool(kwargs.pop("overwrite", False)),
            )
            requested_layout = kwargs.pop("layout", None)
            with ensure_hdf5_file(target, mode=mode, overwrite=overwrite) as h5f:
                layout, used, keymap, order = prepare_hdf5_collection(
                    h5f,
                    kind=type(self).__name__,
                    layout=requested_layout,
                    mode=mode,
                    append=append,
                    is_entry=_is_histogram_hdf5_group,
                    count=len(self),
                )
                for i, h in enumerate(self, start=len(order)):
                    safe = safe_hdf5_key(str(i))
                    name = unique_hdf5_key(safe, used=used)
                    if layout == LAYOUT_DATASET:
                        h.write(h5f, format="hdf5", path=name)
                    else:
                        grp = h5f.require_group(name)
                        h.write(grp, format="hdf5", path="data")
                    keymap[name] = name
                    order.append(name)
                write_hdf5_manifest(
                    h5f,
                    kind=type(self).__name__,
                    layout=layout,
                    keymap=keymap,
                    order=order,
                )
            return target
        from astropy.io import registry

        return registry.write(self, target, *args, **kwargs)


class HistogramList(ListMapMixin, HistogramBaseList[Histogram]):
    """A list of Histogram objects.

    `HistogramList` provides a container for an ordered sequence of
    histograms, supporting batch processing.

    Parameters
    ----------
    *items : Histogram or iterable of Histograms
        Initial items to populate the list.

    Notes
    -----
    Key mapping methods:

    .. autosummary::

       ~HistogramList.fill
       ~HistogramList.rebin
       ~HistogramList.mean

    Examples
    --------
    >>> from gwexpy.histogram import Histogram, HistogramList
    >>> h = Histogram([1, 2], [0, 1, 2])
    >>> hl = HistogramList([h])
    >>> hl
    [<Histogram (nbins=2, unit=)>]

    """

    EntryClass = Histogram

    @staticmethod
    def _reject_multiplication() -> None:
        raise TypeError(
            "HistogramList multiplication is not supported; list repetition "
            "would duplicate measurements."
        )

    def __mul__(self, other):
        self._reject_multiplication()

    def __rmul__(self, other):
        self._reject_multiplication()

    def __imul__(self, other):
        self._reject_multiplication()

    rebin = _make_list_map_method(
        "rebin", doc="Rebin each Histogram in the list. Returns a HistogramList."
    )
    fill = _make_list_map_method(
        "fill", doc="Fill each Histogram in the list with new data."
    )
    to_density = _make_list_plain_method(
        "to_density",
        doc="Convert each Histogram to density representation. Returns a list of Quantities.",
    )
    mean = _make_list_map_method(
        "mean",
        doc="Compute weighted mean of each Histogram. Returns a list of Quantities.",
    )
    var = _make_list_map_method(
        "var",
        doc="Compute weighted variance of each Histogram. Returns a list of Quantities.",
    )
    std = _make_list_map_method(
        "std",
        doc="Compute weighted standard deviation of each Histogram. Returns a list of Quantities.",
    )
    median = _make_list_map_method(
        "median", doc="Compute median of each Histogram. Returns a list of Quantities."
    )
    quantile = _make_list_map_method(
        "quantile",
        doc="Compute quantile of each Histogram. Returns a list of Quantities.",
    )
    min = _make_list_map_method(
        "min",
        doc="Compute lower edge of first non-zero bin for each Histogram. Returns a list of Quantities.",
    )
    max = _make_list_map_method(
        "max",
        doc="Compute upper edge of last non-zero bin for each Histogram. Returns a list of Quantities.",
    )
