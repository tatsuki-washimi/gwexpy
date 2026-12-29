from __future__ import annotations

import logging
import warnings
from collections import UserDict, UserList
from typing import Any, SupportsIndex

import h5py
from astropy import units as u
from gwpy.spectrogram import Spectrogram as BaseSpectrogram

from gwexpy.interop._optional import require_optional
from gwexpy.io.hdf5_collection import (
    LAYOUT_DATASET,
    LAYOUT_GROUP,
    SkippedHDF5Entries,
    detect_hdf5_layout,
    ensure_hdf5_file,
    has_hdf5_collection_manifest,
    is_hdf5_array_entry,
    prepare_hdf5_collection,
    read_hdf5_keymap,
    read_hdf5_order,
    resolve_hdf5_write_mode,
    safe_hdf5_key,
    unique_hdf5_key,
    write_hdf5_manifest,
)
from gwexpy.time._reference import (
    inherit_time_reference,
    require_uniform_time_reference,
)
from gwexpy.types.mixin import PhaseMethodsMixin
from gwexpy.types.mixin._plot_mixin import PlotMixin

from .provenance import ProvenanceSidecarError
from .spectrogram import Spectrogram

logger = logging.getLogger(__name__)


def _is_spectrogram_hdf5_dataset(obj: Any) -> bool:
    """Return whether an HDF5 object is a stored Spectrogram."""
    return is_hdf5_array_entry(obj, ndim=2, axes=("xunit", "yunit"))


def _epoch_seconds(series):
    """GPS seconds of ``series.epoch`` (``0.0`` if it has none), for a Matrix.

    A SpectrogramMatrix stores its ``epoch`` as a raw number; the timing state
    is carried separately (``inherit_time_reference``), so a relative series
    gives a relative matrix and the epoch is not reset to ``0.0`` (#725).
    """
    epoch = getattr(series, "epoch", None)
    if epoch is None:
        return 0.0
    return float(getattr(epoch, "gps", epoch))


def _resolve_crop_compat_args(*args, **kwargs):
    """Normalize deprecated crop arguments to (start, end, copy).

    Supports:
    - crop(start, end)
    - crop(start, end, inplace)  — 3rd positional = legacy inplace (bool)
    - crop(t0=..., t1=..., inplace=...)  — deprecated kwargs
    - crop(start=..., end=..., copy=...)  — modern API

    Raises TypeError for:
    - Too many positional args (>3)
    - Duplicate inplace (positional + keyword)
    - Unexpected keyword arguments (deterministic sorted output)
    """
    if len(args) > 3:
        raise TypeError(
            f"crop() takes at most 3 positional arguments ({len(args)} given)"
        )

    start = args[0] if len(args) > 0 else kwargs.pop("start", None)
    end = args[1] if len(args) > 1 else kwargs.pop("end", None)
    copy = True  # default

    # 3rd positional = legacy inplace
    positional_inplace = None
    if len(args) > 2:
        positional_inplace = args[2]

    # Legacy kwargs
    if "t0" in kwargs:
        warnings.warn("t0 is deprecated, use start", DeprecationWarning, stacklevel=3)
        start = kwargs.pop("t0")
    if "t1" in kwargs:
        warnings.warn("t1 is deprecated, use end", DeprecationWarning, stacklevel=3)
        end = kwargs.pop("t1")

    if "inplace" in kwargs:
        if positional_inplace is not None:
            raise TypeError(
                "Cannot specify inplace as both positional and keyword argument"
            )
        warnings.warn(
            "inplace is deprecated, use copy", DeprecationWarning, stacklevel=3
        )
        copy = not kwargs.pop("inplace")
    elif positional_inplace is not None:
        warnings.warn(
            "positional inplace is deprecated, use copy=",
            DeprecationWarning,
            stacklevel=3,
        )
        copy = not positional_inplace

    if "copy" in kwargs:
        copy = kwargs.pop("copy")

    if kwargs:
        raise TypeError(f"Unexpected keyword arguments: {sorted(kwargs)}")

    return start, end, copy


class SpectrogramList(PhaseMethodsMixin, UserList):
    """A list of Spectrogram objects.

    `SpectrogramList` is a specialized list designed to hold and
    manipulate multiple `Spectrogram` objects. It provides batch
    processing methods (e.g., `crop`, `rebin`, `bootstrap`) that operate
    on all entries at once.

    Parameters
    ----------
    initlist : iterable, optional
        An initial list of `Spectrogram` objects.

    Notes
    -----
    Spectrogram objects can be very large in memory. For large datasets,
    consider using `SpectrogramMatrix` for more efficient 3D/4D
    operations, or use the `inplace=True` option in methods like `rebin`
    when available.

    Key methods:

    .. autosummary::

       ~SpectrogramList.plot
       ~SpectrogramList.to_matrix
       ~SpectrogramList.bootstrap
       ~SpectrogramList.rebin
       ~SpectrogramList.crop

    Examples
    --------
    >>> from gwexpy.spectrogram import Spectrogram, SpectrogramList
    >>> import numpy as np
    >>> spec = Spectrogram(np.ones((2, 2)), dt=1, f0=0, df=1)
    >>> sl = SpectrogramList([spec])
    >>> sl
    [<Spectrogram([[1., 1.],
                  [1., 1.]],
                 unit=Unit(dimensionless),
                 name=None,
                 epoch=<Time object: scale='utc' format='gps' value=0.0>,
                 channel=None,
                 x0=<Quantity 0. s>,
                 dx=<Quantity 1. s>,
                 xindex=<Index [0., 1.] s>,
                 y0=<Quantity 0. Hz>,
                 dy=<Quantity 1. Hz>,
                 yindex=<Index [0., 1.] Hz>)>]

    """

    def __init__(self, initlist=None):
        super().__init__(initlist)
        if initlist:
            self._validate_items(self.data)

    # ``TimeSeriesList`` and ``FrequencySeriesList`` are ``list`` subclasses.
    # Keep their binary list-operator behavior even though this collection uses
    # ``UserList`` internally for validation: concatenation/repetition returns
    # a plain list, while ``*=`` retains the mutable collection instance.
    def __add__(self, other):
        return self.data + other

    def __radd__(self, other):
        return other + self.data

    def __mul__(self, other):
        return self.data * other

    def __rmul__(self, other):
        return other * self.data

    def _validate_items(self, items):
        for i, item in enumerate(items):
            if not isinstance(item, Spectrogram):
                if isinstance(item, BaseSpectrogram):
                    # Auto-convert to gwexpy Spectrogram
                    items[i] = item.view(Spectrogram)
                else:
                    raise TypeError(
                        f"Items must be of type Spectrogram, not {type(item)}"
                    )

    def __setitem__(self, index, item):
        if not isinstance(item, Spectrogram):
            if isinstance(item, BaseSpectrogram):
                item = item.view(Spectrogram)
            else:
                raise TypeError("Value must be a Spectrogram")
        self.data[index] = item

    def append(self, item):
        """Append a spectrogram, coercing compatible base objects when needed."""
        if not isinstance(item, Spectrogram):
            if isinstance(item, BaseSpectrogram):
                item = item.view(Spectrogram)
            else:
                raise TypeError("Can only append Spectrogram objects")
        super().append(item)

    def extend(self, other):
        """Extend the list with validated spectrogram objects."""
        self._validate_items(other)
        super().extend(other)

    def read(self, source, *args, **kwargs):
        """Read spectrograms into the list from HDF5."""
        format = kwargs.get("format", "hdf5")
        new_list = self.__class__()
        if format == "hdf5":
            with h5py.File(source, "r") as h5f:
                manifest_backed = has_hdf5_collection_manifest(h5f)
                layout = detect_hdf5_layout(h5f)
                order = read_hdf5_order(h5f) or list(h5f.keys())
                # ``read`` extends the receiver in place, so judge this call's
                # candidates rather than the size of the resulting list.
                skipped = SkippedHDF5Entries(type(self).__name__, source, len(order))
                if layout == LAYOUT_DATASET or layout is None:
                    for ds_name in order:
                        try:
                            new_list.append(
                                Spectrogram.read(h5f, format="hdf5", path=ds_name)
                            )
                        except ProvenanceSidecarError:
                            raise
                        except (KeyError, ValueError, TypeError, OSError) as e:
                            if manifest_backed:
                                raise
                            skipped.record(ds_name, e)
                    skipped.report()
                    self.extend(new_list)
                    return self
                if layout == LAYOUT_GROUP:
                    for grp_name in order:
                        grp = h5f[grp_name]
                        try:
                            new_list.append(
                                Spectrogram.read(grp, format="hdf5", path="data")
                            )
                        except ProvenanceSidecarError:
                            raise
                        except (KeyError, ValueError, TypeError, OSError) as e:
                            if manifest_backed:
                                raise
                            try:
                                new_list.append(Spectrogram.read(grp, format="hdf5"))
                            except ProvenanceSidecarError:
                                raise
                            except (KeyError, ValueError, TypeError, OSError) as e2:
                                if manifest_backed:
                                    raise e from e2
                                skipped.record(grp_name, e2, e)
                    skipped.report()
                    self.extend(new_list)
                    return self
            _h5py = require_optional("h5py")
            with _h5py.File(source, "r") as f:
                keys = sorted(f.keys(), key=lambda x: int(x) if x.isdigit() else x)
                for k in keys:
                    try:
                        new_list.append(Spectrogram.read(f[k], format="hdf5"))
                    except ProvenanceSidecarError:
                        raise
                    except (TypeError, ValueError, AttributeError):
                        pass
        else:
            raise NotImplementedError(f"Format {format} not supported")
        self.extend(new_list)
        return self

    def __reduce_ex__(self, protocol: SupportsIndex):
        return (list, (list(self),))

    def write(self, target, *args, **kwargs):
        """Write list to file."""
        format = kwargs.get("format", "hdf5")
        if format == "root" or (isinstance(target, str) and target.endswith(".root")):
            from gwexpy.interop import write_root_file

            return write_root_file(self, target, **kwargs)
        if format == "hdf5":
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
                    kind="SpectrogramList",
                    layout=requested_layout,
                    mode=mode,
                    append=append,
                    is_entry=_is_spectrogram_hdf5_dataset,
                    count=len(self),
                )
                for i, s in enumerate(self, start=len(order)):
                    key = safe_hdf5_key(str(i))
                    name = unique_hdf5_key(key, used=used)
                    if layout == LAYOUT_DATASET:
                        s.write(h5f, format="hdf5", path=name)
                    else:
                        grp = h5f.create_group(name)
                        s.write(grp, format="hdf5", path="data")
                    order.append(name)
                write_hdf5_manifest(
                    h5f,
                    kind="SpectrogramList",
                    layout=layout,
                    keymap=keymap,
                    order=order,
                )
        else:
            raise NotImplementedError(f"Format {format} not supported")

    def crop(self, *args, **kwargs):
        """Crop each spectrogram in time.

        Parameters
        ----------
        start : float, optional
            Start time.
        end : float, optional
            End time.
        copy : bool, optional
            If True (default), return a new list. If False, modify in place.
        *args, **kwargs
            Deprecated: ``t0``/``t1``/``inplace`` and positional ``inplace``
            are accepted for backwards compatibility but will be removed in
            a future release.

        """
        start, end, copy = _resolve_crop_compat_args(*args, **kwargs)

        if copy:
            target = self.__class__()
            for s in self:
                target.append(s.crop(start, end))
            return target
        else:
            for i, s in enumerate(self):
                self[i] = s.crop(start, end)
            return self

    def crop_frequencies(self, f0, f1, inplace=False):
        """Crop frequencies."""
        if inplace:
            target = self
        else:
            target = self.__class__()

        for i, s in enumerate(self):
            if hasattr(s, "crop_frequencies"):
                res = s.crop_frequencies(f0, f1)
            else:
                if isinstance(f0, u.Quantity):
                    f0 = f0.to(s.yunit).value
                if isinstance(f1, u.Quantity):
                    f1 = f1.to(s.yunit).value
                res = s.crop_frequencies(f0, f1)

            if inplace:
                self[i] = res
            else:
                target.append(res)
        if inplace:
            return self
        return target

    def rebin(self, dt, df, inplace=False):
        """Rebin each spectrogram."""
        if inplace:
            target = self
        else:
            target = self.__class__()

        for i, s in enumerate(self):
            if hasattr(s, "rebin"):
                res = s.rebin(dt, df)
                if inplace:
                    self[i] = res
                else:
                    target.append(res)
            else:
                raise NotImplementedError("rebin not supported")
        if inplace:
            return self
        return target

    def interpolate(self, dt, df, inplace=False):
        """Interpolate each spectrogram."""
        if inplace:
            target = self
        else:
            target = self.__class__()
        for i, s in enumerate(self):
            if hasattr(s, "interpolate"):
                res = s.interpolate(dt, df)
                if inplace:
                    self[i] = res
                else:
                    target.append(res)
            else:
                raise NotImplementedError("interpolate not supported")
        if inplace:
            return self
        return target

    def plot(self, **kwargs):
        """Plot all spectrograms stacked vertically."""
        from gwexpy.interop._registry import ConverterRegistry

        Plot = ConverterRegistry.get_constructor("Plot")

        if "separate" not in kwargs:
            kwargs["separate"] = True
        if "sharex" not in kwargs:
            kwargs["sharex"] = True

        # We pass self directly to Plot
        return Plot(self, **kwargs)

    def plot_summary(self, **kwargs):
        """Plot the list as spectrograms with percentile summaries."""
        from gwexpy.plot.plot import plot_summary

        return plot_summary(self, **kwargs)

    def to_matrix(self):
        """Convert to SpectrogramMatrix (N, Time, Freq).

        Validation follows SeriesMatrix base rules:

        - Shape must be identical across elements.
        - Times/frequencies are compared by converting to reference (first element)
          unit using .to_value(), then requiring np.array_equal (no tolerance).
          (Reuses gwexpy.types.seriesmatrix_validation logic).
        - Units, names, and channels may differ and are preserved per-element
          in the matrix's MetaDataMatrix.

        Returns
        -------
        SpectrogramMatrix
            3D array of (N, Time, Freq) with per-element metadata.

        Raises
        ------
        ValueError
            If shape or axes differ after unit conversion.

        """
        import numpy as np

        from gwexpy.types.metadata import MetaData, MetaDataMatrix
        from gwexpy.types.seriesmatrix_validation import (
            check_shape_xindex_compatibility,
        )

        from .matrix import SpectrogramMatrix

        if not self:
            return SpectrogramMatrix(np.empty((0, 0, 0)))

        require_uniform_time_reference(self)
        s0 = self[0]
        shape0 = s0.shape
        times0 = s0.times
        freqs0 = s0.frequencies

        # Helper to reuse seriesmatrix_validation logic for arbitrary arrays
        class AxisWrapper:
            def __init__(self, shape, xindex):
                self.shape = shape
                self.xindex = xindex

        for i, s in enumerate(self[1:], start=1):
            # Check times equality (reusing base validation logic)
            try:
                check_shape_xindex_compatibility(
                    AxisWrapper(shape0, times0), AxisWrapper(s.shape, s.times)
                )
            except ValueError as e:
                raise ValueError(f"Times mismatch at index {i}: {e}")

            # Check frequencies equality (reusing base validation logic)
            try:
                check_shape_xindex_compatibility(
                    AxisWrapper(shape0, freqs0), AxisWrapper(s.shape, s.frequencies)
                )
            except ValueError as e:
                raise ValueError(f"Frequencies mismatch at index {i}: {e}")

        arr = np.stack([s.value for s in self])

        # Build per-element metadata (N, 1) for 3D matrix
        N = len(self)
        meta_arr = np.empty((N, 1), dtype=object)
        for i, s in enumerate(self):
            meta_arr[i, 0] = MetaData(
                name=getattr(s, "name", "") or "",
                channel=getattr(s, "channel", "") or "",
                unit=getattr(s, "unit", None),
            )
        meta_matrix = MetaDataMatrix(meta_arr)

        global_unit = s0.unit if all(s.unit == s0.unit for s in self) else None
        return inherit_time_reference(
            SpectrogramMatrix(
                arr,
                times=times0,
                frequencies=freqs0,
                meta=meta_matrix,
                name=None,
                unit=global_unit,
                epoch=_epoch_seconds(s0),
            ),
            s0,
        )

    def to_torch(self, *args, **kwargs) -> list:
        """Convert each item to torch.Tensor. Returns a list."""
        return [s.to_torch(*args, **kwargs) for s in self]

    def to_tensorflow(self, *args, **kwargs) -> list:
        """Convert each item to tensorflow.Tensor. Returns a list."""
        return [s.to_tensorflow(*args, **kwargs) for s in self]

    def to_jax(self, *args, **kwargs) -> list:
        """Convert each item to jax.Array. Returns a list."""
        return [s.to_jax(*args, **kwargs) for s in self]

    def to_cupy(self, *args, **kwargs) -> list:
        """Convert each item to cupy.ndarray. Returns a list."""
        return [s.to_cupy(*args, **kwargs) for s in self]

    def to_dask(self, *args, **kwargs) -> list:
        """Convert each item to dask.array. Returns a list."""
        return [s.to_dask(*args, **kwargs) for s in self]

    def bootstrap(self, *args, **kwargs):
        """Estimate robust ASD from each spectrogram in the list (returns FrequencySeriesList)."""
        from gwexpy.interop._registry import ConverterRegistry

        FrequencySeriesList = ConverterRegistry.get_constructor("FrequencySeriesList")

        new_list = FrequencySeriesList()
        for v in self:
            new_list.append(v.bootstrap(*args, **kwargs))
        return new_list

    def radian(self, unwrap: bool = False) -> SpectrogramList:
        """Compute phase (in radians) of each spectrogram."""
        return self.__class__([s.radian(unwrap=unwrap) for s in self])

    def degree(self, unwrap: bool = False) -> SpectrogramList:
        """Compute phase (in degrees) of each spectrogram."""
        return self.__class__([s.degree(unwrap=unwrap) for s in self])


class SpectrogramDict(PlotMixin, PhaseMethodsMixin, UserDict):
    """A dictionary of Spectrogram objects, indexed by name.

    `SpectrogramDict` is a specialized dictionary designed to hold
    and manipulate multiple `Spectrogram` objects simultaneously.
    It supports batch I/O (HDF5), normalization, and conversion to
    multivariate `SpectrogramMatrix`.

    Parameters
    ----------
    dict : mapping, optional
        A mapping or iterable of `(key, Spectrogram)` pairs.

    **kwargs
        Additional keyword arguments for the dictionary.

    Notes
    -----
    Spectrogram objects can be very large in memory. For large datasets,
    prefer `SpectrogramMatrix` or HDF5-backed storage.

    Key methods:

    .. autosummary::

       ~SpectrogramDict.read
       ~SpectrogramDict.write
       ~SpectrogramDict.plot
       ~SpectrogramDict.to_matrix
       ~SpectrogramDict.rebin

    Examples
    --------
    >>> from gwexpy.spectrogram import Spectrogram, SpectrogramDict
    >>> import numpy as np
    >>> sd = SpectrogramDict()
    >>> sd['H1'] = Spectrogram(np.ones((2, 2)), dt=1, f0=0, df=1)
    >>> sd
    {'H1': <Spectrogram([[1., 1.],
                  [1., 1.]],
                 unit=Unit(dimensionless),
                 name=None,
                 epoch=<Time object: scale='utc' format='gps' value=0.0>,
                 channel=None,
                 x0=<Quantity 0. s>,
                 dx=<Quantity 1. s>,
                 xindex=<Index [0., 1.] s>,
                 y0=<Quantity 0. Hz>,
                 dy=<Quantity 1. Hz>,
                 yindex=<Index [0., 1.] Hz>)>}

    """

    def __init__(self, dict=None, **kwargs):
        self.data = {}
        if dict is not None:
            self.update(dict)
        if kwargs:
            self.update(kwargs)

    def __setitem__(self, key, item):
        if not isinstance(item, Spectrogram):
            if isinstance(item, BaseSpectrogram):
                item = item.view(Spectrogram)
            else:
                raise TypeError("Value must be a Spectrogram")
        self.data[key] = item

    def update(self, other=None, **kwargs):  # type: ignore[override]
        """Update the dictionary with validated spectrogram objects."""
        if other is not None:
            if isinstance(other, dict):
                for k, v in other.items():
                    self[k] = v
            elif hasattr(other, "keys"):
                for k in other.keys():
                    self[k] = other[k]
            else:
                for k, v in other:
                    self[k] = v
        for k, v in kwargs.items():
            self[k] = v

    def read(self, source, *args, **kwargs):
        """Read dictionary from HDF5 file keys -> dict keys.

        ``format="root.datadisplay"`` instead reads the dataDisplay
        ``FFTTIME`` plots of a ROOT file; see
        :func:`gwexpy.spectrogram.io.datadisplay_root.read_spectrogramdict_datadisplay`.
        """
        format = kwargs.get("format", "hdf5")
        if format == "root.datadisplay":
            from .io.datadisplay_root import read_spectrogramdict_datadisplay

            if args:
                raise TypeError(
                    "format='root.datadisplay' takes channels=... as a keyword, "
                    f"not {len(args)} positional argument(s)"
                )
            reader_kwargs = {k: v for k, v in kwargs.items() if k != "format"}
            self.update(read_spectrogramdict_datadisplay(source, **reader_kwargs))
            return self
        if format == "hdf5":
            with h5py.File(source, "r") as h5f:
                manifest_backed = has_hdf5_collection_manifest(h5f)
                layout = detect_hdf5_layout(h5f)
                keymap = read_hdf5_keymap(h5f)
                order = read_hdf5_order(h5f) or list(h5f.keys())
                # ``read`` updates the receiver in place, so judge this call's
                # candidates rather than the size of the resulting dict.
                skipped = SkippedHDF5Entries(type(self).__name__, source, len(order))
                if layout == LAYOUT_DATASET or layout is None:
                    for ds_name in order:
                        try:
                            s = Spectrogram.read(h5f, format="hdf5", path=ds_name)
                        except ProvenanceSidecarError:
                            raise
                        except (KeyError, ValueError, TypeError, OSError) as e:
                            if manifest_backed:
                                raise
                            skipped.record(ds_name, e)
                            continue
                        key = keymap.get(ds_name, ds_name)
                        self[key] = s
                    skipped.report()
                    return self
                if layout == LAYOUT_GROUP:
                    for grp_name in order:
                        grp = h5f[grp_name]
                        try:
                            s = Spectrogram.read(grp, format="hdf5", path="data")
                        except ProvenanceSidecarError:
                            raise
                        except (KeyError, ValueError, TypeError, OSError) as e:
                            if manifest_backed:
                                raise
                            try:
                                s = Spectrogram.read(grp, format="hdf5")
                            except ProvenanceSidecarError:
                                raise
                            except (KeyError, ValueError, TypeError, OSError) as e2:
                                if manifest_backed:
                                    raise e from e2
                                skipped.record(grp_name, e2, e)
                                continue
                        key = keymap.get(grp_name, grp_name)
                        self[key] = s
                    skipped.report()
                    return self
            _h5py = require_optional("h5py")
            with _h5py.File(source, "r") as f:
                for k in f.keys():
                    try:
                        s = Spectrogram.read(f[k], format="hdf5")
                        self[k] = s
                    except ProvenanceSidecarError:
                        raise
                    except (TypeError, ValueError, AttributeError):
                        pass
        else:
            raise NotImplementedError(f"Format {format} not supported")
        return self

    def __reduce_ex__(self, protocol: SupportsIndex):
        return (dict, (dict(self),))

    def write(self, target, *args, **kwargs):
        """Write dictionary to file."""
        format = kwargs.get("format", "hdf5")
        if format == "root" or (isinstance(target, str) and target.endswith(".root")):
            from gwexpy.interop import write_root_file

            return write_root_file(self, target, **kwargs)
        if format == "hdf5":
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
                    kind="SpectrogramDict",
                    layout=requested_layout,
                    mode=mode,
                    append=append,
                    is_entry=_is_spectrogram_hdf5_dataset,
                    keys=self,
                )
                for key, s in self.items():
                    safe = safe_hdf5_key(str(key))
                    name = unique_hdf5_key(safe, used=used)
                    if layout == LAYOUT_DATASET:
                        s.write(h5f, format="hdf5", path=name)
                    else:
                        grp = h5f.create_group(name)
                        s.write(grp, format="hdf5", path="data")
                    keymap[name] = str(key)
                    order.append(name)
                write_hdf5_manifest(
                    h5f,
                    kind="SpectrogramDict",
                    layout=layout,
                    keymap=keymap,
                    order=order,
                )
        else:
            raise NotImplementedError(f"Format {format} not supported")

    def crop(self, *args, **kwargs):
        """Crop each spectrogram in time.

        Parameters
        ----------
        start : float, optional
            Start time.
        end : float, optional
            End time.
        copy : bool, optional
            If True (default), return a new dict. If False, modify in place.
        *args, **kwargs
            Deprecated: ``t0``/``t1``/``inplace`` and positional ``inplace``
            are accepted for backwards compatibility but will be removed in
            a future release.

        Returns
        -------
        SpectrogramDict

        """
        start, end, copy = _resolve_crop_compat_args(*args, **kwargs)

        if copy:
            target = self.__class__()
            for k, v in self.items():
                target[k] = v.crop(start, end)
            return target
        else:
            for k, v in self.items():
                self[k] = v.crop(start, end)
            return self

    def crop_frequencies(self, f0, f1, inplace=False):
        """Crop each spectrogram in frequency.

        Parameters
        ----------
        f0, f1 : float or Quantity
            Start and end frequencies.
        inplace : bool, optional
            If True, modify in place.

        Returns
        -------
        SpectrogramDict

        """
        if inplace:
            target = self
        else:
            target = self.__class__()
        for k, v in self.items():
            if hasattr(v, "crop_frequencies"):
                res = v.crop_frequencies(f0, f1)
            else:
                if isinstance(f0, u.Quantity):
                    f0 = f0.to(v.yunit).value
                if isinstance(f1, u.Quantity):
                    f1 = f1.to(v.yunit).value
                res = v.crop_frequencies(f0, f1)

            if inplace:
                self[k] = res
            else:
                target[k] = res
        if inplace:
            return self
        return target

    def rebin(self, dt, df, inplace=False):
        """Rebin each spectrogram to new time/frequency resolution.

        Parameters
        ----------
        dt : float
            New time bin size.
        df : float
            New frequency bin size.
        inplace : bool, optional
            If True, modify in place.

        Returns
        -------
        SpectrogramDict

        """
        if inplace:
            target = self
        else:
            target = self.__class__()
        for k, v in self.items():
            if hasattr(v, "rebin"):
                res = v.rebin(dt, df)
                if inplace:
                    self[k] = res
                else:
                    target[k] = res
            else:
                raise NotImplementedError("rebin not supported")
        if inplace:
            return self
        return target

    def interpolate(self, dt, df, inplace=False):
        """Interpolate each spectrogram to new resolution.

        Parameters
        ----------
        dt : float
            New time resolution.
        df : float
            New frequency resolution.
        inplace : bool, optional
            If True, modify in place.

        Returns
        -------
        SpectrogramDict

        """
        if inplace:
            target = self
        else:
            target = self.__class__()
        for k, v in self.items():
            if hasattr(v, "interpolate"):
                res = v.interpolate(dt, df)
                if inplace:
                    self[k] = res
                else:
                    target[k] = res
            else:
                raise NotImplementedError("interpolate not supported")
        if inplace:
            return self
        return target

    def plot_summary(self, **kwargs):
        """Plot the dictionary as spectrograms with percentile summaries."""
        from gwexpy.plot.plot import plot_summary

        return plot_summary(self, **kwargs)

    def to_matrix(self):
        """Convert to SpectrogramMatrix.

        Validation follows SeriesMatrix base rules:

        - Shape must be identical across elements.
        - Times/frequencies are compared by converting to reference (first element)
          unit using .to_value(), then requiring np.array_equal (no tolerance).
          (Reuses gwexpy.types.seriesmatrix_validation logic).
        - Units, names, and channels may differ and are preserved per-element
          in the matrix's MetaDataMatrix.

        Returns
        -------
        SpectrogramMatrix
            3D array of (N, Time, Freq) with per-element metadata.

        Raises
        ------
        ValueError
            If shape or axes differ after unit conversion.

        """
        import numpy as np

        from gwexpy.types.metadata import MetaData, MetaDataMatrix
        from gwexpy.types.seriesmatrix_validation import (
            check_shape_xindex_compatibility,
        )

        from .matrix import SpectrogramMatrix

        vals = list(self.values())
        keys = list(self.keys())
        if not vals:
            return SpectrogramMatrix(np.empty((0, 0, 0)))

        require_uniform_time_reference(vals)
        s0 = vals[0]
        shape0 = s0.shape
        times0 = s0.times
        freqs0 = s0.frequencies

        # Helper to reuse seriesmatrix_validation logic for arbitrary arrays
        class AxisWrapper:
            def __init__(self, shape, xindex):
                self.shape = shape
                self.xindex = xindex

        for i, s in enumerate(vals[1:], start=1):
            # Check times equality (reusing base validation logic)
            try:
                check_shape_xindex_compatibility(
                    AxisWrapper(shape0, times0), AxisWrapper(s.shape, s.times)
                )
            except ValueError as e:
                raise ValueError(f"Times mismatch at key {keys[i]}: {e}")

            # Check frequencies equality (reusing base validation logic)
            try:
                check_shape_xindex_compatibility(
                    AxisWrapper(shape0, freqs0), AxisWrapper(s.shape, s.frequencies)
                )
            except ValueError as e:
                raise ValueError(f"Frequencies mismatch at key {keys[i]}: {e}")

        arr = np.stack([s.value for s in vals])

        # Build per-element metadata (N, 1) for 3D matrix
        N = len(vals)
        meta_arr = np.empty((N, 1), dtype=object)
        for i, s in enumerate(vals):
            meta_arr[i, 0] = MetaData(
                name=getattr(s, "name", "") or "",
                channel=getattr(s, "channel", "") or "",
                unit=getattr(s, "unit", None),
            )
        meta_matrix = MetaDataMatrix(meta_arr)

        global_unit = s0.unit if all(s.unit == s0.unit for s in vals) else None
        return inherit_time_reference(
            SpectrogramMatrix(
                arr,
                times=times0,
                frequencies=freqs0,
                rows=keys,
                meta=meta_matrix,
                name=None,
                unit=global_unit,
                epoch=_epoch_seconds(s0),
            ),
            s0,
        )

    def to_torch(self, *args, **kwargs) -> dict:
        """Convert each item to torch.Tensor. Returns a dict."""
        return {k: v.to_torch(*args, **kwargs) for k, v in self.items()}

    def to_tensorflow(self, *args, **kwargs) -> dict:
        """Convert each item to tensorflow.Tensor. Returns a dict."""
        return {k: v.to_tensorflow(*args, **kwargs) for k, v in self.items()}

    def to_jax(self, *args, **kwargs) -> dict:
        """Convert each item to jax.Array. Returns a dict."""
        return {k: v.to_jax(*args, **kwargs) for k, v in self.items()}

    def to_cupy(self, *args, **kwargs) -> dict:
        """Convert each item to cupy.ndarray. Returns a dict."""
        return {k: v.to_cupy(*args, **kwargs) for k, v in self.items()}

    def to_dask(self, *args, **kwargs) -> dict:
        """Convert each item to dask.array. Returns a dict."""
        return {k: v.to_dask(*args, **kwargs) for k, v in self.items()}

    def bootstrap(self, *args, **kwargs):
        """Estimate robust ASD from each spectrogram in the dict (returns FrequencySeriesDict)."""
        from gwexpy.interop._registry import ConverterRegistry

        FrequencySeriesDict = ConverterRegistry.get_constructor("FrequencySeriesDict")

        new_dict = FrequencySeriesDict()
        for k, v in self.items():
            new_dict[k] = v.bootstrap(*args, **kwargs)
        return new_dict

    def radian(self, unwrap: bool = False) -> SpectrogramDict:
        """Compute phase (in radians) of each spectrogram."""
        new_dict = self.__class__()
        for k, v in self.items():
            new_dict[k] = v.radian(unwrap=unwrap)
        return new_dict

    def degree(self, unwrap: bool = False) -> SpectrogramDict:
        """Compute phase (in degrees) of each spectrogram."""
        new_dict = self.__class__()
        for k, v in self.items():
            new_dict[k] = v.degree(unwrap=unwrap)
        return new_dict
