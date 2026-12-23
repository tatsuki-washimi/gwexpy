from __future__ import annotations

import json
import os
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from astropy import units as u

from gwexpy.interop._optional import require_optional
from gwexpy.time._reference import get_time_reference, set_time_reference

from .metadata import MetaData, MetaDataDict, MetaDataMatrix

if TYPE_CHECKING:
    from gwexpy.types.typing import IndexLike


def _to_json_native(value):
    """Convert scalar-like labels to JSON-serializable native values.

    Mirrors the NetCDF4/Zarr key encoders so HDF5 round-trips row/column key
    *types* (int, tuple, nested) instead of coercing everything to ``str``.
    """
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, (list, tuple)):
        return [_to_json_native(item) for item in value]
    if not isinstance(value, (bool, int, float, str, type(None))):
        return str(value)
    return value


def _decode_matrix_key(raw):
    """Deserialize a JSON-encoded row/col key; fall back to string labels."""
    if isinstance(raw, bytes):
        raw = raw.decode()

    def _normalize(decoded):
        if isinstance(decoded, list):
            return tuple(_normalize(item) for item in decoded)
        return decoded

    try:
        return _normalize(json.loads(raw))
    except (json.JSONDecodeError, TypeError, ValueError):
        return str(raw)


def _path_suffix(target: Any) -> str:
    """Return the lower-case suffix of a single path-like, else ``""``.

    File-like objects and lists/tuples of paths have no suffix to infer a
    format from.
    """
    if isinstance(target, (str, os.PathLike)):
        return Path(target).suffix.lower()
    return ""


def _encode_attrs_json(attrs: Any) -> str | None:
    """Encode matrix ``attrs`` for the HDF5 ``attrs_json`` attribute.

    Returns `None` when there are no attrs to store.

    Raises
    ------
    TypeError
        If ``attrs`` cannot be represented in the JSON-based ``attrs_json``
        format (for example an `astropy.units.Quantity` or array value, or a
        circular reference).  The message names the offending top-level keys.

    """
    if attrs is None:
        return None
    try:
        return json.dumps(attrs)
    except (TypeError, ValueError) as exc:
        bad: list[str] = []
        if isinstance(attrs, dict):
            for key, value in attrs.items():
                try:
                    json.dumps({key: value})
                except (TypeError, ValueError):
                    bad.append(f"{key!r} ({type(value).__name__})")
        detail = f" Unsupported entries: {', '.join(bad)}." if bad else ""
        msg = (
            "SeriesMatrix attrs cannot be stored in HDF5: the 'attrs_json' "
            "format only holds JSON-serializable values (str, int, float, "
            f"bool, None, list, dict).{detail} Convert them to JSON-native "
            f"values before writing. ({exc})"
        )
        raise TypeError(msg) from exc


def _write_axis_group(h5file: Any, name: str, axis: Any) -> None:
    """Store coordinate ``axis`` as ``<name>/value`` with an optional unit."""
    group = h5file.create_group(name)
    if isinstance(axis, u.Quantity):
        group.create_dataset("value", data=np.asarray(axis.value))
        group.attrs["unit"] = str(axis.unit)
    else:
        group.create_dataset("value", data=np.asarray(axis))


def _read_axis_group(h5file: Any, name: str) -> Any:
    """Return the coordinate axis stored by `_write_axis_group`."""
    group = h5file[name]
    values = group["value"][:]
    unit = group.attrs.get("unit", None)
    return u.Quantity(values, unit) if unit else values


class SeriesMatrixIOMixin:
    """Mixin for SeriesMatrix I/O and display operations."""

    # Names of coordinate axes, beyond ``xindex``, that a subclass stores
    # independently and that HDF5 must therefore carry.  Each name is both the
    # attribute read on write and the constructor keyword passed on read.
    _hdf5_extra_axes: tuple[str, ...] = ()

    if TYPE_CHECKING:
        _value: np.ndarray
        value: np.ndarray
        x0: Any
        dx: Any
        name: str | None
        epoch: float | int | None
        attrs: dict[str, Any] | None
        rows: MetaDataDict
        cols: MetaDataDict
        meta: MetaDataMatrix
        shape: tuple[int, ...]
        ndim: int

        @property
        def xindex(self) -> IndexLike | None: ...  # noqa: D102

        @xindex.setter
        def xindex(self, value: IndexLike | None) -> None: ...

        @property
        def xunit(self) -> u.Unit | None: ...  # noqa: D102

        @property
        def N_samples(self) -> int: ...  # noqa: D102

        @property
        def shape3D(self) -> tuple[int, ...]: ...  # noqa: D102

        def row_keys(self) -> tuple[Any, ...]: ...  # noqa: D102
        def col_keys(self) -> tuple[Any, ...]: ...  # noqa: D102
        def row_index(self, key: Any) -> int: ...  # noqa: D102
        def col_index(self, key: Any) -> int: ...  # noqa: D102

    # -- I/O (HDF5) -------------------------------------------------
    def to_pandas(self, format="wide"):
        """Convert the matrix to a pandas DataFrame."""
        pd = require_optional("pandas")
        if format == "wide":
            N, M, K = self._value.shape
            val_T = np.moveaxis(self._value, -1, 0)
            val_flat = val_T.reshape(K, -1)
            r_keys = list(self.row_keys())
            c_keys = list(self.col_keys())
            col_names = [f"{r}_{c}" for r in r_keys for c in c_keys]
            xidx = self.xindex
            idx_name = "index"
            if isinstance(xidx, u.Quantity):
                idx_name = f"index [{xidx.unit}]"
                xidx = xidx.value
            df = pd.DataFrame(val_flat, index=xidx, columns=col_names)
            df.index.name = idx_name
            return df
        elif format == "long":
            N, M, K = self._value.shape
            r_keys = list(self.row_keys())
            c_keys = list(self.col_keys())
            xidx = self.xindex
            if isinstance(xidx, u.Quantity):
                xidx = xidx.value
            if xidx is None:
                xidx = np.arange(K)
            long_index = np.tile(np.asarray(xidx), N * M)
            val_list = []
            row_list = []
            col_list = []
            for r in r_keys:
                for c in c_keys:
                    i = self.row_index(r)
                    j = self.col_index(c)
                    val_list.append(self._value[i, j])
                    row_list.extend([r] * K)
                    col_list.extend([c] * K)
            long_values = np.concatenate(val_list)
            df = pd.DataFrame(
                {
                    "index": long_index,
                    "row": row_list,
                    "col": col_list,
                    "value": long_values,
                }
            )
            return df
        else:
            raise ValueError(f"Unknown format: {format}")

    def write(self, target, format=None, **kwargs):
        """Write the matrix to a file.

        Parameters
        ----------
        target : str, path-like or file-like
            Destination.
        format : str, optional
            File format.  If `None`, inferred from the extension of a
            path-like ``target``.
        **kwargs
            Additional arguments passed to the writer.

        Raises
        ------
        ValueError
            If ``format`` is `None` and no format can be identified.  An
            error raised by an identified or explicitly selected writer (for
            example `OSError` or a missing optional backend `ImportError`)
            propagates unchanged.

        """
        from astropy.io.registry import IORegistryError
        from gwpy.io.registry import default_registry as io_registry

        from gwexpy._bootstrap import register_all

        register_all()

        if format is None:
            ext = _path_suffix(target)
            if ext in [".h5", ".hdf5", ".hdf"]:
                format = "hdf5"
            elif ext == ".csv":
                format = "csv"
            elif ext in [".parquet", ".pq"]:
                format = "parquet"

        if format == "hdf5":
            return self.to_hdf5(target, **kwargs)
        if format == "csv":
            df = self.to_pandas(format="wide")
            return df.to_csv(target, **kwargs)
        if format == "parquet":
            df = self.to_pandas(format="wide")
            return df.to_parquet(target, **kwargs)

        # Fall back to unified registry.  Only a genuine identification failure
        # (the registry found no format for this target) gets the friendlier
        # message; an error raised by an identified or explicitly selected
        # writer (OSError, missing optional backend, ...) propagates unchanged.
        try:
            return io_registry.write(self, target, format=format, **kwargs)
        except IORegistryError as exc:
            if format is not None:
                raise
            raise ValueError(
                f"Could not identify format for {target}. "
                "Please specify 'format' argument."
            ) from exc

    def to_hdf5(self, filepath, **kwargs):
        """Write matrix to HDF5 file.

        ``attrs`` are stored as JSON in the ``attrs_json`` file attribute.

        Raises
        ------
        TypeError
            If ``attrs`` contains a value that is not JSON-serializable.  The
            check runs before the target is opened, so an existing file is
            left untouched.

        """
        import h5py  # noqa: F401 - availability check

        # Validate before opening in truncate mode: a failed attrs encoding
        # must neither drop the entry silently nor destroy an existing file.
        attrs_json = _encode_attrs_json(getattr(self, "attrs", None))

        # Resolve the cadence before opening in truncate mode too.  For a
        # zero- or one-sample axis there is no inferable interval, so omit the
        # optional cadence metadata and let readers use the stored xindex.
        # Other failures (for example, a broken explicit axis) must propagate
        # before an existing target can be truncated.
        try:
            cadence = self.dx
        except (AttributeError, IndexError):
            cadence = None
        if cadence is None:
            cadence_value = None
            cadence_unit = None
        else:
            cadence_value = float(cadence.value)
            cadence_unit = str(cadence.unit)

        with h5py.File(filepath, "w", **kwargs) as f:
            f.attrs["name"] = str(getattr(self, "name", ""))
            f.attrs["gwexpy_time_reference"] = get_time_reference(self)
            if cadence_value is not None:
                f.attrs["gwexpy_dx"] = cadence_value
                f.attrs["gwexpy_dx_unit"] = cadence_unit
            try:
                f.attrs["epoch"] = float(getattr(self, "epoch", 0.0))
            except (IndexError, KeyError, TypeError, ValueError, AttributeError):
                pass
            if attrs_json is not None:
                f.attrs["attrs_json"] = attrs_json
            f.create_dataset("data", data=self.value)
            _write_axis_group(f, "xindex", self.xindex)
            for axis_name in self._hdf5_extra_axes:
                axis = getattr(self, axis_name, None)
                if axis is not None:
                    _write_axis_group(f, axis_name, axis)
            meta_grp = f.create_group("meta")
            units = np.vectorize(lambda u_: "" if u_ is None else str(u_))(
                self.meta.units
            )
            names = np.vectorize(lambda n: "" if n is None else str(n))(self.meta.names)
            channels = np.vectorize(lambda c: "" if c is None else str(c))(
                self.meta.channels
            )
            meta_grp.create_dataset("units", data=units.astype("S"))
            meta_grp.create_dataset("names", data=names.astype("S"))
            meta_grp.create_dataset("channels", data=channels.astype("S"))
            row_grp = f.create_group("rows")
            row_grp.attrs["key_format"] = "json"
            row_grp.create_dataset(
                "keys",
                data=np.array(
                    [json.dumps(_to_json_native(k)) for k in self.rows.keys()],
                    dtype="S",
                ),
            )
            row_grp.create_dataset(
                "names",
                data=np.array([str(v.name) for v in self.rows.values()], dtype="S"),
            )
            row_grp.create_dataset(
                "units",
                data=np.array([str(v.unit) for v in self.rows.values()], dtype="S"),
            )
            row_grp.create_dataset(
                "channels",
                data=np.array([str(v.channel) for v in self.rows.values()], dtype="S"),
            )
            col_grp = f.create_group("cols")
            col_grp.attrs["key_format"] = "json"
            col_grp.create_dataset(
                "keys",
                data=np.array(
                    [json.dumps(_to_json_native(k)) for k in self.cols.keys()],
                    dtype="S",
                ),
            )
            col_grp.create_dataset(
                "names",
                data=np.array([str(v.name) for v in self.cols.values()], dtype="S"),
            )
            col_grp.create_dataset(
                "units",
                data=np.array([str(v.unit) for v in self.cols.values()], dtype="S"),
            )
            col_grp.create_dataset(
                "channels",
                data=np.array([str(v.channel) for v in self.cols.values()], dtype="S"),
            )

    ##### Visualizations #####
    def __repr__(self):
        try:
            return f"<SeriesMatrix shape={self.shape3D} rows={self.row_keys()} cols={self.col_keys()}>"
        except (IndexError, KeyError, TypeError, ValueError, AttributeError):
            return "<SeriesMatrix (incomplete or empty)>"

    def __str__(self):
        info = (
            f"SeriesMatrix(shape={self._value.shape},  name='{self.name}')\n"
            f"  epoch   : {self.epoch}\n"
            f"  x0      : {self.x0}\n"
            f"  dx      : {self.dx}\n"
            f"  xunit   : {self.xunit}\n"
            f"  samples : {self.N_samples}\n"
        )
        info += "\n[ Row metadata ]\n" + str(self.rows)
        info += "\n\n[ Column metadata ]\n" + str(self.cols)
        if hasattr(self, "meta"):
            info += "\n\n[ Elements metadata ]\n" + str(self.meta)
        return info

    def _repr_html_(self):
        html = f"<h3>SeriesMatrix: shape={self._value.shape}, name='{json.dumps(str(self.name))[1:-1]}'</h3>"
        html += f"<ul><li><b>epoch:</b> {self.epoch}</li><li><b>x0:</b> {self.x0}, <b>dx:</b> {self.dx}, <b>N_samples:</b> {self.N_samples}</li><li><b>xunit:</b> {self.xunit}</li></ul>"
        html += "<h4>Row Metadata</h4>" + self.rows._repr_html_()
        html += "<h4>Column Metadata</h4>" + self.cols._repr_html_()
        if hasattr(self, "meta"):
            html += "<h4>Element Metadata</h4>" + self.meta._repr_html_()
        if self.attrs:
            html += f"<h4>Attributes</h4><pre>{json.dumps(self.attrs, indent=2)}</pre>"
        return html

    @classmethod
    def read(cls, source, format=None, **kwargs):
        """Read a SeriesMatrix from file.

        Parameters
        ----------
        source : str, path-like, or binary file-like object
            Path to the file.  HDF5 can also be read from an open binary
            file-like object (a file opened with ``"rb"``, or `io.BytesIO`)
            with ``format="hdf5"``.  The reader does not close it; closing it
            is up to the caller.  The stream position is not restored, so call
            ``seek(0)`` before reading it again.
        format : str, optional
            File format. If None, inferred from extension.
        **kwargs
            Additional arguments passed to the reader.

        Returns
        -------
        SeriesMatrix
            The loaded matrix.

        Raises
        ------
        ValueError
            If ``format`` is `None` and no format can be identified.  An
            error raised by an identified or explicitly selected reader (for
            example `FileNotFoundError` or a missing optional backend
            `ImportError`) propagates unchanged.

        """
        import warnings

        import h5py  # noqa: F401 - availability check
        from astropy.io.registry import IORegistryError
        from gwpy.io.registry import default_registry as io_registry

        from gwexpy._bootstrap import register_all

        register_all()

        # ``source`` may be a single path, a file-like object, or a list/tuple
        # of paths (multi-store reads); only single path-likes have a suffix.
        _ext = _path_suffix(source)
        if format is None and _ext in [".h5", ".hdf5", ".hdf"]:
            format = "hdf5"

        # These warnings describe the matrix writer's wide value exports.
        # Parquet availability depends on a reader being registered for this
        # matrix class.
        if format == "csv" or (format is None and _ext == ".csv"):
            warnings.warn(
                "Reading a matrix from CSV/Parquet is a value import only: "
                "row/column keys, per-element metadata, units and attrs are "
                "NOT preserved (synthetic keys are generated). Use HDF5, "
                "NetCDF4 or Zarr for a metadata-preserving round-trip.",
                UserWarning,
                stacklevel=2,
            )
        elif format == "parquet" or (format is None and _ext in {".parquet", ".pq"}):
            warnings.warn(
                "Matrix Parquet files written by this class are wide value exports. "
                "Reading them requires a reader registered for this matrix class.",
                UserWarning,
                stacklevel=2,
            )

        if format != "hdf5":
            # Fall back to unified registry.  Only a genuine identification
            # failure gets the friendlier message; an error raised by an
            # identified or explicitly selected reader (missing file, backend
            # failure, missing optional backend, ...) propagates unchanged.
            try:
                return io_registry.read(cls, source, format=format, **kwargs)
            except IORegistryError as exc:
                if format is not None:
                    raise
                raise ValueError(
                    f"Could not identify format for {source}. "
                    "Please specify 'format' argument."
                ) from exc

        with h5py.File(source, "r") as f:
            data = f["data"][:]

            xindex = _read_axis_group(f, "xindex")
            # A file without the group predates the axis being stored; the
            # axis is then left unset rather than invented.
            extra_axes = {
                axis_name: _read_axis_group(f, axis_name)
                for axis_name in cls._hdf5_extra_axes
                if axis_name in f
            }

            name = f.attrs.get("name", "")
            time_reference = f.attrs.get("gwexpy_time_reference", "absolute")
            try:
                epoch = f.attrs.get("epoch", 0.0)
            except (IndexError, KeyError, TypeError, ValueError, AttributeError):
                epoch = 0.0
            has_cadence_value = "gwexpy_dx" in f.attrs
            has_cadence_unit = "gwexpy_dx_unit" in f.attrs
            if has_cadence_value != has_cadence_unit:
                missing = "gwexpy_dx_unit" if has_cadence_value else "gwexpy_dx"
                raise ValueError(
                    f"Incomplete cadence metadata: missing {missing} attribute"
                )
            if not has_cadence_value:
                cadence = None
            else:
                cadence_value = f.attrs["gwexpy_dx"]
                cadence_unit = f.attrs["gwexpy_dx_unit"]
                if isinstance(cadence_unit, bytes):
                    cadence_unit = cadence_unit.decode()
                cadence = u.Quantity(
                    float(cadence_value),
                    u.Unit(cadence_unit) if cadence_unit else u.dimensionless_unscaled,
                )

            attrs_json = f.attrs.get("attrs_json", None)
            if attrs_json:
                try:
                    attrs = json.loads(attrs_json)
                except (IndexError, KeyError, TypeError, ValueError, AttributeError):
                    attrs = {}
            else:
                attrs = {}

            meta_grp = f["meta"]
            units_raw = meta_grp["units"][:].astype(str)
            names_raw = meta_grp["names"][:].astype(str)
            channels_raw = meta_grp["channels"][:].astype(str)

            N, M = units_raw.shape
            meta_arr = np.empty((N, M), dtype=object)
            for i in range(N):
                for j in range(M):
                    unit_str = units_raw[i, j]
                    unit_val = (
                        u.Unit(unit_str) if unit_str else u.dimensionless_unscaled
                    )
                    meta_arr[i, j] = MetaData(
                        unit=unit_val,
                        name=names_raw[i, j] if names_raw[i, j] else None,
                        channel=channels_raw[i, j] if channels_raw[i, j] else None,
                    )
            meta_matrix = MetaDataMatrix(meta_arr)

            row_grp = f["rows"]
            _row_json = row_grp.attrs.get("key_format") == "json"
            row_keys = [
                _decode_matrix_key(k)
                if _row_json
                else (k.decode() if isinstance(k, bytes) else k)
                for k in row_grp["keys"][:]
            ]
            row_names = [
                n.decode() if isinstance(n, bytes) else n for n in row_grp["names"][:]
            ]
            row_units = [
                u_.decode() if isinstance(u_, bytes) else u_
                for u_ in row_grp["units"][:]
            ]
            row_channels = [
                c.decode() if isinstance(c, bytes) else c
                for c in row_grp["channels"][:]
            ]
            rows = OrderedDict()
            for k, n, u_, c in zip(row_keys, row_names, row_units, row_channels):
                rows[k] = MetaData(
                    unit=u.Unit(u_) if u_ else u.dimensionless_unscaled,
                    name=n if n else None,
                    channel=c if c else None,
                )
            rows = MetaDataDict(rows, expected_size=len(row_keys), key_prefix="row")

            col_grp = f["cols"]
            _col_json = col_grp.attrs.get("key_format") == "json"
            col_keys = [
                _decode_matrix_key(k)
                if _col_json
                else (k.decode() if isinstance(k, bytes) else k)
                for k in col_grp["keys"][:]
            ]
            col_names = [
                n.decode() if isinstance(n, bytes) else n for n in col_grp["names"][:]
            ]
            col_units = [
                u_.decode() if isinstance(u_, bytes) else u_
                for u_ in col_grp["units"][:]
            ]
            col_channels = [
                c.decode() if isinstance(c, bytes) else c
                for c in col_grp["channels"][:]
            ]
            cols = OrderedDict()
            for k, n, u_, c in zip(col_keys, col_names, col_units, col_channels):
                cols[k] = MetaData(
                    unit=u.Unit(u_) if u_ else u.dimensionless_unscaled,
                    name=n if n else None,
                    channel=c if c else None,
                )
            cols = MetaDataDict(cols, expected_size=len(col_keys), key_prefix="col")

        matrix_cls = cast(type[Any], cls)
        result = matrix_cls(
            data,
            xindex=xindex,
            meta=meta_matrix,
            rows=rows,
            cols=cols,
            name=name,
            epoch=epoch,
            attrs=attrs,
            dx=cadence,
            **extra_axes,
        )
        # The xindex setter intentionally invalidates cached values. Restore
        # the stored cadence after constructing the rounded explicit axis.
        if cadence is not None:
            result._dx = cadence
        set_time_reference(result, time_reference)
        return result
