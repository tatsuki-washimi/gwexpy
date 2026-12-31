from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from astropy import units as u

from gwexpy.time._reference import inherit_time_reference
from gwexpy.types.series_matrix_core import _preserve_cached_dx

from .metadata import MetaData, MetaDataMatrix
from .seriesmatrix_validation import _expand_key, _slice_metadata_dict

if TYPE_CHECKING:
    from gwpy.types.index import Index

    from gwexpy.types.metadata import MetaDataDict


def _resolve_label_key(key: Any, resolver: Any) -> Any:
    """Resolve string labels while leaving integer positions unchanged."""
    if isinstance(key, str):
        return resolver(key)
    if isinstance(key, (list, tuple)):
        return [resolver(item) if isinstance(item, str) else item for item in key]
    if isinstance(key, np.ndarray) and key.dtype.kind in "US":
        return [resolver(item) for item in key.tolist()]
    return key


def _is_advanced_axis_selector(key: Any) -> bool:
    """Return True for list-like row/column selectors."""
    if isinstance(key, np.ndarray):
        return key.ndim > 0
    return isinstance(key, (list, tuple))


def _as_position_list(key: Any, axis_len: int) -> list[int]:
    """Normalize a list-like row/column selector into integer positions."""
    arr = np.asarray(key)
    if arr.ndim != 1:
        raise IndexError("SeriesMatrix row/column selectors must be 1-dimensional")
    if arr.size == 0:
        return []
    if arr.dtype == np.bool_:
        if arr.size != axis_len:
            raise IndexError(
                "boolean row/column selector length mismatch: "
                f"expected {axis_len}, got {arr.size}"
            )
        return np.nonzero(arr)[0].tolist()
    if arr.dtype.kind not in "iu":
        raise TypeError("SeriesMatrix row/column selectors must be integer positions")
    positions = [int(item) for item in arr.tolist()]
    for pos in positions:
        if pos < -axis_len or pos >= axis_len:
            raise IndexError(
                f"SeriesMatrix row/column selector index {pos} is out of bounds "
                f"for axis with size {axis_len}"
            )
    return positions


def _slice_meta_keys(keys: list[str], key: Any, axis_len: int) -> list[str]:
    """Return metadata axis keys selected by one normalized matrix selector."""
    if isinstance(key, slice):
        return deepcopy(keys[key])
    if isinstance(key, (int, np.integer)):
        return [deepcopy(keys[int(key)])]
    if _is_advanced_axis_selector(key):
        return [deepcopy(keys[index]) for index in _as_position_list(key, axis_len)]
    return deepcopy(keys)


def _copy_axis_index(index: Any) -> Any:
    """Copy a sliced axis without assuming a particular GWpy index type."""
    try:
        return index.copy()
    except (IndexError, KeyError, TypeError, ValueError, AttributeError):
        return deepcopy(index)


def _copy_metadata_cells_independently(
    metadata: np.ndarray,
    *,
    row_keys: list[str],
    col_keys: list[str],
) -> MetaDataMatrix:
    """Copy every selected metadata cell with an independent deepcopy memo.

    A single ``deepcopy(object_array)`` deliberately preserves aliases within
    that array.  A logical matrix result must not preserve an alias between
    two metadata cells, even when the source deliberately shares a nested
    payload, so copy each cell's mapping independently.
    """
    copied = np.empty(metadata.shape, dtype=object)
    for index in np.ndindex(metadata.shape):
        source = metadata[index]
        if not isinstance(source, MetaData):
            raise TypeError(
                f"SeriesMatrix metadata cell at {index} is "
                f"{type(source).__name__}, expected MetaData"
            )
        copied[index] = MetaData(**deepcopy(dict(source)))
    return MetaDataMatrix(
        copied, row_keys=deepcopy(row_keys), col_keys=deepcopy(col_keys)
    )


def _normalise_integer_sample_index(selector: Any, sample_count: int) -> Any:
    """Normalize one integer sample selector with ordinary Python semantics."""
    if not isinstance(selector, (int, np.integer)):
        return selector
    position = int(selector)
    if position < 0:
        position += sample_count
    if position < 0 or position >= sample_count:
        raise IndexError(
            f"SeriesMatrix sample index {selector} is out of bounds for "
            f"an axis with size {sample_count}"
        )
    return position


class SeriesMatrixIndexingMixin:
    """Mixin for SeriesMatrix indexing and slicing operations."""

    if TYPE_CHECKING:
        _value: np.ndarray
        meta: MetaDataMatrix
        rows: MetaDataDict
        cols: MetaDataDict
        unit: u.Unit | None
        list_class: type[Any]
        series_class: type[Any] | None
        ndim: int
        shape: tuple[int, ...]

        @property
        def xindex(self) -> np.ndarray | u.Quantity | Index | None: ...  # noqa: D102

        @xindex.setter
        def xindex(self, value: np.ndarray | u.Quantity | Index | None) -> None: ...

        def row_index(self, key: Any) -> int: ...  # noqa: D102
        def col_index(self, key: Any) -> int: ...  # noqa: D102
        def view(self, dtype: Any = ..., type: type[Any] | None = ...) -> Any: ...  # noqa: D102

    def _get_series_kwargs(self, xindex, meta):
        """Return keyword arguments for Series constructor.

        Override in subclasses to use specific keys (e.g., 'times' or 'frequencies').
        """
        kwargs = {
            "xindex": xindex,
            "unit": meta.unit,
            "name": meta.name,
            "channel": meta.channel,
        }
        if xindex is None:
            kwargs["epoch"] = getattr(self, "epoch", None)
        return kwargs

    def __getitem__(self, key):
        """Apply label-based or position-based indexing with metadata preservation.

        A Series selected as a single cell holds the same ``Channel`` object as
        the matrix, so editing an attribute of ``series.channel`` also changes
        the matrix.  To keep them apart, first assign
        ``copy.deepcopy(series.channel)`` to ``series.channel``.
        """
        # 1. Expand key to full 3D coordinates
        expanded_key = _expand_key(key, 3)
        r, c, s = expanded_key
        integer_sample_selector = isinstance(s, (int, np.integer))
        s = _normalise_integer_sample_index(s, self.shape[-1])

        # 2. Check if we are selecting a single cell (row key and col key are scalars)
        is_scalar_r = isinstance(r, (int, np.integer, str))
        is_scalar_c = isinstance(c, (int, np.integer, str))

        if is_scalar_r and is_scalar_c:
            # Single cell access -> return a Series
            ri = self.row_index(r) if isinstance(r, str) else r
            ci = self.col_index(c) if isinstance(c, str) else c

            # Index into values
            # Use cast to Any to avoid MyPy errors with super().__getitem__
            result = cast(Any, super()).__getitem__((ri, ci, s))

            # Retrieve metadata
            meta = self.meta[ri, ci]

            # Construct Series
            series_cls = getattr(self, "series_class", None)
            if series_cls is None:
                from gwpy.types.series import Series as _Series

                series_cls = _Series

            # Handle xindex slicing
            xidx = self.xindex
            if xidx is not None:
                new_xidx = xidx[s]
            else:
                new_xidx = None

            # Wrap in Series
            kwargs = self._get_series_kwargs(new_xidx, meta)
            # The element is built from explicit axis/epoch values, which read
            # as absolute; give it the matrix's timing state (#725).
            selected = inherit_time_reference(series_cls(result, **kwargs), self)
            if isinstance(s, slice):
                return _preserve_cached_dx(self, selected, step=s.step or 1)
            if isinstance(s, (int, np.integer)):
                return _preserve_cached_dx(self, selected)
            return selected

        # 3. Handle label-based slicing for rows/cols
        ri = _resolve_label_key(r, self.row_index)
        ci = _resolve_label_key(c, self.col_index)

        # 4. Perform actual ndarray slicing
        if _is_advanced_axis_selector(ri) and _is_advanced_axis_selector(ci):
            ri_pos = _as_position_list(ri, self.shape[0])
            ci_pos = _as_position_list(ci, self.shape[1])
            result = self.view(np.ndarray)[np.ix_(ri_pos, ci_pos)][:, :, s]
            meta_ri: Any = ri_pos
            meta_ci: Any = ci_pos
        else:
            new_key = (ri, ci, s)
            result = cast(Any, super()).__getitem__(new_key)
            meta_ri = ri
            meta_ci = ci

        if not isinstance(result, np.ndarray):
            return result

        if not isinstance(result, type(self)):
            result = result.view(type(self))
        result = cast(SeriesMatrixIndexingMixin, result)

        if result.ndim < 3:
            # Ensure result preserves 3D SeriesMatrix structure (Row, Col, X).
            # We restore dimensions dropped by scalar indices.
            new_shape = list(result.shape)
            if isinstance(s, (int, np.integer)):
                new_shape.append(1)
            if isinstance(ci, (int, np.integer)):
                new_shape.insert(1, 1)
            if isinstance(ri, (int, np.integer)):
                new_shape.insert(0, 1)

            if len(new_shape) != result.ndim:
                # result.reshape is overridden and broken for 2D. Use ndarray reshape.
                result = result.view(np.ndarray).reshape(new_shape).view(type(self))

        # 5. Slice internal metadata
        if _is_advanced_axis_selector(meta_ri) and _is_advanced_axis_selector(meta_ci):
            new_meta = self.meta[
                np.ix_(
                    _as_position_list(meta_ri, self.shape[0]),
                    _as_position_list(meta_ci, self.shape[1]),
                )
            ]
        else:
            new_meta = self.meta[meta_ri, meta_ci]

        # Restore metadata dimensions
        if new_meta.ndim < 2:
            meta_shape = list(new_meta.shape)
            if isinstance(meta_ci, (int, np.integer)):
                meta_shape.insert(1, 1)
            if isinstance(meta_ri, (int, np.integer)):
                meta_shape.insert(0, 1)

            if len(meta_shape) != new_meta.ndim:
                new_meta = new_meta.reshape(meta_shape)
        new_rows = _slice_metadata_dict(self.rows, meta_ri, "row")
        new_cols = _slice_metadata_dict(self.cols, meta_ci, "col")

        # 6. Slice xindex
        if self.xindex is not None:
            if isinstance(s, (int, np.integer)):
                new_xindex = _copy_axis_index(self.xindex[s : s + 1])
            else:
                new_xindex = _copy_axis_index(self.xindex[s])
        else:
            new_xindex = None

        # 7. Update object attributes
        # __array_finalize__ will be called, but we need to re-assign sliced meta
        # ndarray object slicing preserves object references.  A logical
        # SeriesMatrix slice must not: mutating a sliced MetaData/label/attrs
        # object must never mutate its source matrix (D21 data-model rule).
        result.meta = _copy_metadata_cells_independently(
            np.asarray(new_meta, dtype=object),
            row_keys=_slice_meta_keys(
                list(self.meta.row_keys), meta_ri, self.meta.shape[0]
            ),
            col_keys=_slice_meta_keys(
                list(self.meta.col_keys), meta_ci, self.meta.shape[1]
            ),
        )
        result.rows = deepcopy(new_rows)
        result.cols = deepcopy(new_cols)
        result.xindex = new_xindex
        if isinstance(s, slice):
            _preserve_cached_dx(self, result, step=s.step or 1)
        elif integer_sample_selector:
            _preserve_cached_dx(self, result)
        result.attrs = deepcopy(getattr(self, "attrs", {}))
        # A paired list selection goes through a plain ndarray, so NumPy's
        # finalize saw no matrix: restore the epoch and the timing state (#725).
        result.__dict__["epoch"] = getattr(self, "epoch", 0.0)
        inherit_time_reference(result, self)
        if integer_sample_selector:
            result.name = getattr(self, "name", "")

        return result

    def __setitem__(self, key, value):
        """Assign values or Series objects into the matrix."""

        def _to_base(x):
            if hasattr(x, "value"):
                return x.value
            if hasattr(x, "to_value"):
                # Quantity
                return x.value
            return x

        expanded_key = _expand_key(key, 3)
        r, c, s = expanded_key

        ri = _resolve_label_key(r, self.row_index)
        ci = _resolve_label_key(c, self.col_index)
        base_value = _to_base(value) if hasattr(value, "shape") else value

        if _is_advanced_axis_selector(ri) and _is_advanced_axis_selector(ci):
            ri_pos = np.asarray(_as_position_list(ri, self.shape[0]), dtype=int)
            ci_pos = np.asarray(_as_position_list(ci, self.shape[1]), dtype=int)
            self.view(np.ndarray)[ri_pos[:, np.newaxis], ci_pos[np.newaxis, :], s] = (
                base_value
            )
        else:
            self.view(np.ndarray)[ri, ci, s] = base_value

    @property
    def loc(self):
        """Label-based indexer for direct value access."""

        class _LocAccessor:
            def __init__(self, parent):
                self._parent = parent

            def __getitem__(self, key):
                return self._parent[key]

            def __setitem__(self, key, value):
                self._parent[key] = value

        return _LocAccessor(self)

    def submatrix(self, row_keys, col_keys):
        """Extract a submatrix by selecting specific rows and columns."""
        # Validate keys
        if isinstance(row_keys, str):
            row_keys = [row_keys]
        if isinstance(col_keys, str):
            col_keys = [col_keys]

        ri = [self.row_index(k) for k in row_keys]
        ci = [self.col_index(k) for k in col_keys]

        # Direct row/column list selection is Cartesian for SeriesMatrix.
        return self[ri, ci, :]
