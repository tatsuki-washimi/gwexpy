from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from .vector import VectorField

import numpy as np
from astropy import units as u

from .collections import FieldDict
from .scalar import ScalarField

__all__ = ["TensorField"]


class TensorField(FieldDict):
    """A tensor-valued field as a collection of ScalarField components.

    `TensorField` represents a higher-order (typically rank-2) field.
    Each component is indexed by a tuple of integers (e.g., `(0, 0)` for
    $T_{00}$). It supports standard linear algebra operations carried
    out independently at each grid point.

    Parameters
    ----------
    components : dict[tuple, ScalarField] or numpy.ndarray, optional
        Mapping of index tuples to ScalarField objects, or a 6-D numpy array
        of shape ``(n0, n1, n2, n3, i, j)`` representing a rank-2 tensor field.
        When a numpy array is supplied the last two dimensions are the tensor
        indices and each ``(n0, n1, n2, n3)`` slice becomes a ScalarField with
        default ``arange`` coordinate axes.  Axis metadata (units, custom
        coordinates) must be assigned after construction when using this path.

    rank : int, optional
        The tensor rank. If None, it is inferred from keys.

    validate : bool, optional
        If True (default), validates component consistency (shape, units, axes).

    Notes
    -----
    Rank-2 tensor operations like `@` (matrix multiplication) and
    `trace()` are implemented.

    Examples
    --------
    >>> import numpy as np
    >>> from gwexpy.fields import TensorField
    >>> t = TensorField(np.ones((2, 2, 2, 2, 3, 3)))
    >>> t
    <TensorField(2, 2, 2, 2, 3, 3)@time, 1.0>
    >>> t.trace()
    <ScalarField(...), axis0_domain='time', ...>

    """

    _is_gwexpy_field = True

    def __init__(
        self,
        components: dict[tuple[int, ...], ScalarField] | np.ndarray | None = None,
        rank: int | None = None,
        validate: bool = True,
    ):
        if isinstance(components, np.ndarray):
            arr = components
            if arr.ndim != 6:
                raise ValueError(
                    f"TensorField rank-2 expects 6D array, got {arr.ndim}D"
                )

            dim_i, dim_j = arr.shape[-2:]
            new_components: dict[tuple[int, ...], ScalarField] = {}
            for i in range(dim_i):
                for j in range(dim_j):
                    new_components[(i, j)] = ScalarField(arr[..., i, j])
            components = new_components
            if rank is None:
                rank = 2

        super().__init__(components, validate=validate)
        if rank is None and self:
            first_key = next(iter(self.keys()))
            if isinstance(first_key, tuple):
                self.rank: int | None = len(first_key)
            else:
                self.rank = 1  # Fallback for non-tuple keys
        else:
            self.rank = rank

    @staticmethod
    def _validate_entry(key: Any, value: Any) -> None:
        if not isinstance(value, ScalarField):
            raise TypeError(
                f"Key {key!r}: Expected ScalarField for TensorField component, "
                f"got {type(value).__name__}."
            )

    @classmethod
    def read(  # type: ignore[override]
        cls,
        source: Any,
        name: str | None = None,
        *,
        format: str | None = None,
        start: Any = None,
        end: Any = None,
        **kwargs: Any,
    ) -> TensorField:
        """Read a :class:`TensorField` from *source*.

        Parameters
        ----------
        source : str, Path, file-like, or sequence of paths
            Input file, archive, or dataset source.
        name : str, optional
            Tensor quantity selector.
        format : str, optional
            Format identifier.
        start, end : optional
            Continuous range selection along axis 0 where supported.
        **kwargs
            Format-specific reader options.

        """
        from .io.core import read_tensorfield

        return read_tensorfield(
            source,
            name=name,
            format=format,
            start=start,
            end=end,
            **kwargs,
        )

    def write(
        self,
        target: Any,
        format: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Write this :class:`TensorField` to *target*.

        Parameters
        ----------
        target : str, Path, file-like, or h5py.Group
            Destination file path, stream, or HDF5 group.
        format : str, optional
            Output format identifier (e.g. ``'hdf5'``).
        **kwargs
            Format-specific writer options.

        Notes
        -----
        With ``format="hdf5"`` (or ``"h5"``, ``"hdf.field"``), writing to a path
        **replaces an existing file without asking**, and everything in it is
        lost. ``append=True``, ``mode="a"``, ``path=``, ``compression=``, and
        other unrecognized keywords are silently ignored. Do not write to a file
        that holds other data. ``overwrite=False`` raises ``FileExistsError``
        for an existing file instead.

        To store several fields in one file, put them in a
        :class:`~gwexpy.fields.FieldDict` and write it once.

        """
        from .io.core import write_tensorfield

        return write_tensorfield(self, target, format=format, **kwargs)

    def copy(self) -> TensorField:
        """Return a copy of this TensorField."""
        new_components = {k: v.copy() for k, v in self.items()}
        return TensorField(new_components, rank=self.rank, validate=False)

    def __repr__(self) -> str:
        """Return a compact repr with array shape and time-domain marker."""
        if not self:
            return "<TensorField(empty)>"
        first = next(iter(self.values()))
        max_i = max(key[0] for key in self.keys()) + 1
        max_j = max(key[1] for key in self.keys()) + 1
        shape = (*first.shape, max_i, max_j)
        shape_str = ", ".join(str(dim) for dim in shape)
        return f"<TensorField({shape_str})@{first.axis0_domain}, 1.0>"

    def trace(self) -> ScalarField:
        r"""Compute the trace of a rank-2 tensor.

        Returns
        -------
        ScalarField
            The sum of diagonal components :math:`\sum T_{ii}`.

        Raises
        ------
        ValueError
            If the tensor rank is not 2.

        """
        if self.rank != 2:
            raise ValueError(
                f"trace() is only defined for rank-2 tensors, got rank {self.rank}"
            )

        # Find unique indices present in the diagonal
        diag_indices = set()
        for key in self.keys():
            if len(key) == 2 and key[0] == key[1]:
                diag_indices.add(key[0])

        if not diag_indices:
            raise ValueError("No diagonal components found in TensorField")

        res_val = None
        for i in sorted(diag_indices):
            field = self[(i, i)]
            if res_val is None:
                res_val = field.value.copy()
            else:
                res_val += field.value

        # Reconstruction
        first = self[(next(iter(diag_indices)), next(iter(diag_indices)))]
        return ScalarField(
            res_val,
            unit=first.unit,
            epoch=first.epoch,
            axis0=first._axis0_index,
            axis1=first._axis1_index,
            axis2=first._axis2_index,
            axis3=first._axis3_index,
            axis_names=first.axis_names,
            axis0_domain=first.axis0_domain,
            space_domain=first.space_domains,
        )

    def __matmul__(
        self, other: TensorField | VectorField | Any
    ) -> TensorField | VectorField:
        """Matrix multiplication (@) for rank-2 tensors.

        Supports:
        - TensorField @ VectorField -> VectorField
        - TensorField @ TensorField -> TensorField
        """
        if self.rank != 2:
            raise ValueError(
                f"Matmul (@) is only defined for rank-2 tensors, got rank {self.rank}"
            )

        # Mapping for VectorField components
        V_INV = {0: "x", 1: "y", 2: "z"}

        from .vector import VectorField

        if isinstance(other, VectorField):
            # T_ij v_j = r_i
            # Determine size (usually 3)
            indices = {k[0] for k in self.keys()}.union({k[1] for k in self.keys()})
            max_idx = max(indices) if indices else 0

            v_res_components: dict[str, ScalarField] = {}
            for i in range(max_idx + 1):
                row_sum: ScalarField | None = None
                for j in range(max_idx + 1):
                    t_key = (i, j)
                    v_key = V_INV.get(j, j)  # Handle both 'x' and index j

                    if t_key in self and v_key in other:
                        term = self[t_key] * other[v_key]
                        if row_sum is None:
                            row_sum = term
                        else:
                            row_sum += term

                if row_sum is not None:
                    # Map 0, 1, 2 to 'x', 'y', 'z' if possible, else str(i)
                    key = V_INV.get(i, str(i))
                    v_res_components[key] = row_sum

            return VectorField(v_res_components)

        if isinstance(other, TensorField):
            if other.rank != 2:
                raise ValueError("Matmul requires rank-2 TensorField")

            # T_ij S_jk = R_ik
            indices_i = {k[0] for k in self.keys()}
            indices_j = {k[1] for k in self.keys()}
            indices_k = {k[1] for k in other.keys()}

            max_i = max(indices_i) if indices_i else 0
            max_j = max(indices_j) if indices_j else 0
            max_k = max(indices_k) if indices_k else 0

            res_components: dict[tuple[int, ...], ScalarField] = {}
            for i in range(max_i + 1):
                for k in range(max_k + 1):
                    cell_sum: ScalarField | None = None
                    for j in range(max_j + 1):
                        t_key = (i, j)
                        s_key = (j, k)
                        if t_key in self and s_key in other:
                            term = self[t_key] * other[s_key]
                            if cell_sum is None:
                                cell_sum = term
                            else:
                                cell_sum += term

                    if cell_sum is not None:
                        res_components[(i, k)] = cell_sum

            return TensorField(res_components, rank=2)

        return NotImplemented

    def to_array(self, order: Literal["first", "last"] = "last") -> np.ndarray:
        """Convert components into a single NumPy array.

        Parameters
        ----------
        order : {'first', 'last'}, optional
            If 'first' (default for VectorField), the tensor dimensions are at the beginning.
            If 'last' (preferred for linalg), they are at the end.

        Returns
        -------
        ndarray
            Shape (dim1, dim2, N0, N1, N2, N3) if order='first'.
            Shape (N0, N1, N2, N3, dim1, dim2) if order='last'.

        """
        if self.rank != 2:
            raise NotImplementedError("to_array only implemented for rank-2 tensors")

        indices_i = {k[0] for k in self.keys()}
        indices_j = {k[1] for k in self.keys()}
        max_i = max(indices_i) if indices_i else 0
        max_j = max(indices_j) if indices_j else 0

        dim_i = max_i + 1
        dim_j = max_j + 1

        first = next(iter(self.values()))
        n0, n1, n2, n3 = first.shape

        if order == "last":
            out = np.zeros((n0, n1, n2, n3, dim_i, dim_j), dtype=first.dtype)
            for (i, j), field in self.items():
                out[..., i, j] = field.value
        else:
            out = np.zeros((dim_i, dim_j, n0, n1, n2, n3), dtype=first.dtype)
            for (i, j), field in self.items():
                out[i, j, ...] = field.value
        return out

    def det(self) -> ScalarField:
        """Compute the determinant of a rank-2 tensor.

        Returns
        -------
        ScalarField
            The determinant field.

        """
        if self.rank != 2:
            raise ValueError(
                f"det() is only defined for rank-2 tensors, got rank {self.rank}"
            )

        arr = self.to_array(order="last")
        sign, logdet = np.linalg.slogdet(arr)
        det_val = sign * np.exp(logdet)
        dim = arr.shape[-1]

        first = next(iter(self.values()))
        return ScalarField(
            det_val,
            unit=first.unit**dim,
            epoch=first.epoch,
            axis0=first._axis0_index,
            axis1=first._axis1_index,
            axis2=first._axis2_index,
            axis3=first._axis3_index,
            axis_names=first.axis_names,
            axis0_domain=first.axis0_domain,
            space_domain=first.space_domains,
        )

    def symmetrize(self) -> TensorField:
        """Symmetrize a rank-2 tensor: :math:`S_{ij} = (T_{ij} + T_{ji}) / 2`.

        Returns
        -------
        TensorField
            The symmetrized tensor.

        Raises
        ------
        ValueError
            If the tensor rank is not 2.

        """
        if self.rank != 2:
            raise ValueError(
                f"symmetrize() is only defined for rank-2 tensors, got rank {self.rank}"
            )

        new_components: dict[tuple[int, ...], ScalarField] = {}
        all_keys = set(self.keys())
        processed_pairs = set()

        for i, j in all_keys:
            if (i, j) in processed_pairs:
                continue

            if i == j:
                new_components[(i, j)] = self[(i, j)].copy()
                processed_pairs.add((i, j))
            else:
                if (j, i) in self:
                    # (T_ij + T_ji) / 2
                    avg_val = (self[(i, j)].value + self[(j, i)].value) / 2.0
                    first = self[(i, j)]
                    sym_field = ScalarField(
                        avg_val,
                        unit=first.unit,
                        epoch=first.epoch,
                        axis0=first._axis0_index,
                        axis1=first._axis1_index,
                        axis2=first._axis2_index,
                        axis3=first._axis3_index,
                        axis_names=first.axis_names,
                        axis0_domain=first.axis0_domain,
                        space_domain=first.space_domains,
                    )
                    new_components[(i, j)] = sym_field
                    new_components[(j, i)] = sym_field.copy()
                    processed_pairs.add((i, j))
                    processed_pairs.add((j, i))
                else:
                    # Missing symmetric component, treat as 0 or just copy?
                    # For safety, let's treat it as (T_ij + 0) / 2 = T_ij / 2
                    first = self[(i, j)]
                    avg_val = first.value / 2.0
                    sym_field = ScalarField(
                        avg_val,
                        unit=first.unit,
                        epoch=first.epoch,
                        axis0=first._axis0_index,
                        axis1=first._axis1_index,
                        axis2=first._axis2_index,
                        axis3=first._axis3_index,
                        axis_names=first.axis_names,
                        axis0_domain=first.axis0_domain,
                        space_domain=first.space_domains,
                    )
                    new_components[(i, j)] = sym_field
                    # Also create the (j, i) component
                    new_components[(j, i)] = sym_field.copy()
                    processed_pairs.add((i, j))
                    processed_pairs.add((j, i))

        return TensorField(new_components, rank=2, validate=False)

    def plot_components(self, x=None, y=None, **kwargs):
        """Plot the tensor components in a grid layout.

        Parameters
        ----------
        x : str, optional
            X-axis name.
        y : str, optional
            Y-axis name.
        **kwargs
            Fixed coordinates and arguments passed to FieldPlot.add_scalar.

        """
        if self.rank != 2:
            raise NotImplementedError("plot_components only supports rank-2 tensors")

        from gwexpy.interop._registry import ConverterRegistry

        FieldPlot = ConverterRegistry.get_constructor("FieldPlot")

        # Determine dimensions
        indices_i = {k[0] for k in self.keys()}
        indices_j = {k[1] for k in self.keys()}
        dim_i = (max(indices_i) + 1) if indices_i else 1
        dim_j = (max(indices_j) + 1) if indices_j else 1

        # Separate slice kwargs and plot kwargs
        # This is repeated logic, maybe move to FieldBase static helper if needed often?
        # But 'all_axes' info is needed.
        first = next(iter(self.values()))
        all_axes = [
            first._axis0_name,
            first._axis1_name,
            first._axis2_name,
            first._axis3_name,
        ]

        slice_kwargs = {}
        plot_kwargs = {}
        for k, v in kwargs.items():
            if k in all_axes:
                slice_kwargs[k] = v
            else:
                plot_kwargs[k] = v

        # We need to construct a flat list of items or use Plot capability
        # FieldPlot is a Plot. We can utilize separate=True logic or construct axes manually.
        # But FieldPlot.add_scalar works on single ax usually (gca).

        # We'll use subplots geometry
        # Pass geometry to FieldPlot constructor

        fp = FieldPlot(geometry=(dim_i, dim_j), sharex=True, sharey=True)

        for i in range(dim_i):
            for j in range(dim_j):
                ax = fp.axes[i * dim_j + j]
                # Set current axes to this one
                # Matplotlib's sca(ax) affects plt.gca()
                import matplotlib.pyplot as plt

                plt.sca(ax)

                if (i, j) in self:
                    comp = self[(i, j)]
                    # Use add_scalar but ensure it uses gca (which we set)
                    # Label component
                    label = f"T_{{{i}{j}}}"
                    # Pass label to kwargs? no add_scalar has logic.
                    # Add title?

                    fp.add_scalar(
                        comp,
                        x=x,
                        y=y,
                        slice_kwargs=slice_kwargs,
                        label=label,
                        **plot_kwargs,
                    )
                    ax.set_title(label)
                else:
                    ax.axis("off")

        return fp

    # ------------------------------------------------------------------
    # Coordinate Frames and Rotation (#556)
    # ------------------------------------------------------------------

    @property
    def frame(self) -> Any:
        """Coordinate frame / grid orientation geometry (:class:`~gwexpy.fields.GridGeometry`)."""
        own = getattr(self, "_gwex_frame", None)
        if own is not None:
            return own
        if self:
            return getattr(next(iter(self.values())), "_gwex_frame", None)
        return None

    def assume_frame(self, frame: Any) -> TensorField:
        """Return a copy with *frame* assigned to all components without rotation."""
        from .frames import tensor_assume_frame

        return tensor_assume_frame(self, frame)

    def to_frame(
        self,
        frame: Any,
        *,
        require_orthogonal: bool = True,
        strict_datum: bool = True,
    ) -> TensorField:
        r"""Passive basis and component transformation (:math:`T' = R T R^{\mathsf T}`) without spatial interpolation."""
        from .frames import tensor_to_frame

        return tensor_to_frame(
            self,
            frame,
            require_orthogonal=require_orthogonal,
            strict_datum=strict_datum,
        )

    def regrid_to_frame(
        self,
        frame: Any,
        *,
        resolution: float | tuple[float, float] | u.Quantity | None = None,
        method: Literal["nearest", "bilinear", "cubic"] = "bilinear",
        axis_names: tuple[str, str] | None = None,
        strict_datum: bool = True,
    ) -> TensorField:
        r"""Explicitly resample onto *frame*'s grid and rotate components (:math:`T' = R T R^{\mathsf T}`)."""
        from .frames import tensor_regrid_to_frame

        return tensor_regrid_to_frame(
            self,
            frame,
            resolution=resolution,
            method=method,
            axis_names=axis_names,
            strict_datum=strict_datum,
        )

    def rotate_horizontal(
        self,
        angle: float | u.Quantity,
        *,
        center: tuple[float | u.Quantity, float | u.Quantity] | None = None,
        resample: bool = False,
        resolution: float | tuple[float, float] | u.Quantity | None = None,
        method: Literal["nearest", "bilinear", "cubic"] = "bilinear",
    ) -> TensorField:
        r"""Rotate horizontally around the vertical (+z) axis by *angle* (:math:`T' = R T R^{\mathsf T}`)."""
        from .frames import tensor_rotate_horizontal

        return tensor_rotate_horizontal(
            self,
            angle,
            center=center,
            resample=resample,
            resolution=resolution,
            method=method,
        )
