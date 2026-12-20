from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Literal, Optional, TypeVar

import numpy as np
from gwpy.time import LIGOTimeGPS

from ._optional import require_optional

if TYPE_CHECKING:
    import xarray as xr

    from gwexpy.timeseries import TimeSeries

T = TypeVar("T", bound="TimeSeries")


def to_xarray(
    ts: TimeSeries,
    time_coord: Literal["datetime", "utc_datetime", "seconds", "gps"] = "datetime",
) -> xr.DataArray:
    """Convert `TimeSeries` to `xarray.DataArray`.

    ``time_coord="utc_datetime"`` converts absolute GPS instants to UTC
    datetimes. xarray stores these as timezone-naive ``datetime64`` values
    representing UTC. Conversion rounds to microsecond precision. Samples
    inside a leap second and ordinary instants that round into one raise.
    Relative series must first receive an absolute epoch with ``with_epoch(...)``.
    """
    xr = require_optional("xarray")
    if (
        time_coord == "utc_datetime"
        and getattr(ts, "time_reference", None) == "relative"
    ):
        raise ValueError(
            "time_coord='utc_datetime' requires an absolute epoch; provide with_epoch(...) first"
        )

    data = ts.value
    attrs = {
        "unit": str(ts.unit),
        "epoch": float(ts.t0.value if hasattr(ts.t0, "value") else ts.t0),
        "time_coord": time_coord,
    }
    if time_coord == "utc_datetime":
        from astropy import units as u

        attrs["epoch"] = float(ts.t0.to_value(u.s))
    # Only write ``name``/``channel`` when actually set: ``str(None)`` would
    # persist the literal string "None", which round-trips back into a bogus
    # Channel("None")/name="None" on read (the T5 metadata-loss trap).
    if ts.name:
        attrs["name"] = str(ts.name)
    if ts.channel:
        attrs["channel"] = str(ts.channel)

    if time_coord == "utc_datetime":
        if len(data):
            from .pandas_ import _utc_times_for_series

            utc_times = _utc_times_for_series(ts)
            t_vals = np.asarray(utc_times, dtype="datetime64[us]")
        else:
            t_vals = np.asarray([], dtype="datetime64[us]")
    elif time_coord == "datetime":
        times_gps = ts.times.value
        from astropy.time import Time

        t_vals = Time(times_gps, format="gps").to_datetime()
    elif time_coord == "seconds":
        times_gps = ts.times.value
        from astropy.time import Time

        t_vals = Time(times_gps, format="gps").unix
    elif time_coord == "gps":
        times_gps = ts.times.value
        t_vals = times_gps
    else:
        raise ValueError("time_coord must be 'datetime'|'utc_datetime'|'seconds'|'gps'")

    da = xr.DataArray(
        data,
        dims=("time",),
        coords={"time": t_vals},
        name=ts.name,
        attrs=attrs,
    )
    return da


def from_xarray(
    cls: type[T],
    da: xr.DataArray,
    *,
    unit: Optional[str] = None,
    channel: Optional[str] = None,
    name: Optional[str] = None,
) -> T:
    """Convert `xarray.DataArray` to `TimeSeries`.

    ``t0``/``dt`` are recomputed from the ``time`` coordinate. Metadata absent
    from the source (``unit``/``channel``/``name``) can be supplied explicitly;
    an explicit argument takes priority over the stored attribute.
    """
    require_optional("xarray")
    from .base import resolve_meta, resolve_timing

    val = da.values
    t_coord = da.coords["time"].values

    time_coord = da.attrs.get("time_coord")
    inferred_dt: Optional[float]
    if np.issubdtype(t_coord.dtype, np.datetime64):
        from astropy.time import Time

        t_obj = Time(t_coord, format="datetime64")
        t0_gps = float(t_obj[0].gps)
        inferred_dt = float(t_obj[1].gps - t0_gps) if len(t_coord) > 1 else None
    elif time_coord == "seconds":
        from astropy.time import Time

        t_obj = Time(t_coord, format="unix")
        t0_gps = float(t_obj[0].gps)
        inferred_dt = float(t_obj[1].gps - t0_gps) if len(t_coord) > 1 else None
    else:
        t0_gps = float(t_coord[0])
        inferred_dt = float(t_coord[1] - t0_gps) if len(t_coord) > 1 else None

    # ``t0`` always comes from the coordinate; only ``dt`` can be missing (a
    # single-sample array), in which case resolve_timing warns before using 1.0.
    _, dt = resolve_timing(
        None,
        None,
        source="xarray DataArray",
        inferred_t0=t0_gps,
        inferred_dt=inferred_dt,
    )

    _unit = resolve_meta(unit, da.attrs.get("unit"))
    ch = da.attrs.get("channel")
    # Defend against legacy stores that persisted the literal string "None"
    # for an unset channel (see the guard in to_xarray).
    if ch == "None":
        ch = None
    _channel = resolve_meta(channel, ch)
    _name = resolve_meta(name, da.name if da.name is not None else da.attrs.get("name"))

    return cls(
        val,
        t0=LIGOTimeGPS(t0_gps),
        dt=dt,
        unit=_unit,
        name=_name,
        channel=_channel,
    )


# ---------------------------------------------------------------------------
# ScalarField / VectorField  ↔  xarray.DataArray / Dataset
# ---------------------------------------------------------------------------

# Dimension name → axis role detection (CF Convention > MetPy > heuristic)
_AXIS0_CANDIDATES = {"time", "t", "frequency", "freq", "f"}
_AXIS1_CANDIDATES = {"x", "easting", "west_east", "lon", "longitude"}
_AXIS2_CANDIDATES = {"y", "northing", "south_north", "lat", "latitude"}
_AXIS3_CANDIDATES = {"z", "upward", "height", "altitude", "bottom_top", "level"}

_CF_AXIS_TO_ROLE = {"T": 0, "X": 1, "Y": 2, "Z": 3}
_METPY_TO_ROLE = {"time": 0, "x": 1, "y": 2, "vertical": 3}

_ROLE_CANDIDATES = [
    _AXIS0_CANDIDATES,
    _AXIS1_CANDIDATES,
    _AXIS2_CANDIDATES,
    _AXIS3_CANDIDATES,
]


def _detect_dim_role(da: Any, dim: str) -> int | None:
    """Return the axis role (0-3) for *dim* in *da*, or ``None``."""
    coords = da.coords if hasattr(da, "coords") else {}
    # 1. CF Convention `axis` attribute on the coordinate variable
    if dim in coords:
        coord_attrs = coords[dim].attrs
        cf_axis = coord_attrs.get("axis", "").upper()
        if cf_axis in _CF_AXIS_TO_ROLE:
            return _CF_AXIS_TO_ROLE[cf_axis]
        # 2. MetPy `_metpy_axis`
        metpy_axis = coord_attrs.get("_metpy_axis", "")
        if metpy_axis in _METPY_TO_ROLE:
            return _METPY_TO_ROLE[metpy_axis]
    # 3. Heuristic name match
    low = dim.lower()
    for role, candidates in enumerate(_ROLE_CANDIDATES):
        if low in candidates:
            return role
    return None


def _detect_dim_roles(da: Any, dims: tuple[str, ...]) -> dict[int, str]:
    """Map axis roles → dimension names for a DataArray's dimensions.

    Returns ``{role: dim_name}`` for roles 0-3.  Unknown dims are ignored.
    When multiple dims map to the same role, the first one wins.
    """
    role_to_dim: dict[int, str] = {}
    for dim in dims:
        role = _detect_dim_role(da, dim)
        if role is not None and role not in role_to_dim:
            role_to_dim[role] = dim
    return role_to_dim


def _try_parse_unit(unit_str: str) -> Any:
    """Try to parse *unit_str* as an astropy Unit; return ``None`` on failure."""
    try:
        from astropy import units as u  # noqa: PLC0415

        return u.Unit(unit_str)
    except (ValueError, TypeError, OverflowError):
        # astropy signals an unusable unit with ValueError (including UnitsError
        # and UnicodeDecodeError), TypeError, or OverflowError.
        warnings.warn(
            f"Could not parse unit string {unit_str!r} as an astropy Unit. "
            "Unit will be set to None.",
            stacklevel=4,
        )
        return None


def from_xarray_field(
    cls: type,
    da: Any,
    *,
    axis0_dim: str | None = None,
    spatial_dims: tuple[str, ...] | None = None,
    axis0_domain: Literal["time", "frequency"] = "time",
    space_domain: Literal["real", "k"] = "real",
) -> Any:
    """Convert an xarray array or dataset to a GWexpy field or collection.

    Dimension auto-detection priority:

    1. CF Convention ``axis`` attribute (``T`` / ``X`` / ``Y`` / ``Z``)
    2. MetPy ``_metpy_axis`` attribute
    3. Heuristic name matching

    Parameters
    ----------
    cls : type
        ``ScalarField``, ``VectorField``, or ``FieldDict``.
    da : xarray.DataArray or xarray.Dataset
        A Dataset becomes independent quantities when ``cls`` is
        ``FieldDict``. The VectorField conversion treats variables as components.
    axis0_dim : str, optional
        Dimension name to use as axis0.  Auto-detected when ``None``.
    spatial_dims : tuple of str, optional
        Ordered tuple ``(dim_x, dim_y, dim_z)`` for spatial axes.
        Auto-detected when ``None``.  Missing axes are filled with singleton
        dimensions.
    axis0_domain : {"time", "frequency"}, default "time"
        Physical domain of axis0.
    space_domain : {"real", "k"}, default "real"
        Spatial domain label for the resulting ScalarField.

    Returns
    -------
    ScalarField
        When *da* is a DataArray.
    VectorField
        When *da* is a Dataset and *cls* is not FieldDict.
    FieldDict
        When *da* is a Dataset and *cls* is FieldDict.

    Notes
    -----
    The physical unit comes from the ``attrs['units']`` attribute.
    Parseable values supply the Astropy unit. An absent units attribute
    or an empty string yields a result with no physical unit and emits
    no warning. If Astropy rejects the value as a unit, the conversion
    emits a ``UserWarning`` and passes ``unit=None`` to the constructor.
    The result then has no physical unit. The conversion preserves the
    sample values and handles each ``Dataset`` variable's unit attribute
    independently.

    """
    xr = require_optional("xarray")
    from gwexpy.fields import FieldDict, ScalarField, VectorField  # noqa: PLC0415

    if isinstance(da, xr.Dataset):
        components: dict[str, Any] = {}
        for var_name in da.data_vars:
            sf = from_xarray_field(
                FieldDict if cls is FieldDict else ScalarField,
                da[var_name],
                axis0_dim=axis0_dim,
                spatial_dims=spatial_dims,
                axis0_domain=axis0_domain,
                space_domain=space_domain,
            )
            components[var_name] = sf
        if cls is FieldDict:
            return FieldDict(components)
        return VectorField(components)

    # ----- DataArray path -----
    dims = da.dims  # tuple of str

    # Detect roles
    role_to_dim = _detect_dim_roles(da, dims)

    # Resolve axis0
    if axis0_dim is not None:
        role_to_dim[0] = axis0_dim
    ax0_dim = role_to_dim.get(0)

    # Resolve spatial dims (1, 2, 3)
    if spatial_dims is not None:
        for i, spdim in enumerate(spatial_dims[:3], start=1):
            role_to_dim[i] = spdim

    # Collect coordinate arrays
    def _coord_arr(dim: str | None) -> np.ndarray | None:
        if dim is None:
            return None
        if da.coords and dim in da.coords:
            arr = np.asarray(da.coords[dim].values, dtype=np.float64)
            return arr
        return None

    ax0_vals = _coord_arr(ax0_dim)
    ax1_vals = _coord_arr(role_to_dim.get(1))
    ax2_vals = _coord_arr(role_to_dim.get(2))
    ax3_vals = _coord_arr(role_to_dim.get(3))

    # Build the 4-D data array
    # Order: move axis0_dim → position 0, then spatial dims → 1,2,3
    ordered_spatial = [role_to_dim.get(r) for r in (1, 2, 3)]
    spatial_present = [d for d in ordered_spatial if d is not None and d in dims]
    # Transpose: axis0 first, then spatial, then any extras
    new_order = []
    if ax0_dim and ax0_dim in dims:
        new_order.append(ax0_dim)
    new_order.extend(spatial_present)
    for d in dims:
        if d not in new_order:
            new_order.append(d)

    data = np.asarray(da.transpose(*new_order).values)

    # Pad to 4D: prepend singleton axis0 if missing, append singleton spatial axes
    # Resulting shape: (n_ax0, n_x, n_y, n_z)
    ax0_present = ax0_dim and ax0_dim in dims

    if not ax0_present:
        data = data[np.newaxis, ...]

    if cls is FieldDict and len(new_order) == len(spatial_present) + bool(ax0_present):
        for index, dim in enumerate(ordered_spatial, start=1):
            if dim not in dims:
                data = np.expand_dims(data, axis=index)

    # Pad to exactly 4D by appending singleton axes
    while data.ndim < 4:
        data = data[..., np.newaxis]

    # Parse unit
    unit = _try_parse_unit(da.attrs["units"]) if "units" in da.attrs else None

    return ScalarField(
        data,
        unit=unit,
        axis0=ax0_vals,
        axis0_domain=axis0_domain,
        axis1=ax1_vals,
        axis2=ax2_vals,
        axis3=ax3_vals,
        space_domain=space_domain,
    )


def to_xarray_field(
    field: Any,
    *,
    dim_names: tuple[str, str, str, str] | None = None,
) -> Any:
    """Convert a ScalarField or VectorField to an xarray DataArray / Dataset.

    Parameters
    ----------
    field : ScalarField or VectorField
        Source field.
    dim_names : tuple of 4 str, optional
        Dimension names ``(axis0, axis1, axis2, axis3)``.  Defaults to
        ``field.axis_names`` when available, then to ``("t", "x", "y", "z")``.

    Returns
    -------
    xarray.DataArray
        When *field* is a ScalarField.
    xarray.Dataset
        When *field* is a VectorField.

    """
    xr = require_optional("xarray")
    from gwexpy.fields import VectorField  # noqa: PLC0415

    if isinstance(field, VectorField):
        arrays = {}
        for comp_name, sf in field.items():
            arrays[comp_name] = to_xarray_field(sf, dim_names=dim_names)
        return xr.Dataset(arrays)

    # ScalarField path
    default_names = ("t", "x", "y", "z")
    if dim_names is not None:
        names = dim_names
    elif hasattr(field, "axis_names") and field.axis_names is not None:
        names = tuple(field.axis_names)
        if len(names) < 4:
            names = names + default_names[len(names) :]
    else:
        names = default_names

    data = np.asarray(field.value)

    # Build coordinate dicts
    coords: dict[str, np.ndarray] = {}

    def _get_axis(attr: str) -> np.ndarray | None:
        ax = getattr(field, attr, None)
        if ax is None:
            return None
        arr = np.asarray(ax.value if hasattr(ax, "value") else ax)
        return arr if arr.size > 0 else None

    for i, (name, attr) in enumerate(
        zip(names, ("_axis0_index", "_axis1_index", "_axis2_index", "_axis3_index"))
    ):
        vals = _get_axis(attr)
        if vals is not None and vals.size == data.shape[i]:
            coords[name] = vals

    attrs: dict[str, Any] = {}
    if field.unit is not None:
        attrs["units"] = str(field.unit)

    return xr.DataArray(
        data,
        dims=names[: data.ndim],
        coords=coords,
        attrs=attrs,
    )
