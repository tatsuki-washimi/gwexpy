from __future__ import annotations

import posixpath
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Literal, Optional, TypeVar
from uuid import uuid4

import numpy as np

from ._optional import require_optional

if TYPE_CHECKING:
    import h5py
    import pandas as pd
    import xarray as xr

    from gwexpy.frequencyseries import FrequencySeries

T = TypeVar("T", bound="FrequencySeries")


def to_pandas_frequencyseries(
    fs: FrequencySeries,
    index: Literal["frequency"] = "frequency",
    name: Optional[str] = None,
    copy: bool = False,
) -> pd.Series:
    """Convert a `FrequencySeries` to a pandas `Series`."""
    pd = require_optional("pandas")
    data = fs.value.copy() if copy else fs.value
    freqs = fs.frequencies
    if index == "frequency":
        idx = pd.Index(freqs.value, name="frequency")
    else:
        raise ValueError("index must be 'frequency'")
    return pd.Series(data, index=idx, name=name or fs.name)


def from_pandas_frequencyseries(
    cls: type[T],
    series: pd.Series,
    *,
    unit: Optional[str] = None,
    frequencies: Optional[Any] = None,
    df: Optional[float] = None,
    f0: Optional[float] = None,
    epoch: Optional[Any] = None,
) -> T:
    """Create a `FrequencySeries` from a pandas `Series`."""
    vals = series.values
    idx = series.index
    freq_axis = None
    if frequencies is not None:
        freq_axis = frequencies
    elif df is not None:
        df_val = float(df)
        f0_val = float(f0) if f0 is not None else float(np.asarray(idx)[0])
        freq_axis = f0_val + np.arange(len(vals)) * df_val
    else:
        freq_axis = idx.values
    return cls(
        vals,
        frequencies=freq_axis,
        unit=unit or getattr(series, "unit", None),
        name=str(series.name) if series.name is not None else None,
        epoch=epoch,
    )


def to_xarray_frequencyseries(
    fs: FrequencySeries, freq_coord: Literal["Hz"] = "Hz"
) -> xr.DataArray:
    """Convert a `FrequencySeries` to an xarray `DataArray`."""
    xr = require_optional("xarray")
    freqs = fs.frequencies
    coord = freqs.value if freq_coord == "Hz" else np.arange(len(freqs))
    attrs: dict[str, Any] = {
        "unit": str(fs.unit),
        "epoch": float(fs.epoch.to("s").value)
        if getattr(fs, "epoch", None) is not None and hasattr(fs.epoch, "to")
        else getattr(fs, "epoch", None),
    }
    # Only persist ``channel`` when actually set. ``str(getattr(fs, "channel",
    # ""))`` resolves to ``str(None) == "None"`` for an unset channel (the
    # default "" never fires because the attribute always exists on a Series),
    # which would round-trip back into a bogus Channel("None").
    if getattr(fs, "channel", None):
        attrs["channel"] = str(fs.channel)
    da = xr.DataArray(
        fs.value,
        dims=("frequency",),
        coords={"frequency": coord},
        name=fs.name,
        attrs=attrs,
    )
    return da


def from_xarray_frequencyseries(
    cls: type[T],
    da: xr.DataArray,
    *,
    unit: Optional[str] = None,
    freq_coord: str = "frequency",
    epoch: Optional[Any] = None,
) -> T:
    """Create a `FrequencySeries` from an xarray `DataArray`."""
    vals = da.values
    freqs = da.coords[freq_coord].values
    u = unit or da.attrs.get("unit")
    ch = da.attrs.get("channel", None)
    # Defend against legacy stores that persisted the literal string "None"
    # for an unset channel (see the guard in to_xarray_frequencyseries).
    if ch == "None":
        ch = None
    name = str(da.name) if da.name is not None else None
    return cls(
        vals,
        frequencies=freqs,
        unit=u,
        name=name,
        channel=ch,
        epoch=epoch or da.attrs.get("epoch"),
    )


@contextmanager
def _replacing_hdf5_entry(
    group: h5py.Group, path: str, existing: bool
) -> Iterator[None]:
    """Clear ``path`` for a new dataset, and undo that if writing it fails.

    An existing entry is deleted before the new one is written, so that HDF5 can
    reuse its space. A copy is held in an in-memory file until then.
    """
    h5 = require_optional("h5py")
    with h5.File(
        uuid4().hex, "w", driver="core", backing_store=False, libver="latest"
    ) as memory:
        link = None
        if existing:
            try:
                link = group.get(path, getlink=True)
            except RuntimeError:
                # ``.`` and ``/`` are not links; deleting them raises below.
                pass
            if isinstance(link, h5.HardLink):
                group.copy(path, memory, name="previous")
            del group[path]

        written = False
        try:
            yield
            written = True
        finally:
            if not written:
                if path in group:
                    del group[path]
                if isinstance(link, h5.HardLink):
                    # HDF5 cannot copy to a destination path that goes through an
                    # external link, so open the parent group first.
                    slash = b"/" if isinstance(path, bytes) else "/"
                    parent, name = posixpath.split(path.rstrip(slash))
                    memory.copy("previous", group[parent or "."], name=name)
                elif link is not None:
                    group[path] = link


def to_hdf5_frequencyseries(
    fs: FrequencySeries,
    group: h5py.Group,
    path: str,
    overwrite: bool = False,
    compression: Optional[str] = None,
    compression_opts: Any = None,
) -> None:
    """Write a `FrequencySeries` to an HDF5 group."""
    require_optional("h5py")
    # Convert before touching the group, so that a failed conversion neither
    # leaves a partial dataset nor removes the one being overwritten.
    # Not ``to_gps``: it truncates some small-valued ``Time`` inputs by 1 s.
    from gwexpy.fields._surface import _format_epoch_value

    epoch_gps = _format_epoch_value(getattr(fs, "epoch", None))

    def write(**create_kwargs: Any) -> None:
        dset = group.create_dataset(
            path,
            data=fs.value,
            compression=compression,
            compression_opts=compression_opts,
            **create_kwargs,
        )
        dset.attrs["unit"] = str(fs.unit)
        if getattr(fs, "name", None):
            dset.attrs["name"] = fs.name
        if getattr(fs, "channel", None):
            dset.attrs["channel"] = str(fs.channel)
        if epoch_gps is not None:
            dset.attrs["epoch"] = epoch_gps
        if getattr(fs, "df", None) is not None:
            df_val = fs.df
            if hasattr(df_val, "to"):
                dset.attrs["df"] = float(df_val.to("Hz").value)
            else:
                dset.attrs["df"] = float(df_val)
        if getattr(fs, "f0", None) is not None:
            f0_val = fs.f0
            if hasattr(f0_val, "to"):
                dset.attrs["f0"] = float(f0_val.to("Hz").value)
            else:
                dset.attrs["f0"] = float(f0_val)
        dset.attrs["frequencies"] = fs.frequencies.value.tolist()
        dset.attrs["frequency_unit"] = str(getattr(fs.frequencies, "unit", ""))

    existing = path in group
    if existing and not overwrite:
        raise OSError(f"{path} exists in group")

    with _replacing_hdf5_entry(group, path, existing):
        try:
            write()
            retry = False
        except (OSError, RuntimeError):
            retry = True
        # Retry outside the ``except`` block, where the failed dataset is closed
        # and HDF5 can reuse its space.
        if retry:
            # A long frequency axis does not fit in the object header. Tracking
            # attribute order lets HDF5 store it outside the header.
            if path in group:
                del group[path]
            write(track_order=True)


def from_hdf5_frequencyseries(
    cls: type[T],
    group: h5py.Group,
    path: str,
    *,
    frequencies: Any | None = None,
) -> T:
    """Read a `FrequencySeries` from an HDF5 group.

    Parameters
    ----------
    cls : type
        FrequencySeries class used to construct the returned object.
    group : HDF5 group
        Open group containing the dataset.
    path : str
        Dataset path within ``group``.
    frequencies : array-like or `~astropy.units.Quantity`, optional
        Supply the frequency axis only when none of ``frequencies``, ``df``,
        ``f0``, ``xindex``, ``x0``, or ``dx`` is stored on the dataset. Any of
        those attributes, including a partial ``df``/``f0`` pair, raises
        `ValueError` when this argument is supplied. Quantities must have
        frequency dimensions. A nonempty ``frequency_unit`` converts a
        Quantity or assigns units to numeric values; a missing or empty string
        leaves Quantity units intact and uses the constructor default for
        numeric values. A falsey non-string ``frequency_unit`` is rejected
        only when an explicit axis is supplied. Fixed-width HDF5 byte strings
        are decoded as UTF-8; an empty byte string uses the default-unit
        behavior of an empty Python string.

    """
    require_optional("h5py")
    dset = group[path]
    data = dset[()]
    attrs = dset.attrs
    freqs = attrs.get("frequencies", None)
    freq_unit = attrs.get("frequency_unit", "")
    axis_attrs = {"frequencies", "df", "f0", "xindex", "x0", "dx"}
    stored_axis_attrs = axis_attrs.intersection(attrs.keys())
    if frequencies is not None and stored_axis_attrs:
        raise ValueError(
            "frequencies cannot be supplied when the HDF5 dataset already "
            "stores coordinate metadata: "
            f"{sorted(stored_axis_attrs)}"
        )
    external_axis = frequencies is not None
    if external_axis:
        if isinstance(freq_unit, (bytes, np.bytes_)):
            try:
                freq_unit = freq_unit.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError("frequency_unit bytes must be valid UTF-8") from exc
        elif not isinstance(freq_unit, str):
            raise ValueError(
                "frequency_unit must be a string when an explicit axis is supplied"
            )
    if freqs is None and "df" in attrs and "f0" in attrs:
        df = attrs["df"]
        f0 = attrs["f0"]
        freqs = f0 + np.arange(len(data)) * df
    parsed_frequency_unit = None
    if freq_unit or external_axis:
        import astropy.units as u

        if freq_unit:
            parsed_frequency_unit = u.Unit(freq_unit)
        if parsed_frequency_unit is not None and not (
            parsed_frequency_unit.is_equivalent(u.Hz, equivalencies=None)
            if external_axis
            else parsed_frequency_unit.is_equivalent(u.Hz)
        ):
            raise u.UnitConversionError(
                "HDF5 frequency_unit must have frequency dimensions "
                f"compatible with Hz, got {freq_unit!r}"
            )
    if frequencies is not None:
        if np.ndim(frequencies) != 1:
            raise ValueError("frequencies must be one-dimensional")
        freqs = frequencies
        if isinstance(freqs, u.Quantity):
            if not freqs.unit.is_equivalent(u.Hz, equivalencies=None):
                raise u.UnitConversionError(
                    "Explicit frequencies must have units compatible with Hz"
                )
            if parsed_frequency_unit is not None:
                freqs = freqs.to(parsed_frequency_unit, equivalencies=None)
        elif parsed_frequency_unit is not None:
            freqs = np.asarray(freqs) * parsed_frequency_unit
    elif freqs is not None and parsed_frequency_unit is not None:
        freqs = np.asarray(freqs) * parsed_frequency_unit
    unit = attrs.get("unit", "")
    name = attrs.get("name", None)
    epoch = attrs.get("epoch", None)
    channel = attrs.get("channel", None)
    return cls(
        data, frequencies=freqs, unit=unit, name=name, epoch=epoch, channel=channel
    )
