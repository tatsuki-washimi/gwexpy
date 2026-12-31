from __future__ import annotations

from contextlib import suppress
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


# An attribute stored in an HDF5 object header is limited to 64 KiB. A frequency
# axis of this length takes half of that, so only longer ones need a trial write.
_UNCHECKED_AXIS_LENGTH = 4096


def _check_hdf5_write(
    group: h5py.Group,
    data: np.ndarray,
    attrs: dict[str, Any],
    create_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Try a write on an empty dataset in memory, leaving ``group`` untouched.

    Errors in the creation options or attribute values are raised here. The
    return value holds the extra options that the attributes need.
    """
    h5 = require_optional("h5py")
    array = np.asarray(data)
    with h5.File(
        uuid4().hex,
        "w",
        driver="core",
        backing_store=False,
        libver=group.file.libver,
    ) as memory:

        def trial(name: str, **extra: Any) -> None:
            dset = memory.create_dataset(
                name, shape=array.shape, dtype=array.dtype, **create_kwargs, **extra
            )
            for key, value in attrs.items():
                dset.attrs[key] = value

        try:
            trial("default")
            return {}
        except (OSError, RuntimeError):
            pass
        # A long frequency axis does not fit in the object header. Tracking
        # attribute order lets HDF5 store it outside the header.
        trial("tracked", track_order=True)
        return {"track_order": True}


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

    existing = path in group
    if existing and not overwrite:
        raise OSError(f"{path} exists in group")

    data = fs.value
    attrs: dict[str, Any] = {"unit": str(fs.unit)}
    if getattr(fs, "name", None):
        attrs["name"] = fs.name
    if getattr(fs, "channel", None):
        attrs["channel"] = str(fs.channel)
    if epoch_gps is not None:
        attrs["epoch"] = epoch_gps
    for key in ("df", "f0"):
        value = getattr(fs, key, None)
        if value is not None:
            if hasattr(value, "to"):
                value = value.to("Hz").value
            attrs[key] = float(value)
    attrs["frequencies"] = fs.frequencies.value.tolist()
    attrs["frequency_unit"] = str(getattr(fs.frequencies, "unit", ""))

    create_kwargs: dict[str, Any] = {
        "compression": compression,
        "compression_opts": compression_opts,
    }
    # The old entry is deleted before the new one is written, so that HDF5 can
    # reuse its space. Find the errors that can be found before that. A closed
    # group is left to ``create_dataset``, which reports it.
    long_axis = len(attrs["frequencies"]) > _UNCHECKED_AXIS_LENGTH
    if group.id.valid and (existing or long_axis):
        create_kwargs.update(_check_hdf5_write(group, data, attrs, create_kwargs))

    if existing:
        del group[path]

    written = False
    try:
        dset = group.create_dataset(path, data=data, **create_kwargs)
        for key, value in attrs.items():
            dset.attrs[key] = value
        written = True
    finally:
        if not written:
            # Cleaning up can fail as well, for example after an I/O error. The
            # error from the write is the one to report.
            with suppress(KeyError, OSError, RuntimeError, ValueError):
                if path in group:
                    del group[path]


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
