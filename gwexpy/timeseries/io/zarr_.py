"""Zarr reader/writer for gwexpy.

Convention
----------
A Zarr store is a group where each array represents one channel.
Per-array attributes ``sample_rate`` (Hz) and ``t0`` (GPS seconds) are
used to reconstruct the time axis. If ``sample_rate`` is absent the
inverse of ``dt`` is tried. If both are absent, reading fails with a
clear error instead of silently assuming 1 Hz.

Directory stores, zip stores, and any other backend supported by the
``zarr`` library can be used as *source* / *target*.

Irregular and non-affine time axes
----------------------------------
When ``x0``/``dx`` cannot reproduce the stored coordinates exactly
(:func:`gwexpy.io.hdf5_series.needs_explicit_axis`), the writer stores the
coordinates in an ``xindex`` attribute (float64 list) together with ``xunit``
and ``gwexpy_time_reference``, and omits ``sample_rate``/``dt``/``t0`` so that
a reader unaware of ``xindex`` fails on the missing timing metadata instead of
silently resampling the axis onto a uniform grid. Regular axes keep the
``sample_rate``/``t0``/``dt`` layout unchanged.
"""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from collections import OrderedDict
from collections.abc import Generator, Iterable
from pathlib import Path
from typing import Any

import numpy as np
from astropy import units as u
from gwpy.types import Index

from gwexpy.io.hdf5_series import needs_explicit_axis
from gwexpy.io.time_selection import (
    _normalize_bound,
    apply_time_selection,
    pop_time_selection,
)
from gwexpy.io.utils import (
    apply_unit,
    check_pad_dtype_compatible,
    ensure_dependency,
    maybe_pad_timeseries,
    set_provenance,
)
from gwexpy.time._reference import (
    TIME_REFERENCE_ABSOLUTE,
    TIME_REFERENCE_RELATIVE,
    get_time_reference,
    set_time_reference,
)
from gwexpy.types._uncertainty import suppress_uncertainty_drop_warning

from .. import TimeSeries, TimeSeriesDict, TimeSeriesMatrix
from ._multi import expand_multi_source, read_multi_dict
from ._registration import register_timeseries_format

_MATRIX_ARRAY_PREFIX = "__gwexpy_matrix__"


def _import_zarr():
    try:
        zarr = ensure_dependency("zarr", extra="zarr")
    except ImportError as exc:
        raise ImportError(
            "zarr is required for reading/writing Zarr stores. "
            "Install with `pip install 'gwexpy[zarr]'`."
        ) from exc
    return zarr


def _to_json_native(value):
    """Convert scalar-like labels to JSON-serializable native values."""
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, (list, tuple)):
        return [_to_json_native(item) for item in value]
    if not isinstance(value, (bool, int, float, str, type(None))):
        return str(value)
    return value


def _encode_zarr_array_name(key) -> str:
    """Return a Zarr-safe array name for a TimeSeriesDict key."""
    if isinstance(key, tuple):
        digest = hashlib.sha256(repr(key).encode()).hexdigest()[:20]
        return f"{_MATRIX_ARRAY_PREFIX}{digest}"
    return str(key)


def _decode_zarr_key(raw):
    """Deserialize a key stored in Zarr attrs; fall back to string labels."""
    if raw is None:
        return None

    def _normalize(decoded):
        if isinstance(decoded, list):
            return tuple(_normalize(item) for item in decoded)
        return decoded

    try:
        result = json.loads(raw)
        return _normalize(result)
    except (json.JSONDecodeError, TypeError, ValueError):
        return str(raw)


def _zarr_numeric_data(values):
    """Normalize Zarr payloads without losing 64-bit integer or complex data.

    Other numeric dtypes keep the reader and writer's existing float64
    conversion. 64-bit integers need their native representation to retain
    all bits, and complex samples need both components, so those are passed
    through unchanged.
    """
    array = np.asarray(values)
    if array.dtype.kind == "c" or (
        array.dtype.kind in "iu" and array.dtype.itemsize == 8
    ):
        return array
    return np.asarray(array, dtype=np.float64)


# -- Reader --------------------------------------------------------------------


def _coerce_sample_rate_from_attrs_or_override(
    attrs,
    *,
    channel_name,
    sample_rate_override=None,
    dt_override=None,
) -> float:
    """Resolve sample rate from metadata or explicit override.

    The recovery path is intentionally explicit: callers may provide either
    ``sample_rate_override`` or ``dt_override`` when reading legacy stores that
    lack timing metadata, but never both.
    """
    if sample_rate_override is not None and dt_override is not None:
        raise ValueError(
            "Pass only one of sample_rate_override or dt_override when reading "
            f"Zarr channel '{channel_name}'."
        )

    sr = attrs.get("sample_rate")
    if sr is not None:
        sample_rate = float(sr)
        if sample_rate <= 0:
            raise ValueError(
                f"Zarr channel '{channel_name}' has invalid sample_rate={sr!r}. "
                "Expected a positive value in Hz."
            )
        return sample_rate

    dt_val = attrs.get("dt")
    if dt_val is not None:
        dt = float(dt_val)
        if dt <= 0:
            raise ValueError(
                f"Zarr channel '{channel_name}' has invalid dt={dt_val!r}. "
                "Expected a positive time spacing in seconds."
            )
        return 1.0 / dt

    if sample_rate_override is not None:
        sample_rate = float(sample_rate_override)
        if sample_rate <= 0:
            raise ValueError(
                f"sample_rate_override must be positive; got {sample_rate_override!r}."
            )
        return sample_rate

    if dt_override is not None:
        dt = float(dt_override)
        if dt <= 0:
            raise ValueError(f"dt_override must be positive; got {dt_override!r}.")
        return 1.0 / dt

    raise ValueError(
        f"Zarr channel '{channel_name}' is missing timing metadata. "
        "Expected per-array 'sample_rate' (Hz) or 'dt' (seconds) attributes. "
        "To read legacy data intentionally, add that metadata to the store or "
        "pass sample_rate_override=... or dt_override=... to the Zarr reader."
    )


def _validate_gap_arg(gap: object) -> None:
    if gap is not None and gap not in ("raise", "ignore", "pad"):
        raise ValueError(f"gap must be 'raise', 'ignore', or 'pad', got {gap!r}")


def _apply_dict_gap_pad(
    tsd: TimeSeriesDict,
    *,
    start: object = None,
    end: object = None,
    gap: str | None = None,
    pad: object = None,
) -> TimeSeriesDict:
    """Apply GWpy-consistent outer-window ``gap=`` / ``pad=`` semantics to a dict."""
    _validate_gap_arg(gap)
    if gap is None and pad is None:
        return tsd
    start_bound = _normalize_bound(start)
    end_bound = _normalize_bound(end)
    if start_bound is None and end_bound is None:
        return tsd

    eff_gap = gap if gap is not None else "pad"
    if eff_gap == "ignore":
        return tsd
    pad_val = np.nan if pad is None else pad

    out = type(tsd)()
    for key, ts in tsd.items():
        if len(ts) == 0:
            if eff_gap == "raise":
                raise ValueError(
                    f"{type(ts).__name__} '{key}' does not cover requested "
                    f"interval ({start_bound}, {end_bound})"
                )
            if (
                start_bound is not None
                and end_bound is not None
                and end_bound > start_bound
            ):
                if needs_explicit_axis(ts):
                    raise ValueError(
                        f"Cannot pad irregular-axis channel '{key}' that has no "
                        f"samples in ({start_bound}, {end_bound})"
                    )
                check_pad_dtype_compatible(ts.dtype, pad_val)
                rate = float(ts.sample_rate.value)
                n_samples = max(
                    0, int(np.ceil((end_bound - start_bound) * rate - 1e-12))
                )
                padded = TimeSeries(
                    np.full(n_samples, pad_val, dtype=ts.dtype),
                    t0=start_bound,
                    sample_rate=rate,
                    unit=ts.unit,
                    name=ts.name,
                    channel=ts.channel,
                )
                set_time_reference(padded, get_time_reference(ts))
                out[key] = padded
            else:
                out[key] = ts
            continue

        lo, hi = float(ts.span[0]), float(ts.span[1])
        needs_left = start_bound is not None and start_bound < lo
        needs_right = end_bound is not None and end_bound > hi
        if (needs_left or needs_right) and needs_explicit_axis(ts):
            if eff_gap == "raise":
                raise ValueError(
                    f"{type(ts).__name__} '{key}' with span {ts.span} does not "
                    f"cover requested interval ({start_bound}, {end_bound})"
                )
            raise ValueError(
                f"Irregular-axis {type(ts).__name__} '{key}' cannot be padded "
                f"outside its recorded span {ts.span}"
            )

        with suppress_uncertainty_drop_warning():
            padded = maybe_pad_timeseries(
                ts,
                pad_value=pad_val,
                start=start_bound,
                end=end_bound,
                gap=eff_gap,
            )
        if padded is not ts and ts._has_uncertainty():
            snapshot = ts._uncertainty_snapshot()

            def pad_attachment(value):
                if value is None:
                    return None
                return maybe_pad_timeseries(
                    value,
                    pad_value=pad_val,
                    start=start_bound,
                    end=end_bound,
                    gap=eff_gap,
                )

            quantiles = snapshot.get("_gwex_unc_quantiles")
            padded._set_uncertainty(
                lower=pad_attachment(snapshot.get("_gwex_unc_lower")),
                upper=pad_attachment(snapshot.get("_gwex_unc_upper")),
                estimate_mean=pad_attachment(snapshot.get("_gwex_unc_estimate_mean")),
                quantiles=(
                    {key: pad_attachment(value) for key, value in quantiles.items()}
                    if quantiles is not None
                    else None
                ),
                center_kind=snapshot.get("_gwex_unc_center_kind"),
                uncertainty_kind=snapshot.get("_gwex_unc_uncertainty_kind"),
                interval_levels=snapshot.get("_gwex_unc_interval_levels"),
            )
        set_time_reference(padded, get_time_reference(ts))
        out[key] = padded

    provenance = getattr(tsd, "_gwexpy_io", None)
    if isinstance(provenance, dict):
        set_provenance(out, {**provenance})
    return out


def _series_from_explicit_axis(key, arr, attrs, arr_unit) -> TimeSeries:
    """Rebuild a series from the explicit ``xindex`` layout (exact coordinates)."""
    time_ref = attrs.get("gwexpy_time_reference")
    if time_ref is not None and time_ref not in (
        TIME_REFERENCE_RELATIVE,
        TIME_REFERENCE_ABSOLUTE,
    ):
        raise ValueError(
            f"Zarr channel '{key}' has invalid gwexpy_time_reference={time_ref!r}"
        )
    xindex = np.asarray(attrs["xindex"], dtype=np.float64)
    data = _zarr_numeric_data(arr[:])
    if xindex.ndim != 1 or len(xindex) != len(data):
        raise ValueError(
            f"Zarr channel '{key}' xindex length ({xindex.size}) does not "
            f"match data length ({len(data)}) or is not one-dimensional"
        )
    ts = TimeSeries(
        data,
        times=xindex,
        xunit=attrs.get("xunit") or "s",
        name=str(key),
        channel=str(key),
    )
    if arr_unit:
        ts = apply_unit(ts, arr_unit)
    if time_ref is not None:
        set_time_reference(ts, time_ref)
    return ts


def _series_from_zarr_array(
    key,
    arr,
    *,
    unit=None,
    sample_rate_override=None,
    dt_override=None,
    t0_override=None,
) -> TimeSeries:
    attrs = dict(arr.attrs)
    arr_unit = unit or attrs.get("unit") or attrs.get("units")

    if "xindex" in attrs:
        ignored = [
            name
            for name, value in (
                ("sample_rate_override", sample_rate_override),
                ("dt_override", dt_override),
                ("t0_override", t0_override),
            )
            if value is not None
        ]
        if ignored:
            warnings.warn(
                f"Zarr channel '{key}' stores explicit time coordinates "
                f"(xindex); {', '.join(ignored)} is ignored for it.",
                UserWarning,
                stacklevel=2,
            )
        return _series_from_explicit_axis(key, arr, attrs, arr_unit)

    if "t0" in attrs:
        t0 = float(attrs["t0"])
    elif t0_override is not None:
        t0 = float(t0_override)
    else:
        # ``t0`` (the GPS epoch) is optional -- unlike ``sample_rate`` it is
        # not required to reconstruct the sample spacing -- but silently
        # fabricating GPS epoch 0 (1980) is a data-integrity trap (the T1
        # silent-default class).  Warn so legacy/foreign stores that lack a
        # stored epoch are visible; pass ``t0_override=`` to set it explicitly.
        warnings.warn(
            f"Zarr channel '{key}' has no 't0' attribute; assuming t0=0.0 "
            f"(GPS epoch 1980). Pass t0_override=... to set the epoch "
            f"explicitly.",
            UserWarning,
            stacklevel=2,
        )
        t0 = 0.0

    sample_rate = _coerce_sample_rate_from_attrs_or_override(
        attrs,
        channel_name=key,
        sample_rate_override=sample_rate_override,
        dt_override=dt_override,
    )

    ts = TimeSeries(
        _zarr_numeric_data(arr[:]),
        t0=t0,
        sample_rate=sample_rate,
        name=str(key),
        channel=str(key),
    )
    return apply_unit(ts, arr_unit) if arr_unit else ts


def _select_zarr_channels(store, channels) -> list[str]:
    """Resolve array names before payload reads.

    Explicit selections inspect only requested root nodes; an omitted
    selection enumerates the root arrays.
    """
    if channels is None:
        available = {str(key) for key in store.keys() if hasattr(store[key], "shape")}
        return sorted(available)

    selected = [channels] if isinstance(channels, str) else list(channels)
    if len(selected) != len(set(selected)):
        raise ValueError("Zarr channel selection contains duplicate channel names")

    root_keys = {str(key) for key in store.keys()}
    missing = [
        key
        for key in selected
        if key not in root_keys or not hasattr(store[key], "shape")
    ]
    if missing:
        raise ValueError(f"Zarr channel selection contains missing channels: {missing}")
    return selected


def _zarr_output_dtype(dtype: Any) -> np.dtype:
    """Return the dtype produced by the existing Zarr numeric normalizer."""
    dtype = np.dtype(dtype)
    if dtype.kind == "c" or (dtype.kind in "iu" and dtype.itemsize == 8):
        return dtype
    if dtype.kind not in "biuf":
        raise TypeError(f"Unsupported Zarr numeric dtype: {dtype}")
    return np.dtype(np.float64)


def _zarr_regular_metadata(
    key,
    arr,
    *,
    unit=None,
    sample_rate_override=None,
    dt_override=None,
    t0_override=None,
) -> dict[str, Any]:
    """Read one regular channel's metadata without requesting array values."""
    if len(arr.shape) != 1:
        raise ValueError(f"Zarr channel '{key}' must be one-dimensional")
    attrs = dict(arr.attrs)
    if "xindex" in attrs:
        raise ValueError(
            f"Zarr channel '{key}' has explicit xindex; chunked regular-grid "
            "iteration does not resample explicit axes"
        )
    for attr_name in ("sample_rate", "dt"):
        attr_value = attrs.get(attr_name)
        if attr_value is not None:
            try:
                numeric_value = float(attr_value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Zarr channel '{key}' has invalid {attr_name} metadata"
                ) from exc
            if not np.isfinite(numeric_value) or numeric_value <= 0:
                raise ValueError(
                    f"Zarr channel '{key}' has non-finite or non-positive "
                    f"{attr_name} metadata"
                )
    if "t0" in attrs:
        t0 = float(attrs["t0"])
    elif t0_override is not None:
        t0 = float(t0_override)
    else:
        warnings.warn(
            f"Zarr channel '{key}' has no 't0' attribute; assuming t0=0.0 "
            "(GPS epoch 1980). Pass t0_override=... to set the epoch "
            "explicitly.",
            UserWarning,
            stacklevel=3,
        )
        t0 = 0.0
    sample_rate = _coerce_sample_rate_from_attrs_or_override(
        attrs,
        channel_name=key,
        sample_rate_override=sample_rate_override,
        dt_override=dt_override,
    )
    length = int(arr.shape[0])
    if not np.isfinite(t0):
        raise ValueError(f"Zarr channel '{key}' has non-finite t0 metadata")
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError(
            f"Zarr channel '{key}' has non-finite or non-positive sample rate"
        )
    dt = 1.0 / sample_rate
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError(
            f"Zarr channel '{key}' has non-finite or non-positive sample interval"
        )
    if length > 1:
        last_offset = (length - 1) / sample_rate
        last_tick = t0 + last_offset
        if not np.isfinite(last_offset) or not np.isfinite(last_tick):
            raise ValueError(f"Zarr channel '{key}' has a non-finite terminal GPS tick")
        tick_ulp = np.spacing(max(abs(t0), abs(last_tick)))
        # Equality can still duplicate interior ticks when the grid crosses a
        # binary exponent boundary and starts half an ULP from that boundary.
        if dt <= tick_ulp or t0 + dt <= t0:
            raise ValueError(
                f"Zarr channel '{key}' sample interval cannot represent distinct "
                "float64 GPS ticks"
            )
        if length > 1:
            previous_tick = t0 + (length - 2) / sample_rate
            if not np.isfinite(previous_tick) or last_tick <= previous_tick:
                raise ValueError(
                    f"Zarr channel '{key}' terminal float64 GPS tick is not "
                    "representable"
                )

    time_ref = attrs.get("gwexpy_time_reference", TIME_REFERENCE_ABSOLUTE)
    if time_ref not in (
        TIME_REFERENCE_RELATIVE,
        TIME_REFERENCE_ABSOLUTE,
    ):
        raise ValueError(
            f"Zarr channel '{key}' has invalid gwexpy_time_reference={time_ref!r}"
        )
    unit_value = unit or attrs.get("unit") or attrs.get("units")
    try:
        parsed_unit = u.Unit(unit_value) if unit_value else None
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Zarr channel '{key}' has invalid unit metadata {unit_value!r}"
        ) from exc
    dtype = _zarr_output_dtype(arr.dtype)
    return {
        "key": key,
        "length": length,
        "dtype": dtype,
        "t0": t0,
        "sample_rate": sample_rate,
        "unit": parsed_unit,
        "time_reference": time_ref,
    }


def _read_zarr_chunk(arr: Any, start: int, stop: int) -> np.ndarray:
    """Read and normalize one channel slice; kept small for test instrumentation."""
    return _zarr_numeric_data(arr[start:stop])


def _close_zarr_store(store: Any) -> None:
    """Close the store opened by the chunk iterator, when supported."""
    close = getattr(getattr(store, "store", None), "close", None)
    if close is not None:
        close()


class _ZarrTimeSeriesDictIterator:
    """Closable iterator over bounded, aligned Zarr channel chunks."""

    def __init__(
        self, store: Any, chunks: Generator[TimeSeriesDict, None, None]
    ) -> None:
        self._store = store
        self._chunks = chunks
        self._closed = False

    def __iter__(self) -> _ZarrTimeSeriesDictIterator:
        return self

    def __next__(self) -> TimeSeriesDict:
        if self._closed:
            raise StopIteration
        try:
            return next(self._chunks)
        except StopIteration:
            self.close()
            raise
        except BaseException as exc:
            try:
                self.close()
            except BaseException as close_exc:
                exc.add_note(f"Zarr store close also failed: {close_exc!r}")
            raise

    def close(self) -> None:
        """Stop iteration and close the locally opened Zarr store."""
        if self._closed:
            return
        self._closed = True
        try:
            self._chunks.close()
        finally:
            _close_zarr_store(self._store)

    def __enter__(self) -> _ZarrTimeSeriesDictIterator:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if exc is None:
            self.close()
            return
        try:
            self.close()
        except BaseException as close_exc:
            exc.add_note(f"Zarr store close also failed: {close_exc!r}")


def iter_timeseriesdict_zarr(
    source: str | os.PathLike[str],
    *,
    max_payload_bytes: int,
    channels: str | Iterable[str] | None = None,
    unit: Any | None = None,
    sample_rate_override: float | None = None,
    dt_override: float | None = None,
    t0_override: float | None = None,
) -> _ZarrTimeSeriesDictIterator:
    """Iterate over aligned regular channels from one local Zarr store.

    The store metadata is validated before any channel values are requested.
    Each yielded :class:`TimeSeriesDict` contains a contiguous time slice and
    its normalized value arrays together occupy at most ``max_payload_bytes``.
    The budget counts the arrays held by the returned time series, not total
    process memory. Each returned channel also caches a float64 time axis with
    one coordinate per sample; those coordinate arrays are outside the payload
    budget. The iterator owns its store and should be used in a ``with`` block
    or explicitly closed when iteration stops early.

    Parameters
    ----------
    source : str or path-like
        One local Zarr store path. Store objects and collections of stores are
        intentionally unsupported by this bounded reader.
    max_payload_bytes : int
        Maximum aggregate ``value.nbytes`` in each returned chunk. Values are
        counted after the same numeric dtype normalization as the eager reader.
    channels : iterable of str, optional
        Selected root arrays, in requested order. If omitted, root arrays use
        the eager reader's sorted order.
    unit, sample_rate_override, dt_override, t0_override : optional
        The same regular-axis metadata recovery options as the eager reader.

    Raises
    ------
    ValueError
        If selected arrays do not share one length and regular time grid, or
        if the payload budget cannot hold one sample from every channel.
    TypeError
        If ``source`` is not a local path or a selected dtype is unsupported.

    """
    if isinstance(source, (list, tuple)) or not isinstance(source, (str, os.PathLike)):
        raise TypeError("Chunked Zarr iteration requires one local store path")
    if isinstance(max_payload_bytes, bool) or not isinstance(
        max_payload_bytes, (int, np.integer)
    ):
        raise TypeError("max_payload_bytes must be an integer")
    if max_payload_bytes <= 0:
        raise ValueError("max_payload_bytes must be positive")
    path = Path(source)
    if not path.is_dir():
        raise ValueError(f"Local Zarr store directory does not exist: {path}")

    zarr = _import_zarr()
    store = zarr.open_group(str(path), mode="r")
    try:
        keys = _select_zarr_channels(store, channels)
        if not keys:
            raise ValueError("Chunked Zarr iteration requires at least one channel")
        arrays = {key: store[key] for key in keys}
        metadata = [
            _zarr_regular_metadata(
                key,
                arrays[key],
                unit=unit,
                sample_rate_override=sample_rate_override,
                dt_override=dt_override,
                t0_override=t0_override,
            )
            for key in keys
        ]
        reference = metadata[0]
        for item in metadata[1:]:
            if (
                item["length"] != reference["length"]
                or item["t0"] != reference["t0"]
                or item["sample_rate"] != reference["sample_rate"]
            ):
                raise ValueError(
                    "Selected Zarr channels must share length, t0, and sample_rate"
                )
            if item["time_reference"] != reference["time_reference"]:
                raise ValueError(
                    "Selected Zarr channels must share the same time reference "
                    "(absolute or relative)"
                )
        bytes_per_sample = sum(item["dtype"].itemsize for item in metadata)
        if max_payload_bytes < bytes_per_sample:
            raise ValueError(
                "max_payload_bytes is too small for one sample from every "
                f"selected channel ({bytes_per_sample} bytes required)"
            )
        chunk_samples = max(1, max_payload_bytes // bytes_per_sample)
        n_samples = reference["length"]

        def chunks():
            for start in range(0, n_samples, chunk_samples):
                stop = min(start + chunk_samples, n_samples)
                result = TimeSeriesDict()
                axis_values = (
                    reference["t0"]
                    + np.arange(start, stop, dtype=np.float64)
                    / reference["sample_rate"]
                )
                for item in metadata:
                    values = _read_zarr_chunk(arrays[item["key"]], start, stop)
                    series = TimeSeries(
                        values,
                        t0=item["t0"] + start / item["sample_rate"],
                        sample_rate=item["sample_rate"],
                        name=str(item["key"]),
                        channel=str(item["key"]),
                    )
                    # GWpy's lazy Index.define uses a floating stop bound and
                    # np.arange, which can drop a singleton or shift samples
                    # at large GPS epochs. Cache count-based coordinates from
                    # the original store epoch without changing constructor dt.
                    series._xindex = Index(axis_values.copy(), unit=u.s, copy=False)
                    if item["unit"] is not None:
                        series = apply_unit(series, item["unit"])
                    set_time_reference(series, item["time_reference"])
                    result[item["key"]] = series
                payload_bytes = sum(
                    np.asarray(ts.value).nbytes for ts in result.values()
                )
                if payload_bytes > max_payload_bytes:
                    raise RuntimeError(
                        "Normalized Zarr chunk exceeded its preflight payload budget"
                    )
                set_provenance(
                    result,
                    {
                        "format": "zarr",
                        "channels": list(result.keys()),
                        "unit_source": "override" if unit else "file",
                    },
                )
                yield result

        return _ZarrTimeSeriesDictIterator(store, chunks())
    except BaseException as exc:
        try:
            _close_zarr_store(store)
        except BaseException as close_exc:
            exc.add_note(f"Zarr store close also failed: {close_exc!r}")
        raise


def read_timeseriesdict_zarr(
    source,
    *,
    channels=None,
    unit=None,
    sample_rate_override=None,
    dt_override=None,
    t0_override=None,
    **kwargs,
) -> TimeSeriesDict:
    """Read a Zarr store into a TimeSeriesDict.

    Parameters
    ----------
    source : str, path-like, zarr store, or list thereof
        Path to the ``.zarr`` directory (or any zarr-compatible store),
        or a list of stores.  When a list is given, channels found in
        several stores are concatenated along the time axis and
        channels unique to one store are merged in.
    channels : iterable of str, optional
        Array names to read.  If *None*, all arrays in the root group
        are loaded.
    unit : str, optional
        Physical unit override applied to every channel.
    sample_rate_override : float, optional
        Explicit sample-rate recovery value in Hz for legacy stores that lack
        per-array ``sample_rate`` and ``dt`` metadata. Mutually exclusive with
        ``dt_override``.
    dt_override : float, optional
        Explicit sample-spacing recovery value in seconds for legacy stores
        that lack per-array timing metadata. Mutually exclusive with
        ``sample_rate_override``.
    t0_override : float, optional
        Explicit GPS epoch (seconds) for legacy stores that lack a per-array
        ``t0`` attribute. When omitted and ``t0`` is absent, a ``UserWarning``
        is emitted and ``t0=0.0`` is assumed.
    start, end : float, optional
        GPS bounds.  The store is read in full and the result is cropped, so
        this returns exactly ``read(source).crop(start, end)``.
    **kwargs
        Additional keyword arguments forwarded to ``zarr.open_group``.

    """
    # Removed before anything else: these used to reach ``zarr.open_group``,
    # which rejects them with a TypeError naming a function the caller never
    # invoked.  Cropping happens once, on the merged result.
    start, end = pop_time_selection(kwargs)
    gap = kwargs.pop("gap", None)
    pad = kwargs.pop("pad", None)
    _validate_gap_arg(gap)

    multi = expand_multi_source(source)
    if multi is not None:
        result = apply_time_selection(
            read_multi_dict(
                read_timeseriesdict_zarr,
                multi,
                "zarr",
                gap=gap,
                pad=pad,
                channels=channels,
                unit=unit,
                sample_rate_override=sample_rate_override,
                dt_override=dt_override,
                t0_override=t0_override,
                **kwargs,
            ),
            start,
            end,
        )
        return _apply_dict_gap_pad(result, start=start, end=end, gap=gap, pad=pad)

    zarr = _import_zarr()

    # Only coerce to str for path-like objects; pass store objects through
    # directly so that in-memory / remote stores work unchanged.
    if isinstance(source, (str, os.PathLike)):
        source = str(source)
    store = zarr.open_group(source, mode="r", **kwargs)

    tsd = TimeSeriesDict()

    keys = _select_zarr_channels(store, channels)

    for key in keys:
        arr = store[key]

        ts = _series_from_zarr_array(
            key,
            arr,
            unit=unit,
            sample_rate_override=sample_rate_override,
            dt_override=dt_override,
            t0_override=t0_override,
        )
        tsd[key] = ts

    set_provenance(
        tsd,
        {
            "format": "zarr",
            "channels": list(tsd.keys()),
            "unit_source": "override" if unit else "file",
        },
    )
    result = apply_time_selection(tsd, start, end)
    return _apply_dict_gap_pad(result, start=start, end=end, gap=gap, pad=pad)


def read_timeseries_zarr(source, **kwargs) -> TimeSeries:
    """Read exactly one channel from a Zarr store."""
    tsd = read_timeseriesdict_zarr(source, **kwargs)
    if len(tsd) != 1:
        raise ValueError(
            "Single Zarr read requires exactly one channel; pass channels=... "
            "to select one from a multi-channel store."
        )
    return tsd[next(iter(tsd.keys()))]


def read_timeseriesmatrix_zarr(
    source,
    *,
    channels=None,
    unit=None,
    sample_rate_override=None,
    dt_override=None,
    t0_override=None,
    **kwargs,
) -> TimeSeriesMatrix:
    """Read a Zarr store and convert its channels to a matrix.

    ``start``/``end`` are honoured by cropping the assembled matrix, matching
    ``read(source).crop(start, end)``.
    """
    start, end = pop_time_selection(kwargs)

    if isinstance(source, (list, tuple)):
        sources = list(source)
        if not sources:
            raise ValueError("no Zarr stores provided")
        matrices = [
            read_timeseriesmatrix_zarr(
                s,
                channels=channels,
                unit=unit,
                sample_rate_override=sample_rate_override,
                dt_override=dt_override,
                t0_override=t0_override,
                **kwargs,
            )
            for s in sources
        ]
        merged = matrices[0]
        for mat in matrices[1:]:
            if merged.value.dtype != mat.value.dtype:
                raise ValueError(
                    "Zarr stores with different numeric dtypes cannot be "
                    "combined without conversion."
                )
            merged = merged.append(mat, inplace=False, gap="pad", pad=np.nan)
        return apply_time_selection(merged, start, end)

    zarr = _import_zarr()

    if isinstance(source, (str, os.PathLike)):
        source = str(source)
    store = zarr.open_group(source, mode="r", **kwargs)

    keys = _select_zarr_channels(store, channels)
    matrix_entries = []
    saw_matrix_attrs = False
    required_attrs = {
        "gwexpy_row_key",
        "gwexpy_col_key",
        "gwexpy_key_format",
        "gwexpy_row_index",
        "gwexpy_col_index",
    }
    for key in keys:
        arr = store[key]

        attrs = dict(arr.attrs)
        if any(name in attrs for name in required_attrs):
            saw_matrix_attrs = True
            missing = sorted(required_attrs.difference(attrs))
            if missing:
                raise ValueError(
                    f"Zarr matrix channel '{key}' is missing required "
                    f"matrix metadata attributes: {missing}."
                )

        row_raw = attrs.get("gwexpy_row_key")
        col_raw = attrs.get("gwexpy_col_key")
        if row_raw is None or col_raw is None:
            continue

        if attrs.get("gwexpy_key_format") == "json":
            row_key = _decode_zarr_key(row_raw)
            col_key = _decode_zarr_key(col_raw)
        else:
            row_key = str(row_raw)
            col_key = str(col_raw)

        ts = _series_from_zarr_array(
            key,
            arr,
            unit=unit,
            sample_rate_override=sample_rate_override,
            dt_override=dt_override,
            t0_override=t0_override,
        )
        row_index = attrs.get("gwexpy_row_index")
        col_index = attrs.get("gwexpy_col_index")
        if row_index is None or col_index is None:
            raise ValueError(
                f"Zarr matrix channel '{key}' is missing required matrix index "
                "metadata."
            )
        source_unit = attrs.get("unit") or attrs.get("units")
        matrix_entries.append(
            (row_key, col_key, int(row_index), int(col_index), source_unit, ts)
        )

    if not matrix_entries:
        if saw_matrix_attrs:
            raise ValueError("No complete Zarr matrix channels found in store.")
        tsd = read_timeseriesdict_zarr(
            source,
            channels=channels,
            unit=unit,
            sample_rate_override=sample_rate_override,
            dt_override=dt_override,
            t0_override=t0_override,
            **kwargs,
        )
        if len(tsd) == 1:
            key, ts = next(iter(tsd.items()))
            if needs_explicit_axis(ts):
                matrix = TimeSeriesMatrix(
                    _zarr_numeric_data(ts.value)[np.newaxis, np.newaxis, :],
                    times=ts.xindex,
                    unit=ts.unit,
                    channel_names=[key],
                )
                set_time_reference(matrix, get_time_reference(ts))
            else:
                matrix = TimeSeriesMatrix(
                    _zarr_numeric_data(ts.value)[np.newaxis, np.newaxis, :],
                    x0=ts.x0,
                    dt=ts.dt,
                    xunit=ts.xunit,
                    unit=ts.unit,
                    channel_names=[key],
                )
            return apply_time_selection(matrix, start, end)
        series = list(tsd.values())
        payloads = [np.asarray(ts.value) for ts in series]
        preserve_exact_dtype = any(
            array.dtype.kind == "c"
            or (array.dtype.kind in "iu" and array.dtype.itemsize == 8)
            for array in payloads
        )
        native_first = series[0]
        native_explicit = needs_explicit_axis(native_first)
        if native_explicit:
            native_first_xindex = np.asarray(native_first.xindex.value)
        else:
            native_first_t0 = float(native_first.t0.value)
            native_first_dt = float(native_first.dt.value)
        native_first_unit = str(native_first.unit)
        if any(array.dtype != payloads[0].dtype for array in payloads[1:]):
            raise ValueError(
                "Native Zarr matrix channels with different numeric dtypes "
                "cannot be represented together without conversion."
            )
        if any(str(ts.unit) != native_first_unit for ts in series[1:]):
            raise ValueError("Native Zarr matrix channels must have matching units.")
        if native_explicit:
            matching_axis = all(
                len(ts) == len(native_first)
                and needs_explicit_axis(ts)
                and ts.xunit == native_first.xunit
                and np.array_equal(np.asarray(ts.xindex.value), native_first_xindex)
                for ts in series[1:]
            )
        else:
            matching_axis = all(
                not needs_explicit_axis(ts)
                and len(ts) == len(native_first)
                and float(ts.t0.value).hex() == native_first_t0.hex()
                and float(ts.dt.value).hex() == native_first_dt.hex()
                for ts in series[1:]
            )
        if preserve_exact_dtype and not matching_axis:
            raise ValueError(
                "Native Zarr matrix channels with 64-bit integer or complex "
                "data must have matching sample counts and time axes to "
                "preserve values exactly."
            )
        if matching_axis and native_explicit:
            matrix = TimeSeriesMatrix(
                np.stack(payloads)[:, np.newaxis, :],
                times=native_first.xindex,
                unit=native_first.unit,
                channel_names=list(tsd),
            )
            set_time_reference(matrix, get_time_reference(native_first))
            return apply_time_selection(matrix, start, end)
        if matching_axis:
            matrix = TimeSeriesMatrix(
                np.stack(payloads)[:, np.newaxis, :],
                t0=native_first_t0,
                dt=native_first_dt,
                unit=native_first.unit,
                channel_names=list(tsd),
            )
            return apply_time_selection(matrix, start, end)
        if native_explicit or any(needs_explicit_axis(ts) for ts in series):
            # Alignment interpolates onto a uniform grid, which would silently
            # replace the stored explicit coordinates.
            raise ValueError(
                "Native Zarr channels with explicit (irregular) time axes must "
                "have identical xindex values to form a TimeSeriesMatrix; read "
                "them as a TimeSeriesDict instead."
            )
        from ..preprocess import align_timeseries_collection

        aligned, times, _ = align_timeseries_collection(series, how="intersection")
        matrix = TimeSeriesMatrix(
            aligned.T[:, np.newaxis, :],
            times=times,
            unit=native_first.unit,
            channel_names=list(tsd),
        )
        return apply_time_selection(matrix, start, end)

    seen_cells = set()
    row_positions: dict[object, int] = {}
    col_positions: dict[object, int] = {}
    for row_key, col_key, row_index, col_index, _, _ in matrix_entries:
        cell = (row_key, col_key)
        if cell in seen_cells:
            raise ValueError(f"duplicate Zarr matrix cell {cell!r}.")
        seen_cells.add(cell)

        existing_row_index = row_positions.setdefault(row_key, row_index)
        if existing_row_index != row_index:
            raise ValueError(f"Conflicting row index for Zarr matrix key {row_key!r}.")
        existing_col_index = col_positions.setdefault(col_key, col_index)
        if existing_col_index != col_index:
            raise ValueError(
                f"Conflicting column index for Zarr matrix key {col_key!r}."
            )

    row_index_values = sorted(row_positions.values())
    col_index_values = sorted(col_positions.values())
    if row_index_values != list(range(len(row_index_values))):
        raise ValueError("Zarr matrix row indices must be dense and zero-based.")
    if col_index_values != list(range(len(col_index_values))):
        raise ValueError("Zarr matrix column indices must be dense and zero-based.")

    row_keys = [
        row for row, _ in sorted(row_positions.items(), key=lambda item: item[1])
    ]
    col_keys = [
        col for col, _ in sorted(col_positions.items(), key=lambda item: item[1])
    ]

    expected_entries = len(row_keys) * len(col_keys)
    if len(matrix_entries) != expected_entries:
        raise ValueError(
            "Zarr matrix store is incomplete: expected "
            f"{expected_entries} cells from row/column metadata, found "
            f"{len(matrix_entries)}."
        )

    first_source_unit = matrix_entries[0][4]
    first = matrix_entries[0][5]
    n_samples = len(first)
    first_explicit = needs_explicit_axis(first)
    if first_explicit:
        first_xindex = np.asarray(first.xindex.value, dtype=np.float64)
    else:
        first_t0 = float(first.t0.value)
        first_sample_rate = float(first.sample_rate.value)
    first_unit = str(first_source_unit) if first_source_unit is not None else None

    data = np.empty(
        (len(row_keys), len(col_keys), n_samples),
        dtype=_zarr_numeric_data(first.value).dtype,
    )
    row_to_index = {row_key: i for i, row_key in enumerate(row_keys)}
    col_to_index = {col_key: j for j, col_key in enumerate(col_keys)}
    matrix_dtype = data.dtype
    for row_key, col_key, _, _, source_unit, ts in matrix_entries:
        if len(ts) != n_samples:
            raise ValueError("Zarr matrix channels must have matching sample counts")
        if first_explicit:
            if (
                not needs_explicit_axis(ts)
                or ts.xunit != first.xunit
                or not np.array_equal(
                    np.asarray(ts.xindex.value, dtype=np.float64), first_xindex
                )
            ):
                raise ValueError(
                    "Zarr matrix channels must have matching xindex values"
                )
        else:
            if needs_explicit_axis(ts):
                raise ValueError(
                    "Zarr matrix channels must have matching xindex values"
                )
            if float(ts.t0.value).hex() != first_t0.hex():
                raise ValueError("Zarr matrix channels must have matching t0 values")
            if float(ts.sample_rate.value).hex() != first_sample_rate.hex():
                raise ValueError(
                    "Zarr matrix channels must have matching sample_rate values"
                )
        ts_unit = str(source_unit) if source_unit is not None else None
        if ts_unit != first_unit:
            raise ValueError("Zarr matrix channels must have matching units")
        channel_data = _zarr_numeric_data(ts.value)
        if channel_data.dtype != matrix_dtype:
            raise ValueError(
                "Zarr matrix channels with different numeric dtypes cannot be "
                "represented together without conversion."
            )
        i = row_to_index[row_key]
        j = col_to_index[col_key]
        data[i, j, :] = channel_data

    if first_explicit:
        matrix = TimeSeriesMatrix(data, times=first.xindex, unit=first.unit)
        set_time_reference(matrix, get_time_reference(first))
    else:
        matrix = TimeSeriesMatrix(
            data,
            t0=first_t0,
            sample_rate=first_sample_rate,
            unit=first.unit,
        )
    if row_keys != list(matrix.row_keys()) or col_keys != list(matrix.col_keys()):
        from gwexpy.types.metadata import MetaData, MetaDataDict

        matrix.rows = MetaDataDict(
            OrderedDict((key, MetaData()) for key in row_keys),
            expected_size=len(row_keys),
            key_prefix="row",
        )
        matrix.cols = MetaDataDict(
            OrderedDict((key, MetaData()) for key in col_keys),
            expected_size=len(col_keys),
            key_prefix="col",
        )
    return apply_time_selection(matrix, start, end)


# -- Writer --------------------------------------------------------------------


def _write_zarr_series_attrs(arr, ts) -> None:
    """Write timing and unit attributes for one Zarr array.

    Regular axes keep the legacy ``sample_rate``/``t0``/``dt`` layout with no
    additional attributes. Axes that ``x0``/``dx`` cannot reproduce exactly get
    ``xindex``/``xunit``/``gwexpy_time_reference`` instead; ``sample_rate``,
    ``dt`` and ``t0`` are deliberately omitted so that a reader unaware of
    ``xindex`` fails on missing timing metadata rather than equalising the axis.
    """
    if needs_explicit_axis(ts):
        arr.attrs["xindex"] = np.asarray(ts.xindex.value, dtype=np.float64).tolist()
        arr.attrs["xunit"] = str(ts.xunit)
        arr.attrs["gwexpy_time_reference"] = get_time_reference(ts)
    else:
        arr.attrs["sample_rate"] = float(ts.sample_rate.value)
        arr.attrs["t0"] = float(ts.t0.value)
        arr.attrs["dt"] = float(ts.dt.value)
    if ts.unit is not None:
        arr.attrs["unit"] = str(ts.unit)


def write_timeseriesdict_zarr(tsd, target, **kwargs):
    """Write a TimeSeriesDict to a Zarr store.

    Each channel is written as an array in the root group with
    ``sample_rate``, ``t0``, and ``unit`` stored as attributes. Channels whose
    time axis ``t0``/``dt`` cannot reproduce exactly (irregular, or GWpy-regular
    but non-affine) store the exact ``xindex`` and ``xunit`` instead.
    """
    zarr = _import_zarr()

    if not tsd:
        raise ValueError("Cannot write empty TimeSeriesDict to Zarr")

    if isinstance(target, (str, os.PathLike)):
        target = str(target)
    store = zarr.open_group(target, mode="w", **kwargs)

    row_positions: OrderedDict[object, int] = OrderedDict()
    col_positions: OrderedDict[object, int] = OrderedDict()
    for key in tsd:
        if isinstance(key, tuple) and len(key) == 2:
            row_positions.setdefault(key[0], len(row_positions))
            col_positions.setdefault(key[1], len(col_positions))

    for key, ts in tsd.items():
        data = _zarr_numeric_data(ts.value)
        # zarr>=3 uses create_array(data=...) and removed create_dataset.
        # zarr<3 has create_dataset; fall back for compatibility.
        creator = getattr(store, "create_array", None) or store.create_dataset
        arr = creator(_encode_zarr_array_name(key), data=data, overwrite=True)
        _write_zarr_series_attrs(arr, ts)
        if isinstance(key, tuple) and len(key) == 2:
            arr.attrs["gwexpy_row_key"] = json.dumps(_to_json_native(key[0]))
            arr.attrs["gwexpy_col_key"] = json.dumps(_to_json_native(key[1]))
            arr.attrs["gwexpy_key_format"] = "json"
            arr.attrs["gwexpy_row_index"] = row_positions[key[0]]
            arr.attrs["gwexpy_col_index"] = col_positions[key[1]]


def write_timeseries_zarr(ts, target, **kwargs):
    """Write one ``TimeSeries`` to a Zarr store."""
    write_timeseriesdict_zarr(
        TimeSeriesDict({ts.name or "channel_0": ts}), target, **kwargs
    )


def write_timeseriesmatrix_zarr(tsm, target, **kwargs):
    """Write a TimeSeriesMatrix to a Zarr store preserving row/column labels."""
    zarr = _import_zarr()

    if isinstance(target, (str, os.PathLike)):
        target = str(target)
    store = zarr.open_group(target, mode="w", **kwargs)

    row_keys = list(tsm.row_keys())
    col_keys = list(tsm.col_keys())
    if not row_keys or not col_keys:
        raise ValueError("Cannot write empty TimeSeriesMatrix to Zarr")

    creator = getattr(store, "create_array", None) or store.create_dataset
    first = tsm[0, 0]
    n_samples = len(first)
    first_explicit = needs_explicit_axis(first)
    first_unit = str(first.unit) if first.unit is not None else None
    if first_explicit:
        first_xindex = np.asarray(first.xindex.value, dtype=np.float64)
    else:
        first_t0 = float(first.t0.value)
        first_sample_rate = float(first.sample_rate.value)

    for i, row_key in enumerate(row_keys):
        for j, col_key in enumerate(col_keys):
            ts = tsm[i, j]
            if len(ts) != n_samples:
                raise ValueError(
                    "Zarr matrix channels must have matching sample counts"
                )
            if first_explicit:
                # Exact coordinate comparison: no tolerance for explicit axes.
                if ts.xunit != first.xunit or not np.array_equal(
                    np.asarray(ts.xindex.value, dtype=np.float64), first_xindex
                ):
                    raise ValueError(
                        "Zarr matrix channels must have matching xindex values"
                    )
            else:
                if needs_explicit_axis(ts):
                    raise ValueError(
                        "Zarr matrix channels must have matching xindex values"
                    )
                if not np.isclose(float(ts.t0.value), first_t0, rtol=1e-12, atol=1e-12):
                    raise ValueError(
                        "Zarr matrix channels must have matching t0 values"
                    )
                if not np.isclose(
                    float(ts.sample_rate.value),
                    first_sample_rate,
                    rtol=1e-12,
                    atol=1e-12,
                ):
                    raise ValueError(
                        "Zarr matrix channels must have matching sample_rate values"
                    )
            ts_unit = str(ts.unit) if ts.unit is not None else None
            if ts_unit != first_unit:
                raise ValueError("Zarr matrix channels must have matching units")
            data = _zarr_numeric_data(ts.value)
            array_key = (row_key, col_key)
            arr = creator(_encode_zarr_array_name(array_key), data=data, overwrite=True)
            _write_zarr_series_attrs(arr, ts)
            arr.attrs["gwexpy_row_key"] = json.dumps(_to_json_native(row_key))
            arr.attrs["gwexpy_col_key"] = json.dumps(_to_json_native(col_key))
            arr.attrs["gwexpy_key_format"] = "json"
            arr.attrs["gwexpy_row_index"] = i
            arr.attrs["gwexpy_col_index"] = j


# -- Registration --------------------------------------------------------------

register_timeseries_format(
    "zarr",
    reader_dict=read_timeseriesdict_zarr,
    reader_single=read_timeseries_zarr,
    reader_matrix=read_timeseriesmatrix_zarr,
    writer_dict=write_timeseriesdict_zarr,
    writer_single=write_timeseries_zarr,
    writer_matrix=write_timeseriesmatrix_zarr,
    extension="zarr",
)
