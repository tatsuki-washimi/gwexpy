"""Extended TimeSeries class for gwexpy.

This module provides the main TimeSeries class for gwexpy, which extends
gwpy's TimeSeries with additional functionality.

The implementation is modularized across several files:
- _core.py: Core class definition and basic operations
- _spectral.py: Spectral transforms (FFT, CWT, etc.)
- _timeseries_legacy.py: Remaining methods (signal, resampling, analysis, interop)

This module integrates all Mixins into a single TimeSeries class.
"""

from __future__ import annotations

import inspect
import os
from contextvars import ContextVar
from datetime import date
from operator import index
from typing import TYPE_CHECKING, Any, Literal, SupportsIndex, cast

import numpy as np
from astropy import units as u
from numpy.typing import ArrayLike

from gwexpy.fitting.mixin import FittingMixin
from gwexpy.time._reference import (
    TIME_INPUT_UNSET,
    TIME_REFERENCE_RELATIVE,
    TimeReferenceMixin,
    check_time_setter_value,
    get_time_reference,
    inherits_time_reference,
    rebuild_with_time_reference,
    set_time_reference,
)
from gwexpy.types._uncertainty import (
    UNCERTAINTY_STATE_KEYS,
    UncertaintyMixin,
    suppress_uncertainty_drop_warning,
    warn_uncertainty_dropped,
)
from gwexpy.types.mixin import PhaseMethodsMixin, SignalAnalysisMixin
from gwexpy.types.mixin._plot_mixin import PlotMixin

from ._analysis import TimeSeriesAnalysisMixin

# Import Core Base
from ._core import TimeSeriesCore
from ._epoch import (
    _EXACT_BUFFER_APPEND_DEPTH,
    _integer_gps_ns,
    _integral_dt_gps_ns,
    _prepare_time_reference,
)
from ._gwf_io import (
    _GWF_BACKENDS,
    _GWF_PARALLEL_HELP,
    _copy_gwf_custom_attributes,
    _extract_gwf_read_args,
    _format_gwf_import_error,
    _gwf_parallel_read_signature,
    _GWFParallelContractError,
    _normalize_gwf_parallel_kwargs,
    _prepare_gwf_parallel_source,
    _source_for_gwf_channel_listing,
    _validate_gwf_parallel_source,
)
from ._interop import TimeSeriesInteropMixin
from ._resampling import TimeSeriesResamplingMixin
from ._signal import TimeSeriesSignalMixin

# Import Mixins
from ._spectral import TimeSeriesSpectralMixin
from ._statistics import StatisticsMixin

# Import legacy for remaining methods

if TYPE_CHECKING:
    from gwpy.plot import Plot

    from gwexpy.timeseries import TimeSeriesDict


_SUPPRESS_EXACT_FINALIZE_FROM: ContextVar[frozenset[int]] = ContextVar(
    "_SUPPRESS_EXACT_FINALIZE_FROM", default=frozenset()
)
_EXACT_STATE_KEYS = frozenset({"_gwex_t0_gps_ns", "_gwex_dt_gps_ns"})
_TIMESERIES_NEW_BINDING_SIGNATURE: inspect.Signature
_CSV_ENHANCED_READER_KEYS = frozenset(
    {"config", "channels", "timezone", "resample", "resample_method"}
)


def _is_gwexpy_only_epoch(value: object) -> bool:
    """Return whether ``value`` needs GWexpy's explicit time normalizer."""
    # ``datetime`` deliberately arrives through its ``date`` base class.
    # NumPy ``datetime64`` is excluded: GWpy 4 accepts it (despite producing an
    # unusual axis), so default construction must pass it through unchanged.
    if isinstance(value, date):
        return True
    if isinstance(value, str):
        try:
            float(value)
        except ValueError:
            return True
    if isinstance(value, (tuple, list)) and 3 <= len(value) <= 7:
        return all(
            isinstance(item, (int, float, np.number))
            and not isinstance(item, (bool, np.bool_))
            for item in value
        )
    return False


class TimeSeries(
    PlotMixin,  # Centralized plot() via deferred import
    TimeSeriesInteropMixin,  # Interoperability (highest priority)
    TimeSeriesAnalysisMixin,  # Analysis
    TimeSeriesResamplingMixin,  # Resampling
    TimeSeriesSignalMixin,  # Signal processing
    SignalAnalysisMixin,  # Generic Signal Analysis (smooth, find_peaks)
    TimeSeriesSpectralMixin,  # Spectral transforms
    StatisticsMixin,  # Statistical analysis & correlation
    FittingMixin,  # Fitting functionality
    PhaseMethodsMixin,  # Phase/Angle methods (radian, degree, phase, angle)
    UncertaintyMixin,  # Optional uncertainty metadata & propagation hooks (#758)
    TimeReferenceMixin,  # time_reference state (#725); before the GWpy base
    TimeSeriesCore,  # Core operations (tail, crop, append, find_peaks, RegularityMixin)
):
    """A data array holding some metadata to represent a time-series.

    `TimeSeries` is the primary object used to represent time-domain
    data in `gwexpy`. It extends the standard `gwpy.timeseries.TimeSeries`
    by incorporating additional mixins for plotting, signal analysis,
    regularity checks, numerical fitting, statistical methods, and
    enhanced interoperability.

    Parameters
    ----------
    data : array-like
        Input data array.

    unit : `~astropy.units.Unit`, optional
        Physical unit of these data.

    t0 : `~gwpy.time.LIGOTimeGPS`, `float`, `str`, optional, default: `0`
        GPS epoch associated with these data,
        any input parsable by `~gwpy.time.to_gps` is fine.

    t0_ns : `int`, optional, keyword-only
        Exact GPS epoch in integer nanoseconds. This is the authoritative
        epoch representation for :attr:`t0_gps_ns`; it cannot be combined
        with ``t0``, ``epoch``, ``x0``, ``xindex``, or ``times``.

    dt : `float`, `~astropy.units.Quantity`, optional, default: `1`
        Time resolution for these data.

    sample_rate : `float`, `~astropy.units.Quantity`, optional, default: `1`
        Sample rate for these data.

    times : `array-like`
        The complete array of times indexing the data.
        This argument takes precedence over `t0` and `dt` so should
        be given in place of these if relevant, not alongside.

    name : `str`, optional
        Descriptive title for this array.

    channel : `~gwpy.detector.Channel`, `str`, optional
        Source data stream for these data.

    dtype : `~numpy.dtype`, optional
        Input data type.

    copy : `bool`, optional, default: `False`
        Choose to copy the input data to new memory.

    subok : `bool`, optional, default: `True`
        Allow passing of sub-classes by the array generator.

    Notes
    -----
    In addition to the standard GWpy functionality, this class provides
    advanced features such as time-domain differentiation/integration,
    rolling statistics, and seamless interoperability with PyTorch,
    Xarray, and Polars.

    Key methods:

    .. autosummary::

       ~TimeSeries.plot
       ~TimeSeries.resample
       ~TimeSeries.filter
       ~TimeSeries.fft
       ~TimeSeries.psd
       ~TimeSeries.spectrogram

    Examples
    --------
    >>> from gwexpy.timeseries import TimeSeries
    >>> import numpy as np
    >>> data = np.array([0.1, -1.2, 0.5])
    >>> ts = TimeSeries(data, sample_rate=1000, unit='V')
    >>> ts
    <TimeSeries([ 0.1, -1.2,  0.5],
                unit=Unit("V"),
                t0=<Quantity 0. s>,
                dt=<Quantity 0.001 s>,
                name=None,
                channel=None)>

    """

    def plot(
        self,
        method: str = "plot",
        figsize: tuple[int, int] = (12, 4),
        xscale: str = "auto-gps",
        **kwargs,
    ) -> Plot:
        """Plot the data for this timeseries."""
        kwargs.update(figsize=figsize, xscale=xscale)
        return super().plot(method=method, **kwargs)

    @classmethod
    def read(cls, source, *args, **kwargs):  # type: ignore[override]
        """Read a `TimeSeries` from a supported source.

        This override adds explicit CSV and `.gwf` handling for deterministic
        behavior when `.read()` is called through the public API.

        GWF accepts the compatible ``parallel=`` and ``nproc=`` keywords; see
        the generated signature and the GWF I/O guide for their constraints.
        """
        from gwexpy._bootstrap import register_all

        register_all()

        fmt = kwargs.get("format")
        auto_zarr_path = (
            fmt is None
            and isinstance(source, (str, os.PathLike))
            and os.fsdecode(source).lower().endswith(".zarr")
        )
        if fmt in {"nc", "netcdf4"}:
            from .io.netcdf4_ import read_timeseries_netcdf4

            reader_kwargs = dict(kwargs)
            reader_kwargs.pop("format", None)
            return cls(read_timeseries_netcdf4(source, **reader_kwargs))
        if fmt == "zarr" or auto_zarr_path:
            if args:
                raise TypeError(
                    "TimeSeries.read(..., format='zarr') does not accept "
                    "positional reader arguments; use channels=..., start=..., "
                    "and end=... keyword arguments."
                )
            from .io.zarr_ import read_timeseries_zarr

            reader_kwargs = dict(kwargs)
            reader_kwargs.pop("format", None)
            return cls(read_timeseries_zarr(source, **reader_kwargs))
        if fmt in {None, "csv"} and not _CSV_ENHANCED_READER_KEYS.isdisjoint(kwargs):
            from .io.csv_enhanced import read_timeseries_csv

            reader_kwargs = dict(kwargs)
            reader_kwargs.pop("format", None)
            return read_timeseries_csv(source, **reader_kwargs)

        source, gwf_format = _prepare_gwf_parallel_source(
            source, kwargs.get("format"), kwargs, True
        )
        if gwf_format is not None:
            channels, start, end, gwf_kwargs = _extract_gwf_read_args(
                args,
                kwargs,
                allow_multiple_channels=False,
            )
            source = _validate_gwf_parallel_source(source, gwf_kwargs)
            _, parallel_workers = _normalize_gwf_parallel_kwargs(
                dict(gwf_kwargs),
                number_of_spans=len(source) if isinstance(source, (list, tuple)) else 1,
            )
            backend = gwf_kwargs.pop("backend", _GWF_BACKENDS[gwf_format])
            try:
                from gwpy.io.gwf.core import get_channel_names

                if channels is None:
                    channel_source = _source_for_gwf_channel_listing(source)
                    channels = get_channel_names(channel_source, backend=backend)
                    if not channels:
                        raise ValueError(f"No channels found in GWF source: {source}")
                channel = channels[0]
                from .collections import TimeSeriesDict

                tsd = TimeSeriesDict.read(
                    source,
                    [channel],
                    start=start,
                    end=end,
                    backend=backend,
                    format=gwf_format,
                    **gwf_kwargs,
                )
            except ImportError as exc:
                if parallel_workers > 1:
                    # A multi-worker backend exception has already crossed the
                    # parent-owned executor boundary.  Keep its public type,
                    # args, and provenance intact rather than treating it as a
                    # serial optional-dependency discovery failure.
                    raise
                raise _format_gwf_import_error(gwf_format, exc)
            except _GWFParallelContractError:
                raise
            except TypeError as exc:
                if parallel_workers > 1:
                    raise
                raise ValueError(f"Invalid input for GWF read: {exc}") from exc
            if not tsd:
                raise ValueError(f"No data found in {gwf_format} source: {source}")
            series = next(iter(tsd.values()))
            result = cls(series)
            _copy_gwf_custom_attributes(series, result, only_missing=False)
            return result

        return super().read(source, *args, **kwargs)

    def write(self, target, *args, **kwargs):  # type: ignore[override]
        """Write a `TimeSeries` through the registered I/O handlers.

        Parameters
        ----------
        target : `str`, `pathlib.Path`, or file-like
            Where to write.
        *args
            Further arguments of the writer selected by ``format``.
        **kwargs
            ``format`` and the keyword arguments of that writer.

        Notes
        -----
        GWF output with the FrameL backend: strided, reversed and
        non-native-endian arrays are copied to a contiguous, native-endian
        array before they are written; the series itself is not changed.
        FrameL has no type for ``bool``, ``int8``, ``float16`` or extended
        precision data; these raise `TypeError` before the file is opened.

        """
        from ._gwf_io import _require_absolute_for_gwf_write

        _require_absolute_for_gwf_write(
            target, kwargs.get("format"), [(repr(self.name or "TimeSeries"), self)]
        )
        from gwexpy._bootstrap import register_all

        register_all()
        return super().write(target, *args, **kwargs)

    def _get_meta_for_constructor(self) -> dict[str, Any]:
        """Reconstruct the object for SignalAnalysisMixin."""
        exact_t0_ns = getattr(self, "_gwex_t0_gps_ns", None)
        dt = self.dt
        xunit = getattr(self, "xunit", None)

        if exact_t0_ns is not None:
            return {
                "t0_ns": exact_t0_ns,
                "dt": dt,
                "xunit": xunit,
            }
        # ``t0`` is the GWpy absolute-time alias.  For a non-second or
        # dimensionless axis, passing it back through the constructor changes
        # the coordinate interpretation (for example ``1 min`` becomes
        # ``60 min``).  Preserve the axis-coordinate authority explicitly.
        if dt is not None and xunit is not None and u.Unit(xunit) != u.s:
            return {
                "x0": self.x0,
                "dt": dt,
                "xunit": xunit,
            }
        return {
            "t0": self.t0,
            "dt": dt,
        }

    def __new__(
        cls,
        data: ArrayLike,
        *args: Any,
        t0_ns: int | None = None,
        **kwargs: Any,
    ) -> TimeSeries:
        """Create a new TimeSeries.

        This constructor extends the standard `gwpy.timeseries.TimeSeries` constructor
        by adding support for automatic GPS time coercion for ``t0`` and
        ``epoch`` parameters, plus an exact integer-nanosecond ``t0_ns``
        authority.
        """
        from gwexpy.timeseries.utils import _coerce_t0_gps

        binding_kwargs = dict(kwargs)
        if t0_ns is not None:
            binding_kwargs["t0_ns"] = t0_ns
        bound = _TIMESERIES_NEW_BINDING_SIGNATURE.bind(
            cls, data, *args, **binding_kwargs
        )
        t0_supplied = "t0" in bound.arguments
        times_supplied = "times" in bound.arguments
        t0 = bound.arguments.get("t0")
        dt = bound.arguments.get("dt")
        parent_args = list(args)
        parent_kwargs = dict(kwargs)

        def replace_t0(value: object) -> None:
            if len(parent_args) >= 2:
                parent_args[1] = value
            else:
                parent_kwargs["t0"] = value

        exact_t0_ns: int | None = None
        if t0_ns is not None:
            if isinstance(t0_ns, (bool, np.bool_)):
                raise TypeError("t0_ns must be an integer number of GPS nanoseconds")
            try:
                exact_t0_ns = index(t0_ns)
            except TypeError as exc:
                raise TypeError(
                    "t0_ns must be an integer number of GPS nanoseconds"
                ) from exc

            conflicting = {"epoch", "x0", "xindex"}.intersection(kwargs)
            if t0_supplied:
                conflicting.add("t0")
            if times_supplied:
                conflicting.add("times")
            if conflicting:
                names = ", ".join(sorted(conflicting))
                raise TypeError(
                    f"t0_ns cannot be combined with another epoch authority ({names})"
                )

        # #725, PR #928: omitted t0/epoch -> absolute; None/NaN -> relative;
        # finite (including 0.0) -> absolute; +/-Inf -> ValueError.  NaN is
        # removed here so it never reaches the axis.
        time_reference = _prepare_time_reference(
            data,
            parent_args,
            parent_kwargs,
            t0=bound.arguments["t0"] if t0_supplied else TIME_INPUT_UNSET,
            times_given=times_supplied,
            exact_t0_ns=exact_t0_ns,
        )

        should_coerce = True
        xunit = parent_kwargs.get("xunit", None)
        if xunit is not None:
            try:
                should_coerce = u.Unit(xunit).is_equivalent(u.s)
            except (ValueError, TypeError):
                should_coerce = False
        else:
            if isinstance(dt, u.Quantity):
                phys = getattr(dt.unit, "physical_type", None)
                if dt.unit != u.dimensionless_unscaled and phys != "time":
                    should_coerce = False

        def _target_axis_unit() -> u.UnitBase:
            explicit_xunit: u.UnitBase | None = None
            if xunit is not None:
                try:
                    explicit_xunit = u.Unit(xunit)
                except (ValueError, TypeError):
                    pass
                else:
                    if explicit_xunit.is_equivalent(u.s):
                        return explicit_xunit
            if isinstance(dt, u.Quantity):
                return dt.unit
            if explicit_xunit is not None:
                return explicit_xunit
            return u.s

        if should_coerce:
            # Determine target unit for t0/epoch normalization
            target_unit = _target_axis_unit()

            def normalize_epoch(value: object) -> object:
                if isinstance(value, (tuple, list)):
                    from gwpy.time import to_gps as gwpy_to_gps

                    epoch_q = u.Quantity(float(gwpy_to_gps(value)), u.s)
                else:
                    epoch_q = _coerce_t0_gps(value)
                if epoch_q is None:
                    return value
                try:
                    # GWpy stores a bare x0 in the axis unit selected by dt/xunit.
                    return float(epoch_q.to(target_unit).value)
                except (u.UnitConversionError, AttributeError, TypeError):
                    return epoch_q

            epoch = parent_kwargs.get("epoch")

            # Let GWpy own conflicting-authority failures unchanged.
            if not (t0 is not None and epoch is not None):
                if t0 is not None and _is_gwexpy_only_epoch(t0):
                    replace_t0(normalize_epoch(t0))
                elif epoch is not None and _is_gwexpy_only_epoch(epoch):
                    parent_kwargs["epoch"] = normalize_epoch(epoch)
        if exact_t0_ns is not None:
            # GWpy's public axis is float/Quantity based.  Retain that view
            # for compatibility, while keeping the supplied integer as the
            # only exact authority.  Normalise into the actual axis unit so
            # GWpy does not reinterpret seconds as (for example) nanoseconds.
            target_unit = _target_axis_unit()
            replace_t0(float(u.Quantity(exact_t0_ns, u.ns).to_value(target_unit)))

        new = super().__new__(cls, data, *parent_args, **parent_kwargs)
        if time_reference is not None:
            # Also clears a relative state inherited from ``data`` when an
            # explicit finite epoch was given.
            set_time_reference(new, time_reference)
        if exact_t0_ns is not None:
            new._gwex_t0_gps_ns = exact_t0_ns
            try:
                new._gwex_dt_gps_ns = _integral_dt_gps_ns(new.dt)
            except (TypeError, ValueError):
                # Construction remains compatible for non-integral sampling
                # periods; operations requiring an exact derived epoch fail
                # closed when they encounter one.
                pass
        return new

    @property
    def t0_gps_ns(self) -> int:
        """GPS epoch as exact integer nanoseconds.

        Objects constructed with ``t0_ns=`` return the original integer
        authority without a float conversion.  Legacy objects constructed
        with GWpy's float-compatible epoch inputs retain their historical
        behaviour and are normalised through ``LIGOTimeGPS`` on demand.
        """
        exact = getattr(self, "_gwex_t0_gps_ns", None)
        if exact is not None:
            return int(exact)

        from gwpy.time import LIGOTimeGPS

        value = self.t0.to_value(u.s) if hasattr(self.t0, "to_value") else self.t0
        return LIGOTimeGPS(float(value)).ns()

    @property
    def t0(self) -> Any:
        """GWpy-compatible epoch view, synchronized with exact metadata."""
        from gwpy.timeseries import TimeSeries as BaseTimeSeries

        return BaseTimeSeries.t0.__get__(self, type(self))

    @t0.setter
    def t0(self, value: Any) -> None:
        self._set_exact_epoch(value, alias="t0")

    @t0.deleter
    def t0(self) -> None:
        from gwpy.timeseries import TimeSeries as BaseTimeSeries

        BaseTimeSeries.t0.__delete__(self)
        self.__dict__.pop("_gwex_t0_gps_ns", None)

    @property
    def epoch(self) -> Any:
        """GWpy-compatible GPS epoch view (``Time``), unchanged in ``relative`` state.

        For a ``time_reference == "relative"`` series this is still the finite
        GWpy projection (``Time(0, gps)`` at origin 0), not a known GPS time.
        """
        from gwpy.timeseries import TimeSeries as BaseTimeSeries

        return BaseTimeSeries.epoch.__get__(self, type(self))

    @epoch.setter
    def epoch(self, value: Any) -> None:
        from gwpy.timeseries import TimeSeries as BaseTimeSeries

        # Reject NaN/Inf here: GWpy's ``to_gps`` would otherwise fail first
        # with an unrelated ``RuntimeError`` (#725).
        check_time_setter_value(value, name="epoch")
        BaseTimeSeries.epoch.__set__(self, value)

    @property
    def x0(self) -> Any:
        """GWpy-compatible axis-origin alias, synchronized with ``t0_ns``."""
        from gwpy.timeseries import TimeSeries as BaseTimeSeries

        return BaseTimeSeries.x0.__get__(self, type(self))

    @x0.setter
    def x0(self, value: Any) -> None:
        self._set_exact_epoch(value, alias="x0")

    @x0.deleter
    def x0(self) -> None:
        from gwpy.timeseries import TimeSeries as BaseTimeSeries

        BaseTimeSeries.x0.__delete__(self)
        self.__dict__.pop("_gwex_t0_gps_ns", None)

    @property
    def dt(self) -> Any:
        """GWpy-compatible cadence view synchronized with exact metadata."""
        from gwpy.timeseries import TimeSeries as BaseTimeSeries

        return BaseTimeSeries.dt.__get__(self, type(self))

    @dt.setter
    def dt(self, value: Any) -> None:
        from gwpy.timeseries import TimeSeries as BaseTimeSeries

        BaseTimeSeries.dt.__set__(self, value)

    @dt.deleter
    def dt(self) -> None:
        from gwpy.timeseries import TimeSeries as BaseTimeSeries

        BaseTimeSeries.dt.__delete__(self)
        self._synchronize_exact_cadence()

    @property
    def dx(self) -> Any:
        """GWpy-compatible cadence alias synchronized with exact metadata."""
        from gwpy.timeseries import TimeSeries as BaseTimeSeries

        return BaseTimeSeries.dx.__get__(self, type(self))

    @dx.setter
    def dx(self, value: Any) -> None:
        from gwpy.timeseries import TimeSeries as BaseTimeSeries

        BaseTimeSeries.dx.__set__(self, value)

    @dx.deleter
    def dx(self) -> None:
        from gwpy.timeseries import TimeSeries as BaseTimeSeries

        BaseTimeSeries.dx.__delete__(self)
        self._synchronize_exact_cadence()

    def _set_exact_epoch(self, value: Any, *, alias: str) -> None:
        """Set a GWpy epoch alias without desynchronizing exact authority."""
        from gwpy.timeseries import TimeSeries as BaseTimeSeries

        # #725 (U-1): a non-finite assignment is rejected, never stored.
        # A finite assignment keeps GWpy semantics and leaves the
        # ``time_reference`` state unchanged.
        check_time_setter_value(value, name=alias)
        exact_t0_ns = getattr(self, "_gwex_t0_gps_ns", None)
        if alias == "t0":
            BaseTimeSeries.t0.__set__(self, value)
        else:
            BaseTimeSeries.x0.__set__(self, value)
        if exact_t0_ns is None:
            return
        if _EXACT_BUFFER_APPEND_DEPTH.get():
            return

        # Conversion is private augmentation after the parent has accepted the
        # original value.  A successful but sub-nanosecond/non-scalar parent
        # value invalidates exact authority without changing GWpy semantics.
        try:
            new_t0_ns = _integer_gps_ns(value, default_unit=self.xunit)
        except (TypeError, ValueError):
            self.__dict__.pop("_gwex_t0_gps_ns", None)
        else:
            self._gwex_t0_gps_ns = new_t0_ns

    def _update_index(self, axis: str, attr: str, value: Any) -> None:
        """Update a parent-owned index and synchronize exact cadence state."""
        super()._update_index(axis, attr, value)
        if axis != "x" or attr != "dx":
            return
        self._synchronize_exact_cadence()

    def _synchronize_exact_cadence(self) -> None:
        """Refresh private integral cadence after a successful parent update."""
        if getattr(self, "_gwex_t0_gps_ns", None) is None:
            return
        try:
            self._gwex_dt_gps_ns = _integral_dt_gps_ns(self.dt)
        except (AttributeError, TypeError, ValueError):
            self.__dict__.pop("_gwex_dt_gps_ns", None)

    def copy(self, order: Literal["C", "F", "A", "K"] = "C") -> TimeSeries:
        """Copy this series without reconstructing its exact epoch from ``t0``."""
        from gwpy.timeseries import TimeSeries as BaseTimeSeries

        with suppress_uncertainty_drop_warning():
            result = BaseTimeSeries.copy(self, order=order)
        exact_t0_ns = getattr(self, "_gwex_t0_gps_ns", None)
        if exact_t0_ns is not None:
            result._gwex_t0_gps_ns = exact_t0_ns
        exact_dt_ns = getattr(self, "_gwex_dt_gps_ns", None)
        if exact_dt_ns is not None:
            result._gwex_dt_gps_ns = exact_dt_ns
        if self._has_uncertainty() and isinstance(result, UncertaintyMixin):
            self._copy_uncertainty_to(result, order=order)
        return result

    def __getitem__(self, item: Any) -> Any:
        """Preserve an exact epoch authority when a regular slice advances it."""
        exact = getattr(self, "_gwex_t0_gps_ns", None)
        exact_dt = getattr(self, "_gwex_dt_gps_ns", None)
        has_uncertainty = self._has_uncertainty()
        slice_item = item[0] if isinstance(item, tuple) and len(item) == 1 else item
        is_slice = isinstance(slice_item, slice)
        if (exact is not None or has_uncertainty) and is_slice:
            suppressed = _SUPPRESS_EXACT_FINALIZE_FROM.get()
            token = (
                _SUPPRESS_EXACT_FINALIZE_FROM.set(suppressed | {id(self)})
                if exact is not None
                else None
            )
            try:
                with suppress_uncertainty_drop_warning():
                    result = super().__getitem__(item)
            finally:
                if token is not None:
                    _SUPPRESS_EXACT_FINALIZE_FROM.reset(token)
        else:
            result = super().__getitem__(item)

        if has_uncertainty:
            if is_slice and isinstance(result, type(self)) and result.ndim == 1:
                self._slice_uncertainty_to(result, item)
            elif not is_slice and isinstance(result, UncertaintyMixin):
                result._clear_uncertainty()
                warn_uncertainty_dropped("non-slice indexing", stacklevel=2)

        if exact is None or not is_slice or not isinstance(result, type(self)):
            return result

        try:
            dt_ns = exact_dt
            if dt_ns is None:
                dt_ns = _integral_dt_gps_ns(self.dt)
        except (AttributeError, TypeError, ValueError, OverflowError):
            return result

        start, _, step = slice_item.indices(len(self))
        result._gwex_t0_gps_ns = int(exact) + start * dt_ns
        result._gwex_dt_gps_ns = dt_ns * step
        return result

    def __array_finalize__(self, obj: Any) -> None:
        """Finalize the array after creation (slicing, view casting).

        Ensures that attributes starting with `_gwex_` are propagated
        from the parent object to the new view/instance, while excluding
        uncertainty metadata keys that are governed by explicit propagation
        and warn-and-drop hooks.
        """
        super().__array_finalize__(obj)
        if obj is None:
            return

        # Propagate custom _gwex_ attributes (excluding uncertainty metadata).
        suppress_exact = id(obj) in _SUPPRESS_EXACT_FINALIZE_FROM.get()
        for key, val in getattr(obj, "__dict__", {}).items():
            if key in UNCERTAINTY_STATE_KEYS:
                continue
            if suppress_exact and key in _EXACT_STATE_KEYS:
                continue
            if key.startswith("_gwex_") and key not in self.__dict__:
                self.__dict__[key] = val

    def __reduce_ex__(self, protocol: SupportsIndex):
        """Provide pickle serialization support."""
        from gwexpy.io.pickle_compat import (
            _build_gwexpy_timeseries,
            timeseries_reduce_args,
        )

        reduced = timeseries_reduce_args(self)
        if get_time_reference(self) != TIME_REFERENCE_RELATIVE:
            return reduced
        # A relative series is rebuilt through GWexpy so that its state is
        # restored; the payload would otherwise carry an explicit
        # ``epoch=0.0`` and come back as an absolute GPS 0.  (Absolute
        # payloads keep their GWpy-only portability.)
        return rebuild_with_time_reference, (
            _build_gwexpy_timeseries,
            reduced[1],
            TIME_REFERENCE_RELATIVE,
        )

    # Basic operations (tail, crop, append, find_peaks) are inherited from TimeSeriesCore

    def to_simpeg(
        self,
        location: ArrayLike | None = None,
        rx_type: str = "PointElectricField",
        orientation: str = "x",
        **kwargs: Any,
    ) -> Any:
        """Convert to SimPEG Data object.

        Parameters
        ----------
        location : array_like, optional
            Rx location (x, y, z). Default is [0, 0, 0].
        rx_type : str, optional
            Receiver class name. Default "PointElectricField".
        orientation : str, optional
            Receiver orientation ('x', 'y', 'z'). Default 'x'.
        **kwargs : Any
            Additional arguments passed to SimPEG converter.

        Returns
        -------
        simpeg.data.Data

        """
        from gwexpy.interop import to_simpeg

        return to_simpeg(
            self, location=location, rx_type=rx_type, orientation=orientation, **kwargs
        )

    @classmethod
    def from_simpeg(cls, data_obj: Any, **kwargs: Any) -> TimeSeries:
        """Create TimeSeries from SimPEG Data object.

        Parameters
        ----------
        data_obj : simpeg.data.Data
            Input SimPEG Data.
        **kwargs : Any
            Additional arguments passed to constructor.

        Returns
        -------
        TimeSeries

        """
        from gwexpy.interop import from_simpeg

        return from_simpeg(cls, data_obj, **kwargs)

    @classmethod
    def from_control(cls, response: Any, **kwargs: Any) -> TimeSeries | TimeSeriesDict:
        """Create TimeSeries from python-control TimeResponseData.

        Parameters
        ----------
        response : control.TimeResponseData
            The simulation result from python-control.
        **kwargs : dict
            Additional arguments passed to the constructor.

        Returns
        -------
        TimeSeries or TimeSeriesDict
            The converted time-domain data.

        """
        from gwexpy.interop import from_control_response

        return from_control_response(cls, response, **kwargs)

    # =========================================================================
    # ARIMA / Modeling Methods
    # =========================================================================

    def forecast(
        self,
        backend: str = "chronos",
        *,
        horizon: float | int | u.Quantity,
        quantiles: tuple[float, ...] | list[float] | None = None,
        percentiles: tuple[float, ...] | list[float] | None = None,
    ) -> TimeSeries:
        """Forecast future samples with an optional pretrained backend.

        Optional ML backends are loaded only
        when this method is called; they are not imported by importing
        :mod:`gwexpy`.

        Parameters
        ----------
        backend : {"chronos", "timesfm", "chronos-bolt", "timestral"}, default="chronos"
            Pretrained forecasting backend name.
            Chronos-Bolt uses the ``chronos`` extra. Timestral requires its
            separately installed upstream package and Python 3.10 or newer.
        horizon : float, int, or Quantity
            Forecast time span from the last observed sample in seconds (or an
            Astropy time ``Quantity``). The number of predicted samples is
            ``N_pred = floor(horizon / dt)`` (guarded against floating-point
            undercounting). Currently raises ``ValueError`` when
            ``0 < horizon < dt`` (``N_pred == 0``). For ``backend="timesfm"``,
            the continuous quantile head supports at most 1024 predicted
            samples.
        quantiles : sequence of float, optional
            Quantile levels strictly in ``(0, 1)`` containing ``0.5``.
            Defaults to ``(0.1, 0.5, 0.9)``. For ``backend="timesfm"``, levels
            must be a subset of ``(0.1, 0.2, ..., 0.9)``.
        percentiles : sequence of float, optional
            Percentile levels corresponding to quantiles multiplied by 100.
            Cannot be supplied together with ``quantiles``.

        Returns
        -------
        TimeSeries
            Forecast series whose values are the 0.5 quantile (median), with
            uncertainty metadata (``.lower``, ``.upper``, ``.quantiles``,
            ``.center_kind``, ``.uncertainty_kind``, ``.interval_levels``)
            attached directly. ``.estimate_mean`` is ``None`` for both
            Chronos-2 and the initial TimesFM 2.5 adapter.

        """
        from ._forecast import SUPPORTED_BACKENDS, _resolve_percentiles, forecast_series

        if backend not in SUPPORTED_BACKENDS:
            raise ValueError(f"Unsupported forecast backend: {backend!r}")

        return forecast_series(
            self,
            backend=backend,
            horizon=horizon,
            quantiles=_resolve_percentiles(quantiles, percentiles),
        )

    def arima(
        self,
        order: tuple[int, int, int] = (1, 0, 0),
        *,
        seasonal_order: tuple[int, int, int, int] | None = None,
        auto: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Fit an ARIMA or SARIMAX model to this TimeSeries.

        This method wraps `statsmodels.tsa.arima.model.ARIMA` (or SARIMAX).
        If `auto=True`, it uses `pmdarima` to automatically find the best parameters.

        Parameters
        ----------
        order : tuple, default=(1, 0, 0)
            The (p,d,q) order of the model.
        seasonal_order : tuple, optional
            The (P,D,Q,s) seasonal order.
        auto : bool, default=False
            If True, perform Auto-ARIMA search (requires pmdarima).
        **kwargs
            Additional arguments passed to `fit_arima`.

        Returns
        -------
        ArimaResult
            Object containing the fitted model, with methods .predict(), .forecast(), .plot().

        Warnings
        --------
        Known limitation: results depend on the data amplitude. When the
        residual standard deviation is far from 1 (checked range: about 0.1 to
        100), they can be wrong without any warning. Normalize the data before
        fitting; see :func:`gwexpy.timeseries.arima.fit_arima`.

        """
        from .arima import fit_arima

        return fit_arima(
            self, order=order, seasonal_order=seasonal_order, auto=auto, **kwargs
        )

    def ar(self, p: int = 1, **kwargs: Any) -> Any:
        """Fit an AutoRegressive AR(p) model.

        Shortcut for .arima(order=(p, 0, 0)).

        Known limitation: like :meth:`arima`, the result can be wrong without
        any warning when the residual standard deviation is far from 1.
        Normalize the data before fitting.
        """
        return self.arima(order=(p, 0, 0), **kwargs)

    def ma(self, q: int = 1, **kwargs: Any) -> Any:
        """Fit a Moving Average MA(q) model.

        Shortcut for .arima(order=(0, 0, q)).

        Known limitation: like :meth:`arima`, the result can be wrong without
        any warning when the residual standard deviation is far from 1.
        Normalize the data before fitting.
        """
        return self.arima(order=(0, 0, q), **kwargs)

    def arma(self, p: int = 1, q: int = 1, **kwargs: Any) -> Any:
        """Fit an ARMA(p, q) model.

        Shortcut for .arima(order=(p, 0, q)).

        Known limitation: like :meth:`arima`, the result can be wrong without
        any warning when the residual standard deviation is far from 1.
        Normalize the data before fitting.
        """
        return self.arima(order=(p, 0, q), **kwargs)


# ``smooth`` lives in the shared SignalAnalysisMixin, which rebuilds its result
# from ``t0=self.t0``; keep the timing-reference state of the source (#725).
setattr(TimeSeries, "smooth", inherits_time_reference(TimeSeries.smooth))

_timeseries_new = cast(Any, TimeSeries.__new__)
_parent_timeseries_new_signature = inspect.signature(
    TimeSeriesCore.__new__, follow_wrapped=False
)
_parent_timeseries_new_parameters = list(
    _parent_timeseries_new_signature.parameters.values()
)
_parent_timeseries_new_kwargs = _parent_timeseries_new_parameters.pop()
_TIMESERIES_NEW_BINDING_SIGNATURE = _parent_timeseries_new_signature.replace(
    parameters=[
        *_parent_timeseries_new_parameters,
        inspect.Parameter(
            "t0_ns",
            kind=inspect.Parameter.KEYWORD_ONLY,
            default=None,
            annotation=int | None,
        ),
        _parent_timeseries_new_kwargs,
    ]
)
_timeseries_new.__signature__ = _TIMESERIES_NEW_BINDING_SIGNATURE

_timeseries_read = cast(Any, TimeSeries.read).__func__
_timeseries_read.__signature__ = _gwf_parallel_read_signature(_timeseries_read)
_timeseries_read.__doc__ = f"{_timeseries_read.__doc__}{_GWF_PARALLEL_HELP}"

__all__ = ["TimeSeries"]
