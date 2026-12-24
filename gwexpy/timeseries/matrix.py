from __future__ import annotations

from typing import Any, cast

import numpy as np
from astropy import units as u

try:
    import scipy.signal  # noqa: F401 - availability check
except ImportError:
    # scipy.signal is checked here for availability but not strictly required
    # for basic TimeSeriesMatrix initialization.
    pass

from gwpy.timeseries import TimeSeries as BaseTimeSeries

from gwexpy.time._reference import (
    TIME_INPUT_UNSET,
    TimeReferenceMixin,
    inherits_time_reference,
    resolve_time_inputs,
    set_time_reference,
)
from gwexpy.types.mixin import PhaseMethodsMixin
from gwexpy.types.seriesmatrix import SeriesMatrix
from gwexpy.types.typing import ArrayLike, IndexLike

from ._gwf_io import _resolve_gwf_format
from .collections import TimeSeriesDict, TimeSeriesList
from .matrix_analysis import TimeSeriesMatrixAnalysisMixin
from .matrix_core import TimeSeriesMatrixCoreMixin
from .matrix_interop import TimeSeriesMatrixInteropMixin
from .matrix_spectral import TimeSeriesMatrixSpectralMixin
from .timeseries import TimeSeries
from .utils import SeriesType


class TimeSeriesMatrix(  # type: ignore[misc]
    PhaseMethodsMixin,
    TimeSeriesMatrixCoreMixin,
    TimeSeriesMatrixAnalysisMixin,
    TimeSeriesMatrixSpectralMixin,
    TimeSeriesMatrixInteropMixin,
    SeriesMatrix,
):
    """A 2D matrix of TimeSeries objects sharing a common time axis.

    `TimeSeriesMatrix` represents a 2-dimensional array (rows x columns)
    where each element is a `TimeSeries`. All elements in the matrix
    must share the same time synchronization (same `t0`, `dt`, and
    number of samples).

    This class is ideal for representing multi-channel data from a
    detector sub-system or a set of sensors where the spatial or logical
    relationship is best represented as a grid.

    Parameters
    ----------
    data : array-like
        The data values for the matrix. Should be of shape
        `(rows, columns, samples)`.

    times : array-like, optional
        The time values corresponding to each sample. If provided,
        `dt` and `t0` are ignored.

    dt : `float`, `~astropy.units.Quantity`, optional
        The time step between samples.

    t0 : `float`, `~astropy.units.Quantity`, optional
        The start time of the data.

    sample_rate : `float`, `~astropy.units.Quantity`, optional
        The sample rate of the data (1/dt).

    epoch : `float`, `~astropy.units.Quantity`, optional
        The epoch of the data.  Omitting ``t0`` and ``epoch`` (also when only
        ``times`` is given) makes ``time_reference`` ``"absolute"``, or keeps
        the state of a matrix passed as data.  ``None`` or ``NaN`` makes it
        ``"relative"``: no absolute GPS time is known, and ``epoch == 0.0``
        then does **not** mean GPS 0.  A finite value (including an explicit
        ``0.0``) is an absolute GPS time.  ``+Inf`` and ``-Inf`` raise
        `ValueError`.

    **kwargs
        Additional keyword arguments:
        - `channel_names`: list of strings for channel labels.
        - `unit`: physical unit of the data.
        - `name`: descriptive title for the matrix.

    Notes
    -----
    `TimeSeriesMatrix` supports element-wise signal processing (e.g.,
    `detrend`, `filter`, `resample`) and bivariate spectral methods
    (e.g., `csd`, `coherence`) between matrices.

    `resample` (both a sample rate and a time-bin width) and `lock_in` rebuild
    the matrix from the per-element results.  Row and column keys are
    regenerated (``row0``, ..., ``col0``, ...), row and column metadata are
    reset, and the matrix ``name`` and ``attrs`` are empty.  `lock_in` also
    does not carry over ``epoch``: its outputs have ``epoch`` 0, while ``t0``
    and the time axis match ``TimeSeries.lock_in`` on each cell.

    Key methods:

    .. autosummary::

       ~TimeSeriesMatrix.plot
       ~TimeSeriesMatrix.fft
       ~TimeSeriesMatrix.psd
       ~TimeSeriesMatrix.csd
       ~TimeSeriesMatrix.coherence
       ~TimeSeriesMatrix.to_dict

    Examples
    --------
    >>> from gwexpy.timeseries import TimeSeriesMatrix
    >>> import numpy as np
    >>> data = np.ones((2, 2, 3))
    >>> tsm = TimeSeriesMatrix(data, sample_rate=1, unit='m')
    >>> tsm
    <SeriesMatrix shape=(2, 2, 3) rows=('row0', 'row1') cols=('col0', 'col1')>

    """

    series_class = TimeSeries
    dict_class = TimeSeriesDict
    list_class = TimeSeriesList
    series_type = SeriesType.TIME
    default_xunit = "s"
    default_yunit: str | u.Unit | None = None
    _default_plot_method = "plot"

    _KNOWN_GWF_FORMAT_TOKENS = frozenset(
        {
            "gwf",
            "frame",
            "framecpp",
            "framel",
            "lalframe",
            "gwf.framecpp",
            "gwf.framel",
            "gwf.lalframe",
        }
    )

    @classmethod
    def _looks_like_format_token(cls, source: Any, token: Any) -> bool:
        """Heuristic check for positional format-like first arguments."""
        if not isinstance(token, str):
            return False
        normalized = token.strip().lower()
        if normalized in cls._KNOWN_GWF_FORMAT_TOKENS:
            # Accept GWF aliases as explicit formats for non-GWF sources.
            return _resolve_gwf_format(source, normalized) is not None
        return False

    @staticmethod
    def _is_ndscope_hdf5_candidate(source: Any) -> bool:
        try:
            path = str(source)
        except TypeError:
            return False
        lower = path.lower()
        return lower.endswith(".hdf5") or lower.endswith(".h5")

    @classmethod
    def read(cls, source, *args: Any, **kwargs: Any):  # type: ignore[override]
        """Read a `TimeSeriesMatrix` from a supported source.

        With ``format="hdf5"`` given explicitly, ``source`` may also be an open
        binary file-like object.  The reader does not close it and does not
        restore the stream position.
        """
        from gwexpy._bootstrap import register_all

        register_all()

        read_kwargs = dict(kwargs)
        normalized_format = read_kwargs.pop("format", None)
        positional_format = args[0] if args else None
        read_args: tuple[Any, ...] = args
        if normalized_format is None and read_args == (None,):
            read_args = ()

        # The public API supports ``read(source, format=None, **kwargs)``.
        # Also handle explicit positional format tokens while preserving channel
        # selectors for GWF reads (first positional is often a channel there).
        if normalized_format is None and isinstance(positional_format, str):
            if cls._looks_like_format_token(source, positional_format):
                normalized_format = positional_format
                read_args = args[1:]

        gwf_format = _resolve_gwf_format(source, normalized_format)
        if gwf_format is not None:
            gwf_read_kwargs = dict(read_kwargs)
            if normalized_format is not None:
                gwf_read_kwargs["format"] = normalized_format
            tsd = TimeSeriesDict.read(source, *read_args, **gwf_read_kwargs)
            if len(tsd) == 0:
                raise ValueError(f"No data found in {gwf_format} source: {source}")
            return tsd.to_matrix()

        if normalized_format in {"nc", "netcdf4"}:
            from .io.netcdf4_ import read_timeseriesmatrix_netcdf4

            return read_timeseriesmatrix_netcdf4(source, **read_kwargs)

        if (
            normalized_format is None
            and not read_args
            and cls._is_ndscope_hdf5_candidate(source)
        ):
            from .io.ndscope_hdf5 import identify_ndscope_hdf5

            if identify_ndscope_hdf5(TimeSeriesDict, source, None):
                ndscope_kwargs = dict(read_kwargs)
                ndscope_kwargs["format"] = "hdf.ndscope"
                tsd = TimeSeriesDict.read(source, **ndscope_kwargs)
                if len(tsd) == 0:
                    raise ValueError(f"No data found in ndscope source: {source}")
                return tsd.to_matrix()

        super_read_args = read_args
        if normalized_format is not None:
            super_read_args = (normalized_format, *read_args)
        return super().read(source, *super_read_args, **read_kwargs)

    def __new__(
        cls,
        data: ArrayLike | BaseTimeSeries | TimeSeriesMatrix | None = None,
        times: IndexLike | None = None,
        dt: float | u.Quantity | None = None,
        t0: Any = TIME_INPUT_UNSET,
        sample_rate: float | u.Quantity | None = None,
        epoch: Any = TIME_INPUT_UNSET,
        **kwargs: Any,
    ) -> TimeSeriesMatrix:
        """Create a new TimeSeriesMatrix.

        This constructor extends the standard `SeriesMatrix` by adding support
        for time-domain metadata (`t0`, `dt`, `sample_rate`) and automatic
        GPS time coercion.
        """
        import warnings

        from gwexpy.timeseries.utils import _coerce_t0_gps

        channel_names = kwargs.pop("channel_names", None)
        should_coerce = True
        xunit = kwargs.get("xunit", None)
        if xunit is not None:
            try:
                should_coerce = u.Unit(xunit).is_equivalent(u.s)
            except (ValueError, TypeError):
                should_coerce = False
        elif isinstance(dt, u.Quantity):
            phys = getattr(dt.unit, "physical_type", None)
            if dt.unit != u.dimensionless_unscaled and phys != "time":
                should_coerce = False

        t0_omitted = t0 is TIME_INPUT_UNSET
        epoch_omitted = epoch is TIME_INPUT_UNSET
        raw_t0 = None if t0_omitted else t0
        raw_epoch = None if epoch_omitted else epoch

        # 1. Enforce Mutual Exclusivity (GWpy rules)
        if raw_epoch is not None and raw_t0 is not None:
            raise ValueError("give only one of epoch or t0")
        if sample_rate is not None and dt is not None:
            raise ValueError("give only one of sample_rate or dt")

        # #725 (Plan I): omitted t0/epoch/x0 -> absolute (GWpy-compatible
        # default); explicit None/NaN -> relative; finite (including 0.0) ->
        # absolute; +/-Inf -> ValueError.  A matrix passed as ``data`` keeps
        # its state when no origin is given (``time_reference is None``).
        time_reference, cleared = resolve_time_inputs(
            {
                "t0": t0,
                "epoch": epoch,
                "x0": kwargs["x0"] if "x0" in kwargs else TIME_INPUT_UNSET,
            },
            explicit_axis=times is not None or kwargs.get("xindex") is not None,
            inherit=isinstance(data, TimeReferenceMixin),
        )
        t0 = None if "t0" in cleared else raw_t0
        epoch = None if "epoch" in cleared else raw_epoch
        for cleared_name in cleared:
            if cleared_name not in ("t0", "epoch"):
                kwargs.pop(cleared_name, None)

        # 2. Map time-specific args to SeriesMatrix generic args
        if times is not None:
            # If times (xindex) is provided, it takes priority.
            # GWpy semantics: Ignore dx, x0 args if times is present.
            # epoch is preserved as metadata.
            existing_xindex = kwargs.pop("xindex", None)
            kwargs["xindex"] = times

            if epoch is not None:
                kwargs["epoch"] = epoch
            elif "epoch" not in kwargs:
                # Default to times[0] if possible
                try:
                    kwargs["epoch"] = times[0]
                except (IndexError, TypeError):
                    pass

            conflict = False
            if existing_xindex is not None:
                conflict = True
            if dt is not None or sample_rate is not None:
                conflict = True
            if t0 is not None:
                conflict = True

            if "dx" in kwargs:
                conflict = True
                kwargs.pop("dx")
            if "x0" in kwargs:
                conflict = True
                kwargs.pop("x0")

            if conflict:
                warnings.warn(
                    "dt/sample_rate/t0/dx/x0/xindex given with times, ignoring",
                    UserWarning,
                )
        else:
            # 3. Handle dt / sample_rate -> dx
            if dt is not None:
                kwargs["dx"] = dt
            elif sample_rate is not None:
                if isinstance(sample_rate, u.Quantity):
                    sr_quantity = sample_rate
                else:
                    sr_quantity = u.Quantity(sample_rate, "Hz")

                kwargs["dx"] = (1.0 / sr_quantity).to(
                    kwargs.get("xunit", cls.default_xunit)
                )

            # 4. Handle t0 / epoch -> x0 and epoch
            if t0 is not None:
                kwargs["x0"] = _coerce_t0_gps(t0) if should_coerce else t0
                if "epoch" not in kwargs:
                    kwargs["epoch"] = t0
            elif epoch is not None and "x0" not in kwargs:
                kwargs["x0"] = _coerce_t0_gps(epoch) if should_coerce else epoch
                if "epoch" not in kwargs:
                    kwargs["epoch"] = epoch

            if "dx" in kwargs and "x0" not in kwargs:
                if kwargs.get("xindex") is None:
                    kwargs["x0"] = 0

        # Default xunit
        if "xunit" not in kwargs:
            kwargs["xunit"] = cls.default_xunit

        if channel_names is not None:
            if "names" not in kwargs:
                cn = np.asarray(channel_names)

                # Intelligent reshaping based on data shape
                try:
                    dshape: tuple[int, ...]
                    if data is None:
                        dshape = ()
                    else:
                        dshape = np.shape(data)

                    if len(dshape) >= 2:
                        N, M = dshape[:2]
                        if cn.size == N * M:
                            kwargs["names"] = cn.reshape(N, M)
                        elif cn.size == N:
                            kwargs["names"] = cn.reshape(N, 1)
                        else:
                            # Default to 1D, which broadcasts to (..., M) if size matches M
                            kwargs["names"] = cn
                    else:
                        kwargs["names"] = cn
                except (ValueError, TypeError, AttributeError):
                    if cn.ndim == 1:
                        kwargs["names"] = cn.reshape(-1, 1)
                    else:
                        kwargs["names"] = cn

        obj = super().__new__(cls, data, **kwargs)
        # A generated Index takes a difference of large GPS timestamps and can
        # lose bits of a valid input dt. Keep the caller's regular-axis values
        # authoritative, including before xindex has been materialized.
        if times is None and dt is not None:
            axis_unit = u.Unit(kwargs["xunit"])
            obj._dx = u.Quantity(dt, axis_unit)
            if t0 is not None:
                obj._x0 = u.Quantity(kwargs["x0"], axis_unit)

        if time_reference is not None:
            set_time_reference(obj, time_reference)

        return cast("TimeSeriesMatrix", obj)


# --- Dynamic Registration of TimeSeries Methods ---

_TSM_TIME_DOMAIN_METHODS = [
    "detrend",
    "taper",
    "whiten",
    "hilbert",
    "instantaneous_phase",
    "filter",
    "lowpass",
    "highpass",
    "bandpass",
    "notch",
    "resample",
    "smooth",
    "find_peaks",
]

_TSM_MISSING_TIME_DOMAIN_METHODS = [
    m for m in _TSM_TIME_DOMAIN_METHODS if not hasattr(BaseTimeSeries, m)
]

for _m in _TSM_TIME_DOMAIN_METHODS:
    if _m in _TSM_MISSING_TIME_DOMAIN_METHODS:
        continue

    # Use the helper from core, but wrap it to add metadata if needed
    # Actually, the helpers in CoreMixin were slightly different (docstring etc.)
    # Let's redefine them here to maintain exact behavior
    def _make_wrapper(name):
        def _wrapper(self, *args, **kwargs):
            return self._apply_timeseries_method(name, *args, **kwargs)

        _wrapper.__name__ = name
        _wrapper.__qualname__ = f"TimeSeriesMatrix.{name}"
        _wrapper.__doc__ = (
            f"Apply `TimeSeries.{name}` element-wise to all entries in the matrix.\n\n"
            f"This method delegates the call to the underlying `TimeSeries` objects, "
            f"preserving the matrix structure and per-element metadata while updating "
            f"the data values and time axis according to the operation."
        )
        return _wrapper

    setattr(TimeSeriesMatrix, _m, _make_wrapper(_m))


_TSM_BIVARIATE_METHODS = [
    "csd",
    "coherence",
    "transfer_function",
]

_TSM_UNIVARIATE_METHODS = [
    "auto_coherence",
]

for _m in _TSM_BIVARIATE_METHODS:
    if hasattr(BaseTimeSeries, _m):

        def _make_biv_wrapper(name):
            def _wrapper(self, other, *args, **kwargs):
                return self._apply_bivariate_spectral_method(
                    name, other, *args, **kwargs
                )

            _wrapper.__name__ = name
            _wrapper.__qualname__ = f"TimeSeriesMatrix.{name}"
            _wrapper.__doc__ = (
                f"Apply `TimeSeries.{name}` element-wise with another `TimeSeries` object.\n\n"
                f"This method delegates the bivariate call to each `TimeSeries` in "
                f"the matrix, using the provided `other` object as the second operand."
            )
            return _wrapper

        setattr(TimeSeriesMatrix, _m, _make_biv_wrapper(_m))

for _m in _TSM_UNIVARIATE_METHODS:
    if hasattr(BaseTimeSeries, _m):

        def _make_univ_wrapper(name):
            def _wrapper(self, *args, **kwargs):
                return self._apply_univariate_spectral_method(name, *args, **kwargs)

            _wrapper.__name__ = name
            _wrapper.__qualname__ = f"TimeSeriesMatrix.{name}"
            _wrapper.__doc__ = (
                f"Apply univariate spectral method `TimeSeries.{name}` element-wise.\n\n"
                f"Computes the {name} for each entry in the matrix, returning a "
                f"FrequencySeriesMatrix containing the results."
            )
            return _wrapper

        setattr(TimeSeriesMatrix, _m, _make_univ_wrapper(_m))


# Methods that rebuild a matrix from per-element results or from an explicit
# ``epoch``/axis.  Each returned matrix keeps the ``time_reference`` state of
# the matrix the method was called on, including the FrequencySeriesMatrix and
# SpectrogramMatrix results of the spectral methods (#725).
_TSM_TIME_REFERENCE_METHODS = (
    *_TSM_TIME_DOMAIN_METHODS,
    *_TSM_BIVARIATE_METHODS,
    *_TSM_UNIVARIATE_METHODS,
    "radian",
    "degree",
    "impute",
    "standardize",
    "whiten_channels",
    "rolling_mean",
    "rolling_std",
    "rolling_median",
    "rolling_min",
    "rolling_max",
    "crop",
    "lock_in",
    "fft",
    "psd",
    "asd",
    "spectrogram",
    "spectrogram2",
    "q_transform",
)
for _m in _TSM_TIME_REFERENCE_METHODS:
    _method = getattr(TimeSeriesMatrix, _m, None)
    if _method is not None:
        setattr(TimeSeriesMatrix, _m, inherits_time_reference(_method))
