from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

import numpy as np
from astropy import units as u

from gwexpy.numerics import SAFE_FLOOR_STRAIN
from gwexpy.numerics.scaling import _resolve_epsilon

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from .matrix import TimeSeriesMatrix

from .decomposition import (
    ica_fit,
    ica_inverse_transform,
    ica_transform,
    pca_fit,
    pca_inverse_transform,
    pca_transform,
)
from .preprocess import impute_timeseries, standardize_matrix, whiten_matrix


def _calc_correlation_direct(ts, target, meth):
    """Picklable helper for correlation_vector."""
    try:
        # Ensure ts is a gwexpy TimeSeries to have .correlation() method
        if not hasattr(ts, "correlation"):
            from .timeseries import TimeSeries as GWExTimeSeries

            sr = getattr(ts, "sample_rate", None)
            x0 = getattr(ts, "x0", getattr(ts, "t0", None))
            ts = GWExTimeSeries(ts.value, x0=x0, sample_rate=sr, name=ts.name)
        return ts.correlation(target, method=meth)
    except (AttributeError, TypeError, ValueError) as exc:
        warnings.warn(
            f"Correlation calculation failed for {getattr(ts, 'name', 'unknown')}: {exc}",
            UserWarning,
            stacklevel=4,
        )
        logger.debug(
            "Correlation calculation failed for %s",
            getattr(ts, "name", "unknown"),
            exc_info=True,
        )
        return np.nan


class TimeSeriesMatrixAnalysisMixin:
    """Analysis and preprocessing methods for TimeSeriesMatrix."""

    class _ResampleCropCapable(Protocol):
        def resample(self, rate: Any, *args: Any, **kwargs: Any) -> Any: ...
        def crop(
            self, start: Any = None, end: Any = None, copy: bool = False
        ) -> Any: ...

    def _resolve_axis(self: Any, axis):
        """Convert string axis to integer axis."""
        if axis == "time":
            return self._x_axis_norm
        elif axis == "channel":
            return 0
        return axis

    def skewness(
        self: Any, axis: Any = "time", nan_policy: str = "propagate", **kwargs: Any
    ) -> np.ndarray:
        """Compute the skewness of the matrix along the specified axis.

        Parameters
        ----------
        axis : str or int
            'time' (default), 'channel', or integer axis.
        nan_policy : str
            How to handle NaNs: 'propagate', 'raise', or 'omit'.
        **kwargs : Any
            Additional keyword arguments passed to ``scipy.stats.skew``.

        """
        from scipy import stats

        ax = self._resolve_axis(axis)
        return stats.skew(self.value, axis=ax, nan_policy=nan_policy, **kwargs)

    def kurtosis(
        self: Any,
        axis: Any = "time",
        fisher: bool = True,
        nan_policy: str = "propagate",
        **kwargs: Any,
    ) -> np.ndarray:
        """Compute the kurtosis of the matrix along the specified axis.

        Parameters
        ----------
        axis : str or int
            'time' (default), 'channel', or integer axis.
        fisher : bool
            If True, Fisher's definition (normal ==> 0.0).
        nan_policy : str
            How to handle NaNs: 'propagate', 'raise', or 'omit'.
        **kwargs : Any
            Additional keyword arguments passed to ``scipy.stats.kurtosis``.

        """
        from scipy import stats

        ax = self._resolve_axis(axis)
        return stats.kurtosis(
            self.value, axis=ax, fisher=fisher, nan_policy=nan_policy, **kwargs
        )

    def mean(
        self: Any,
        axis: Any = "time",
        dtype: Any = None,
        out: Any = None,
        keepdims: bool = False,
        where: Any = True,
        **kwargs: Any,
    ) -> Any:
        """Compute mean along the specified axis.

        ``axis`` is 'time' (default), 'channel' (axis 0, the rows), an integer,
        a tuple of integers, or None for all elements.  NaNs propagate unless
        ``ignore_nan=True``.  Returns a NumPy array or scalar, without unit,
        keys or time axis.
        """
        ignore_nan = kwargs.pop("ignore_nan", False)
        ax = self._resolve_axis(axis)
        func = np.nanmean if ignore_nan else np.mean
        return func(
            self.value,
            axis=ax,
            dtype=dtype,
            out=out,
            keepdims=keepdims,
            where=where,
            **kwargs,
        )

    def std(
        self: Any,
        axis="time",
        dtype=None,
        out=None,
        ddof=0,
        keepdims=False,
        where=True,
        **kwargs,
    ):
        """Compute standard deviation along the specified axis.

        ``axis`` is 'time' (default), 'channel' (axis 0, the rows), an integer,
        a tuple of integers, or None for all elements.  NaNs propagate unless
        ``ignore_nan=True``.  Returns a NumPy array or scalar, without unit,
        keys or time axis.
        """
        ignore_nan = kwargs.pop("ignore_nan", False)
        ax = self._resolve_axis(axis)
        func = np.nanstd if ignore_nan else np.std
        return func(
            self.value,
            axis=ax,
            dtype=dtype,
            out=out,
            ddof=ddof,
            keepdims=keepdims,
            where=where,
            **kwargs,
        )

    def rms(
        self: Any,
        axis: Any = "time",
        keepdims: bool = False,
        ignore_nan: bool = False,
        **kwargs: Any,
    ) -> np.ndarray:
        """Compute root-mean-square along the specified axis.

        By default, NaNs propagate within each reduced slice. Set
        ``ignore_nan=True`` to omit NaNs. The reduction returns numerical RMS
        values as a NumPy array or scalar, without unit, keys or time axis.
        For complex data no magnitude is taken: the result is
        ``sqrt(mean(x**2))`` and complex.  Use ``matrix.abs().rms()`` for the
        RMS of the magnitude.

        Parameters
        ----------
        axis : str, int, tuple of int or None
            'time' (default), 'channel' (axis 0, the rows), an integer, a
            tuple of integers, or None for all elements.
        keepdims : bool, optional
            If True, keep the reduced axes with length 1.
        ignore_nan : bool, optional
            If True, omit NaNs.  Default is False.
        **kwargs
            Passed to ``numpy.mean`` or ``numpy.nanmean``.

        Notes
        -----
        ``FrequencySeriesMatrix.rms`` defaults to ``ignore_nan=True``; pass
        ``ignore_nan`` explicitly to choose the same NaN treatment for either
        matrix type.

        """
        ax = self._resolve_axis(axis)
        func = np.nanmean if ignore_nan else np.mean
        # RMS does not support all kwargs in mean (like keepdims? No, mean supports keepdims)
        # But base rms passes argument 'keepdims' to mean.
        return np.sqrt(
            func(np.square(self.value), axis=ax, keepdims=keepdims, **kwargs)
        )

    def min(
        self: Any,
        axis: Any = "time",
        out: Any = None,
        keepdims: bool = False,
        initial: Any = None,
        where: Any = True,
        **kwargs: Any,
    ) -> Any:
        """Compute minimum along the specified axis.

        ``axis`` is 'time' (default), 'channel' (axis 0, the rows), an integer,
        a tuple of integers, or None for all elements.  NaNs propagate unless
        ``ignore_nan=True``.  Returns a NumPy array or scalar with the input
        dtype, without unit, keys or time axis.
        """
        ignore_nan = kwargs.pop("ignore_nan", False)
        ax = self._resolve_axis(axis)
        func = np.nanmin if ignore_nan else np.min
        return func(
            self.value,
            axis=ax,
            out=out,
            keepdims=keepdims,
            initial=initial,
            where=where,
            **kwargs,
        )

    def max(
        self: Any,
        axis: Any = "time",
        out: Any = None,
        keepdims: bool = False,
        initial: Any = None,
        where: Any = True,
        **kwargs: Any,
    ) -> Any:
        """Compute maximum along the specified axis.

        ``axis`` is 'time' (default), 'channel' (axis 0, the rows), an integer,
        a tuple of integers, or None for all elements.  NaNs propagate unless
        ``ignore_nan=True``.  Returns a NumPy array or scalar with the input
        dtype, without unit, keys or time axis.
        """
        ignore_nan = kwargs.pop("ignore_nan", False)
        ax = self._resolve_axis(axis)
        func = np.nanmax if ignore_nan else np.max
        return func(
            self.value,
            axis=ax,
            out=out,
            keepdims=keepdims,
            initial=initial,
            where=where,
            **kwargs,
        )

    def _vectorized_detrend(self: Any, detrend: str = "linear", **kwargs: Any) -> Any:
        """Run a vectorized detrend operation."""
        from scipy.signal import detrend as scipy_detrend

        inplace = kwargs.pop("inplace", False)

        # Scipy detrend supports axis
        # Note: GWpy uses 'constant' or 'linear'. Scipy uses 'constant' or 'linear'.
        new_data = scipy_detrend(self.value, axis=-1, type=detrend, **kwargs)

        if inplace:
            self.value[:] = new_data
            return self

        new_mat = self.copy()
        new_mat.value[:] = new_data
        return new_mat

    def _vectorized_taper(self: Any, side: str = "leftright", **kwargs: Any) -> Any:
        """Run a semi-vectorized taper compatible with GWpy."""
        # GWpy's taper implementation is complex (zero-crossing detection etc.)
        # To ensure exact match, we apply it per channel but avoid TimeSeriesMatrix overhead.
        from gwpy.timeseries import TimeSeries as BaseTimeSeries

        data = np.asarray(self.value)
        out_data = np.empty_like(data)

        N, M = self.shape[:2]
        for i in range(N):
            for j in range(M):
                # Use a minimal BaseTimeSeries to get GWpy's taper logic
                ts = BaseTimeSeries(data[i, j], dt=self.dt)
                out_data[i, j] = ts.taper(side=side, **kwargs).value

        inplace = kwargs.get("inplace", False)
        if inplace:
            self.value[:] = out_data
            return self

        new_mat = self.copy()
        new_mat.value[:] = out_data
        return new_mat

    def hilbert(self: Any, **kwargs: Any) -> Any:
        """Compute the analytic signal via the Hilbert transform."""
        return self._apply_timeseries_method("hilbert", **kwargs)

    def _vectorized_filter(self: Any, *filt: Any, **kwargs: Any) -> Any:
        """Run a vectorized filter operation when possible."""
        from scipy.signal import filtfilt, sosfiltfilt

        data = np.asarray(self.value)
        inplace = kwargs.pop("inplace", False)

        # Handle SOS or BA filter
        if (
            len(filt) == 1
            and np.asarray(filt[0]).ndim == 2
            and np.asarray(filt[0]).shape[1] == 6
        ):
            new_data = sosfiltfilt(filt[0], data, axis=-1, **kwargs)
        elif len(filt) == 2:
            new_data = filtfilt(filt[0], filt[1], data, axis=-1, **kwargs)
        else:
            return self._apply_timeseries_method(
                "filter", *filt, inplace=inplace, **kwargs
            )

        if inplace:
            self.value[:] = new_data
            return self

        new_mat = self.copy()
        new_mat.value[:] = new_data
        return new_mat

    def _vectorized_hilbert(self: Any, **kwargs: Any) -> Any:
        """Run a vectorized Hilbert transform."""
        from scipy.signal import hilbert

        data = np.asarray(self.value)
        h_data = hilbert(data, axis=-1)

        new_mat = self.copy().astype(complex)
        new_mat.value[:] = h_data
        return new_mat

    def _vectorized_radian(self: Any, unwrap: bool = False) -> Any:
        """Compute phase in radians with a vectorized implementation."""
        phi = np.angle(self.value)

        if unwrap:
            phi = np.unwrap(phi, axis=-1)

        new_mat = self._component_result(phi, name=self.name)
        new_mat.unit = u.rad
        new_mat.meta.units = np.full(new_mat.meta.shape, u.rad, dtype=object)
        return new_mat

    def _vectorized_degree(self: Any, unwrap: bool = False) -> Any:
        """Compute phase in degrees with a vectorized implementation."""
        phi = np.angle(self.value, deg=True)

        if unwrap:
            phi = np.unwrap(phi, axis=-1, period=360.0)

        new_mat = self._component_result(phi, name=self.name)
        new_mat.unit = u.deg
        new_mat.meta.units = np.full(new_mat.meta.shape, u.deg, dtype=object)
        return new_mat

    def radian(self: Any, unwrap: bool = False) -> Any:
        """Calculate the phase angle of the matrix in radians.

        Computes np.angle(self.value) directly. Works for both real and complex
        matrices. For real data, returns 0 or π depending on sign.

        Parameters
        ----------
        unwrap : bool, optional
            If True, unwrap the phase. Default is False.

        Returns
        -------
        TimeSeriesMatrix
            Phase angle in radians.

        """
        return self._vectorized_radian(unwrap=unwrap)

    def degree(self: Any, unwrap: bool = False) -> Any:
        """Calculate the phase angle of the matrix in degrees.

        Computes np.angle(self.value) directly. Works for both real and complex
        matrices. For real data, returns 0 or 180 depending on sign.

        Parameters
        ----------
        unwrap : bool, optional
            If True, unwrap the phase. Default is False.

        Returns
        -------
        TimeSeriesMatrix
            Phase angle in degrees.

        """
        return self._vectorized_degree(unwrap=unwrap)

    def resample(self: Any, rate: Any, *args: Any, **kwargs: Any) -> Any:
        """Resample the TimeSeriesMatrix.

        If 'rate' is a time-string (e.g. '1s') or time Quantity, performs time-bin aggregation.
        Otherwise, performs signal processing resampling.
        """
        is_time_bin = False
        if isinstance(rate, str):
            is_time_bin = True
        elif isinstance(rate, u.Quantity):
            if rate.unit.physical_type == "time":
                is_time_bin = True

        if is_time_bin:
            return self._apply_timeseries_method("resample", rate, *args, **kwargs)
        else:
            # Signal processing resampling (GWpy)
            self._check_regular("Signal processing resample")
            parent = cast(
                TimeSeriesMatrixAnalysisMixin._ResampleCropCapable,
                super(),
            )
            return parent.resample(rate, *args, **kwargs)

    def impute(
        self: Any,
        *,
        method: str = "linear",
        limit: int | None = None,
        axis: str = "time",
        max_gap: float | None = None,
        **kwargs: Any,
    ) -> Any:
        """Impute missing values in the matrix."""
        new_val = impute_timeseries(
            self.value, method=method, limit=limit, axis=axis, max_gap=max_gap, **kwargs
        )
        new_mat = self.copy()
        new_mat.value[:] = new_val
        return new_mat

    def standardize(
        self: Any,
        *,
        axis: str = "time",
        method: str = "zscore",
        ddof: int = 0,
        **kwargs: Any,
    ) -> Any:
        """Standardize the matrix.

        See gwexpy.timeseries.preprocess.standardize_matrix.
        """
        return standardize_matrix(
            cast("TimeSeriesMatrix", self),
            axis=cast(Literal["time", "channel"], axis),
            method=method,
            ddof=ddof,
            **kwargs,
        )

    def whiten_channels(
        self: Any,
        *,
        method: str = "pca",
        eps: float | Literal["auto"] | None = "auto",
        n_components: int | None = None,
        return_model: bool = True,
    ) -> Any:
        """Whiten the matrix across channels or components.

        Returns (whitened_matrix, WhiteningModel) by default.
        Set return_model=False to return only the whitened matrix.
        See gwexpy.timeseries.preprocess.whiten_matrix.
        """
        mat, model = whiten_matrix(
            cast("TimeSeriesMatrix", self),
            method=cast(Literal["pca", "zca"], method),
            eps=eps,
            n_components=n_components,
        )
        if return_model:
            return mat, model
        return mat

    def rolling_mean(
        self: Any,
        window: Any,
        *,
        center: bool = False,
        min_count: int = 1,
        nan_policy: str = "omit",
        backend: str = "auto",
        ignore_nan: bool | None = None,
    ) -> Any:
        """Compute a rolling mean along the time axis."""
        from gwexpy.timeseries.rolling import rolling_mean

        return rolling_mean(
            self,
            window,
            center=center,
            min_count=min_count,
            nan_policy=nan_policy,
            backend=backend,
            ignore_nan=ignore_nan,
        )

    def rolling_std(
        self: Any,
        window: Any,
        *,
        center: bool = False,
        min_count: int = 1,
        nan_policy: str = "omit",
        backend: str = "auto",
        ddof: int = 0,
        ignore_nan: bool | None = None,
    ) -> Any:
        """Compute a rolling standard deviation along the time axis."""
        from gwexpy.timeseries.rolling import rolling_std

        return rolling_std(
            self,
            window,
            center=center,
            min_count=min_count,
            nan_policy=nan_policy,
            backend=backend,
            ddof=ddof,
            ignore_nan=ignore_nan,
        )

    def rolling_median(
        self: Any,
        window: Any,
        *,
        center: bool = False,
        min_count: int = 1,
        nan_policy: str = "omit",
        backend: str = "auto",
        ignore_nan: bool | None = None,
    ) -> Any:
        """Compute a rolling median along the time axis."""
        from gwexpy.timeseries.rolling import rolling_median

        return rolling_median(
            self,
            window,
            center=center,
            min_count=min_count,
            nan_policy=nan_policy,
            backend=backend,
            ignore_nan=ignore_nan,
        )

    def rolling_min(
        self: Any,
        window: Any,
        *,
        center: bool = False,
        min_count: int = 1,
        nan_policy: str = "omit",
        backend: str = "auto",
        ignore_nan: bool | None = None,
    ) -> Any:
        """Compute a rolling minimum along the time axis."""
        from gwexpy.timeseries.rolling import rolling_min

        return rolling_min(
            self,
            window,
            center=center,
            min_count=min_count,
            nan_policy=nan_policy,
            backend=backend,
            ignore_nan=ignore_nan,
        )

    def rolling_max(
        self: Any,
        window: Any,
        *,
        center: bool = False,
        min_count: int = 1,
        nan_policy: str = "omit",
        backend: str = "auto",
        ignore_nan: bool | None = None,
    ) -> Any:
        """Compute a rolling maximum along the time axis."""
        from gwexpy.timeseries.rolling import rolling_max

        return rolling_max(
            self,
            window,
            center=center,
            min_count=min_count,
            nan_policy=nan_policy,
            backend=backend,
            ignore_nan=ignore_nan,
        )

    def crop(self: Any, start: Any = None, end: Any = None, copy: bool = False) -> Any:
        """Crop this matrix to the given GPS start and end times.

        Accepts any time format supported by gwexpy.time.to_gps (str, datetime, pandas, obspy, etc).
        """
        from copy import deepcopy

        from gwexpy.timeseries._core import (
            _crop_bound_to_axis,
            _is_gwexpy_only_crop_bound,
            _regular_crop_slice,
        )

        axis_unit = getattr(self, "xunit", None) or u.s

        def _bound_to_axis(value: Any) -> float | None:
            if value is None:
                return None
            if isinstance(value, u.Quantity):
                return float(value.to_value(axis_unit))
            if isinstance(value, (int, float, np.integer, np.floating)):
                return float(value)
            if _is_gwexpy_only_crop_bound(value):
                return _crop_bound_to_axis(value, axis_unit)
            # Preserve the existing absolute-time extension for strings and
            # other scalar adapters, but express it in the matrix axis unit.
            return _crop_bound_to_axis(value, axis_unit)

        start_float = _bound_to_axis(start)
        end_float = _bound_to_axis(end)
        dt = self.dx
        t0 = self.x0
        t0_value = float(t0.to_value(axis_unit))
        dt_value = float(dt.to_value(axis_unit))
        sample_slice = _regular_crop_slice(
            start_float,
            end_float,
            t0=t0_value,
            dt=dt_value,
            size=self.shape[-1],
        )
        result = self[..., sample_slice]
        if copy:
            result = result.copy()
        # Slicing clears cached regular-axis metadata.  Restore it from the
        # source and derive t0 from integer sample arithmetic, never from the
        # materialized large-GPS index.
        result._dx = dt.copy()
        result._x0 = t0 + sample_slice.start * dt
        result.attrs = deepcopy(getattr(self, "attrs", {}))
        return result

    def pca_fit(self, **kwargs: Any) -> Any:
        """Fit PCA."""
        return pca_fit(self, **kwargs)

    def pca_transform(self, pca_res: Any, **kwargs: Any) -> Any:
        """Transform using PCA."""
        return pca_transform(pca_res, self, **kwargs)

    def pca_inverse_transform(self, pca_res: Any, scores: Any) -> Any:
        """Inverse transform PCA scores."""
        return pca_inverse_transform(pca_res, scores)

    def pca(self: Any, return_model: bool = False, **kwargs: Any) -> Any:
        """Fit and transform PCA."""
        res = self.pca_fit(**kwargs)
        scores = self.pca_transform(res, n_components=kwargs.get("n_components"))
        if return_model:
            return scores, res
        return scores

    def ica_fit(self, **kwargs: Any) -> Any:
        """Fit ICA."""
        return ica_fit(self, **kwargs)

    def ica_transform(self, ica_res: Any) -> Any:
        """Transform using ICA."""
        return ica_transform(ica_res, self)

    def ica_inverse_transform(self, ica_res: Any, sources: Any) -> Any:
        """Inverse transform ICA sources."""
        return ica_inverse_transform(ica_res, sources)

    def ica(self: Any, return_model: bool = False, **kwargs: Any) -> Any:
        """Fit and transform ICA."""
        res = self.ica_fit(**kwargs)
        sources = self.ica_transform(res)
        if return_model:
            return sources, res
        return sources

    def correlation(
        self: Any, other: Any = None, method: str = "pearson", **kwargs: Any
    ) -> Any:
        """Calculate correlation coefficients.

        - If `other` is None: Returns (N, M) x (N, M) pairwise correlation ndarray.
        - If `other` is a TimeSeries: Returns correlation with target as a DataFrame (via correlation_vector).
        - If `other` is a TimeSeriesMatrix: Element-wise correlation (if shapes match).
        """
        if other is None:
            # Pairwise correlation between all channels
            # Reshape (N, M, T) -> (N*M, T)
            data = self.value.reshape(-1, self.shape[-1])
            if method == "pearson":
                return np.corrcoef(data)
            # Other methods might need loops or specialized vectorized impls

        if hasattr(other, "ndim") and other.ndim == 1:
            # Target TimeSeries
            return self.correlation_vector(other, method=method, **kwargs)

        return self._apply_timeseries_method(
            "correlation", other, method=method, **kwargs
        )

    def mic(self: Any, other: Any, **kwargs: Any) -> Any:
        """Calculate the maximal information coefficient (MIC)."""
        return self.correlation(other, method="mic", **kwargs)

    def distance_correlation(self: Any, other: Any, **kwargs: Any) -> Any:
        """Calculate distance correlation."""
        return self.correlation(other, method="distance", **kwargs)

    def pcc(self: Any, other: Any, **kwargs: Any) -> Any:
        """Calculate the Pearson correlation coefficient."""
        return self.correlation(other, method="pearson", **kwargs)

    def ktau(self: Any, other: Any, **kwargs: Any) -> Any:
        """Calculate Kendall's rank correlation coefficient."""
        return self.correlation(other, method="kendall", **kwargs)

    def correlation_vector(
        self: Any,
        target_timeseries: Any,
        method: str = "mic",
        parallel: int | None = None,
    ) -> Any:
        """Calculate correlation between a target series and all channels."""
        import os
        from concurrent.futures import ProcessPoolExecutor

        import pandas as pd

        if method not in ("pearson", "kendall", "mic", "distance", "fastmi"):
            raise ValueError(f"Unknown correlation method: {method}")

        if parallel is None:
            parallel = os.cpu_count() or 1

        N, M, _ = self.shape
        num_channels = N * M

        if method == "pearson":
            try:
                target = target_timeseries
                if (
                    hasattr(target, "sample_rate")
                    and self.sample_rate != target.sample_rate
                ):
                    warnings.warn(
                        "Sample rates do not match. Resampling 'target' to match matrix."
                    )
                    target = target.resample(self.sample_rate)

                min_len = min(self.shape[-1], len(target))
                data = self.value.reshape(-1, self.shape[-1])[:, :min_len]
                target_vec = np.asarray(target.value[:min_len]).flatten()

                target_centered = target_vec - np.mean(target_vec)
                data_centered = data - np.mean(data, axis=1, keepdims=True)
                numerator = data_centered @ target_centered
                denom = np.linalg.norm(data_centered, axis=1) * np.linalg.norm(
                    target_centered
                )
                with np.errstate(divide="ignore", invalid="ignore"):
                    scores = numerator / denom

                rows, cols = np.indices((N, M))
                names = np.asarray(self.names).reshape(-1)
                df = pd.DataFrame(
                    {
                        "row": rows.reshape(-1),
                        "col": cols.reshape(-1),
                        "channel": names,
                        "score": scores,
                    }
                )
                df = df.sort_values("score", ascending=False, key=abs).reset_index(
                    drop=True
                )
            except Exception:
                logger.debug(
                    "Vectorized Pearson correlation failed; falling back to loop.",
                    exc_info=True,
                )
            else:
                if min_len < 2:
                    raise ValueError("x and y must have length at least 2.")
                return df

        if parallel > 1:
            parallel = min(parallel, num_channels)
            if num_channels < 32:
                parallel = 1
        results = []

        def _run_serial():
            for i in range(N):
                for j in range(M):
                    ts = self[i, j]
                    score = _calc_correlation_direct(ts, target_timeseries, method)
                    results.append(
                        {"row": i, "col": j, "channel": ts.name, "score": score}
                    )

        if parallel is None or parallel <= 1:
            _run_serial()
        else:
            try:
                with ProcessPoolExecutor(max_workers=parallel) as executor:
                    futures = {}
                    for i in range(N):
                        for j in range(M):
                            ts = self[i, j]
                            fut = executor.submit(
                                _calc_correlation_direct, ts, target_timeseries, method
                            )
                            futures[fut] = (i, j, ts.name)

                    for fut in futures:
                        i, j, name = futures[fut]
                        try:
                            score = fut.result()
                        except (RuntimeError, TypeError, ValueError) as exc:
                            warnings.warn(
                                f"Parallel correlation failed for {name}: {exc}",
                                UserWarning,
                                stacklevel=2,
                            )
                            logger.debug(
                                "Failed to retrieve parallel correlation result for %s",
                                name,
                                exc_info=True,
                            )
                            score = np.nan
                        results.append(
                            {"row": i, "col": j, "channel": name, "score": score}
                        )
            except (OSError, PermissionError, RuntimeError):
                _run_serial()

        df = pd.DataFrame(results)
        df = df.sort_values("score", ascending=False, key=abs).reset_index(drop=True)
        return df

    def partial_correlation_matrix(
        self: Any,
        *,
        estimator: str = "empirical",
        shrinkage: float | str | None = None,
        eps: float | Literal["auto"] | None = "auto",
        return_precision: bool = False,
    ) -> Any:
        """Compute a partial-correlation matrix across all channels.

        ``eps='auto'`` adds a covariance-scale-relative ridge term after
        optional shrinkage.  ``eps=None`` preserves the legacy behavior of
        adding no ridge, as does ``eps=0``.  A finite explicit ``eps > 0``
        uses that value instead; optional shrinkage and the pseudo-inverse
        fallback remain in effect.

        Input data and the computed covariance must be finite.  Singular
        inputs with ``eps=0`` can still yield non-finite off-diagonal values.
        """
        data = self.value.reshape(-1, self.shape[-1])
        n_channels, n_samples = data.shape
        if n_samples < 2:
            raise ValueError("Need at least 2 samples to compute covariance.")
        if not np.all(np.isfinite(data)):
            raise ValueError("partial correlation requires finite input data")

        if estimator != "empirical":
            raise ValueError(f"Unknown estimator: {estimator}")

        cov = np.atleast_2d(np.cov(data, rowvar=True))
        if not np.all(np.isfinite(cov)):
            raise ValueError("partial correlation covariance must be finite")

        if shrinkage is not None:
            if isinstance(shrinkage, str):
                if shrinkage != "auto":
                    raise ValueError(f"Unknown shrinkage: {shrinkage}")
                shrinkage = min(1.0, n_channels / max(1, n_samples))
            shrink = cast(float, shrinkage)
            if not 0.0 <= shrink <= 1.0:
                raise ValueError("shrinkage must be within [0, 1].")
            avg_var = np.trace(cov) / n_channels
            cov = (1.0 - shrink) * cov + shrink * avg_var * np.eye(n_channels)

        # ``None`` historically disabled the added ridge in this API.  Keep
        # that behavior while reserving the new ``"auto"`` default for the
        # covariance-scale-relative regularization.
        eps_value = 0.0 if eps is None else _resolve_epsilon(eps)
        if eps_value is None:
            covariance_scale = float(abs(np.trace(cov) / n_channels))
            if not np.isfinite(covariance_scale):
                raise ValueError("partial correlation covariance scale must be finite")
            eps_value = max(SAFE_FLOOR_STRAIN, covariance_scale * 1e-6)

        if eps_value > 0:
            cov = cov + eps_value * np.eye(n_channels)

        try:
            precision = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            precision = np.linalg.pinv(cov)

        denom = np.sqrt(np.outer(np.diag(precision), np.diag(precision)))
        with np.errstate(divide="ignore", invalid="ignore"):
            pcorr = -precision / denom
        np.fill_diagonal(pcorr, 1.0)

        if return_precision:
            return pcorr, precision
        return pcorr

    def coherence_ranking(
        self: Any,
        target: str,
        band: tuple[float, float] | None = None,
        top_n: int = 5,
        fftlength: float = 2.0,
        overlap: float | None = None,
        parallel: int = 4,
    ) -> Any:
        """Compute pairwise Welch coherence between *target* and all other channels.

        Return a ranked summary of the resulting coherence values.

        Internally delegates to :class:`~gwexpy.analysis.bruco.Bruco` (lazy
        import) so that the heavy coherence computation is isolated from the
        core time-series module.

        Parameters
        ----------
        target:
            Name of the target channel (must match one of
            :attr:`~gwexpy.types.series_matrix_core.SeriesMatrixCoreMixin.channel_names`).
        band:
            Optional ``(f_low, f_high)`` tuple in Hz for band-limited
            coherence scoring.  Passed through to
            :meth:`~gwexpy.analysis.bruco.BrucoResult.get_ranked_channels`.
        top_n:
            Number of top-coherent channels to track per frequency bin.
        fftlength:
            FFT segment length in seconds for the Welch estimator.
        overlap:
            Overlap between consecutive FFT segments in seconds.
            Defaults to ``fftlength / 2``.
        parallel:
            Number of worker processes for the coherence scan.

        Returns
        -------
        BrucoResult
            A result object with :meth:`~gwexpy.analysis.bruco.BrucoResult.topk`
            and :meth:`~gwexpy.analysis.bruco.BrucoResult.plot_ranked` helpers.

        Raises
        ------
        KeyError
            If *target* is not among the channel names of this matrix.

        """
        from gwpy.timeseries import TimeSeriesDict as _TimeSeriesDict

        from gwexpy.analysis.bruco import Bruco

        flat: dict[str, Any] = cast(Any, self).to_dict_flat()

        if target not in flat:
            raise KeyError(
                f"Target channel {target!r} not found in matrix. "
                f"Available channels: {list(flat.keys())}"
            )

        target_ts = flat[target]
        # Build a TimeSeriesDict so Bruco.compute takes Case A-1 (in-memory)
        # and does NOT fall through to the network-fetch Case B.
        aux_tsdict = _TimeSeriesDict({k: v for k, v in flat.items() if k != target})

        _overlap = overlap if overlap is not None else fftlength / 2

        # Pass aux_channels=[] so that Bruco.channels_to_scan is empty
        # and the network-fetch Case B in compute() is skipped entirely.
        # All aux data is supplied in-memory via aux_data.
        bruco = Bruco(
            target_channel=target,
            aux_channels=[],
        )
        return bruco.compute(
            fftlength=fftlength,
            overlap=_overlap,
            parallel=parallel,
            top_n=top_n,
            target_data=target_ts,
            aux_data=aux_tsdict,
        )
