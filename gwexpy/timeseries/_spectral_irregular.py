"""Spectral estimation for irregularly sampled `TimeSeries` (Lomb-Scargle)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
from astropy import units as u
from astropy.timeseries import LombScargle

from gwexpy.interop._registry import ConverterRegistry

from ._typing import TimeSeriesAttrs

if TYPE_CHECKING:
    from gwexpy.frequencyseries import FrequencySeries

_PSD_LIKE = "psd"


def _relative_seconds(series: Any) -> npt.NDArray[np.float64]:
    """Return sample times in seconds measured from the series origin.

    Regular series are rebuilt from ``dt`` so that a large GPS ``t0`` never
    enters the float arithmetic. Irregular series use the explicit time axis
    with its first element subtracted.
    """
    n = len(series)
    if bool(series.is_regular) and series.dt is not None:
        dt = u.Quantity(series.dt)
        try:
            dt_s = float(dt.to("s").value)
        except u.UnitConversionError as exc:
            raise ValueError("TimeSeries dt must be convertible to seconds.") from exc
        return np.arange(n, dtype=np.float64) * dt_s
    axis = u.Quantity(series.times)
    try:
        t = np.asarray(axis.to("s").value, dtype=np.float64)
    except u.UnitConversionError as exc:
        raise ValueError("TimeSeries times must be convertible to seconds.") from exc
    finite = np.isfinite(t)
    if not finite.any():
        return t
    return t - t[finite][0]


def _coerce_frequencies(
    frequencies: Any, *, positive: bool = True
) -> npt.NDArray[np.float64]:
    """Convert user frequencies (Hz Quantity or plain numbers) to a Hz array.

    With ``positive=False`` zero and negative frequencies are accepted (only
    finiteness is required), as needed for sampling-window evaluation.
    """
    if isinstance(frequencies, u.Quantity):
        try:
            values = frequencies.to("Hz").value
        except u.UnitConversionError as exc:
            raise ValueError("frequencies must be convertible to Hz.") from exc
    else:
        values = frequencies
    try:
        freq = np.atleast_1d(np.asarray(values, dtype=np.float64))
    except (TypeError, ValueError) as exc:
        raise ValueError("frequencies must be a 1-D numeric array.") from exc
    return _validate_frequencies(freq, positive=positive)


def _validate_frequencies(
    freq: npt.NDArray[np.float64], *, positive: bool = True
) -> npt.NDArray[np.float64]:
    if freq.ndim != 1:
        raise ValueError("frequencies must be one-dimensional.")
    if freq.size == 0:
        raise ValueError("frequencies must not be empty.")
    if positive:
        if not np.all(np.isfinite(freq)) or np.any(freq <= 0):
            raise ValueError("frequencies must be finite and strictly positive.")
    elif not np.all(np.isfinite(freq)):
        raise ValueError("frequencies must be finite.")
    return freq


def _coerce_dy(dy: Any, unit: Any, n: int) -> npt.NDArray[np.float64]:
    """Return ``dy`` as a float array of length ``n`` in units of ``unit``."""
    if isinstance(dy, u.Quantity):
        try:
            values = dy.to(unit).value
        except u.UnitConversionError as exc:
            raise ValueError(
                f"dy must be convertible to the series unit ({unit})."
            ) from exc
    else:
        values = dy
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("dy must be numeric.") from exc
    if arr.ndim == 0:
        return np.full(n, float(arr))
    if arr.shape != (n,):
        raise ValueError(f"dy must be a scalar or have length {n}; got {arr.shape}.")
    return arr


def _as_regular_grid(
    freq: npt.NDArray[np.float64],
) -> tuple[float, float] | None:
    """Return ``(f0, df)`` if ``freq`` is an increasing equally spaced grid.

    The grid is accepted only if ``f0 + df * arange(n)`` reproduces every input
    frequency to within ``1e-9 * df``, so the stored axis cannot drift away
    from the frequencies the periodogram was evaluated at.
    """
    n = freq.size
    if n < 2:
        return None
    f0 = float(freq[0])
    df = (float(freq[-1]) - f0) / (n - 1)
    if not df > 0:
        return None
    if np.max(np.abs(f0 + df * np.arange(n) - freq)) > 1e-9 * df:
        return None
    return f0, df


class TimeSeriesSpectralIrregularMixin(TimeSeriesAttrs):
    """Provide spectral estimators that accept irregular sampling."""

    def lombscargle(
        self,
        frequencies: Any = None,
        *,
        normalization: str = "standard",
        fit_mean: bool = True,
        center_data: bool = True,
        dy: Any = None,
        nterms: int = 1,
        minimum_frequency: Any = None,
        maximum_frequency: Any = None,
        samples_per_peak: float = 5,
        nyquist_factor: float = 5,
        method: str = "auto",
    ) -> FrequencySeries:
        """Compute the generalized Lomb-Scargle periodogram.

        This wraps :class:`astropy.timeseries.LombScargle` and works for both
        regularly and irregularly sampled data, including series with gaps.

        Parameters
        ----------
        frequencies : `~astropy.units.Quantity` or array-like, optional
            Frequencies at which to evaluate the periodogram. A Quantity must
            be convertible to Hz; plain numbers are taken as Hz. All values
            must be finite and strictly positive. If `None`, a grid is chosen
            with :meth:`astropy.timeseries.LombScargle.autofrequency`.
        normalization : {'standard', 'model', 'log', 'psd'}, optional
            Astropy normalization of the power. Default ``'standard'``.
            ``'psd'`` is Astropy's PSD-like normalization; it is **not** a
            calibrated physical one-sided power spectral density. Its unit
            is ``self.unit**2`` (``self.unit**2 / Hz`` would be a density,
            which this is not).
        fit_mean : bool, optional
            Fit a floating mean term (generalized Lomb-Scargle). Default `True`.
        center_data : bool, optional
            Subtract the (weighted) mean before fitting. Default `True`.
        dy : float, array-like or `~astropy.units.Quantity`, optional
            Measurement uncertainty of each sample, a scalar or an array with
            one value per sample (same length as the series, before invalid
            samples are removed). A Quantity is converted to ``self.unit``;
            plain numbers are taken in ``self.unit``. Values must be strictly
            positive.
        nterms : int, optional
            Number of Fourier terms (multi-harmonic fit). Default 1. The
            restrictions that Astropy places on ``method`` and
            ``normalization`` for ``nterms > 1`` apply unchanged and its
            exceptions are propagated.
        minimum_frequency, maximum_frequency : float or Quantity, optional
            Limits of the automatic grid (Hz for plain numbers). Only valid
            when ``frequencies`` is `None`.
        samples_per_peak : float, optional
            Grid points per spectral peak for the automatic grid. Default 5.
            Ignored when ``frequencies`` is given.
        nyquist_factor : float, optional
            The automatic grid extends to ``nyquist_factor`` times the
            average Nyquist frequency ``0.5 / mean sample spacing``. Default 5.
            Ignored when ``frequencies`` is given.
        method : str, optional
            Astropy computation method. Default ``'auto'``.

        Returns
        -------
        `~gwexpy.frequencyseries.FrequencySeries`
            Periodogram power versus frequency in Hz. The frequency axis is
            stored as ``f0``/``df`` when the frequencies form an increasing
            equally spaced grid and as an explicit axis otherwise (including
            when ``f0 + df * arange(n)`` would not reproduce the frequencies
            within ``1e-9 * df``). ``name`` and ``channel`` are copied from
            the input. The unit is ``self.unit**2`` for
            ``normalization='psd'`` without ``dy`` (not ``self.unit**2 / Hz``;
            it is not a frequency density); otherwise it is dimensionless.

        Raises
        ------
        TypeError
            If the series has a complex dtype. The imaginary part would be
            discarded silently, so take the real part, imaginary part or
            magnitude explicitly before calling.
        ValueError
            If ``frequencies``, ``dy`` or the frequency limits are invalid,
            if fewer than two valid samples remain, or if Astropy rejects the
            option combination (for example ``nterms > 1`` with an
            unsupported ``method``).

        Notes
        -----
        Time origin: times are passed to Astropy in seconds relative to the
        first valid sample. The periodogram is shift invariant, so this origin
        does not change the result. Regular series are rebuilt from ``dt``, so
        the size of ``t0`` does not affect them. Irregular series use their
        explicit time axis, so their precision is limited by that axis as
        stored (float64 GPS seconds): about 2e-7 s near GPS 1e9 s. Subtracting
        the first time afterwards does not recover precision already lost.

        Invalid samples (NaN or infinite values, or non-finite times or
        ``dy``) are removed, and an array ``dy`` is masked identically.

        Aliasing: Lomb-Scargle suppresses, but does not remove, aliases caused
        by the sampling window. Gaps and periodic sampling produce spectral
        window sidelobes and alias peaks, so a large peak must be checked
        against the window function. :meth:`spectral_window` evaluates the
        sampling window directly on a frequency grid; compare the peak
        pattern with its ``|W(f)|^2`` (exact for a DFT, approximate for
        Lomb-Scargle). A constant series is not a usable test signal here:
        the generalized Lomb-Scargle fit floats the mean, so its periodogram
        degenerates instead of reproducing the window.

        Frequency limit: for irregular sampling there is no single Nyquist
        frequency. Information can exist above the Nyquist frequency of the
        average sample spacing, and the default ``nyquist_factor=5`` only
        sets a heuristic upper edge. Choose ``maximum_frequency`` from the
        physics and the smallest sampling intervals, not from this default.

        Difference from Welch/FFT: :meth:`psd` and :meth:`fft` need regular
        samples and use windowed, averaged DFT segments with a defined
        physical normalization. Lomb-Scargle is a least-squares sinusoid fit
        at each requested frequency over the entire record: it has no
        segment averaging, no window-based leakage control, and (with
        ``'psd'``) no calibrated one-sided PSD. Do not compare its power with
        ``psd()`` values without rescaling.

        False-alarm probability and retrieval of the fitted model are not
        provided here; they are planned as follow-up work.

        Examples
        --------
        >>> import numpy as np
        >>> from gwexpy.timeseries import TimeSeries
        >>> t = np.sort(np.random.default_rng(0).uniform(0, 10, 200))
        >>> ts = TimeSeries(np.sin(2 * np.pi * 3 * t), times=t)
        >>> ls = ts.lombscargle(np.linspace(0.5, 6, 500))
        >>> bool(abs(ls.frequencies[ls.value.argmax()].value - 3) < 0.2)
        True

        """
        if self.ndim != 1:
            raise ValueError("lombscargle requires a one-dimensional TimeSeries.")
        n = len(self)

        if frequencies is not None and (
            minimum_frequency is not None or maximum_frequency is not None
        ):
            raise ValueError(
                "minimum_frequency/maximum_frequency cannot be combined with "
                "an explicit frequencies argument."
            )
        freq_user = None if frequencies is None else _coerce_frequencies(frequencies)

        t_all = _relative_seconds(self)
        if np.iscomplexobj(self.value):
            raise TypeError(
                "lombscargle does not accept complex-valued data because "
                "converting it to float would silently discard the imaginary "
                "part. Take a real-valued quantity explicitly first, e.g. "
                "ts.real, ts.imag or abs(ts), and call lombscargle on that."
            )
        y_all = np.asarray(self.value, dtype=np.float64)
        dy_all = None if dy is None else _coerce_dy(dy, self.unit, n)

        valid = np.isfinite(y_all) & np.isfinite(t_all)
        if dy_all is not None:
            valid &= np.isfinite(dy_all)
        if int(valid.sum()) < 2:
            raise ValueError("lombscargle needs at least two valid samples.")
        t = t_all[valid]
        y = y_all[valid]
        dy_valid = None if dy_all is None else dy_all[valid]
        if dy_valid is not None and np.any(dy_valid <= 0):
            raise ValueError("dy must be strictly positive.")
        t = t - t[0]
        if not t[-1] > t[0]:
            raise ValueError("valid samples must span a nonzero time interval.")

        ls = LombScargle(
            t,
            y,
            dy_valid,
            fit_mean=fit_mean,
            center_data=center_data,
            nterms=nterms,
            normalization=normalization,
        )

        if freq_user is None:
            freq = _validate_frequencies(
                np.asarray(
                    ls.autofrequency(
                        samples_per_peak=samples_per_peak,
                        nyquist_factor=nyquist_factor,
                        minimum_frequency=_hz_or_none(minimum_frequency),
                        maximum_frequency=_hz_or_none(maximum_frequency),
                    ),
                    dtype=np.float64,
                )
            )
        else:
            freq = freq_user

        power = np.asarray(ls.power(freq, method=method), dtype=np.float64)

        if normalization == _PSD_LIKE and dy_valid is None:
            unit = u.Unit(self.unit) ** 2
        else:
            unit = u.dimensionless_unscaled

        constructor = ConverterRegistry.get_constructor("FrequencySeries")
        grid = _as_regular_grid(freq)
        axis_kwargs: dict[str, Any]
        if grid is not None:
            axis_kwargs = {"f0": grid[0] * u.Hz, "df": grid[1] * u.Hz}
        else:
            axis_kwargs = {"frequencies": freq * u.Hz}
        result = constructor(
            power,
            unit=unit,
            name=self.name,
            channel=self.channel,
            **axis_kwargs,
        )
        return cast("FrequencySeries", result)

    def spectral_window(
        self,
        frequencies: Any,
        *,
        weights: Any = None,
        output: str = "power",
    ) -> FrequencySeries:
        r"""Evaluate the sampling window of the valid samples on a frequency grid.

        The (complex) spectral window is

        .. math::

            W(f) = \frac{\sum_k w_k \, e^{-2 \pi i f t_k}}{\sum_k w_k}

        where :math:`t_k` are the times of the valid samples in seconds,
        measured from the first valid sample with positive weight, and
        :math:`w_k \ge 0` are
        weights (all ones by default). The sign convention is that of
        :meth:`fft` (NumPy's ``exp(-2j * pi * f * t)``). With positive
        weights ``W(0) = 1``.

        Parameters
        ----------
        frequencies : `~astropy.units.Quantity` or array-like
            Frequencies at which to evaluate the window (required). A
            Quantity must be convertible to Hz; plain numbers are taken as
            Hz. Values must be finite and one-dimensional and non-empty; zero
            and negative frequencies are allowed (``W(-f) = conj(W(f))``).
        weights : array-like, optional
            Non-negative finite real weight per sample, with the same length as
            the series (before invalid samples are removed). Complex weights
            and weights with a physical unit are rejected; a dimensionless
            Quantity is accepted. The same invalid samples are removed from
            the weights. The sum of the weights over the valid samples must be
            positive. Only the ratio of weights matters, so scaling all
            weights leaves the result unchanged and a sample with weight 0 is
            equivalent to a removed sample, including for the time origin and
            hence the phase of ``'complex'``. Default `None` means unit
            weights.
        output : {'power', 'complex'}, optional
            ``'power'`` returns :math:`|W(f)|^2`; ``'complex'`` returns
            :math:`W(f)`. Both are dimensionless. Default ``'power'``.

        Returns
        -------
        `~gwexpy.frequencyseries.FrequencySeries`
            Dimensionless window versus frequency in Hz. The frequency axis
            is stored as ``f0``/``df`` when the frequencies form an increasing
            equally spaced grid and as an explicit axis otherwise (same rule
            as :meth:`lombscargle`). The ``name`` is
            ``"<name> spectral window"`` (``"spectral window"`` if the series
            has no name) so that it cannot be mistaken for a spectrum of the
            signal; ``channel`` is copied from the input.

        Raises
        ------
        ValueError
            If ``output`` is not ``'power'`` or ``'complex'``; if
            ``frequencies`` is empty, not one-dimensional, non-finite or not
            convertible to Hz; if ``weights`` has the wrong length or shape, is
            complex or carries a physical unit, is negative or non-finite, or
            sums to zero over the valid
            samples; if the series is not one-dimensional; or if no valid
            sample remains.

        Notes
        -----
        What this is: ``W`` depends only on *when* the signal was observed
        (and the weights), not on the data values. It is the Fourier
        transform of the normalized sampling comb, not a power spectral
        density of the signal, and it carries no PSD normalization or
        physical unit. Use it to judge which features of a Lomb-Scargle
        (:meth:`lombscargle`) or non-uniform Fourier spectrum are caused by
        the sampling: the Fourier transform of the weighted samples equals
        the true spectrum convolved with ``W``, so every spectral line
        appears with the shape of ``W`` around it. Lomb-Scargle is a
        least-squares fit and only approximately such a convolution, but it
        shows the same sidelobes.

        Valid samples: samples with a non-finite value (NaN or infinity; for
        complex data either part) or a non-finite time are removed, because
        that is how missing data are represented. The window is evaluated at
        the actual sample times, not on the nominal ``dt`` grid.

        Time origin: times are taken in seconds relative to the first valid
        sample with positive weight (so a zero-weight sample at the start
        behaves exactly like a removed one). ``'power'`` does not depend on
        the origin, but the phase of ``'complex'`` does: shifting the origin
        by :math:`\tau` multiplies ``W(f)`` by ``exp(-2j * pi * f * tau)``.
        Regular series are rebuilt from ``dt`` so that a large GPS ``t0``
        does not lose precision; irregular series are limited by the
        precision of their stored times.

        Phase precision: the phase ``2 pi f t`` is evaluated in float64 and
        carries an error of about ``eps * 2 pi f t``. An irregular series is
        bound to the precision of its stored times; a float64 GPS time near
        1.4e9 s resolves only about 2.4e-7 s, which is about 1.5e-3 rad at
        1 kHz. ``'power'`` is largely insensitive to this, but the phase of
        ``'complex'`` and the exact zeros of sidelobes are affected.

        Periodic gaps: if observations are missing periodically with period
        :math:`P` (for example a daily gap), ``W`` has sidelobes at multiples
        of :math:`1/P`, around ``f = 0`` and, by convolution, around every
        line of the spectrum. A spectral peak that sits at ``1/P`` from a
        stronger line may therefore be a window artifact.

        Regular sampling: if all valid sample times lie on a grid of integer
        multiples of ``dt`` (this includes a regular grid with gaps where
        samples are missing as NaN), ``W`` is periodic in ``f`` with period
        ``1 / dt = fs``, so ``W = 1`` at every integer multiple of ``fs``
        (aliasing). This does not hold for jittered or otherwise irregular
        times. For ``N`` valid samples at a constant spacing ``dt`` with no
        gaps and unit weights, ``|W|^2`` is the Fejer kernel
        ``(sin(pi f N dt) / (N sin(pi f dt)))**2``.

        Memory: frequencies are processed in blocks, so the cost is
        ``O(len(frequencies) * n_valid)`` time but bounded memory.

        Examples
        --------
        >>> import numpy as np
        >>> from gwexpy.timeseries import TimeSeries
        >>> # 40 s at 10 Hz in which every other 1 s block is missing (P = 2 s)
        >>> y = np.where((np.arange(400) // 10) % 2 == 0, 1.0, np.nan)
        >>> ts = TimeSeries(y, dt=0.1)
        >>> win = ts.spectral_window([0.0, 0.5, 1.0])  # 0, 1/P, 2/P
        >>> round(float(win.value[0]), 12)
        1.0
        >>> bool(win.value[1] > win.value[2])
        True

        """
        if self.ndim != 1:
            raise ValueError("spectral_window requires a one-dimensional TimeSeries.")
        if output not in ("power", "complex"):
            raise ValueError(f"output must be 'power' or 'complex'; got {output!r}.")
        n = len(self)
        freq = _coerce_frequencies(frequencies, positive=False)

        if weights is None:
            w_all = np.ones(n, dtype=np.float64)
        else:
            if isinstance(weights, u.Quantity):
                # Weights are pure ratios: dimensionless is fine, any
                # physical dimension is a mistake and must not be dropped.
                try:
                    weights = weights.to(u.dimensionless_unscaled).value
                except u.UnitConversionError as exc:
                    raise ValueError(
                        f"weights must be dimensionless; got unit {weights.unit}."
                    ) from exc
            if np.iscomplexobj(weights):
                raise ValueError("weights must be real, not complex.")
            try:
                w_all = np.asarray(weights, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError("weights must be a numeric array.") from exc
            if w_all.shape != (n,):
                raise ValueError(
                    f"weights must have shape ({n},) like the series; "
                    f"got {w_all.shape}."
                )
            if not np.all(np.isfinite(w_all)) or np.any(w_all < 0):
                raise ValueError("weights must be finite and non-negative.")

        t_all = _relative_seconds(self)
        values = np.asarray(self.value)
        valid = np.isfinite(values) & np.isfinite(t_all)
        if not valid.any():
            raise ValueError("spectral_window needs at least one valid sample.")
        w = w_all[valid]
        # Zero-weight samples are dropped before the origin is chosen, so that
        # a zero weight is exactly equivalent to removal (also for the phase).
        positive = w > 0
        if not positive.any():
            raise ValueError("weights must have a positive sum over the valid samples.")
        t = t_all[valid][positive]
        t = t - t[0]
        w = w[positive]
        w = w / float(w.sum())

        win = _evaluate_window(t, w, freq)
        data = np.abs(win) ** 2 if output == "power" else win

        base = self.name
        name = f"{base} spectral window" if base else "spectral window"
        constructor = ConverterRegistry.get_constructor("FrequencySeries")
        grid = _as_regular_grid(freq)
        axis_kwargs: dict[str, Any]
        if grid is not None:
            axis_kwargs = {"f0": grid[0] * u.Hz, "df": grid[1] * u.Hz}
        else:
            axis_kwargs = {"frequencies": freq * u.Hz}
        result = constructor(
            data,
            unit=u.dimensionless_unscaled,
            name=name,
            channel=self.channel,
            **axis_kwargs,
        )
        return cast("FrequencySeries", result)


    def _wosa_lombscargle(self, frequencies: Any, windows: Any) -> FrequencySeries:
        """Compute the internal equal-window mean of standard LS powers.

        ``windows`` is an (n, 2) array of explicit relative-second bounds;
        each interval is half-open. Inputs must have a common rectangular
        support: every window must contain at least three finite observations
        and a full-rank, finite phase design at each frequency. Exact integer
        and half-integer cycles are handled as exact cardinal phases. Finite
        cycle products above 2**40 are rejected. Near cardinal phases are
        also rejected when the binary64 cycle-product ULP is material relative
        to either normalized sinusoid column; low frequency alone is not a
        rejection criterion.
        """
        if isinstance(windows, u.Quantity):
            raise ValueError(
                "windows must be numeric relative seconds, not a Quantity."
            )
        bounds = np.asarray(windows, dtype=np.float64)
        if bounds.ndim != 2 or bounds.shape[1] != 2 or not bounds.shape[0]:
            raise ValueError("windows must be a non-empty (n, 2) array.")
        if not np.all(np.isfinite(bounds)) or np.any(bounds[:, 1] <= bounds[:, 0]):
            raise ValueError("window bounds must be finite and increasing.")
        freq = _coerce_frequencies(frequencies)
        # TimeSeries axes (including absolute GPS axes) are reduced to seconds
        # relative to their first sample before window membership is tested.
        times = _relative_seconds(self)
        if np.iscomplexobj(self.value):
            raise TypeError("_wosa_lombscargle requires real-valued data.")
        values = np.asarray(self.value, dtype=np.float64)
        if times.shape != values.shape:
            raise ValueError("time and value arrays must have matching shapes.")
        powers = []
        support = np.isfinite(times) & np.isfinite(values)
        for start, stop in bounds:
            keep = support & (times >= start) & (times < stop)
            if int(keep.sum()) < 3:
                raise ValueError(
                    "each window needs at least three finite observations."
                )
            tw = times[keep]
            yw = values[keep]
            tw = tw - tw[0]
            # Subtract a representable reference before scaling so a large
            # common offset does not dominate the standard-power calculation.
            reference = float(yw[0])
            with np.errstate(over="ignore", invalid="ignore"):
                y_centered = yw - reference
            if not np.all(np.isfinite(y_centered)):
                reference = float(yw[np.argmin(np.abs(yw))])
                with np.errstate(over="ignore", invalid="ignore"):
                    y_centered = yw - reference
            y_scale = float(np.max(np.abs(y_centered)))
            if not np.isfinite(y_scale) or y_scale == 0:
                raise ValueError(
                    f"window [{start}, {stop}) has zero/nonfinite null residual."
                )
            yn = y_centered / y_scale
            rss_null = float(np.dot(yn - np.mean(yn), yn - np.mean(yn)))
            if not np.isfinite(rss_null) or rss_null <= 0:
                raise ValueError(
                    f"window [{start}, {stop}) has zero/nonfinite null residual."
                )
            power = np.empty(freq.size, dtype=np.float64)
            for index, frequency in enumerate(freq):
                with np.errstate(over="ignore", invalid="ignore"):
                    cycles = frequency * tw
                if not np.all(np.isfinite(cycles)):
                    raise ValueError(
                        f"window [{start}, {stop}) has nonfinite phase at {frequency} Hz."
                    )
                if np.max(np.abs(cycles)) > 2**40:
                    raise ValueError(
                        f"window [{start}, {stop}) phase resolution is unsupported at {frequency} Hz."
                    )
                cycle_ulp = np.spacing(np.abs(cycles))
                reduced = cycles - np.rint(cycles)
                half_cycle = np.abs(reduced) == 0.5
                reduced[half_cycle] = 0.5
                phase = 2 * np.pi * reduced
                sine = np.sin(phase)
                cos_minus_one = -2 * np.sin(phase / 2) ** 2
                sine[half_cycle] = 0.0
                cos_minus_one[half_cycle] = -2.0
                sine_norm = float(np.linalg.norm(sine))
                cos_norm = float(np.linalg.norm(cos_minus_one))
                phase_uncertainty = float(np.linalg.norm(2 * np.pi * cycle_ulp))
                if (sine_norm > 0 and phase_uncertainty > 1e-8 * sine_norm) or (
                    cos_norm > 0 and phase_uncertainty > 1e-8 * cos_norm
                ):
                    raise ValueError(
                        f"window [{start}, {stop}) phase resolution is insufficient at {frequency} Hz."
                    )
                if (
                    not np.isfinite(sine_norm + cos_norm)
                    or sine_norm == 0
                    or cos_norm == 0
                ):
                    raise ValueError(
                        f"window [{start}, {stop}) has rank-deficient design at {frequency} Hz."
                    )
                design = np.column_stack(
                    (np.ones(tw.size), sine / sine_norm, cos_minus_one / cos_norm)
                )
                coefficients, _, rank, _ = np.linalg.lstsq(design, yn, rcond=None)
                if rank < 3:
                    raise ValueError(
                        f"window [{start}, {stop}) has rank-deficient design at {frequency} Hz."
                    )
                residual = yn - design @ coefficients
                rss_fit = float(np.dot(residual, residual))
                power[index] = 1.0 - rss_fit / rss_null
                if -1e-12 <= power[index] < 0:
                    power[index] = 0.0
                elif 1 < power[index] <= 1 + 1e-12:
                    power[index] = 1.0
                elif power[index] < 0 or power[index] > 1:
                    raise ValueError(
                        f"window [{start}, {stop}) produced invalid standard power {power[index]} at {frequency} Hz."
                    )
                if not np.isfinite(power[index]):
                    raise ValueError(
                        f"window [{start}, {stop}) produced nonfinite power at {frequency} Hz."
                    )
            powers.append(power)
        power = np.mean(np.asarray(powers), axis=0)
        constructor = ConverterRegistry.get_constructor("FrequencySeries")
        grid = _as_regular_grid(freq)
        axis = (
            {"f0": grid[0] * u.Hz, "df": grid[1] * u.Hz}
            if grid
            else {"frequencies": freq * u.Hz}
        )
        return cast(
            "FrequencySeries",
            constructor(
                power,
                unit=u.dimensionless_unscaled,
                name=self.name,
                channel=self.channel,
                **axis,
            ),
        )

_WINDOW_BLOCK_ELEMENTS = 2_000_000


def _evaluate_window(
    t: npt.NDArray[np.float64],
    w: npt.NDArray[np.float64],
    freq: npt.NDArray[np.float64],
) -> npt.NDArray[np.complex128]:
    """Return ``sum_k w_k exp(-2j pi f t_k)`` for each ``f`` (``w`` normalized).

    Frequencies are processed in blocks so the temporary phase matrix stays
    bounded in size.
    """
    out = np.empty(freq.size, dtype=np.complex128)
    block = max(1, _WINDOW_BLOCK_ELEMENTS // max(t.size, 1))
    for start in range(0, freq.size, block):
        f_blk = freq[start : start + block]
        phase = np.exp(-2j * np.pi * np.multiply.outer(f_blk, t))
        out[start : start + block] = phase @ w
    return out


def _hz_or_none(value: Any) -> float | None:
    """Convert an optional frequency limit to a float in Hz."""
    if value is None:
        return None
    if isinstance(value, u.Quantity):
        try:
            return float(value.to("Hz").value)
        except u.UnitConversionError as exc:
            raise ValueError("frequency limits must be convertible to Hz.") from exc
    return float(value)
