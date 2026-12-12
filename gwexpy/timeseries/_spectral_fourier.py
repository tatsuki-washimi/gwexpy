"""Standard Fourier-based spectral transform methods for `TimeSeries`."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal, Union, cast

try:
    from typing import TypeAlias
except ImportError:
    from typing import TypeAlias

import numpy as np
import numpy.typing as npt
from astropy import units as u

from gwexpy.interop._registry import ConverterRegistry
from gwexpy.time._reference import inherits_time_reference

from ._typing import TimeSeriesAttrs

if TYPE_CHECKING:
    from gwexpy.frequencyseries import FrequencySeries
    from gwexpy.spectrogram import Spectrogram

NumberLike: TypeAlias = Union[int, float, np.number]
WindowLike: TypeAlias = Union[str, tuple[Any, ...], npt.ArrayLike]


def _rayleigh_with_hop_count(
    timeseries: Any,
    segmentlength: int,
    noverlap: int = 0,
    window: WindowLike = "hann",
) -> Any:
    """Calculate Rayleigh spectra using the Welch hop for segment count.

    GWpy's Rayleigh implementation advances slices by ``segmentlength -
    noverlap`` but counts them using ``noverlap``.  Those are equal only for
    exactly 50% overlap; odd-length recommended Hann overlaps otherwise omit
    valid segments or request short ones.  Keep the count and slice starts
    derived from the same hop.
    """
    from gwpy.frequencyseries import FrequencySeries
    from gwpy.signal.spectral._scipy import welch

    if not 0 <= noverlap < segmentlength:
        raise ValueError("overlap must be non-negative and smaller than fftlength")

    hop = segmentlength - noverlap
    if timeseries.size < segmentlength:
        raise ValueError("not enough samples for one complete FFT segment")
    numsegs = 1 + (timeseries.size - segmentlength) // hop
    tmpdata = np.empty((numsegs, int(segmentlength // 2 + 1)))
    for index in range(numsegs):
        start = index * hop
        tmpdata[index, :] = welch(
            timeseries[start : start + segmentlength],
            segmentlength,
            window=window,
        )
    return FrequencySeries(
        tmpdata.std(axis=0) / tmpdata.mean(axis=0),
        unit="",
        copy=False,
        f0=0,
        epoch=timeseries.epoch,
        df=timeseries.sample_rate.value / segmentlength,
        channel=timeseries.channel,
        name=f"Rayleigh spectrum of {timeseries.name}",
    )


def _get_next_fast_len() -> Callable[[int], int]:
    """Return scipy's next_fast_len if available, else identity."""
    try:
        import scipy.fft

        return scipy.fft.next_fast_len
    except ImportError:
        try:
            from scipy.fftpack import next_fast_len

            return next_fast_len  # type: ignore[return-value]
        except ImportError:
            return lambda n: n


class TimeSeriesSpectralFourierMixin(TimeSeriesAttrs):
    """Provide standard Fourier-based spectral transform methods."""

    def _super_ts(self) -> TimeSeriesAttrs:
        return cast(TimeSeriesAttrs, super())

    def _restore_spectral_metadata(self, result: FrequencySeries) -> FrequencySeries:
        """Restore input metadata that backend spectral routines may drop."""
        result.name = self.name
        result.channel = self.channel
        result.epoch = self.epoch
        return result

    def _prepare_data_for_transform(
        self,
        data: npt.ArrayLike | None = None,
        window: WindowLike | None = None,
        detrend: bool = False,
    ) -> npt.NDArray[Any]:
        """Copy data and apply optional detrending and windowing."""
        try:
            import scipy.signal  # noqa: F401 - availability check
        except ImportError:
            raise ImportError("scipy is required for this transform")

        if data is None:
            data_array = self.value.copy()
        else:
            data_array = np.asarray(data).copy()

        if detrend:
            data_array = scipy.signal.detrend(data_array, type="linear")

        if window is not None:
            if isinstance(window, (str, tuple)):
                win = scipy.signal.get_window(window, len(data_array))
            else:
                win = np.asarray(window)
                if len(win) != len(data_array):
                    raise ValueError("Window length must match data length")
            data_array *= win
        return data_array

    def fft(
        self,
        nfft: NumberLike | None = None,
        *,
        mode: Literal["gwpy", "transient"] = "gwpy",
        pad_mode: Literal["zero", "reflect"] = "zero",
        pad_left: NumberLike = 0,
        pad_right: NumberLike = 0,
        nfft_mode: str | None = None,
        other_length: NumberLike | None = None,
        **kwargs: Any,
    ) -> FrequencySeries:
        """Compute the Discrete Fourier Transform (DFT).

        Parameters
        ----------
        nfft : `int`, optional
            Length of the FFT.
        mode : `str`, optional
            "gwpy": standard GWpy FFT (normalized).
            "transient": transient-restoration mode for round-trip IFFT.
        pad_mode : `str`, optional
            Padding mode ("zero", "reflect"). Only for "transient" mode.
        pad_left, pad_right : `int`, optional
            Padding length (samples or seconds).
        nfft_mode : `str`, optional
            "next_fast_len" for optimal performance.
        other_length : `int`, optional
            For convolution-like transforms.
        **kwargs
            Additional keyword arguments forwarded to the output constructor.

        Returns
        -------
        `FrequencySeries`
            One-sided complex spectrum with the same unit as the input and
            ``frequencies`` in Hz (``f0``/``df`` of the FFT, not the sample
            rate).  Its ``epoch`` and ``time_reference`` are those of this
            series; the values do not depend on ``time_reference``.

        Notes
        -----
        Normalization (``mode="gwpy"``, as GWpy): ``rfft(x, n=nfft) / nfft``
        with every bin except DC multiplied by 2, so a sinusoid's peak
        amplitude is read directly.  ``mode="transient"`` uses the
        amplitude-spectrum convention described in :meth:`_fft_transient`.

        """
        from gwexpy.types._uncertainty import (
            suppress_uncertainty_drop_warning,
            warn_uncertainty_dropped,
        )

        has_unc = getattr(self, "_has_uncertainty", lambda: False)()
        if has_unc:
            warn_uncertainty_dropped("fft", stacklevel=2)

        with suppress_uncertainty_drop_warning():
            if mode == "gwpy":
                return self._fft_gwpy(nfft=nfft, **kwargs)

            if mode == "transient":
                self._check_regular("fft")
                return self._fft_transient(
                    nfft=nfft,
                    pad_mode=pad_mode,
                    pad_left=pad_left,
                    pad_right=pad_right,
                    nfft_mode=nfft_mode,
                    other_length=other_length,
                    **kwargs,
                )

        raise ValueError(f"Unknown mode: {mode}")

    @inherits_time_reference
    def zoom_fft(
        self,
        flow: float | u.Quantity,
        fhigh: float | u.Quantity,
        m: int | None = None,
        *,
        endpoint: bool = False,
    ) -> FrequencySeries:
        """Evaluate the one-sided DFT on a dense, selected frequency band.

        The limits are named arguments, following the ``flow``/``fhigh``
        convention of GWpy's `~gwpy.timeseries.TimeSeries.bandpass`; they
        may be passed positionally or by name, e.g.
        ``series.zoom_fft(3 * u.Hz, 12 * u.Hz)`` or
        ``series.zoom_fft(flow=3 * u.Hz, fhigh=12 * u.Hz)``.

        Parameters
        ----------
        flow : float or `~astropy.units.Quantity`
            Lower band limit. Plain numbers are interpreted as Hz;
            quantities are converted to Hz. Must satisfy
            ``0 <= flow < fhigh``.
        fhigh : float or `~astropy.units.Quantity`
            Upper band limit, interpreted like ``flow``. Must satisfy
            ``flow < fhigh <= Nyquist``, where Nyquist is half the sample
            rate.
        m : int, optional
            Number of output frequencies. Defaults to the input sample count.
        endpoint : bool, optional
            Include ``fhigh`` in the output grid. Defaults to ``False``
            (the last grid frequency is below ``fhigh``); set it to
            ``True`` to include ``fhigh`` as the last frequency.

        Returns
        -------
        `FrequencySeries`
            Complex one-sided amplitude spectrum for real-valued input,
            with the same physical unit as the input data.

        Notes
        -----
        The output grid starts at ``flow`` and is linearly spaced toward
        ``fhigh``. With ``endpoint=False`` the spacing is
        ``(fhigh - flow) / m`` and ``fhigh`` itself is excluded; with
        ``endpoint=True`` the spacing is ``(fhigh - flow) / (m - 1)``, the
        last frequency is ``fhigh``, and ``m >= 2`` is required. The values
        use the normalization and one-sided scaling of the default
        :meth:`fft`: the forward sum uses sample indices relative to the
        first sample, is divided by the number of input samples, and every
        bin except DC is doubled (including even-length Nyquist, matching
        the current GWpy-backed default). The epoch is retained as metadata
        and does not rotate the complex phase.

        A denser grid samples the same finite-duration Fourier transform more
        finely; it does not improve the intrinsic frequency resolution set by
        the observation duration.

        The computed sample rate and every grid coordinate must be finite.
        Multi-point grids must also be strictly increasing after floating-point
        representation; requests finer than representable frequency spacing
        raise `ValueError`.

        Non-finite sample values can produce non-finite transform results;
        they are not removed or rejected. Their exact propagation can differ
        from :meth:`fft` because the selected-frequency evaluation follows a
        separate numerical path.

        """
        from gwexpy.types._uncertainty import (
            suppress_uncertainty_drop_warning,
            warn_uncertainty_dropped,
        )

        has_unc = getattr(self, "_has_uncertainty", lambda: False)()
        if has_unc:
            warn_uncertainty_dropped("zoom_fft", stacklevel=2)

        with suppress_uncertainty_drop_warning():
            return self._zoom_fft_impl(flow, fhigh, m=m, endpoint=endpoint)

    def _zoom_fft_impl(
        self,
        flow: float | u.Quantity,
        fhigh: float | u.Quantity,
        *,
        m: int | None,
        endpoint: bool,
    ) -> FrequencySeries:
        self._check_regular("zoom_fft")
        if self.dt is None:
            raise ValueError("zoom_fft requires a valid sample interval")
        values_array = np.asarray(self.value)
        if values_array.dtype.kind not in "buif":
            raise TypeError(
                "zoom_fft requires real numeric data with a boolean, integer, "
                "or floating-point dtype"
            )
        if values_array.size == 0:
            raise ValueError("zoom_fft requires at least one sample")

        def _hz(value: float | u.Quantity, name: str) -> float:
            if isinstance(value, u.Quantity):
                try:
                    result = float(value.to_value(u.Hz))
                except u.UnitConversionError as exc:
                    raise ValueError(f"{name} must be a frequency") from exc
            else:
                result = float(value)
            if not np.isfinite(result):
                raise ValueError(f"{name} must be finite")
            return result

        low = _hz(flow, "flow")
        high = _hz(fhigh, "fhigh")
        if low < 0:
            raise ValueError("flow must be non-negative (0 <= flow < fhigh)")
        if high <= low:
            raise ValueError("fhigh must be greater than flow (0 <= flow < fhigh)")
        sample_rate = float(self.sample_rate.to_value(u.Hz))
        if not np.isfinite(sample_rate) or sample_rate <= 0:
            raise ValueError("zoom_fft requires a finite, positive sample rate")
        nyquist = sample_rate / 2
        if high > nyquist:
            raise ValueError("fhigh must not exceed the Nyquist frequency")
        if m is None:
            m = len(self)
        if isinstance(m, (bool, np.bool_)) or not isinstance(m, (int, np.integer)):
            raise ValueError("m must be a positive integer")
        if m < 1:
            raise ValueError("m must be a positive integer")
        if endpoint and m < 2:
            raise ValueError("endpoint=True requires m >= 2")

        frequencies = (
            np.linspace(low, high, int(m), endpoint=True)
            if endpoint
            else low + np.arange(int(m)) * ((high - low) / int(m))
        )
        if not np.all(np.isfinite(frequencies)):
            raise ValueError("zoom_fft frequency grid must be finite")
        if int(m) > 1 and np.any(np.diff(frequencies) <= 0):
            raise ValueError(
                "zoom_fft frequency grid must be strictly increasing at "
                "floating-point precision"
            )

        try:
            from scipy.signal import zoom_fft as scipy_zoom_fft
        except ImportError as exc:
            raise ImportError("scipy is required for zoom_fft") from exc

        values = scipy_zoom_fft(
            self.value,
            (low, high),
            m=int(m),
            fs=sample_rate,
            endpoint=endpoint,
        ) / len(self)
        scale = np.full(int(m), 2.0)
        scale[frequencies == 0] = 1.0
        values = values * scale

        frequency_series_class = ConverterRegistry.get_constructor("FrequencySeries")
        # Pass the source t0 as numeric seconds, not the Astropy Time epoch:
        # the GWpy FrequencySeries constructor shifts an integer-second Time
        # epoch by about a second, while numeric seconds reproduce the
        # source's public epoch. ``inherits_time_reference`` on ``zoom_fft``
        # still copies the absolute/relative state onto the result.
        result = frequency_series_class(
            values,
            frequencies=frequencies * u.Hz,
            unit=self.unit,
            name=self.name,
            channel=self.channel,
            epoch=float(self.t0.to_value(u.s)),
        )
        return result

    @inherits_time_reference
    def _fft_gwpy(
        self, nfft: NumberLike | None = None, **kwargs: Any
    ) -> FrequencySeries:
        """Compute the standard GWpy FFT."""
        GWEXFrequencySeries = ConverterRegistry.get_constructor("FrequencySeries")

        base_fs = self._super_ts().fft(nfft=nfft, **kwargs)
        if isinstance(base_fs, GWEXFrequencySeries):
            return cast(FrequencySeries, base_fs)
        return GWEXFrequencySeries(
            base_fs.value,
            frequencies=base_fs.frequencies,
            unit=base_fs.unit,
            name=base_fs.name,
            channel=base_fs.channel,
            epoch=base_fs.epoch,
        )

    @inherits_time_reference
    def _fft_transient(
        self,
        nfft: NumberLike | None = None,
        pad_mode: Literal["zero", "reflect"] = "zero",
        pad_left: NumberLike = 0,
        pad_right: NumberLike = 0,
        nfft_mode: str | None = None,
        other_length: NumberLike | None = None,
        **kwargs: Any,
    ) -> FrequencySeries:
        """Compute the transient-restoration FFT.

        Returns an **amplitude spectrum** (not a density spectrum [V/√Hz]).
        The formula ``rfft(x) / N`` with one-sided values doubled allows
        direct reading of sinusoidal amplitudes.

        Notes
        -----
        This function returns an amplitude spectrum, not a power spectral
        density. The normalization ``rfft(x) / N`` with factor-of-2
        correction for one-sided spectrum (excluding DC and Nyquist)
        yields the peak amplitude of sinusoidal components.

        This convention has been validated through unit tests and independent technical review.
        The suggestion to multiply by ``dt`` (Gemini Web) applies to density
        spectra, not amplitude spectra used for transient analysis.

        References
        ----------
        .. [1] Oppenheim & Schafer, Discrete-Time Signal Processing
               (3rd ed., 2010), §8.6.2
        .. [2] SciPy rfft documentation

        """
        x = self.value

        if pad_left > 0 or pad_right > 0:
            if hasattr(pad_left, "to"):
                pad_left = pad_left.to("s").value * self.sample_rate.value
            elif isinstance(pad_left, float):
                pad_left = pad_left * self.sample_rate.value

            if hasattr(pad_right, "to"):
                pad_right = pad_right.to("s").value * self.sample_rate.value
            elif isinstance(pad_right, float):
                pad_right = pad_right * self.sample_rate.value

            pad_left = int(round(float(pad_left)))
            pad_right = int(round(float(pad_right)))

            if pad_left > 0 or pad_right > 0:
                if pad_mode == "zero":
                    x = np.pad(
                        x, (pad_left, pad_right), mode="constant", constant_values=0
                    )
                elif pad_mode == "reflect":
                    x = np.pad(x, (pad_left, pad_right), mode="reflect")
                else:
                    raise ValueError(f"Unknown pad_mode: {pad_mode}")

        len_x = x.shape[0]

        if nfft is not None:
            if nfft < len_x:
                raise ValueError(f"nfft={nfft} must be >= padded length {len_x}")
            target_nfft = int(nfft)
        else:
            if other_length is not None:
                target_len = len_x + int(other_length) - 1
            else:
                target_len = len_x

            if nfft_mode == "next_fast_len":
                next_fast_len_func = _get_next_fast_len()
                target_nfft = int(next_fast_len_func(target_len))
            else:
                target_nfft = target_len

        dft = np.fft.rfft(x, n=target_nfft) / target_nfft
        n_freq = dft.shape[0]
        if n_freq > 1:
            # One-sided spectrum amplitude correction:
            # - DC (index 0): no correction (unique)
            # - Nyquist (last index, even-length only): no correction (unique)
            # - Other frequencies: multiply by 2 (positive + negative pair)
            if target_nfft % 2 == 0:
                # Even length: DC=0 and Nyquist=n_freq-1 are unique
                dft[1:-1] *= 2.0
            else:
                # Odd length: only DC=0 is unique (no Nyquist)
                dft[1:] *= 2.0

        FrequencySeries = ConverterRegistry.get_constructor("FrequencySeries")

        fs = FrequencySeries(
            dft,
            epoch=self.epoch,
            unit=self.unit,
            name=self.name,
            channel=self.channel,
            **kwargs,
        )
        if self.dt is None:
            raise ValueError("FFT requires defined dt.")
        fs.frequencies = np.fft.rfftfreq(target_nfft, d=self.dt.value) * u.Hz
        fs._gwex_fft_mode = "transient"
        fs._gwex_pad_left = pad_left
        fs._gwex_pad_right = pad_right
        fs._gwex_pad_mode = pad_mode
        fs._gwex_target_nfft = target_nfft
        fs._gwex_original_n = len(self)
        fs._gwex_other_length = other_length

        return fs

    def rfft(self, *args: Any, **kwargs: Any) -> FrequencySeries:
        """Real-valued Fast Fourier Transform.

        Compute the one-dimensional discrete Fourier Transform for real input.
        This method delegates to GWpy's TimeSeries.rfft() and returns a
        FrequencySeries with Hermitian symmetry.

        Parameters
        ----------
        *args : tuple
            Positional arguments passed to `gwpy.timeseries.TimeSeries.rfft`
        **kwargs : dict
            Keyword arguments passed to `gwpy.timeseries.TimeSeries.rfft`

        Returns
        -------
        FrequencySeries
            The FFT of the input, with Hermitian symmetry (only positive
            frequencies). The output length is ``len(self) // 2 + 1``.

        Raises
        ------
        ValueError
            If the TimeSeries is not regularly sampled.

        See Also
        --------
        numpy.fft.rfft : NumPy's real FFT function
        TimeSeries.fft : Standard FFT with complex output (both pos/neg freqs)
        FrequencySeries.ifft : Inverse FFT
        gwpy.timeseries.TimeSeries.rfft : GWpy's rfft implementation

        Notes
        -----
        For real-valued input, the FFT is Hermitian-symmetric, so only the
        positive frequencies are stored to save memory. The output has length
        ``n//2 + 1`` for input length ``n``.

        Examples
        --------
        >>> from gwexpy.timeseries import TimeSeries
        >>> ts = TimeSeries([1.0, 2.0, 3.0, 4.0], sample_rate=1.0)
        >>> fft = ts.rfft()
        >>> print(fft.size)
        3

        """
        self._check_regular("rfft")
        from gwexpy.types._uncertainty import (
            suppress_uncertainty_drop_warning,
            warn_uncertainty_dropped,
        )

        if getattr(self, "_has_uncertainty", lambda: False)():
            warn_uncertainty_dropped("rfft", stacklevel=2)
        with suppress_uncertainty_drop_warning():
            return self._super_ts().rfft(*args, **kwargs)

    @inherits_time_reference
    def psd(self, *args: Any, **kwargs: Any) -> FrequencySeries:
        """Power spectral density (GWpy ``psd``), keeping the time reference.

        Normalization: one-sided density in ``unit**2 / Hz`` (as
        ``scipy.signal.welch(scaling="density")``); the averaging method,
        window and overlap are those of GWpy.  ``epoch`` and
        ``time_reference`` are those of this series.
        """
        from gwexpy.types._uncertainty import (
            suppress_uncertainty_drop_warning,
            warn_uncertainty_dropped,
        )

        FrequencySeries = ConverterRegistry.get_constructor("FrequencySeries")

        if getattr(self, "_has_uncertainty", lambda: False)():
            warn_uncertainty_dropped("psd", stacklevel=2)
        with suppress_uncertainty_drop_warning():
            res = self._super_ts().psd(*args, **kwargs)
            return self._restore_spectral_metadata(res.view(FrequencySeries))

    @inherits_time_reference
    def asd(self, *args: Any, **kwargs: Any) -> FrequencySeries:
        """Amplitude spectral density, ``sqrt(psd)`` in ``unit / Hz**0.5``.

        Same normalization as :meth:`psd`; ``epoch`` and ``time_reference``
        are those of this series.
        """
        from gwexpy.types._uncertainty import (
            suppress_uncertainty_drop_warning,
            warn_uncertainty_dropped,
        )

        FrequencySeries = ConverterRegistry.get_constructor("FrequencySeries")

        if getattr(self, "_has_uncertainty", lambda: False)():
            warn_uncertainty_dropped("asd", stacklevel=2)
        with suppress_uncertainty_drop_warning():
            res = self._super_ts().asd(*args, **kwargs)
            return self._restore_spectral_metadata(res.view(FrequencySeries))

    @inherits_time_reference
    def csd(self, other: Any, *args: Any, **kwargs: Any) -> FrequencySeries:
        """Cross spectral density with ``other`` (GWpy ``csd``).

        Normalization: one-sided density, same convention as :meth:`psd`.
        ``time_reference`` follows this (the first) series.
        """
        FrequencySeries = ConverterRegistry.get_constructor("FrequencySeries")

        res = self._super_ts().csd(other, *args, **kwargs)
        return res.view(FrequencySeries)

    @inherits_time_reference
    def coherence(self, *args: Any, **kwargs: Any) -> FrequencySeries:
        """Magnitude-squared coherence with another series (GWpy ``coherence``).

        Dimensionless, in ``[0, 1]``; the density normalization of the PSD and
        CSD cancels.  ``time_reference`` follows this (the first) series.
        """
        FrequencySeries = ConverterRegistry.get_constructor("FrequencySeries")

        res = self._super_ts().coherence(*args, **kwargs)
        return res.view(FrequencySeries)

    @inherits_time_reference
    def spectrogram(
        self,
        stride: float,
        fftlength: float | None = None,
        overlap: float | None = None,
        window: WindowLike = "hann",
        method: str = "median",
        nproc: int = 1,
        **kwargs: Any,
    ) -> Spectrogram:
        """Compute the average power spectrogram.

        This method overrides the base gwpy implementation to return
        gwexpy.spectrogram.Spectrogram instead of gwpy.spectrogram.Spectrogram.

        Returns
        -------
        Spectrogram
            gwexpy.spectrogram.Spectrogram instance.  Each row is a
            one-sided PSD in ``unit**2 / Hz`` (same normalization as
            :meth:`psd`).  ``epoch`` and ``time_reference`` are those of this
            series.

        """
        Spectrogram = ConverterRegistry.get_constructor("Spectrogram")

        res = self._super_ts().spectrogram(
            stride,
            fftlength=fftlength,
            overlap=overlap,
            window=window,
            method=method,
            nproc=nproc,
            **kwargs,
        )
        return res.view(Spectrogram)

    @inherits_time_reference
    def spectrogram2(
        self,
        fftlength: float,
        overlap: float | None = None,
        window: WindowLike = "hann",
        **kwargs: Any,
    ) -> Spectrogram:
        """Compute non-averaged spectrogram; use ``spectrogram`` for averaging.

        ``**kwargs`` reach SciPy's ``periodogram``; ``method=`` raises ``TypeError``; GWpy 4.0.1 ``nproc>1`` raises ``AttributeError``.
        """
        Spectrogram = ConverterRegistry.get_constructor("Spectrogram")

        res = self._super_ts().spectrogram2(
            fftlength,
            overlap=overlap,
            window=window,
            **kwargs,
        )
        return res.view(Spectrogram)

    @inherits_time_reference
    def rayleigh_spectrogram(
        self,
        stride: float,
        fftlength: float | None = None,
        overlap: float | None = 0,
        window: WindowLike = "hann",
        nproc: int = 1,
        **kwargs: Any,
    ) -> Spectrogram:
        """Compute the Rayleigh statistic spectrogram.

        This method overrides the base gwpy implementation to return
        gwexpy.spectrogram.Spectrogram instead of gwpy.spectrogram.Spectrogram.

        Returns
        -------
        Spectrogram
            gwexpy.spectrogram.Spectrogram instance

        Notes
        -----
        The default path preserves GWpy's segment selection and numerical
        result. GWexpy's corrected hop-count implementation remains private
        and is used only by the GWexpy-specific `TimeSeries.rayleigh_test()`.

        """
        Spectrogram = ConverterRegistry.get_constructor("Spectrogram")

        res = self._super_ts().rayleigh_spectrogram(
            stride,
            fftlength=fftlength,
            overlap=overlap,
            window=window,
            nproc=nproc,
            **kwargs,
        )
        return res.view(Spectrogram)

    @inherits_time_reference
    def _rayleigh_spectrogram_with_hop_count(
        self,
        stride: float,
        fftlength: float | None = None,
        overlap: float | None = 0,
        window: WindowLike = "hann",
        nproc: int = 1,
        **kwargs: Any,
    ) -> Spectrogram:
        """Compute a Rayleigh spectrogram with the private corrected hop count."""
        Spectrogram = ConverterRegistry.get_constructor("Spectrogram")

        from gwpy.signal.spectral import _ui as spectral_ui
        from gwpy.timeseries import TimeSeries as BaseTimeSeries

        res = spectral_ui.average_spectrogram(
            cast(Any, self).view(BaseTimeSeries),
            _rayleigh_with_hop_count,
            stride,
            fftlength=fftlength,
            overlap=overlap,
            window=window,
            nproc=nproc,
            **kwargs,
        )
        res.override_unit("")
        return res.view(Spectrogram)

    @inherits_time_reference
    def dct(
        self,
        type: int = 2,
        norm: str = "ortho",
        *,
        window: WindowLike | None = None,
        detrend: bool = False,
    ) -> FrequencySeries:
        """Compute the Discrete Cosine Transform (DCT).

        The DCT expresses the signal as a sum of cosine functions at
        different frequencies. It is widely used in signal compression
        and spectral analysis due to its energy compaction properties.

        Parameters
        ----------
        type : int, optional
            DCT type (1, 2, 3, or 4). Default is 2 (most common).
        norm : str, optional
            Normalization mode: 'ortho' for orthonormal, None for standard.
            Default is 'ortho'.
        window : str, tuple, or array-like, optional
            Window function to apply before the transform.
        detrend : bool, optional
            If True, remove linear trend before the transform.

        Returns
        -------
        FrequencySeries
            The DCT coefficients as a FrequencySeries. The frequencies
            represent DCT bin indices (k / 2*N*dt).

        Notes
        -----
        The DCT is useful for analyzing signals where edge effects are
        a concern, as it implicitly assumes even symmetry at boundaries.

        Examples
        --------
        >>> ts = TimeSeries(data, sample_rate=1024)
        >>> dct_coeffs = ts.dct()

        """
        self._check_regular("dct")

        try:
            import scipy.fft
        except ImportError:
            raise ImportError("scipy is required for dct.")

        data = self._prepare_data_for_transform(window=window, detrend=detrend)
        out_dct = scipy.fft.dct(data, type=type, norm=norm)
        N = len(data)
        if self.dt is None:
            raise ValueError(
                "TimeSeries must have a valid dt for DCT frequency calculation"
            )
        dt = self.dt.to("s").value
        k = np.arange(N)
        freqs_val = k / (2 * N * dt)
        frequencies = u.Quantity(freqs_val, "Hz")

        FrequencySeries = ConverterRegistry.get_constructor("FrequencySeries")

        fs = FrequencySeries(
            out_dct,
            frequencies=frequencies,
            unit=self.unit,
            name=self.name + "_dct" if self.name else "dct",
            channel=self.channel,
            epoch=self.epoch,
        )
        fs.transform = "dct"
        fs.dct_type = type
        fs.dct_norm = norm
        fs.original_n = N
        fs.dt = self.dt
        return fs

    @inherits_time_reference
    def cepstrum(
        self,
        kind: Literal["real", "complex", "power"] = "real",
        *,
        window: WindowLike | None = None,
        detrend: bool = False,
        eps: float | None = None,
        fft_mode: str = "gwpy",
    ) -> FrequencySeries:
        """Compute the cepstrum of the time series.

        The cepstrum is the inverse Fourier transform of the log spectrum.
        It is useful for detecting periodicity in the spectrum, such as
        for pitch detection, echo analysis, and deconvolution.

        Parameters
        ----------
        kind : {'real', 'complex', 'power'}, optional
            Type of cepstrum to compute:
            - 'real': IFFT of log magnitude spectrum (default)
            - 'complex': IFFT of log complex spectrum
            - 'power': IFFT of log power spectrum
        window : str, tuple, or array-like, optional
            Window function to apply before the transform.
        detrend : bool, optional
            If True, remove linear trend before the transform.
        eps : float, optional
            Small value to add to spectrum to avoid log(0).
        fft_mode : str, optional
            FFT mode (reserved for future use).

        Returns
        -------
        FrequencySeries
            The cepstrum with quefrency axis (in seconds).

        Notes
        -----
        The x-axis of the output is in "quefrency" (time units), which
        represents periodicity in the spectrum. Peaks in the cepstrum
        indicate harmonic spacing or echo delays.

        Examples
        --------
        >>> ts = TimeSeries(data, sample_rate=1024)
        >>> ceps = ts.cepstrum(kind='real')
        >>> # Find fundamental period from peak in cepstrum

        """
        try:
            import scipy.fft
        except ImportError:
            raise ImportError("scipy is required for cepstrum.")

        data = self._prepare_data_for_transform(window=window, detrend=detrend)
        if kind == "complex":
            spec = scipy.fft.rfft(data)
            if eps is not None:
                spec += eps
            with np.errstate(divide="ignore", invalid="ignore"):
                log_spec = np.log(spec)
            ceps = scipy.fft.irfft(log_spec, n=len(data))
        elif kind == "real":
            spec = scipy.fft.rfft(data)
            mag = np.abs(spec)
            if eps is not None:
                mag += eps
            with np.errstate(divide="ignore"):
                log_mag = np.log(mag)
            ceps = scipy.fft.irfft(log_mag, n=len(data))
        elif kind == "power":
            spec = scipy.fft.rfft(data)
            pwr = np.abs(spec) ** 2
            if eps is not None:
                pwr += eps
            with np.errstate(divide="ignore"):
                log_pwr = np.log(pwr)
            ceps = scipy.fft.irfft(log_pwr, n=len(data))
        else:
            raise ValueError(f"Unknown cepstrum kind: {kind}")

        if self.dt is None:
            dt = 1.0
        else:
            dt = self.dt.to("s").value

        n = len(ceps)
        quefrencies = np.arange(n) * dt
        quefrencies = u.Quantity(quefrencies, "s")

        FrequencySeries = ConverterRegistry.get_constructor("FrequencySeries")

        fs = FrequencySeries(
            ceps,
            frequencies=quefrencies,
            unit=u.dimensionless_unscaled,
            name=self.name + "_cepstrum" if self.name else "cepstrum",
            channel=self.channel,
            epoch=self.epoch,
        )
        fs.axis_type = "quefrency"
        fs.transform = "cepstrum"
        fs.cepstrum_kind = kind
        fs.original_n = len(data)
        fs.dt = self.dt
        return fs
