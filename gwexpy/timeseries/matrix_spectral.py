from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
from astropy import units as u

from gwexpy.interop._registry import ConverterRegistry
from gwexpy.types.metadata import MetaData, MetaDataMatrix

from .utils import _extract_axis_info, _validate_common_axis

if TYPE_CHECKING:
    from .matrix import TimeSeriesMatrix


class TimeSeriesMatrixSpectralMixin:
    """Spectral analysis methods for TimeSeriesMatrix."""

    def _vectorized_fft(self, **kwargs: Any) -> Any:
        """Compute a vectorized FFT."""
        FrequencySeriesMatrix = ConverterRegistry.get_constructor(
            "FrequencySeriesMatrix"
        )

        # We assume regular sampling for vectorized FFT
        cast("TimeSeriesMatrix", self)._check_regular("Vectorized FFT")

        # Handle n-dimensional array (N, M, T)
        # np.fft.rfft handles axis
        data = np.asarray(cast("TimeSeriesMatrix", self).value)
        n = data.shape[-1]

        # Pass kwargs to rfft (like n)
        rfft_len = kwargs.get("n", n)
        if rfft_len is None:
            rfft_len = n
        rfft_len_int = int(rfft_len)
        fs_data = np.fft.rfft(data, n=rfft_len_int, axis=-1)

        # Calculate frequencies
        freqs = (
            np.fft.rfftfreq(rfft_len_int, d=cast("TimeSeriesMatrix", self).dt.value)
            * u.Hz
        )

        # Metadata logic: simplified for now, uses same meta for all
        return FrequencySeriesMatrix(
            fs_data,
            frequencies=freqs,
            meta=cast("TimeSeriesMatrix", self).meta,
            rows=cast("TimeSeriesMatrix", self).rows,
            cols=cast("TimeSeriesMatrix", self).cols,
            name=cast("TimeSeriesMatrix", self).name,
            epoch=cast("TimeSeriesMatrix", self).epoch,
        )

    def _vectorized_psd(self, **kwargs: Any) -> Any:
        """Compute a vectorized Welch PSD."""
        from scipy.signal import welch

        FrequencySeriesMatrix = ConverterRegistry.get_constructor(
            "FrequencySeriesMatrix"
        )
        from gwexpy.utils.fft_args import (
            check_deprecated_kwargs,
            get_default_overlap,
            parse_fftlength_or_overlap,
        )

        check_deprecated_kwargs(**kwargs)

        cast("TimeSeriesMatrix", self)._check_regular("Vectorized PSD")

        data = np.asarray(cast("TimeSeriesMatrix", self).value)
        fs = 1.0 / cast("TimeSeriesMatrix", self).dt.value

        # Convert fftlength/overlap to samples
        fftlength_val = kwargs.pop("fftlength", None)
        overlap_val = kwargs.pop("overlap", None)
        window = kwargs.get("window", "hann")

        fftlength_sec, nperseg = parse_fftlength_or_overlap(
            fftlength_val, fs, "fftlength"
        )
        overlap_sec, noverlap = parse_fftlength_or_overlap(overlap_val, fs, "overlap")

        if noverlap is None and fftlength_sec is not None:
            overlap_sec_default = get_default_overlap(fftlength_sec, window=window)
            if overlap_sec_default is not None:
                noverlap = max(1, int(round(overlap_sec_default * fs)))

        freqs, psd_data = welch(
            data, fs=fs, nperseg=nperseg, noverlap=noverlap, axis=-1, **kwargs
        )

        return FrequencySeriesMatrix(
            psd_data,
            frequencies=freqs * u.Hz,
            meta=cast("TimeSeriesMatrix", self).meta,
            rows=cast("TimeSeriesMatrix", self).rows,
            cols=cast("TimeSeriesMatrix", self).cols,
            name=cast("TimeSeriesMatrix", self).name,
            epoch=cast("TimeSeriesMatrix", self).epoch,
        )

    def _vectorized_asd(self, **kwargs: Any) -> Any:
        """Compute a vectorized ASD."""
        psd = self._vectorized_psd(**kwargs)
        asd_data = np.sqrt(psd.value)
        psd.value[:] = asd_data
        return psd

        asd_data = np.sqrt(psd.value)
        psd.value[:] = asd_data
        return psd

    def _vectorized_csd(self, other: Any, **kwargs: Any) -> Any:
        """Compute a vectorized CSD."""
        from scipy.signal import csd

        FrequencySeriesMatrix = ConverterRegistry.get_constructor(
            "FrequencySeriesMatrix"
        )
        from gwexpy.utils.fft_args import (
            check_deprecated_kwargs,
            get_default_overlap,
            parse_fftlength_or_overlap,
        )

        check_deprecated_kwargs(**kwargs)

        cast("TimeSeriesMatrix", self)._check_regular("Vectorized CSD")

        data = np.asarray(cast("TimeSeriesMatrix", self).value)
        other_data = np.asarray(other.value)
        fs = 1.0 / cast("TimeSeriesMatrix", self).dt.value

        # Convert fftlength/overlap to samples
        fftlength_val = kwargs.pop("fftlength", None)
        overlap_val = kwargs.pop("overlap", None)
        window = kwargs.get("window", "hann")

        fftlength_sec, nperseg = parse_fftlength_or_overlap(
            fftlength_val, fs, "fftlength"
        )
        overlap_sec, noverlap = parse_fftlength_or_overlap(overlap_val, fs, "overlap")

        if noverlap is None and fftlength_sec is not None:
            overlap_sec_default = get_default_overlap(fftlength_sec, window=window)
            if overlap_sec_default is not None:
                noverlap = max(1, int(round(overlap_sec_default * fs)))

        freqs, csd_data = csd(
            data,
            other_data,
            fs=fs,
            nperseg=nperseg,
            noverlap=noverlap,
            axis=-1,
            **kwargs,
        )

        return FrequencySeriesMatrix(
            csd_data,
            frequencies=freqs * u.Hz,
            meta=cast("TimeSeriesMatrix", self).meta,
            rows=cast("TimeSeriesMatrix", self).rows,
            cols=cast("TimeSeriesMatrix", self).cols,
            name=cast("TimeSeriesMatrix", self).name,
            epoch=cast("TimeSeriesMatrix", self).epoch,
        )

    def _vectorized_coherence(self, other: Any, **kwargs: Any) -> Any:
        """Compute vectorized coherence."""
        from scipy.signal import coherence

        FrequencySeriesMatrix = ConverterRegistry.get_constructor(
            "FrequencySeriesMatrix"
        )
        from gwexpy.utils.fft_args import (
            check_deprecated_kwargs,
            get_default_overlap,
            parse_fftlength_or_overlap,
        )

        check_deprecated_kwargs(**kwargs)

        cast("TimeSeriesMatrix", self)._check_regular("Vectorized Coherence")

        data = np.asarray(cast("TimeSeriesMatrix", self).value)
        other_data = np.asarray(other.value)
        fs = 1.0 / cast("TimeSeriesMatrix", self).dt.value

        # Convert fftlength/overlap to samples
        fftlength_val = kwargs.pop("fftlength", None)
        overlap_val = kwargs.pop("overlap", None)
        window = kwargs.get("window", "hann")

        fftlength_sec, nperseg = parse_fftlength_or_overlap(
            fftlength_val, fs, "fftlength"
        )
        overlap_sec, noverlap = parse_fftlength_or_overlap(overlap_val, fs, "overlap")

        if noverlap is None and fftlength_sec is not None:
            overlap_sec_default = get_default_overlap(fftlength_sec, window=window)
            if overlap_sec_default is not None:
                noverlap = max(1, int(round(overlap_sec_default * fs)))

        freqs, coh_data = coherence(
            data,
            other_data,
            fs=fs,
            nperseg=nperseg,
            noverlap=noverlap,
            axis=-1,
            **kwargs,
        )

        return FrequencySeriesMatrix(
            coh_data,
            frequencies=freqs * u.Hz,
            meta=cast("TimeSeriesMatrix", self).meta,
            rows=cast("TimeSeriesMatrix", self).rows,
            cols=cast("TimeSeriesMatrix", self).cols,
            name=cast("TimeSeriesMatrix", self).name,
            epoch=cast("TimeSeriesMatrix", self).epoch,
        )

    def lock_in(self, **kwargs: Any) -> Any:
        """Apply lock-in amplification element-wise.

        Returns
        -------
        TimeSeriesMatrix or tuple of TimeSeriesMatrix
            If output='amp_phase' (default) or 'iq', returns (matrix1, matrix2).
            If output='complex', returns a single complex TimeSeriesMatrix.

        Notes
        -----
        Each cell is processed by ``TimeSeries.lock_in`` and stays at its row
        and column position, with the name, channel and unit of that scalar
        result.  Row and column keys are regenerated (``row0``, ...,
        ``col0``, ...), row and column metadata are reset, and the matrix
        ``name`` and ``attrs`` are empty.  The source ``epoch`` is not carried
        over: the outputs have ``epoch`` 0, while ``t0`` and the time axis match
        ``TimeSeries.lock_in`` on each cell.

        """
        output = kwargs.get("output", "amp_phase")
        expect_tuple = output in ["amp_phase", "iq"]

        N, M, _ = cast("TimeSeriesMatrix", self).shape
        if N == 0 or M == 0:
            if expect_tuple:
                return cast("TimeSeriesMatrix", self).copy(), cast(
                    "TimeSeriesMatrix", self
                ).copy()
            return cast("TimeSeriesMatrix", self).copy()

        vals1: list[list[Any]] = [[None for _ in range(M)] for _ in range(N)]
        vals2: list[list[Any]] | None = (
            [[None for _ in range(M)] for _ in range(N)] if expect_tuple else None
        )

        meta1 = np.empty((N, M), dtype=object)
        meta2 = np.empty((N, M), dtype=object) if expect_tuple else None

        ax_infos = []
        method_name = "lock_in"
        dtype1 = None
        dtype2 = None

        for i in range(N):
            for j in range(M):
                ts = cast("TimeSeriesMatrix", self)[i, j]
                res = ts.lock_in(**kwargs)

                if expect_tuple:
                    assert vals2 is not None
                    assert meta2 is not None
                    r1, r2 = res
                    cast(list[list[Any]], vals1)[i][j] = np.asarray(r1.value)
                    meta1[i, j] = MetaData(
                        unit=str(r1.unit), name=r1.name, channel=r1.channel
                    )
                    dtype1 = (
                        np.result_type(dtype1, r1.value.dtype)
                        if dtype1
                        else r1.value.dtype
                    )

                    cast(list[list[Any]], vals2)[i][j] = np.asarray(r2.value)
                    meta2[i, j] = MetaData(
                        unit=str(r2.unit), name=r2.name, channel=r2.channel
                    )
                    dtype2 = (
                        np.result_type(dtype2, r2.value.dtype)
                        if dtype2
                        else r2.value.dtype
                    )

                    ax_infos.append(_extract_axis_info(r1))
                else:
                    # Single return
                    cast(list[list[Any]], vals1)[i][j] = np.asarray(res.value)
                    meta1[i, j] = MetaData(
                        unit=str(res.unit), name=res.name, channel=res.channel
                    )
                    dtype1 = (
                        np.result_type(dtype1, res.value.dtype)
                        if dtype1
                        else res.value.dtype
                    )
                    ax_infos.append(_extract_axis_info(res))

        # Validate common axis
        common_axis, axis_len = _validate_common_axis(ax_infos, method_name)

        def _build(v, d, m):
            out_shape = (N, M, axis_len)
            out = np.empty(out_shape, dtype=d)
            for r in range(N):
                for c in range(M):
                    out[r, c, :] = v[r][c]
            new_mat = cast("TimeSeriesMatrix", self).__class__(
                out,
                xindex=common_axis,
                xunit=common_axis.unit if isinstance(common_axis, u.Quantity) else None,
            )
            new_mat.meta = MetaDataMatrix(m)
            return new_mat

        m1 = _build(vals1, dtype1, meta1)
        if expect_tuple:
            m2 = _build(vals2, dtype2, meta2)
            return m1, m2
        return m1

    def fft(self, **kwargs: Any) -> Any:
        """Compute the FFT of each element.

        Returns FrequencySeriesMatrix.
        """
        return self._run_spectral_method("fft", **kwargs)

    def psd(self, **kwargs: Any) -> Any:
        """Compute the PSD of each element.

        Returns FrequencySeriesMatrix.
        """
        return self._run_spectral_method("psd", **kwargs)

    def asd(self, **kwargs: Any) -> Any:
        """Compute the ASD of each element.

        Returns FrequencySeriesMatrix.
        """
        return self._run_spectral_method("asd", **kwargs)

    def spectrogram(self, *args: Any, **kwargs: Any) -> Any:
        """Compute a spectrogram of each element.

        Returns SpectrogramMatrix.
        """
        return cast("TimeSeriesMatrix", self)._apply_spectrogram_method(
            "spectrogram", *args, **kwargs
        )

    def spectrogram2(self, *args: Any, **kwargs: Any) -> Any:
        """Compute ``spectrogram2`` for each element.

        Returns SpectrogramMatrix.
        """
        return cast("TimeSeriesMatrix", self)._apply_spectrogram_method(
            "spectrogram2", *args, **kwargs
        )

    def q_transform(self, *args: Any, **kwargs: Any) -> Any:
        """Compute the Q-transform of each element.

        Returns SpectrogramMatrix.
        """
        return cast("TimeSeriesMatrix", self)._apply_spectrogram_method(
            "q_transform", *args, **kwargs
        )

    def _run_spectral_method(self, method_name: str, **kwargs: Any) -> Any:
        """Run a shared spectral method implementation."""
        FrequencySeriesMatrix = ConverterRegistry.get_constructor(
            "FrequencySeriesMatrix"
        )

        N, M, K = cast("TimeSeriesMatrix", self).shape

        # Run first element to determine frequency axis and output properties
        ts0 = cast("TimeSeriesMatrix", self)[0, 0]
        method = getattr(ts0, method_name)
        fs0 = method(**kwargs)

        # Prepare output array
        n_freq = len(fs0)
        out_shape = (N, M, n_freq)
        out_data = np.empty(out_shape, dtype=fs0.dtype)

        # Attributes
        out_units = np.empty((N, M), dtype=object)
        out_names = np.empty((N, M), dtype=object)
        out_channels = np.empty((N, M), dtype=object)

        # Loop over all elements
        for i in range(N):
            for j in range(M):
                if i == 0 and j == 0:
                    fs = fs0
                else:
                    ts = cast("TimeSeriesMatrix", self)[i, j]
                    fs = getattr(ts, method_name)(**kwargs)

                out_data[i, j, :] = fs.value
                out_units[i, j] = fs.unit
                out_names[i, j] = fs.name
                out_channels[i, j] = fs.channel

        return FrequencySeriesMatrix(
            out_data,
            frequencies=fs0.frequencies,
            units=out_units,
            names=out_names,
            channels=out_channels,
            rows=cast("TimeSeriesMatrix", self).rows,
            cols=cast("TimeSeriesMatrix", self).cols,
            name=getattr(self, "name", ""),
            epoch=getattr(self, "epoch", None),
        )
