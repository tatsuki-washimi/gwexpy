from __future__ import annotations

import html
import logging
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from typing import Any, TypedDict, Union, cast

try:
    from typing import TypeAlias
except ImportError:
    from typing import TypeAlias

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy import units as u
from gwpy.timeseries import TimeSeries, TimeSeriesDict

try:
    from gwpy.io.registry import GetExceptionGroup
except ImportError:  # a GWpy release without the grouped get() error
    _GET_ERRORS: tuple[type[Exception], ...] = ()
else:
    _GET_ERRORS = (GetExceptionGroup,)


class _ComputePoolState:
    """Lazily own the process pool used by one ``Bruco.compute`` call."""

    def __init__(self, max_workers: int):
        self.max_workers = max_workers
        self.executor: ProcessPoolExecutor | None = None

    def __enter__(self) -> _ComputePoolState:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def get_executor(self) -> ProcessPoolExecutor:
        if self.executor is None:
            self.executor = ProcessPoolExecutor(max_workers=self.max_workers)
        return self.executor

    def reset_broken_executor(self) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=True)
            self.executor = None

    def close(self) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=True)
            self.executor = None


try:
    from scipy.interpolate import interp1d
except ImportError as _exc:
    raise ImportError(
        "scipy is required for gwexpy.analysis.bruco. Install with: pip install scipy"
    ) from _exc

# Logger configuration
logger = logging.getLogger(__name__)
_BRUCO_BLOCK_SIZE_DEFAULT = 256
_BRUCO_BLOCK_BYTES_DEFAULT = 64 * 1024 * 1024
_BRUCO_BLOCK_SIZE_MIN = 16
_BRUCO_BLOCK_SIZE_MAX = 1024
# GWpy's ``get()`` raises GetExceptionGroup when every data source fails.
_FETCH_ERRORS: tuple[type[Exception], ...] = (
    *_GET_ERRORS,
    OSError,
    RuntimeError,
    ValueError,
)
# Bounds for failure reasons written to the log.
_LOG_TEXT_MAX = 200
_LOG_REASONS_MAX = 10
_LOG_NOTES_EDGE = 2  # notes kept at each end of a long list

BrucoMetadataValue: TypeAlias = Union[str, int, float, bool]
BrucoMetadata: TypeAlias = Mapping[str, BrucoMetadataValue]


def _shorten(text: str) -> str:
    if len(text) <= _LOG_TEXT_MAX:
        return text
    return text[: _LOG_TEXT_MAX - 3] + "..."


def _fetch_reasons(error: BaseException, notes: tuple[str, ...] = ()) -> Iterable[str]:
    """Yield one reason per exception in a (possibly nested) group.

    GWpy records the name of the data source in ``__notes__``.
    """
    notes = (*notes, *getattr(error, "__notes__", ()))
    if isinstance(error, BaseExceptionGroup):
        for sub_error in error.exceptions:
            yield from _fetch_reasons(sub_error, notes)
        return
    reason = _shorten(f"{type(error).__name__}: {error}")
    if notes:
        # Shorten note by note, and drop from the middle: GWpy appends the data
        # source after any note the exception already has.
        shown = [_shorten(note) for note in notes]
        if len(shown) > 2 * _LOG_NOTES_EDGE:
            omitted = len(shown) - 2 * _LOG_NOTES_EDGE
            shown[_LOG_NOTES_EDGE:-_LOG_NOTES_EDGE] = [f"and {omitted} more"]
        reason += f" ({'; '.join(shown)})"
    yield reason


def _describe_fetch_error(error: Exception) -> str:
    """Return a log message that keeps the per-source reasons of a failure."""
    if not isinstance(error, _GET_ERRORS):
        return str(error)
    reasons = list(_fetch_reasons(error))
    omitted = len(reasons) - _LOG_REASONS_MAX
    if omitted > 0:
        reasons = [*reasons[:_LOG_REASONS_MAX], f"and {omitted} more"]
    return f"{error} [{'; '.join(reasons)}]"


class _BatchResults(list):
    """Coherence results of a batch, with ``None`` for each failed channel.

    ``failures`` holds their (name, reason) pairs, so that a worker process can
    hand them back to the parent, which logs them.
    """

    def __init__(self) -> None:
        super().__init__()
        self.failures: list[tuple[str, str]] = []


def _limited(items: Sequence[str], separator: str) -> str:
    shown = list(items[:_LOG_REASONS_MAX])
    if len(items) > _LOG_REASONS_MAX:
        shown.append(f"and {len(items) - _LOG_REASONS_MAX} more")
    return separator.join(shown)


def _warn_failed_channels(failures: Sequence[tuple[str, str]]) -> None:
    """Log one warning for all channels of a batch that gave no result.

    The warning lists a limited number of them; each one is logged at DEBUG.
    """
    if not failures:
        return
    by_reason: dict[str, list[str]] = {}
    for name, reason in failures:
        logger.debug("Left out of the result: %s (%s)", name, _shorten(reason))
        by_reason.setdefault(_shorten(reason), []).append(name)
    reasons = [
        f"{reason} ({names[0]}"
        + (f" and {len(names) - 1} other(s))" if len(names) > 1 else ")")
        for reason, names in by_reason.items()
    ]
    logger.warning(
        f"Coherence calculation failed for {len(failures)} channel(s), which are "
        "left out of the result: "
        f"{_limited([name for name, _ in failures], ', ')}. "
        f"Reasons: {_limited(reasons, '; ')}"
    )


def _metadata_dict(metadata: BrucoMetadata | None) -> dict[str, BrucoMetadataValue]:
    if metadata is None:
        return {}
    clean: dict[str, BrucoMetadataValue] = {}
    for key, value in metadata.items():
        if isinstance(value, np.generic):
            value = value.item()
        if not isinstance(value, (str, int, float, bool)):
            raise TypeError("BrucoResult metadata values must be scalar.")
        clean[key] = value
    return clean


class BrucoPairSummary(TypedDict):
    """Summary of coherence for a single target-auxiliary pair."""

    channel: str
    max_coherence: float
    freq_at_max: float


def _auto_block_size(n_bins: int, top_n: int) -> int:
    if n_bins <= 0:
        return _BRUCO_BLOCK_SIZE_DEFAULT
    try:
        budget = int(os.getenv("GWEXPY_BRUCO_BLOCK_BYTES", _BRUCO_BLOCK_BYTES_DEFAULT))
    except ValueError:
        budget = _BRUCO_BLOCK_BYTES_DEFAULT
    if budget <= 0:
        budget = _BRUCO_BLOCK_BYTES_DEFAULT
    max_cols = (budget // (n_bins * 8)) - top_n
    if max_cols < _BRUCO_BLOCK_SIZE_MIN:
        return _BRUCO_BLOCK_SIZE_MIN
    if max_cols > _BRUCO_BLOCK_SIZE_MAX:
        return _BRUCO_BLOCK_SIZE_MAX
    return int(max_cols)


def _resolve_block_size(block_size: int | str | None, n_bins: int, top_n: int) -> int:
    if block_size is None:
        block_size = os.getenv("GWEXPY_BRUCO_BLOCK_SIZE", _BRUCO_BLOCK_SIZE_DEFAULT)

    if isinstance(block_size, str):
        if block_size.lower() == "auto":
            return _auto_block_size(n_bins, top_n)
        try:
            block_size = int(block_size)
        except ValueError as exc:
            raise ValueError("block_size must be an int or 'auto'") from exc

    if not isinstance(block_size, int):
        raise TypeError("block_size must be an int or 'auto'")
    if block_size < 1:
        raise ValueError("block_size must be >= 1")
    return block_size


class FastCoherenceEngine:
    """Welch coherence engine optimized for repeated coherence computations.

    The engine caches FFTs / PSD of a *target* TimeSeries so that coherence
    between that target and multiple auxiliary (witness) TimeSeries can be
    computed efficiently. It implements an internal Welch-like windowing and
    scaling to produce coherence estimates compatible with typical `welch`
    PSD scaling (density).

    Parameters
    ----------
    target_data : TimeSeries
        The target TimeSeries whose FFT and PSD are cached.
    fftlength : float
        Segment length in seconds used for FFT (must be positive and large
        enough that nperseg > 0 for the target sample rate).
    overlap : float
        Overlap between segments (in seconds, or fractional overlap if you
        normalize accordingly). Must be smaller than `fftlength`.

    Attributes
    ----------
    sample_rate : float
        Resolved sample rate in Hz (float).
    nperseg : int
        Number of samples per segment (rounded from fftlength * sample_rate).
    noverlap : int
        Number of overlap samples.
    frequencies : numpy.ndarray
        Frequency bin centers (Hz) corresponding to the cached FFT/PSD.
    _target_fft : numpy.ndarray
        Cached complex FFT for each segment of the target (used internally).
    _target_psd : numpy.ndarray
        Cached PSD for the target (array of length n_freqs).

    Raises
    ------
    ValueError
        If `fftlength` is too small for the target sample rate or if `noverlap`
        is not smaller than `nperseg`.

    Notes
    -----
    - The engine assumes a Hann window and scales results to produce PSD in
      units of power per Hz.
    - When computing coherence with an auxiliary TimeSeries, the auxiliary is
      resampled to the target sample rate if necessary, and its length is
      truncated or padded to match the cached target length.

    Methods
    -------
    compute_coherence(aux_data)
        Compute the magnitude-squared coherence between the cached target and
        `aux_data`. Returns a 1D array over the engine's frequency bins.

    Examples
    --------
    >>> from gwexpy.analysis.bruco import FastCoherenceEngine
    >>> from gwpy.timeseries import TimeSeries
    >>> ts_target = TimeSeries(np.random.randn(1024), sample_rate=1024.0)
    >>> engine = FastCoherenceEngine(ts_target, fftlength=1.0, overlap=0.5)
    >>> ts_aux = TimeSeries(np.random.randn(1024), sample_rate=1024.0)
    >>> coh = engine.compute_coherence(ts_aux)
    >>> # coh is a numpy.ndarray with length equal to len(engine.frequencies)

    """

    def __init__(
        self, target_data: TimeSeries, fftlength: float, overlap: float
    ) -> None:
        self.fftlength = fftlength
        self.overlap = overlap
        self.sample_rate = float(target_data.sample_rate.value)
        self.nperseg = int(round(self.fftlength * self.sample_rate))
        if self.nperseg <= 0:
            raise ValueError("fftlength too small for sample rate")
        self.noverlap = int(round(self.overlap * self.sample_rate))
        if self.noverlap >= self.nperseg:
            raise ValueError("overlap must be smaller than fftlength")

        self._window = np.hanning(self.nperseg).astype(float)
        self._window_power = np.sum(self._window**2)
        self._scale = self._onesided_density_scale(
            self.nperseg,
            self.sample_rate,
            self._window,
        )

        target_array = np.asarray(target_data.value, dtype=float)
        self._target_len = len(target_array)
        segments = self._segment_array(target_array, self.nperseg, self.noverlap)
        windowed = segments * self._window[None, :]
        self._target_fft = np.fft.rfft(windowed, axis=1)
        self._target_psd = np.mean(np.abs(self._target_fft) ** 2, axis=0) * self._scale
        self.frequencies = np.fft.rfftfreq(self.nperseg, d=1.0 / self.sample_rate)

    @staticmethod
    def _onesided_density_scale(
        nperseg: int,
        sample_rate: float,
        window: np.ndarray,
    ) -> np.ndarray:
        """Return SciPy-compatible one-sided Welch density scale per RFFT bin."""
        if sample_rate <= 0:
            return np.ones(nperseg // 2 + 1, dtype=float)
        window_power = np.sum(window**2)
        scale = np.full(nperseg // 2 + 1, 1.0 / (sample_rate * window_power))
        if nperseg % 2 == 0:
            scale[1:-1] *= 2.0
        else:
            scale[1:] *= 2.0
        return scale

    @staticmethod
    def _segment_array(data: np.ndarray, nperseg: int, noverlap: int) -> np.ndarray:
        step = nperseg - noverlap
        if step <= 0:
            raise ValueError("noverlap must be smaller than nperseg")
        if len(data) < nperseg:
            raise ValueError("data length shorter than fftlength")
        # Ensure contiguous array to prevent undefined behavior with as_strided
        data = np.ascontiguousarray(data)
        nseg = 1 + (len(data) - nperseg) // step
        shape = (nseg, nperseg)
        strides = (data.strides[0] * step, data.strides[0])
        return np.lib.stride_tricks.as_strided(data, shape=shape, strides=strides)

    def compute_coherence(self, aux_data: TimeSeries) -> np.ndarray:
        """Compute the magnitude-squared coherence between target and aux_data."""
        if not np.isclose(float(aux_data.sample_rate.value), self.sample_rate):
            aux_data = aux_data.resample(self.sample_rate * u.Hz)
        aux_array = np.asarray(aux_data.value, dtype=float)
        if len(aux_array) < self._target_len:
            raise ValueError("aux data shorter than cached target length")
        if len(aux_array) > self._target_len:
            aux_array = aux_array[: self._target_len]

        segments = self._segment_array(aux_array, self.nperseg, self.noverlap)
        windowed = segments * self._window[None, :]
        aux_fft = np.fft.rfft(windowed, axis=1)
        aux_psd = np.mean(np.abs(aux_fft) ** 2, axis=0) * self._scale

        csd = np.mean(self._target_fft * np.conj(aux_fft), axis=0) * self._scale
        denom = self._target_psd * aux_psd
        coherence = np.zeros_like(denom, dtype=float)
        valid = denom > 0
        coherence[valid] = (np.abs(csd[valid]) ** 2) / denom[valid]
        return coherence


class BrucoResult:
    """Hold and analyze Bruco results with Top-N coherence per frequency bin.

    BrucoResult stores the results of a Top-N coherence analysis for a single
    target channel. It tracks the top-N coherent witness channels per frequency
    bin and provides utilities to compute noise projections and per-channel
    projections for visualization and further analysis.

    Parameters
    ----------
    frequencies : numpy.ndarray
        Frequency vector in Hz. Length must match `target_spectrum`.
    target_name : str
        Name of the target channel.
    target_spectrum : numpy.ndarray or FrequencySeries
        PSD (power spectral density) of the target channel aligned to `frequencies`.
        If a FrequencySeries is provided, its xindex is expected to match `frequencies`.
    top_n : int, optional
        Number of top witness channels to keep per frequency bin (default: 5).
    metadata : dict | None, optional
        Optional mapping of metadata values (reporting or provenance).
    block_size : int or 'auto' or None, optional
        Number of channels processed per internal block for Top-N updates. Use
        'auto' to let the engine estimate a block size from memory budget.

    Attributes
    ----------
    frequencies : numpy.ndarray
        Frequency vector (Hz).
    target_name : str
        Target channel name.
    target_spectrum : numpy.ndarray or FrequencySeries
        Target PSD used as reference for projections.
    top_n : int
        Number of top channels recorded per frequency bin.
    n_bins : int
        Number of frequency bins (len(frequencies)).
    block_size : int
        Resolved block size used for batch Top-N updates.
    top_coherence : numpy.ndarray
        Array of shape (n_bins, top_n) with stored coherence values (float).
    top_channels : numpy.ndarray
        Object array of shape (n_bins, top_n) with witness channel names (str).
    metadata : dict
        User-provided metadata for reporting.

    Notes
    -----
    - Internally, coherence values that are invalid are stored as zeros or NaNs
      depending on the operation; users should consult `valid_mask` (if present)
      or check for NaNs before numerical aggregation.
    - `get_noise_projection` returns ASD by default (sqrt of PSD) if `asd=True`.

    Methods
    -------
    update_batch(channel_names, coherences)
        Update Top-N records using a new batch of coherence results.
    get_noise_projection(rank=0, asd=True, coherence_threshold=0.0)
        Return (projection, coherence) for the channel at the given rank.
    projection_for_channel(channel, asd=True, coherence_threshold=0.0)
        Return the projected (ASD or PSD) spectrum for `channel` as recorded
        in Top-N across ranks.

    Examples
    --------
    >>> from gwexpy.analysis.bruco import BrucoResult
    >>> import numpy as np
    >>> freqs = np.linspace(0, 512, 257)
    >>> target_psd = np.ones_like(freqs)  # example PSD
    >>> res = BrucoResult(frequencies=freqs, target_name="TGT", target_spectrum=target_psd)
    >>> # Suppose we have coherences of shape (n_channels, n_bins)
    >>> channels = ["W1", "W2", "W3"]
    >>> coherences = np.random.rand(len(channels), len(freqs))
    >>> res.update_batch(channels, coherences)
    >>> proj_asd, coh = res.get_noise_projection(rank=0, asd=True)

    """

    def __init__(
        self,
        frequencies: np.ndarray,
        target_name: str,
        target_spectrum: np.ndarray,
        top_n: int = 5,
        metadata: BrucoMetadata | None = None,
        block_size: int | str | None = None,
    ) -> None:

        if top_n < 1:
            raise ValueError("top_n must be >= 1")
        if len(frequencies) != len(target_spectrum):
            raise ValueError(
                "frequencies and target_spectrum must have the same length"
            )

        self.frequencies = frequencies
        self.target_name = target_name
        self.target_spectrum = target_spectrum
        # Internal calculations use PSD; ASD is derived only for display.
        self.top_n = top_n
        self.metadata = _metadata_dict(metadata)
        self.n_bins = len(frequencies)
        self.block_size = _resolve_block_size(block_size, self.n_bins, self.top_n)

        # Top-N storage: [n_bins, top_n]
        self.top_coherence = np.zeros((self.n_bins, top_n), dtype=float)
        self.top_channels = np.full((self.n_bins, top_n), None, dtype=object)

    def update_batch(
        self, channel_names: Sequence[str], coherences: np.ndarray
    ) -> None:
        """Update the Top-N records with a new batch of results.

        Args:
            channel_names: List of channel names in this batch.
            coherences: Coherence matrix of shape (n_channels, n_bins).
                        Must align to self.frequencies.

        """
        if len(channel_names) == 0:
            return
        if coherences.ndim != 2:
            raise ValueError("coherences must be a 2D array")
        if coherences.shape[0] != len(channel_names):
            raise ValueError("coherences rows must match channel_names length")
        if coherences.shape[1] != self.n_bins:
            raise ValueError("coherences columns must match number of frequency bins")

        coh_clean = np.nan_to_num(coherences, nan=0.0, posinf=0.0, neginf=0.0)
        batch_names = np.asarray(channel_names, dtype=object)

        # Blocked top-k update to cap memory while keeping vectorized selection.
        block_size = min(batch_names.size, self.block_size)
        for start in range(0, batch_names.size, block_size):
            end = start + block_size
            block_names = batch_names[start:end]
            block_coh = coh_clean[start:end]
            block_coh_t = block_coh.T  # (bins, n_block)
            if block_coh_t.size == 0:
                continue

            open_slots = np.any(np.equal(self.top_channels, cast(Any, None)), axis=1)
            block_max = np.max(block_coh_t, axis=1)
            needs_update = open_slots | (block_max > self.top_coherence[:, -1])
            if not np.any(needs_update):
                continue

            combined_coh = np.concatenate(
                [self.top_coherence[needs_update], block_coh_t[needs_update]],
                axis=1,
            )
            name_block = np.broadcast_to(
                block_names, (combined_coh.shape[0], block_names.size)
            )
            combined_names = np.concatenate(
                [self.top_channels[needs_update], name_block],
                axis=1,
            )

            row_indices = np.arange(combined_coh.shape[0])[:, None]
            if combined_coh.shape[1] <= self.top_n:
                sorted_indices = np.argsort(-combined_coh, axis=1)
                top_indices = sorted_indices[:, : self.top_n]
            else:
                partition_indices = np.argpartition(
                    -combined_coh, self.top_n - 1, axis=1
                )[:, : self.top_n]
                partition_coh = combined_coh[row_indices, partition_indices]
                order = np.argsort(-partition_coh, axis=1)
                top_indices = partition_indices[row_indices, order]

            self.top_coherence[needs_update] = combined_coh[row_indices, top_indices]
            self.top_channels[needs_update] = combined_names[row_indices, top_indices]

    def _apply_projection(
        self,
        spectrum: np.ndarray,
        coherence: np.ndarray,
        asd: bool = True,
        threshold: float = 0.0,
    ) -> np.ndarray:
        """Apply coherence to PSD and optionally return ASD for display."""
        coh_safe = np.clip(coherence, 0.0, None)
        if threshold > 0:
            comparison_thresh = threshold**2 if asd else threshold
            coh_safe = np.where(coh_safe < comparison_thresh, np.nan, coh_safe)

        proj_psd = spectrum * coh_safe
        if asd:
            return np.sqrt(proj_psd)
        return proj_psd

    def get_noise_projection(
        self,
        rank: int = 0,
        asd: bool = True,
        coherence_threshold: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Calculate noise projection for the channel at a specific rank.

        Parameters
        ----------
        rank : int
            The rank of the witness channel (0 = highest coherence).
        asd : bool, default=True
            If True, return ASD projection. If False, return PSD.
        coherence_threshold : float, default=0.0
            If positive, the projection is NaN where the coherence is below this
            value (below its square when ``asd=True``).

        Returns
        -------
        projection : numpy.ndarray
            The projected spectrum.
        coherence : numpy.ndarray
            The coherence spectrum used for the projection.

        """
        if rank >= self.top_n or rank < 0:
            raise ValueError(f"Rank {rank} is out of range for top_n={self.top_n}")

        coh = self.top_coherence[:, rank]
        proj = self._apply_projection(
            self.target_spectrum, coh, asd=asd, threshold=coherence_threshold
        )
        return proj, coh

    def projection_for_channel(
        self,
        channel: str,
        asd: bool = True,
        coherence_threshold: float = 0.0,
    ) -> np.ndarray:
        """Calculate projection spectrum for a specific channel where it appears in Top-N."""
        projection = np.zeros(self.n_bins, dtype=float)

        for rank in range(self.top_n):
            mask = self.top_channels[:, rank] == channel
            if np.any(mask):
                projection[mask] = self._apply_projection(
                    self.target_spectrum[mask],
                    self.top_coherence[mask, rank],
                    asd=asd,
                    threshold=coherence_threshold,
                )
        return projection

    def dominant_channel(self, rank: int = 0) -> str | None:
        """Return the most frequent channel name at a given rank."""
        if rank >= self.top_n or rank < 0:
            raise ValueError(f"Rank {rank} is out of range for top_n={self.top_n}")
        channels = self.top_channels[:, rank]
        channels = channels[channels != None]  # noqa: E711
        if channels.size == 0:
            return None
        values, counts = np.unique(channels, return_counts=True)
        return values[np.argmax(counts)]

    def get_ranked_channels(
        self,
        limit: int = 5,
        band: tuple[float, float] | None = None,
    ) -> list[str]:
        """Get a list of channels ranked by their maximum coherence.

        A channel's score is the largest coherence recorded for it in any
        frequency bin where it is in the Top-N, not a sum or average over bins.

        Args:
            limit: Maximum number of channels to return.
            band: Optional ``(f_low, f_high)`` tuple (Hz).  When given, only
                frequency bins inside the band contribute to the per-channel
                score.  Bins outside the band that happen to appear in the
                Top-N arrays are ignored.  NaN bins (outside Top-N) are always
                excluded via :func:`numpy.nanmax`.

        Returns:
            List of channel names sorted by importance.

        """
        if band is not None:
            f_low, f_high = band
            freq_mask = (self.frequencies >= f_low) & (self.frequencies <= f_high)
        else:
            freq_mask = np.ones(len(self.frequencies), dtype=bool)

        channel_scores: dict[str, float] = {}
        for rank in range(self.top_n):
            names = self.top_channels[freq_mask, rank]
            cohs = self.top_coherence[freq_mask, rank]
            unique_names = np.unique(names[names != None])  # noqa: E711
            for name in unique_names:
                mask = names == name
                score = np.nanmax(cohs[mask])
                channel_scores[name] = max(channel_scores.get(name, 0.0), score)

        sorted_channels = sorted(
            channel_scores.items(), key=lambda x: x[1], reverse=True
        )
        return [name for name, score in sorted_channels[:limit]]

    def topk(
        self,
        n: int = 5,
        band: tuple[float, float] | None = None,
    ) -> list[str]:
        """Return the top-*n* channels ranked by coherence.

        This is a convenience alias for :meth:`get_ranked_channels`.

        Args:
            n: Number of channels to return.
            band: Optional ``(f_low, f_high)`` frequency band (Hz) for
                band-limited scoring.

        Returns:
            List of up to *n* channel names, most coherent first.

        """
        return self.get_ranked_channels(limit=n, band=band)

    def plot_ranked(
        self,
        top_k: int = 3,
        band: tuple[float, float] | None = None,
        asd: bool = True,
        coherence_threshold: float = 0.0,
        save_path: str | None = None,
    ) -> plt.Figure:
        """Plot coherence spectra for the top-ranked channels.

        Selects channels via :meth:`topk` (optionally band-limited) and
        delegates to :meth:`plot_coherence`.

        Args:
            top_k: Number of top channels to plot.
            band: Optional ``(f_low, f_high)`` frequency band (Hz) for
                band-limited ranking.
            asd: If True (default), plot Amplitude Coherence ``sqrt(Coh^2)``.
            coherence_threshold: Draw a horizontal reference line at this
                value (default ``0.0`` = off).
            save_path: Optional file path to save the figure.

        Returns:
            :class:`matplotlib.figure.Figure`

        """
        channels = self.topk(n=top_k, band=band)
        return self.plot_coherence(
            channels=channels,
            asd=asd,
            coherence_threshold=coherence_threshold,
            save_path=save_path,
        )

    def coherence_for_channel(
        self,
        channel: str,
        asd: bool = True,
    ) -> np.ndarray:
        """Get the coherence spectrum for a specific channel.

        Values are NaN where the channel is not in the Top-N.

        Parameters
        ----------
        channel : str
            Channel name.
        asd : bool, default=True
            If True, return Amplitude Coherence. If False, Squared Coherence.

        Returns
        -------
        numpy.ndarray
            Coherence spectrum (same length as frequencies).

        """
        coherence = np.full(self.n_bins, np.nan, dtype=float)

        for rank in range(self.top_n):
            mask = self.top_channels[:, rank] == channel
            if np.any(mask):
                coherence[mask] = self.top_coherence[mask, rank]

        if asd:
            return np.sqrt(coherence)
        return coherence

    def to_dataframe(
        self,
        ranks: Sequence[int] | None = None,
        stride: int = 1,
        asd: bool = True,
        coherence_threshold: float = 0.0,
        include_metadata: bool = False,
    ) -> pd.DataFrame:
        """Convert results to a long-form DataFrame."""
        if ranks is None:
            ranks = list(range(self.top_n))
        ranks = [r for r in ranks if 0 <= r < self.top_n]
        stride = max(stride, 1)

        frames = []
        freqs = self.frequencies[::stride]

        spectrum = self.target_spectrum[::stride]

        for rank in ranks:
            coh = self.top_coherence[::stride, rank]
            proj = self._apply_projection(
                spectrum, coh, asd=asd, threshold=coherence_threshold
            )
            ch = self.top_channels[::stride, rank]
            coh_display = np.sqrt(np.clip(coh, 0.0, None)) if asd else coh
            frames.append(
                pd.DataFrame(
                    {
                        "frequency": freqs,
                        "rank": rank + 1,
                        "channel": ch,
                        "coherence": coh_display,
                        "projection": proj,
                    }
                )
            )
        if not frames:
            return pd.DataFrame(
                columns=["frequency", "rank", "channel", "coherence", "projection"]
            )
        exported = pd.concat(frames, ignore_index=True)
        if include_metadata:
            for key, value in self.metadata.items():
                exported[f"metadata_{key}"] = value
        return exported

    def plot_projection(
        self,
        ranks: Sequence[int] | None = None,
        channels: Sequence[str] | None = None,
        max_channels: int = 3,
        asd: bool = True,
        coherence_threshold: float = 0.0,
        save_path: str | None = None,
    ) -> plt.Figure:
        """Plot target spectrum and noise projections for selected ranks or channels.

        Default behavior (ranks=None, channels=None):
            Plots the Top-K channels by maximum coherence (per-channel mode).
        """
        if ranks is None and channels is None:
            channels = self.get_ranked_channels(max_channels)

        if ranks is not None and isinstance(ranks, int):
            ranks = [ranks]
        if channels is not None and isinstance(channels, str):
            channels = [channels]

        fig, ax = plt.subplots(figsize=(12, 8))

        target = self.target_spectrum
        if asd:
            target = np.sqrt(target)

        ax.loglog(
            self.frequencies,
            target,
            label=f"Target: {self.target_name}",
            color="black",
            linewidth=1,
            alpha=0.5,
        )

        if ranks is not None:
            for rank in ranks:
                proj, _ = self.get_noise_projection(
                    rank, asd=asd, coherence_threshold=coherence_threshold
                )
                dominant = self.dominant_channel(rank)
                label = f"Projection (Rank {rank + 1})"
                if dominant:
                    label = f"{label} [Dom: {dominant}]"
                ax.loglog(
                    self.frequencies,
                    proj,
                    label=label,
                    alpha=0.9,
                    linewidth=2,
                    marker=".",
                )

        if channels is not None:
            for channel in channels[:max_channels]:
                proj = self.projection_for_channel(
                    channel, asd=asd, coherence_threshold=coherence_threshold
                )
                ax.loglog(
                    self.frequencies,
                    proj,
                    label=f"Projection: {channel}",
                    alpha=0.9,
                    linewidth=2,
                    marker=".",
                )

        ax.set_xlabel("Frequency [Hz]")
        ylabel = "ASD" if asd else "PSD"
        ax.set_ylabel(ylabel)
        ax.set_title(f"Noise Projection: {self.target_name}")
        ax.legend()
        ax.grid(True, which="both", ls="-", alpha=0.4)
        if len(self.frequencies) > 1:
            ax.set_xlim(self.frequencies[1], self.frequencies[-1])

        if save_path:
            fig.savefig(save_path)
            plt.close(fig)
        return fig

    def plot_coherence(
        self,
        ranks: Sequence[int] | None = None,
        channels: Sequence[str] | None = None,
        max_channels: int = 3,
        asd: bool = True,
        coherence_threshold: float = 0.0,
        save_path: str | None = None,
    ) -> plt.Figure:
        """Plot coherence spectrum for selected ranks or channels.

        Default behavior (ranks=None, channels=None):
            Plots the Top-K channels by maximum coherence (per-channel mode).

        Parameters
        ----------
        ranks : list of int, optional
            Ranks to plot (e.g., [0, 1] for Top-1 and Top-2).
        channels : list of str, optional
            Specific channel names to plot.
        max_channels : int, default=3
            Maximum number of channels to plot.
        asd : bool, default=True
            If True, plot Amplitude Coherence (sqrt(Coh^2)).
            If False, plot Squared Coherence (Coh^2).
        coherence_threshold : float, default=0.0
            Draw a horizontal line at this value (0.0=off).
        save_path : str, optional
            Optional file path to save the figure.

        Returns
        -------
        matplotlib.figure.Figure
            The generated figure.

        """
        if ranks is None and channels is None:
            channels = self.get_ranked_channels(max_channels)

        if ranks is not None and isinstance(ranks, int):
            ranks = [ranks]
        if channels is not None and isinstance(channels, str):
            channels = [channels]

        fig, ax = plt.subplots(figsize=(12, 6))

        if ranks is not None:
            for rank in ranks:
                coh = self.top_coherence[:, rank]
                if asd:
                    coh = np.sqrt(np.clip(coh, 0.0, None))
                label = f"Rank {rank + 1}"
                ax.semilogx(self.frequencies, coh, label=label)

        if channels is not None:
            for channel in channels:
                coh = self.coherence_for_channel(channel, asd=asd)
                ax.semilogx(
                    self.frequencies, coh, label=f"Coherence: {channel}", alpha=0.9
                )
        ax.set_xlabel("Frequency [Hz]")
        ylabel = "Coherence (Amplitude)" if asd else "Coherence (Power)"
        ax.set_ylabel(ylabel)
        ax.set_ylim(0.0, 1.05)

        # Plot threshold line
        if coherence_threshold > 0:
            ax.axhline(
                coherence_threshold,
                color="red",
                linestyle="--",
                linewidth=1.5,
                label=f"Threshold ({coherence_threshold:.2g})",
            )

        ax.grid(True, which="both", ls="-", alpha=0.4)
        ax.legend()
        if len(self.frequencies) > 1:
            ax.set_xlim(self.frequencies[1], self.frequencies[-1])

        if save_path:
            fig.savefig(save_path)
            plt.close(fig)
        return fig

    def _coherence_color(self, value: float) -> str:
        value = float(np.clip(value, 0.0, 1.0))
        red = 255
        green = int(255 - 160 * value)
        blue = int(255 - 160 * value)
        return f"rgb({red},{green},{blue})"

    def generate_report(
        self,
        output_dir: str,
        max_rows: int = 2000,
        coherence_threshold: float = 0.5,
        plot_ranks: int = 3,
        asd: bool = True,
    ) -> str:
        """Generate an HTML report with plots and data summary.

        Parameters
        ----------
        output_dir : str
            Directory to save the report and plots.
        max_rows : int, default=2000
            Maximum rows for the frequency table.
        coherence_threshold : float, default=0.5
            Threshold for significant peaks and color coding.
        plot_ranks : int, default=3
            Number of Top-N ranks to include in plots.
        asd : bool, default=True
            If True, report and plots use ASD units.

        Returns
        -------
        str
            Path to the generated HTML file.

        """
        os.makedirs(output_dir, exist_ok=True)

        proj_plot_path = os.path.join(output_dir, "projection.png")
        self.plot_projection(
            ranks=list(range(min(plot_ranks, self.top_n))),
            asd=asd,
            coherence_threshold=coherence_threshold,
            save_path=proj_plot_path,
        )
        coh_plot_path = os.path.join(output_dir, "coherence.png")
        self.plot_coherence(
            ranks=list(range(min(plot_ranks, self.top_n))),
            asd=asd,
            coherence_threshold=coherence_threshold,
            save_path=coh_plot_path,
        )

        stride = max(1, int(np.ceil(self.n_bins / max_rows))) if max_rows else 1
        table_freqs = self.frequencies[::stride]
        table_channels = self.top_channels[::stride, 0]
        table_coherent_values = self.top_coherence[::stride, 0]

        table_proj = self._apply_projection(
            self.target_spectrum[::stride],
            table_coherent_values,
            asd=asd,
            threshold=coherence_threshold,
        )

        rows = []
        for freq, ch, coh, proj in zip(
            table_freqs, table_channels, table_coherent_values, table_proj
        ):
            # Display coherence value (amplitude or squared)
            display_coh = coh
            if asd:
                display_coh = np.sqrt(np.clip(coh, 0.0, None))

            color = self._coherence_color(coh)  # Color logic uses Squared [0-1]
            rows.append(
                "<tr>"
                f"<td>{freq:.3g}</td>"
                f"<td>{html.escape(str(ch))}</td>"
                f"<td style='background-color:{color}'>{display_coh:.3e}</td>"
                f"<td>{proj:.3e}</td>"
                "</tr>"
            )
        top_table_html = (
            "<h3>Top Channel per Frequency Bin (Rank 1)</h3>"
            "<table class='table'>"
            "<thead><tr><th>Frequency [Hz]</th><th>Channel</th><th>Coherence</th><th>Projection</th></tr></thead>"
            "<tbody>" + "\n".join(rows) + "</tbody></table>"
        )

        thresh_coh = coherence_threshold**2 if asd else coherence_threshold
        peak_mask = self.top_coherence[:, 0] >= thresh_coh
        peak_freqs = self.frequencies[peak_mask]
        peak_ch = self.top_channels[peak_mask, 0]
        peak_coh = self.top_coherence[peak_mask, 0]

        peak_coh = self.top_coherence[peak_mask, 0]

        peak_proj = self._apply_projection(
            self.target_spectrum[peak_mask],
            peak_coh,
            asd=asd,
            threshold=coherence_threshold,
        )

        display_peak_coh = peak_coh
        col_coh_name = "Coherence (Amplitude)" if asd else "Coherence (Squared)"
        if asd:
            display_peak_coh = np.sqrt(np.clip(peak_coh, 0.0, None))

        peaks_df = pd.DataFrame(
            {
                "Frequency [Hz]": peak_freqs,
                "Channel": peak_ch,
                f"{col_coh_name}": display_peak_coh,
                "Projection": peak_proj,
            }
        )
        if len(peaks_df) > 200:
            peaks_df = peaks_df.sort_values(f"{col_coh_name}", ascending=False).head(
                200
            )
        peaks_html = "<h3>Significant Coherence Peaks</h3>"
        if len(peaks_df) > 0:
            peaks_html += peaks_df.to_html(classes="table", index=False)
        else:
            peaks_html += "<p>No peaks above threshold.</p>"

        meta_rows = []
        for key, value in self.metadata.items():
            meta_rows.append(
                f"<tr><th>{html.escape(str(key))}</th><td>{html.escape(str(value))}</td></tr>"
            )
        meta_html = ""
        if meta_rows:
            meta_html = (
                "<h3>Run Summary</h3>"
                "<table class='table'>" + "".join(meta_rows) + "</table>"
            )

        html_content = (
            "<!DOCTYPE html>\n"
            "<html>\n"
            "<head>\n"
            f"    <title>Bruco Report: {html.escape(self.target_name)}</title>\n"
            "    <style>\n"
            "        body { font-family: sans-serif; margin: 20px; }\n"
            "        img { max-width: 100%; border: 1px solid #ddd; margin-bottom: 20px; }\n"
            "        .table { border-collapse: collapse; width: 100%; margin-bottom: 20px; }\n"
            "        .table th, .table td { border: 1px solid #ddd; padding: 6px 8px; text-align: left; }\n"
            "        .table th { background-color: #f2f2f2; }\n"
            "    </style>\n"
            "</head>\n"
            "<body>\n"
            "    <h1>Bruco Analysis Report</h1>\n"
            f"    <h2>Target: {html.escape(self.target_name)}</h2>\n"
            f"    {meta_html}\n"
            "    <h3>Noise Projection</h3>\n"
            '    <img src="projection.png" alt="Noise Projection Plot">\n'
            "    <h3>Coherence Spectra</h3>\n"
            '    <img src="coherence.png" alt="Coherence Plot">\n'
            f"    {top_table_html}\n"
            f"    {peaks_html}\n"
            "</body>\n"
            "</html>"
        )

        report_path = os.path.join(output_dir, "index.html")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(html_content)

        logger.info("Report generated at %s", report_path)
        return report_path


class Bruco:
    """Brute force Coherence (Bruco) scanner.

    The scanner facilitates large-scale coherence searches between a target
    channel and a list of auxiliary (witness) channels. It handles data
    fetching, batching, and parallelized coherence computation.

    Parameters
    ----------
    target_channel : str
        The main channel to analyze (e.g., 'H1:GDS-CALIB_STRAIN_CLEAN').
    aux_channels : list of str
        A list of all available auxiliary channels to scan.
    excluded_channels : list of str, optional
        Channels to ignore (e.g., specific calibration lines or known
        self-coupling channels).

    Attributes
    ----------
    target : str
        The name of the target channel.
    aux_channels : list of str
        The original list of auxiliary channels.
    excluded : set of str
        The set of excluded channel names.
    channels_to_scan : list of str
        The final sorted list of channels to be scanned (aux - excluded - target).

    Examples
    --------
    Prepare the scanner from an already curated channel list:

    >>> from gwexpy.analysis import Bruco
    >>> bruco = Bruco(
    ...     target_channel="H1:CAL-DELTAL_EXTERNAL_DQ",
    ...     aux_channels=["H1:ASC-X_TR_A_NSUM_OUT_DQ", "H1:PEM-CS_ACC_BSC1_ITMY_X_DQ"],
    ... )
    >>> len(bruco.channels_to_scan)
    2

    Run the coherence scan with pre-fetched data when acquisition is handled
    elsewhere:

    Channels in ``aux_channels`` are fetched with ``get()`` even when
    ``aux_data`` is given, so leave it empty to analyze only ``aux_data``:

    >>> bruco = Bruco("H1:CAL-DELTAL_EXTERNAL_DQ", aux_channels=[])
    >>> result = bruco.compute(
    ...     fftlength=4.0,
    ...     overlap=2.0,
    ...     top_n=3,
    ...     target_data=target_ts,
    ...     aux_data=aux_dict,
    ... )
    >>> result.topk(3)[0]
    'H1:ASC-X_TR_A_NSUM_OUT_DQ'

    """

    def __init__(
        self,
        target_channel: str,
        aux_channels: list[str],
        excluded_channels: list[str] | None = None,
    ) -> None:
        """Initialize the Bruco scanner.

        Parameters
        ----------
        target_channel : str
            The main channel to analyze.
        aux_channels : list of str
            Candidate witness channels to compare against the target.
        excluded_channels : list of str, optional
            Channels to ignore before scanning, such as known self-couplings
            or calibration lines.

        """
        self.target = str(target_channel)
        self.aux_channels = [str(c) for c in aux_channels]
        self.excluded = (
            {str(c) for c in excluded_channels} if excluded_channels else set()
        )

        # Exclude target and excluded channels
        self.channels_to_scan = sorted(
            list(set(self.aux_channels) - self.excluded - {self.target})
        )

        logger.info(
            f"Bruco initialized. Target: {self.target}, "
            f"Auxiliary channels: {len(self.channels_to_scan)} (after exclusions)"
        )

    def compute(
        self,
        start: int | float | None = None,
        duration: int | None = None,
        fftlength: float = 2.0,
        overlap: float = 1.0,
        parallel: int = 4,
        batch_size: int = 100,
        top_n: int = 5,
        block_size: int | str | None = None,
        target_data: TimeSeries | None = None,
        aux_data: TimeSeriesDict | Iterable[TimeSeries] | None = None,
        preprocess_batch: Callable[[TimeSeriesDict], TimeSeriesDict] | None = None,
    ) -> BrucoResult:
        """Execute the coherence scan and return the results.

        Parameters
        ----------
        start : int or float, optional
            GPS start time. Required if not inferable from data.
        duration : int, optional
            Duration of data in seconds. Required if not inferable.
        fftlength : float, default=2.0
            FFT length in seconds.
        overlap : float, default=1.0
            Overlap in seconds.
        parallel : int, default=4
            Number of parallel jobs for reading data and computing coherence.
        batch_size : int, default=100
            Number of channels processed per fetch/compute batch.
        top_n : int, default=5
            Number of top channels to keep per frequency bin in the result.
        block_size : int or 'auto', optional
            Channels per internal block in Top-N updates.
        target_data : TimeSeries, optional
            Pre-loaded target channel data. If provided, `start` and `duration`
            can be inferred.
        aux_data : TimeSeriesDict or Iterable[TimeSeries], optional
            Pre-loaded auxiliary channels data. Can be a dictionary or a
            generator yielding TimeSeries. The scanner's ``aux_channels`` are
            still fetched and analyzed in addition to these.
        preprocess_batch : callable, optional
            Optional callback to preprocess each batch of TimeSeriesDict.

        Returns
        -------
        BrucoResult
            Object containing frequency-wise Top-N analysis results.

        Raises
        ------
        ValueError
            If `start`/`duration` are missing and cannot be inferred, if
            `fftlength` exceeds `duration`, or if `aux_data` does not cover the
            analysis span (a mapping is checked by its first series; a series
            from another iterable raises only if it is also shorter than
            `fftlength`).
        gwpy.io.registry.GetExceptionGroup
            If the target has to be fetched and every data source fails.
            An ``OSError``, ``RuntimeError`` or ``ValueError`` raised while
            fetching the target or computing its spectrum also propagates.

        """
        with _ComputePoolState(parallel) as pool_state:
            # --- 0. Infer start/duration if missing ---
            if start is None or duration is None:
                # 1. Infer from target_data
                if target_data is not None:
                    if start is None:
                        start = float(target_data.t0.value)
                    if duration is None:
                        duration = int(round(target_data.duration.value))
                # 2. Infer from aux_data (only if dict-like)
                elif isinstance(aux_data, Mapping):
                    # Check if empty (keys/len)
                    if len(aux_data) > 0:
                        try:
                            # Peek at first item
                            # TimeSeriesDict / Dict
                            first_ts = next(iter(aux_data.values()))

                            if start is None:
                                start = float(first_ts.t0.value)
                            if duration is None:
                                duration = int(round(first_ts.duration.value))
                        except (
                            StopIteration,
                            AttributeError,
                            TypeError,
                            ValueError,
                        ) as e:
                            logger.debug(
                                f"Failed to infer start/duration from aux_data: {e}"
                            )
                            pass  # infer failed

                # Final check
                if start is None or duration is None:
                    raise ValueError(
                        "Arguments 'start' and 'duration' must be provided if they cannot be inferred from 'target_data' or 'aux_data' (Dict)."
                    )

            end = start + duration
            # GWpy's GWOSC source rejects a negative thread count.
            fetch_parallel = max(1, parallel or 1)
            if fftlength > duration:
                raise ValueError(
                    f"fftlength ({fftlength}) cannot be longer than duration ({duration})."
                )

            logger.info(
                f"Starting Bruco scan at {start} for {duration}s. Batch size: {batch_size}"
            )

            # 1. Prepare Target Data & Calculate Reference Spectrum
            try:
                if target_data is not None:
                    logger.info("Using provided target data.")
                    target_ts = target_data
                else:
                    logger.info(f"Fetching target data: {self.target}")
                    target_ts = TimeSeries.get(
                        self.target, start, end, parallel=fetch_parallel
                    )

                # Calculate Target PSD reference (Internal storage is PSD)
                target_spectrum = target_ts.psd(fftlength=fftlength, overlap=overlap)

                target_frequencies = target_spectrum.frequencies.value
                target_spectrum_values = target_spectrum.value

                # Store Frequency resolution for alignment checks
                df = 1.0 / fftlength
                # Verify df matches
                if len(target_frequencies) > 1:
                    actual_df = target_frequencies[1] - target_frequencies[0]
                    if not np.isclose(df, actual_df, rtol=1e-3):
                        logger.warning(
                            f"Calculated df {df} does not match spectrum df {actual_df}"
                        )

            except _FETCH_ERRORS as e:
                logger.error(
                    f"Failed to fetch or process target channel {self.target}: "
                    f"{_describe_fetch_error(e)}"
                )
                raise

            # Initialize Result container
            resolved_block_size = _resolve_block_size(
                block_size, len(target_frequencies), top_n
            )
            metadata = {
                "start": start,
                "end": end,
                "duration": duration,
                "fftlength": fftlength,
                "overlap": overlap,
                "top_n": top_n,
                "batch_size": batch_size,
                "parallel": parallel,
                "target": self.target,
                "target_sample_rate": target_ts.sample_rate.value,
                "block_size_requested": "default"
                if block_size is None
                else str(block_size),
                "block_size": resolved_block_size,
                "n_frequency_bins": len(target_frequencies),
                "frequency_resolution": float(
                    target_frequencies[1] - target_frequencies[0]
                )
                if len(target_frequencies) > 1
                else float("nan"),
            }
            result = BrucoResult(
                target_frequencies,
                self.target,
                target_spectrum_values,
                top_n=top_n,
                metadata=metadata,
                block_size=resolved_block_size,
            )

            # 2. Processing

            # Case A: Aux data provided
            if aux_data is not None:
                # Case A-1: Dictionary-like (Everything in memory)
                if isinstance(aux_data, Mapping):
                    logger.info(
                        f"Using provided auxiliary data dict ({len(aux_data)} channels)."
                    )
                    all_aux_channels = list(aux_data.keys())
                    total_channels = len(all_aux_channels)

                    # Validation: check span overlap
                    # Only check the first channel for performance? Or checks per batch?
                    # User asked to error if span contradicts.
                    # Let's check the first one if possible.
                    if total_channels > 0:
                        first_ts = aux_data[all_aux_channels[0]]
                        # Simple check: does it cover start ~ end?
                        # allow small tolerance
                        if (
                            first_ts.t0.value > start + 0.1
                            or (first_ts.t0.value + first_ts.duration.value) < end - 0.1
                        ):
                            msg = (
                                f"Aux data TimeSeries (t0={first_ts.t0.value}, dur={first_ts.duration.value}) "
                                f"does not cover requested analysis span (start={start}, end={end})."
                            )
                            logger.error(msg)
                            raise ValueError(msg)

                    for i in range(0, total_channels, batch_size):
                        batch_keys = all_aux_channels[i : i + batch_size]
                        logger.info(
                            f"Processing data batch {i // batch_size + 1}/{(total_channels // batch_size) + 1} "
                            f"({len(batch_keys)} channels)"
                        )

                        # Slice the dict
                        batch_dict = TimeSeriesDict()
                        for k in batch_keys:
                            batch_dict[k] = aux_data[k]

                        # Apply preprocessing if callback provided
                        if preprocess_batch is not None:
                            batch_dict = preprocess_batch(batch_dict)

                        self._run_and_update_batch(
                            result,
                            target_ts,
                            batch_dict,
                            fftlength,
                            overlap,
                            parallel,
                            target_frequencies,
                            pool_state=pool_state,
                        )

                # Case A-2: Iterable/Generator (Memory efficient streaming)
                elif aux_data is not None:
                    logger.info("Using provided auxiliary data generator/iterable.")
                    batch_dict = TimeSeriesDict()
                    batch_count = 0

                    for ts in aux_data:
                        # Ensure it has a name, handle potential missing name if not TimeSeries
                        if not hasattr(ts, "name") or not ts.name:
                            logger.warning(
                                "Skipping unnamed TimeSeries in aux_data iterator."
                            )
                            continue

                        # Optional: Check span for streamed data?
                        # Might be computationally expensive to check every single one strictly,
                        # but valuable for safety.
                        if (
                            ts.t0.value > start + 0.1
                            or (ts.t0.value + ts.duration.value) < end - 0.1
                        ):
                            # Raise error if spans are inconsistent.
                            if (ts.duration.value) < fftlength:
                                raise ValueError(
                                    f"Streamed TimeSeries {ts.name} does not cover requested span."
                                )

                        batch_dict[ts.name] = ts

                        if len(batch_dict) >= batch_size:
                            batch_count += 1
                            logger.info(
                                f"Processing generator batch {batch_count} ({len(batch_dict)} channels)"
                            )

                            self._run_and_update_batch(
                                result,
                                target_ts,
                                batch_dict,
                                fftlength,
                                overlap,
                                parallel,
                                target_frequencies,
                                pool_state=pool_state,
                            )
                            batch_dict = TimeSeriesDict()  # Clear memory

                    # Process remaining
                    if len(batch_dict) > 0:
                        batch_count += 1
                        logger.info(
                            f"Processing generator batch {batch_count} ({len(batch_dict)} channels)"
                        )
                        self._run_and_update_batch(
                            result,
                            target_ts,
                            batch_dict,
                            fftlength,
                            overlap,
                            parallel,
                            target_frequencies,
                            pool_state=pool_state,
                        )

            # Case B: Fetching Loop (Execute if channels_to_scan is not empty)
            if self.channels_to_scan:
                total_channels = len(self.channels_to_scan)
                logger.info(
                    f"Starting auto-fetch for {total_channels} channels configured in Bruco."
                )

                for i in range(0, total_channels, batch_size):
                    batch_channels = self.channels_to_scan[i : i + batch_size]
                    logger.info(
                        f"Processing auto-fetch batch {i // batch_size + 1}/{(total_channels // batch_size) + 1} "
                        f"({len(batch_channels)} channels)"
                    )

                    # Fetch batch data
                    try:
                        batch_dict = TimeSeriesDict.get(
                            batch_channels,
                            start,
                            end,
                            allow_tape=True,
                            parallel=fetch_parallel,
                        )
                    except _FETCH_ERRORS as e:
                        logger.warning(
                            f"Batch fetch failed: {_describe_fetch_error(e)}. "
                            "Falling back to individual fetch."
                        )
                        batch_dict = TimeSeriesDict()
                        for ch in batch_channels:
                            try:
                                # Fetch individually
                                batch_dict[ch] = TimeSeries.get(
                                    ch, start, end, allow_tape=True
                                )
                            except _FETCH_ERRORS as ch_err:
                                logger.warning(
                                    f"Failed to fetch individual channel {ch}: "
                                    f"{_describe_fetch_error(ch_err)}"
                                )

                        if not batch_dict:
                            logger.warning(
                                "No valid channels in this batch after fallback. Skipping."
                            )
                            continue

                    # Apply preprocessing if callback provided
                    if preprocess_batch is not None:
                        batch_dict = preprocess_batch(batch_dict)

                    self._run_and_update_batch(
                        result,
                        target_ts,
                        batch_dict,
                        fftlength,
                        overlap,
                        parallel,
                        target_frequencies,
                        pool_state=pool_state,
                    )

            logger.info("Scan complete.")
            return result

    def _run_and_update_batch(
        self,
        result: BrucoResult,
        target_ts: TimeSeries,
        aux_dict: TimeSeriesDict,
        fftlength: float,
        overlap: float,
        parallel: int,
        target_frequencies: np.ndarray,
        pool_state: _ComputePoolState | None = None,
    ) -> None:
        # Calculate Coherence for batch
        # Returns list of (name, coherence_array)
        batch_results_list = self._process_batch(
            target_ts,
            aux_dict,
            fftlength,
            overlap,
            parallel,
            target_frequencies,
            pool_state,
        )

        # Unpack results
        valid_names = []
        valid_coherences = []

        for res in batch_results_list:
            if res is not None:
                name, coh = res
                valid_names.append(name)
                valid_coherences.append(coh)

        if valid_names:
            # Stack coherences -> (n_channels, n_bins)
            batch_coh_matrix = np.vstack(valid_coherences)
            result.update_batch(valid_names, batch_coh_matrix)

    def _process_batch(
        self,
        target_ts: TimeSeries,
        aux_dict: TimeSeriesDict,
        fftlength: float,
        overlap: float,
        parallel: int,
        target_frequencies: np.ndarray,
        pool_state: _ComputePoolState | None = None,
    ) -> list[tuple[str, np.ndarray] | None]:
        """Process a single batch of channels.

        Passes target_frequencies to worker to ensure alignment.
        """
        aux_list = list(aux_dict.values())
        if not aux_list:
            return []
        if parallel <= 1:
            serial_results = self._calculate_batch_coherence_fast(
                target_ts,
                aux_list,
                fftlength,
                overlap,
                target_frequencies,
            )
            _warn_failed_channels(getattr(serial_results, "failures", []))
            return serial_results

        if pool_state is None:
            with _ComputePoolState(parallel) as owned_state:
                return self._process_batch(
                    target_ts,
                    aux_dict,
                    fftlength,
                    overlap,
                    parallel,
                    target_frequencies,
                    owned_state,
                )

        chunk_size = max(1, int(np.ceil(len(aux_list) / parallel)))
        results: list[tuple[str, np.ndarray] | None] = []
        failures: list[tuple[str, str]] = []
        chunks = list(self._chunk_aux_list(aux_list, chunk_size))

        def submit_chunks(executor: ProcessPoolExecutor) -> dict[Any, Any]:
            return {
                executor.submit(
                    self._calculate_batch_coherence_fast,
                    target_ts,
                    chunk,
                    fftlength,
                    overlap,
                    target_frequencies,
                ): chunk
                for chunk in chunks
            }

        try:
            futures = submit_chunks(pool_state.get_executor())
        except BrokenProcessPool:
            # A worker died since the last batch. Run this batch on a new pool.
            pool_state.reset_broken_executor()
            futures = submit_chunks(pool_state.get_executor())
        for future in as_completed(futures):
            try:
                chunk_results = future.result()
            except (RuntimeError, ValueError, TypeError) as exc:
                if isinstance(exc, BrokenProcessPool):
                    pool_state.reset_broken_executor()
                reason = f"{type(exc).__name__}: {exc}"
                failures.extend(
                    (str(getattr(aux, "name", None)), reason) for aux in futures[future]
                )
            else:
                results.extend(chunk_results)
                failures.extend(getattr(chunk_results, "failures", []))

        _warn_failed_channels(failures)
        return results

    @staticmethod
    def _calculate_aligned_coherence(
        target: TimeSeries,
        aux: TimeSeries,
        fftlength: float,
        overlap: float,
        target_frequencies: np.ndarray,
    ) -> tuple[str, np.ndarray] | None:
        """Calculate coherence and align to target frequencies (Worker).

        Returns (channel_name, coherence_values_aligned).
        """
        try:
            # Resampling logic
            if target.sample_rate != aux.sample_rate:
                sr_target = target.sample_rate.value
                sr_aux = aux.sample_rate.value
                common_rate = min(sr_target, sr_aux)

                if sr_target > common_rate:
                    target = target.resample(common_rate * u.Hz)
                if sr_aux > common_rate:
                    aux = aux.resample(common_rate * u.Hz)

            # Crop length
            if len(target) != len(aux):
                min_len = min(len(target), len(aux))
                target = target[:min_len]
                aux = aux[:min_len]

            # Calculate Coherence
            # gwpy coherence returns a FrequencySeries
            coh = target.coherence(aux, fftlength=fftlength, overlap=overlap)
            coh_val = coh.value
            coh_freqs = coh.frequencies.value

            # Align to target_frequencies
            # If sampling rates were identical, and params identical, they should match.
            # But if aux was downsampled, coh is shorter.

            final_coh = np.zeros_like(target_frequencies, dtype=float)

            # Case 1: Identical match (most common if same SR)
            if len(coh_val) == len(target_frequencies):
                final_coh = coh_val

            # Case 2: Aux range is smaller (lower sampling rate)
            elif len(coh_val) < len(target_frequencies):
                # Assume starting at 0Hz and same df
                # Copy what we have
                n = len(coh_val)
                final_coh[:n] = coh_val
                # Leave rest as 0

            # Case 3: Aux range is larger (higher sampling rate? Should not happen due to resample logic)
            # or frequency bins slightly off.
            else:
                # Interpolate just to be safe, or slice if df matches
                # If df is same, slice.
                if (
                    len(coh_freqs) > 1
                    and len(target_frequencies) > 1
                    and np.isclose(
                        coh_freqs[1] - coh_freqs[0],
                        target_frequencies[1] - target_frequencies[0],
                    )
                ):
                    final_coh = coh_val[: len(target_frequencies)]
                else:
                    # Interpolate
                    f = interp1d(coh_freqs, coh_val, bounds_error=False, fill_value=0.0)
                    final_coh = f(target_frequencies)

            return (aux.name, final_coh)

        except (RuntimeError, ValueError, TypeError) as e:
            logger.debug(
                f"Coherence calculation failed for channel {getattr(aux, 'name', 'unknown')}: {e}"
            )
            return None

    @staticmethod
    def _chunk_aux_list(
        aux_list: list[TimeSeries],
        chunk_size: int,
    ) -> Iterable[list[TimeSeries]]:
        for idx in range(0, len(aux_list), chunk_size):
            yield aux_list[idx : idx + chunk_size]

    @staticmethod
    def _calculate_batch_coherence_fast(
        target: TimeSeries,
        aux_list: list[TimeSeries],
        fftlength: float,
        overlap: float,
        target_frequencies: np.ndarray,
    ) -> list[tuple[str, np.ndarray] | None]:
        results = _BatchResults()
        engine_cache: dict[tuple[float, int], FastCoherenceEngine] = {}
        target_cache: dict[float, TimeSeries] = {}

        for aux in aux_list:
            reasons: list[str] = []
            try:
                res = Bruco._calculate_fast_coherence(
                    target,
                    aux,
                    fftlength,
                    overlap,
                    target_frequencies,
                    engine_cache,
                    target_cache,
                    reasons,
                )
            except (RuntimeError, ValueError, TypeError) as exc:
                logger.debug(f"Calculation failed for {aux.name}: {exc}")
                reasons.append(f"{type(exc).__name__}: {exc}")
                res = None
            results.append(res)
            if res is None:
                reason = reasons[0] if reasons else "no result"
                results.failures.append((str(getattr(aux, "name", None)), reason))

        return results

    @staticmethod
    def _calculate_fast_coherence(
        target: TimeSeries,
        aux: TimeSeries,
        fftlength: float,
        overlap: float,
        target_frequencies: np.ndarray,
        engine_cache: dict[tuple[float, int], FastCoherenceEngine],
        target_cache: dict[float, TimeSeries],
        reasons: list[str] | None = None,
    ) -> tuple[str, np.ndarray] | None:
        """Return ``(name, coherence)``, or ``None`` after adding to ``reasons``."""
        try:
            sr_target = float(target.sample_rate.value)
            sr_aux = float(aux.sample_rate.value)
            if np.isclose(sr_target, sr_aux):
                common_rate = sr_target
                target_rs = target
                aux_rs = aux
            else:
                common_rate = min(sr_target, sr_aux)
                if sr_target > common_rate:
                    target_rs = target_cache.get(common_rate)
                    if target_rs is None:
                        target_rs = target.resample(common_rate * u.Hz)
                        target_cache[common_rate] = target_rs
                else:
                    target_rs = target

                if sr_aux > common_rate:
                    aux_rs = aux.resample(common_rate * u.Hz)
                else:
                    aux_rs = aux

            min_len = min(len(target_rs), len(aux_rs))
            if min_len <= 0:
                if reasons is not None:
                    reasons.append("no samples to compare")
                return None
            if len(target_rs) != min_len:
                target_rs = target_rs[:min_len]
            if len(aux_rs) != min_len:
                aux_rs = aux_rs[:min_len]

            cache_key = (float(common_rate), int(min_len))
            engine = engine_cache.get(cache_key)
            if engine is None:
                engine = FastCoherenceEngine(target_rs, fftlength, overlap)
                engine_cache[cache_key] = engine

            coh_val = engine.compute_coherence(aux_rs)
            final_coh = np.zeros_like(target_frequencies, dtype=float)

            if len(coh_val) == len(target_frequencies):
                final_coh = coh_val
            elif len(coh_val) < len(target_frequencies):
                final_coh[: len(coh_val)] = coh_val
            else:
                engine_freqs = engine.frequencies
                if (
                    len(engine_freqs) > 1
                    and len(target_frequencies) > 1
                    and np.isclose(
                        engine_freqs[1] - engine_freqs[0],
                        target_frequencies[1] - target_frequencies[0],
                    )
                ):
                    final_coh = coh_val[: len(target_frequencies)]
                else:
                    interp = interp1d(
                        engine_freqs, coh_val, bounds_error=False, fill_value=0.0
                    )
                    final_coh = interp(target_frequencies)

            return (aux.name, final_coh)
        except (RuntimeError, ValueError, TypeError) as e:
            logger.debug(
                f"Coherence calculation (fast engine) failed for channel {getattr(aux, 'name', 'unknown')}: {e}"
            )
            if reasons is not None:
                reasons.append(f"{type(e).__name__}: {e}")
            return None

    @staticmethod
    def _calculate_pair_coherence(
        target: TimeSeries,
        aux: TimeSeries,
        fftlength: float,
        overlap: float,
    ) -> BrucoPairSummary:
        """Summarize coherence for a single target-auxiliary pair."""
        coh = target.coherence(aux, fftlength=fftlength, overlap=overlap)
        coh_val = coh.value
        coh_freqs = coh.frequencies.value
        if len(coh_val) == 0:
            return {"channel": aux.name, "max_coherence": 0.0, "freq_at_max": 0.0}
        idx = int(np.argmax(coh_val))
        return {
            "channel": aux.name,
            "max_coherence": float(coh_val[idx]),
            "freq_at_max": float(coh_freqs[idx]),
        }
