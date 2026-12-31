"""gwexpy.statistics.rayleigh_test - Rayleigh statistic test p-values."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

try:
    import scipy  # noqa: F401
except ImportError as _exc:
    raise ImportError(
        "scipy is required for gwexpy.statistics. Install with: pip install scipy"
    ) from _exc

from ..spectrogram import Spectrogram
from ..spectrogram.provenance import analysis_provenance
from ._common import UniformRandomSource, warn_at_user_call
from ._monte_carlo import two_sided_rank_pvalue

if TYPE_CHECKING:
    pass


def rayleigh_pvalue(
    rayleigh_spec: Spectrogram,
    n_samples: int,
    n_monte_carlo: int = 1000,
    *,
    nfft: int | None = None,
    rng: UniformRandomSource | None = None,
    seed: int | None = None,
) -> Spectrogram:
    """Convert Rayleigh statistic spectrogram to p-value spectrogram.

    Rayleigh statistic is around 1 for Gaussian noise.

    Parameters
    ----------
    rayleigh_spec : Spectrogram
        The output of TimeSeries.rayleigh_spectrogram().
    n_samples : int
        Number of segments used to compute the Rayleigh statistic. Must be
        at least 2; a smaller value cannot produce a meaningful sample
        coefficient of variation and raises `ValueError`.
    n_monte_carlo : int, default=1000
        Number of trials for background distribution.
    nfft : int, optional
        FFT length in samples used to compute ``rayleigh_spec``. Only its
        parity is used, to decide whether the last frequency bin is the
        Nyquist bin (see Notes). Assumes ``rayleigh_spec`` spans the full
        one-sided FFT output; pass ``None`` for a frequency-restricted
        spectrogram, in which case only the DC bin is masked.
    rng : numpy.random.Generator, optional
        Generator for the Monte Carlo null; takes priority over `seed` when both
        are given and bypasses the simulated-null cache.
    seed : int, optional
        Seed for the null Generator; used only when `rng` is absent and
        bypasses that cache. Without either, misses draw from NumPy's legacy
        global RNG (prior draws matter); hits reuse the null without draws.

    Returns
    -------
    Spectrogram (p-values)
        ``n_monte_carlo`` (and ``seed`` or ``rng_provided``/``seed_unused``,
        as applicable) are attached as attributes on the returned instance
        for provenance. These are one-off analysis attributes local to this
        instance, not persisted metadata: they do not survive `.copy()`,
        slicing, arithmetic, or serialization.

    Notes
    -----
    The null distribution is simulated from Exp(1) *power* samples, matching
    the power-based statistic that `TimeSeries.rayleigh_spectrogram()`
    reports. Through v0.1.11 it was simulated from Rayleigh *amplitude*
    samples instead; the mismatched distribution shape made the reported
    p-values systematically miscalibrated by an amount that depended on the
    ``stride``/``fftlength`` ratio. Fixed in v0.1.12 (#506); this changed
    the function's numeric output.

    ``n_samples`` must be the number of periodogram segments GWpy actually
    averaged per column, which is *not* ``dt * df`` whenever the segments
    overlap. Prefer `TimeSeries.rayleigh_test()`, which derives it from the
    `fftlength`/`stride`/`overlap` actually used; a wrong ``n_samples``
    silently mis-scales every p-value.

    The DC bin and, when ``nfft`` is even, the Nyquist bin are reported as
    NaN. A real-valued input's DC and Nyquist FFT coefficients are purely
    real, so their power follows chi2_1 rather than Exp(1) and the null
    above does not apply to them -- comparing against it anyway fires on
    pure Gaussian noise about 77% of the time at nominal ``alpha=0.05``
    (n=64). An odd ``nfft`` has no exact Nyquist bin: its last one-sided bin
    is an ordinary interior bin and is *not* masked. Recovering detection
    power at these bins with a chi2_1 null is tracked separately.

    The p-value is two-sided and doubles the smaller one-sided tail:
    ``p = min(1, 2 * (min(r_upper, r_lower) + 1) / (N + 1))`` with
    ``N = n_monte_carlo``, ``r_upper`` the number of simulated statistics
    ``>=`` the observed one and ``r_lower`` the number ``<=`` it. Counting
    the observed statistic among ``N + 1`` exchangeable values keeps the
    test size at or below the nominal level; the smallest reportable value
    is ``2 / (N + 1)``, so ``p < 0.001`` requires ``n_monte_carlo >= 2000``.
    Through v0.2.9 the estimate was ``2 * min(r_upper, r_lower) / N``, which
    could return exactly 0 (#507).

    """
    _validate_n_samples(n_samples)

    if rng is not None and seed is not None:
        warn_at_user_call(
            "rayleigh_pvalue: both rng and seed were given; seed is "
            "ignored because rng takes priority",
            UserWarning,
        )

    # 1. Get background distribution of Rayleigh statistic for n_samples
    dist = _get_rayleigh_stat_null_distribution(
        n_samples, n_monte_carlo, rng=rng, seed=seed
    )

    # 2. Compute p-values (both-sided)
    # R is concentrated around 1.
    # Small p-value means R is significantly different from 1.

    r_vals = rayleigh_spec.value

    # Double the smaller one-sided tail, ranking the observed statistic among
    # the N + 1 exchangeable values (#507). The minimum is 2/(N+1), never 0.
    p_vals = two_sided_rank_pvalue(dist, r_vals)

    # A real-input FFT's DC and (for an even nfft) Nyquist coefficients are
    # purely real, so their power follows chi2_1, not the Exp(1) the null
    # above is built from. Report NaN for those bins so they are excluded
    # from downstream vetoes, following the same convention as the
    # non-finite handling below (#506). Identified structurally, as in
    # student_t_indicator (#465): index 0 is DC whenever the spectrogram
    # starts at f=0, and for an even nfft the one-sided output ends exactly
    # at the Nyquist bin. An odd nfft has no exact Nyquist bin -- its last
    # bin is an ordinary interior bin, so masking it would throw away a
    # valid measurement.
    real_only = np.zeros(p_vals.shape[1], dtype=bool)
    has_dc = float(rayleigh_spec.f0.value) == 0.0
    has_nyquist = nfft is not None and nfft % 2 == 0
    if has_dc:
        real_only[0] = True
    if has_nyquist:
        real_only[-1] = True
    if np.any(real_only):
        which = " and ".join(
            [n for n, f in (("DC", has_dc), ("Nyquist", has_nyquist)) if f]
        )
        warn_at_user_call(
            f"rayleigh_pvalue: {which} bin(s) set to NaN p-value (excluded "
            "from veto) because their power follows chi2_1, not the Exp(1) "
            "used for the null distribution",
            RuntimeWarning,
        )
        p_vals[:, real_only] = np.nan

    # A non-finite Rayleigh statistic sorts to the end of `dist`, so
    # searchsorted would make min(upper, lower)=0 -> p=0.0, i.e. a false
    # maximal-significance detection that triggers a spurious veto in
    # to_segments. Report NaN for those bins instead (issue #459 / S6).
    nonfinite = ~np.isfinite(r_vals)
    if np.any(nonfinite):
        n_bad = int(np.count_nonzero(nonfinite))
        warn_at_user_call(
            f"rayleigh_pvalue: {n_bad} non-finite Rayleigh statistic value(s) "
            "set to NaN p-value (excluded from veto) instead of a false p=0",
            RuntimeWarning,
        )
        p_vals[nonfinite] = np.nan

    result = Spectrogram(
        p_vals,
        times=rayleigh_spec.times,
        frequencies=rayleigh_spec.frequencies,
        unit="",
        name=f"p-value({rayleigh_spec.name})",
    )
    result.provenance = analysis_provenance(
        "rayleigh_pvalue",
        {"n_samples": n_samples, "n_monte_carlo": n_monte_carlo, "nfft": nfft},
        seed=seed,
        rng_provided=rng is not None,
        seed_unused=rng is not None and seed is not None,
    )
    result.n_monte_carlo = n_monte_carlo
    if rng is not None:
        result.rng_provided = True
        if seed is not None:
            result.seed_unused = True
    elif seed is not None:
        result.seed = seed
    return result


_RAYLEIGH_STAT_CACHE: dict[tuple[int, int], np.ndarray] = {}
_RAYLEIGH_STAT_CACHE_LOCK = threading.Lock()


def _validate_n_samples(n: int) -> None:
    """Reject segment counts too small for a sample coefficient of variation.

    The Rayleigh statistic is ``std(P)/mean(P)`` over `n` periodogram
    segments, so it needs at least two: `n == 1` gives ``std == 0`` for every
    trial, i.e. a degenerate all-zero null against which every observed
    statistic scores ``p == 0``, and `n <= 0` makes ``np.std``/``np.mean``
    return NaN, i.e. an all-NaN null with the same effect. Both are silent
    without this guard (#459, #506).
    """
    if n < 2:
        raise ValueError(f"n_samples must be >= 2 for a Rayleigh statistic, got {n}")


def _simulate_rayleigh_null(
    n: int, n_trials: int, draw_uniform: Callable[[int], np.ndarray]
) -> np.ndarray:
    """Draw `n_trials` Rayleigh statistics, each from `n` Exp(1) power samples.

    The statistic GWpy's ``rayleigh_spectrogram()`` reports is the sample
    coefficient of variation ``std(P)/mean(P)`` of `n` single-periodogram
    *power* estimates (GWpy calls `welch` with ``nperseg == segmentlength``,
    so each `P` is one periodogram, not a Welch average). Under Gaussian
    noise an interior one-sided periodogram bin is exponentially
    distributed, so the null is drawn from Exp(1) by inverse transform.

    Before #506 this drew Rayleigh-distributed *amplitude* samples
    (``sqrt(-2 log u)``) and divided by ``sqrt((4-pi)/pi)``, the Rayleigh
    distribution's population CV -- a different distribution shape from the
    statistic it was compared against. Exp(1) has population CV 1, so no
    normalizing constant is needed here.

    `draw_uniform(size)` must return `size` uniform(0, 1) samples -- either a
    `numpy.random.Generator.random` bound method or the legacy
    `numpy.random.random` global-state function, so the caller controls
    whether draws come from an explicit Generator or the seedable global
    state.
    """
    _validate_n_samples(n)
    null_stats = np.zeros(n_trials)

    for i in range(n_trials):
        # Exp(1) samples; floor the uniform draw away from 0 so log(0)=-inf
        # cannot inject an Inf into the null distribution (#459). The clip's
        # effect changed magnitude with #506: -log(tiny) ~= 708 is now the
        # most extreme value it admits, where the previous amplitude form
        # gave sqrt(2 * 708) ~= 37.6. P(u == 0) = 2**-53 either way, so this
        # bound is unreachable in practice.
        u = np.clip(draw_uniform(n), np.finfo(float).tiny, 1.0)
        x = -np.log(u)
        # Rayleigh statistic R: sample CV. np.std's ddof=0 matches the
        # ndarray.std() that GWpy uses to compute the observed statistic.
        null_stats[i] = np.std(x) / np.mean(x)

    return np.sort(null_stats)


def _get_rayleigh_stat_null_distribution(
    n: int,
    n_trials: int = 1000,
    *,
    rng: UniformRandomSource | None = None,
    seed: int | None = None,
) -> np.ndarray:
    """Generate the null distribution of the Rayleigh statistic for `n` segments.

    Reproducibility contract (#464):

    - Neither `rng` nor `seed`: backward-compatible non-deterministic
      behavior, drawn from the legacy global `numpy.random` state (so
      `numpy.random.seed(...)` still controls it, as it always has) and
      cached by `(n, n_trials)` for reuse across calls (cache population is
      serialized, so this path is thread-safe).
    - `seed=`: reproducible across calls with the same `(n, n_trials, seed)`,
      via a dedicated `numpy.random.Generator` independent of the legacy
      global state.
    - `rng=`: follows the given Generator's own state (not reproducible by
      itself unless the caller seeds and re-supplies the Generator).
    - Both given: `rng` is used and `seed` is ignored.

    Passing either `rng` or `seed` bypasses the shared cache -- a
    cached-by-`(n, n_trials)` entry could otherwise silently hand back a
    distribution drawn under a different (or no) seed than the one just
    requested.
    """
    # Entry-point guards: too few segments give a degenerate null (see
    # _validate_n_samples); an empty trial set (n_trials<=0) makes the later
    # len(dist) division a silent 0/0 -> all-NaN p-values (issue #459).
    _validate_n_samples(n)
    if n_trials <= 0:
        raise ValueError(f"n_monte_carlo must be >= 1, got {n_trials}")

    if rng is not None or seed is not None:
        effective_rng = rng if rng is not None else np.random.default_rng(seed)
        return _simulate_rayleigh_null(n, n_trials, effective_rng.random)

    # Key the cache by (n, n_trials): keying by n alone silently returns a
    # low-resolution distribution when a later caller requests more trials.
    key = (n, n_trials)
    with _RAYLEIGH_STAT_CACHE_LOCK:
        if key not in _RAYLEIGH_STAT_CACHE:
            # Legacy global state, not a fresh Generator: preserves the
            # pre-#464 contract that `numpy.random.seed(...)` controls the
            # no-args path.
            _RAYLEIGH_STAT_CACHE[key] = _simulate_rayleigh_null(
                n, n_trials, np.random.random
            )
        return _RAYLEIGH_STAT_CACHE[key]
