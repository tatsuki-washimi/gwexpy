"""Reproducible numerical examples for "Fourier Transform and Spectral Conventions".

This script is the single source of every number and figure quoted in
``docs_redesign/explanation/spectral_conventions.md``.  Run it from a working
folder::

    python spectral_conventions_examples.py            # print the numbers
    python spectral_conventions_examples.py --figures out_dir  # also write PNGs

Inputs (all fixed, so the output is deterministic):

* sampling frequency ``FS = 1024 Hz``;
* sinusoid ``x(t) = A sin(2 pi f0 t)`` with ``A = 2 V``, ``f0 = 100 Hz``
  (an exact FFT bin for every record length used below);
* white noise from ``numpy.random.default_rng(SEED)`` with ``SEED = 953`` and
  standard deviation ``1 V``;
* damped oscillation ``x(t) = A exp(-t/tau) sin(2 pi f0 t)`` for ``t >= 0``
  with ``A = 1 V``, ``f0 = 50 Hz`` and ``tau = 0.1 s``.

APIs used: :meth:`gwexpy.timeseries.TimeSeries.fft` (``mode="gwpy"`` and
``mode="transient"``), ``TimeSeries.asd`` / ``TimeSeries.psd``,
:func:`scipy.signal.welch` and :func:`numpy.fft.rfft`.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from scipy import signal as sps

from gwexpy.timeseries import TimeSeries

FS = 1024.0
DT = 1.0 / FS
SEED = 953

SINE_A = 2.0
SINE_F0 = 100.0
NOISE_SIGMA = 1.0
DAMP_A = 1.0
DAMP_F0 = 50.0
DAMP_TAU = 0.1


# --------------------------------------------------------------------------
# Signals
# --------------------------------------------------------------------------
def make_sine(duration: float) -> np.ndarray:
    """Generate a stationary 100 Hz sinusoid."""
    t = np.arange(int(round(duration * FS))) * DT
    return SINE_A * np.sin(2 * np.pi * SINE_F0 * t)


def make_white(duration: float) -> np.ndarray:
    """Generate seeded Gaussian white noise."""
    rng = np.random.default_rng(SEED)
    return rng.normal(0.0, NOISE_SIGMA, int(round(duration * FS)))


def make_damped(duration: float, tau: float = DAMP_TAU) -> np.ndarray:
    """Generate a damped 50 Hz sinusoid."""
    t = np.arange(int(round(duration * FS))) * DT
    return DAMP_A * np.exp(-t / tau) * np.sin(2 * np.pi * DAMP_F0 * t)


def _ts(x: np.ndarray, **kw) -> TimeSeries:
    return TimeSeries(x, sample_rate=FS, unit="V", **kw)


# --------------------------------------------------------------------------
# Normalisations written out explicitly (Section "Spectral quantities")
# --------------------------------------------------------------------------
def window_constants(w: np.ndarray) -> dict:
    """Coherent gain, noise power gain and ENBW (in bins) of a window."""
    n = len(w)
    cg = w.sum() / n
    s2 = (w**2).sum() / n
    return {"cg": cg, "s2": s2, "enbw_bins": s2 / cg**2}


def peak_amplitude_spectrum(x: np.ndarray, window: str = "boxcar") -> np.ndarray:
    """One-sided peak amplitude spectrum, coherent-gain corrected [V]."""
    w = sps.get_window(window, len(x), fftbins=True)
    c = np.fft.rfft(x * w) / w.sum()
    c[1:] *= 2.0
    if len(x) % 2 == 0:
        c[-1] /= 2.0  # Nyquist bin is not doubled
    return np.abs(c)


def asd_single_segment(x: np.ndarray, window: str = "boxcar") -> np.ndarray:
    """One-sided ASD of a single segment, no detrend [V/sqrt(Hz)]."""
    _, p = sps.welch(
        x,
        fs=FS,
        window=window,
        nperseg=len(x),
        noverlap=0,
        detrend=False,
        scaling="density",
    )
    return np.sqrt(p)


def rms_spectrum_single_segment(x: np.ndarray, window: str = "boxcar") -> np.ndarray:
    """SciPy ``scaling="spectrum"`` amplitude: sqrt of the power spectrum [V rms]."""
    _, p = sps.welch(
        x,
        fs=FS,
        window=window,
        nperseg=len(x),
        noverlap=0,
        detrend=False,
        scaling="spectrum",
    )
    return np.sqrt(p)


# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------
def sine_experiment() -> dict:
    """Compare peak amplitude spectrum and ASD of a stationary sinusoid."""
    out = {}
    for T in (2.0, 8.0):
        x = make_sine(T)
        k = int(round(SINE_F0 * T))
        row = {
            "df": 1.0 / T,
            "gwpy_fft_peak": float(np.abs(_ts(x).fft().value[k])),
            "asd_rect_peak": float(
                np.asarray(
                    _ts(x).asd(fftlength=T, window="boxcar", method="welch").value
                )[k]
            ),
            "asd_rect_peak_formula": SINE_A * math.sqrt(T / 2.0),
            "peak_amp_hann_corrected": float(peak_amplitude_spectrum(x, "hann")[k]),
            "peak_amp_hann_uncorrected": float(
                np.abs(np.fft.rfft(x * sps.get_window("hann", len(x))))[k] * 2 / len(x)
            ),
            "rms_spectrum_rect": float(rms_spectrum_single_segment(x, "boxcar")[k]),
            "rms_spectrum_hann": float(rms_spectrum_single_segment(x, "hann")[k]),
            "asd_hann_peak": float(asd_single_segment(x, "hann")[k]),
        }
        out[T] = row
    return out


def noise_experiment() -> dict:
    """Compare peak amplitude spectrum and ASD of white noise across durations."""
    out = {}
    for T in (2.0, 8.0, 32.0):
        x = make_white(T)
        n = len(x)
        amp = peak_amplitude_spectrum(x, "boxcar")[1:-1]
        asd = np.asarray(
            _ts(x).asd(fftlength=T, window="boxcar", method="welch").value
        )[1:-1]
        out[T] = {
            "df": 1.0 / T,
            "amp_median": float(np.median(amp)),
            "amp_rms": float(np.sqrt(np.mean(amp**2))),
            "amp_rms_formula": 2 * NOISE_SIGMA / math.sqrt(n),
            "asd_rms_over_bins": float(np.sqrt(np.mean(asd**2))),
            "asd_formula": math.sqrt(2 * NOISE_SIGMA**2 / FS),
            "bin_rms_over_bins": float(np.sqrt(np.mean(asd**2)) * math.sqrt(1 / T)),
            "std": float(np.std(x)),
        }
    return out


def enbw_experiment() -> dict:
    """Bin width df versus ENBW, white noise and line (Welch, 50 % overlap)."""
    T_seg = 4.0
    n = int(T_seg * FS)
    x_noise = make_white(256.0)
    x_line = make_sine(256.0)
    out = {}
    for window in ("boxcar", "hann", "flattop"):
        w = sps.get_window(window, n, fftbins=True)
        wc = window_constants(w)
        kw = dict(fs=FS, window=window, nperseg=n, noverlap=n // 2, detrend=False)
        _, p_den = sps.welch(x_noise, scaling="density", **kw)
        _, p_spec = sps.welch(x_noise, scaling="spectrum", **kw)
        ratio = float(
            np.sqrt(np.mean(p_spec[2:-2]) / np.mean(p_den[2:-2]))
        )  # sqrt(spectrum / density) averaged over bins
        df = 1.0 / T_seg
        _, ls = sps.welch(x_line, scaling="spectrum", **kw)
        _, ld = sps.welch(x_line, scaling="density", **kw)
        k = int(round(SINE_F0 / df))
        # integrate the line over a few bins: power spectrum sums, PSD integrates
        sl = slice(k - 6, k + 7)
        out[window] = {
            "cg": wc["cg"],
            "enbw_bins": wc["enbw_bins"],
            "enbw_hz": wc["enbw_bins"] * df,
            "sqrt_enbw_over_sqrt_df": math.sqrt(wc["enbw_bins"]),
            "measured_noise_ratio_over_sqrt_df": ratio / math.sqrt(df),
            "line_peak_spectrum_scaling": float(np.sqrt(ls[k])),
            "line_peak_density_times_sqrt_enbw": float(
                np.sqrt(ld[k] * wc["enbw_bins"] * df)
            ),
            "line_peak_density_times_sqrt_df": float(np.sqrt(ld[k] * df)),
            "line_power_sum_spectrum": float(ls[sl].sum()),
            "line_power_int_density": float(ld[sl].sum() * df),
        }
    return out


def averaging_experiment() -> dict:
    """Mean-power, amplitude-mean and median averaging of white noise."""
    n = int(1.0 * FS)
    x = make_white(1024.0)
    w = sps.get_window("hann", n)
    step = n // 2
    segs = np.array([x[i : i + n] * w for i in range(0, len(x) - n + 1, step)])
    scale = math.sqrt(2.0 * DT / (w**2).sum())
    mod = np.abs(np.fft.rfft(segs, axis=1))[:, 2:-2] * scale
    truth = math.sqrt(2 * NOISE_SIGMA**2 / FS)
    asd_power = np.sqrt(np.mean(mod**2, axis=0)).mean()
    asd_amp = np.mean(mod, axis=0).mean()
    asd_med = np.median(mod, axis=0).mean()
    gw_median = float(
        np.mean(
            np.asarray(
                _ts(x)
                .asd(fftlength=1.0, overlap=0.5, window="hann", method="median")
                .value
            )[2:-2]
        )
    )
    gw_mean = float(
        np.mean(
            np.asarray(
                _ts(x)
                .asd(fftlength=1.0, overlap=0.5, window="hann", method="welch")
                .value
            )[2:-2]
        )
    )
    return {
        "n_segments": int(len(segs)),
        "truth": truth,
        "power_mean_sqrt_over_truth": float(asd_power / truth),
        "amplitude_mean_over_truth": float(asd_amp / truth),
        "raw_median_over_truth": float(asd_med / truth),
        "expected_amplitude_mean": math.sqrt(math.pi) / 2,
        "expected_raw_median": math.sqrt(math.log(2)),
        "gwpy_welch_over_truth": gw_mean / truth,
        "gwpy_median_over_truth": gw_median / truth,
    }


def transient_experiment() -> dict:
    """Zero padding versus a physically longer signal (transient mode)."""
    L = 1.0
    x = make_damped(L)
    out = {"padding": {}, "tau": {}}
    ts = _ts(x)
    for T in (1.0, 4.0, 16.0):
        pad = int(round((T - L) * FS))
        fs_t = ts.fft(mode="transient", pad_right=pad)
        n = len(fs_t.value) - 1
        assert n * 2 == int(round(T * FS))
        v = np.asarray(fs_t.value)
        # Locate the maximum near f0 to avoid assuming bin alignment
        j = int(np.argmax(np.abs(v)))
        gw = _ts(np.pad(x, (0, pad))).fft(mode="gwpy")
        diff = np.abs(np.asarray(gw.value) - v)
        out["padding"][T] = {
            "df": 1.0 / T,
            "peak_abs": float(np.abs(v[j])),
            "peak_freq": float(np.asarray(fs_t.frequencies.value)[j]),
            "peak_times_T_over_2": float(np.abs(v[j]) * T / 2.0),
            "peak_formula_A_tau_over_T": DAMP_A * DAMP_TAU / T,
            "max_diff_vs_gwpy_mode_excluding_nyquist": float(diff[:-1].max()),
            "nyquist_ratio_gwpy_over_transient": float(
                np.abs(gw.value[-1]) / np.abs(v[-1]) if abs(v[-1]) > 0 else np.nan
            ),
            "parseval_two_sided": None,
        }
        # Parseval for the transient (energy) quantity X(f) = (T/2) c_k
        N = int(round(T * FS))
        full = np.pad(x, (0, pad))
        big = np.fft.fft(full) * DT  # approximates continuous FT [V s = V/Hz]
        energy_t = float(np.sum(full**2) * DT)
        energy_f = float(np.sum(np.abs(big) ** 2) * (1.0 / T))
        out["padding"][T]["energy_time"] = energy_t
        out["padding"][T]["energy_freq"] = energy_f
        # Check (T/2) * c_k recovers X(f) for interior bins
        rec = np.abs(v[1:-1]) * T / 2.0
        ref = np.abs(big[1 : N // 2])
        out["padding"][T]["reconstruction_max_rel_err"] = float(
            np.max(np.abs(rec - ref) / (np.abs(ref) + 1e-30))
        )
        out["padding"][T].pop("parseval_two_sided")
    # Physically longer signal on a fixed 16 s analysis interval
    T = 16.0
    for tau in (0.1, 0.2, 0.4):
        xx = make_damped(T, tau=tau)
        v = np.abs(_ts(xx).fft(mode="transient").value)
        out["tau"][tau] = {
            "peak_abs": float(v.max()),
            "peak_formula_A_tau_over_T": DAMP_A * tau / T,
        }
    # Phase / time origin and metadata independence
    t0_a = _ts(make_damped(1.0)).fft(mode="transient")
    t0_b = TimeSeries(make_damped(1.0), sample_rate=FS, unit="V", t0=1_000_000_000).fft(
        mode="transient"
    )
    out["epoch_independent"] = bool(np.array_equal(t0_a.value, t0_b.value))
    # Delayed copy: phase shifts by -2 pi f tau_d relative to first sample
    xd = np.roll(make_damped(1.0), 0)
    delay = 16  # samples
    xs = np.concatenate([np.zeros(delay), xd[:-delay]])
    ca = np.asarray(_ts(xd).fft(mode="transient").value)
    cb = np.asarray(_ts(xs).fft(mode="transient").value)
    j = int(np.argmax(np.abs(ca)))
    f = float(np.asarray(_ts(xd).fft(mode="transient").frequencies.value)[j])
    out["phase_shift_measured"] = float(np.angle(cb[j] / ca[j]))
    out["phase_shift_expected"] = float(np.angle(np.exp(-2j * np.pi * f * delay * DT)))
    # Cosine with phase phi: coefficient angle equals phi
    t = np.arange(1024) * DT
    phi = 0.7
    cc = _ts(1.5 * np.cos(2 * np.pi * 100.0 * t + phi)).fft(mode="transient").value
    out["cos_phase"] = {
        "amp": float(np.abs(cc[100])),
        "angle": float(np.angle(cc[100])),
        "phi": phi,
    }
    # Round trip, odd and even length, and Nyquist handling
    rng = np.random.default_rng(SEED)
    res = {}
    for n in (1000, 1001):
        xr = rng.normal(size=n)
        back = _ts(xr).fft(mode="transient").ifft().value
        res[n] = float(np.max(np.abs(back - xr)))
    xn = np.cos(np.pi * np.arange(8))  # pure Nyquist tone, +1,-1,...
    fn = _ts(xn).fft(mode="transient")
    res["nyquist_amp_transient"] = float(np.abs(fn.value[-1]))
    res["nyquist_amp_gwpy"] = float(np.abs(_ts(xn).fft(mode="gwpy").value[-1]))
    res["nyquist_roundtrip_amp"] = float(np.max(np.abs(fn.ifft().value)))
    res["nyquist_roundtrip_max_abs_error"] = float(np.max(np.abs(fn.ifft().value - xn)))
    # Padded round trip is restored to the original length
    pad = 3000
    ts = _ts(make_damped(1.0))
    fp = ts.fft(mode="transient", pad_right=pad)
    back = fp.ifft()
    res["padded_roundtrip_len"] = [len(ts), len(back)]
    res["padded_roundtrip_err"] = float(np.max(np.abs(back.value - ts.value)))
    out["roundtrip"] = res
    return out


def zero_padding_experiment() -> dict:
    """Zero-pad a stationary record and check which normalizations survive."""
    L, T = 2.0, 8.0  # record and padded lengths [s]
    nfft = int(T * FS)
    out = {}
    x = make_sine(L)
    k = int(round(SINE_F0 * T))
    out["sine_gwpy_fft_nfft_peak"] = float(np.abs(_ts(x).fft(nfft=nfft).value[k]))
    w = np.ones(len(x))
    c = np.fft.rfft(x, n=nfft)[k] * 2.0 / w.sum()
    out["sine_sum_w_normalised_peak"] = float(np.abs(c))
    _, p = sps.welch(
        x,
        fs=FS,
        window="boxcar",
        nperseg=len(x),
        nfft=nfft,
        noverlap=0,
        detrend=False,
        scaling="density",
    )
    out["sine_asd_peak_padded"] = float(np.sqrt(p[k]))
    out["sine_asd_peak_formula_L"] = SINE_A * math.sqrt(L / 2.0)
    xn = make_white(L)
    _, pn = sps.welch(
        xn,
        fs=FS,
        window="boxcar",
        nperseg=len(xn),
        nfft=nfft,
        noverlap=0,
        detrend=False,
        scaling="density",
    )
    out["noise_asd_level_padded"] = float(np.sqrt(np.mean(pn[2:-2])))
    out["noise_asd_level_formula"] = math.sqrt(2 * NOISE_SIGMA**2 / FS)
    out["df_padded"] = 1.0 / T
    out["resolving_width_hz"] = 1.0 / L
    return out


def parseval_experiment() -> dict:
    """Integrated PSD versus mean square and variance."""
    out = {}
    x = make_white(8.0) + 3.0  # 3 V offset
    n = len(x)
    # single rectangular segment, no detrend: sum(S df) == mean(x**2) exactly
    f, p = sps.welch(
        x,
        fs=FS,
        window="boxcar",
        nperseg=n,
        noverlap=0,
        detrend=False,
        scaling="density",
    )
    df = f[1] - f[0]
    out["rect_nodetrend_integral"] = float(p.sum() * df)
    out["mean_square"] = float(np.mean(x**2))
    out["variance"] = float(np.var(x))
    # default detrend="constant": integral is the variance
    f, p = sps.welch(
        x,
        fs=FS,
        window="boxcar",
        nperseg=n,
        noverlap=0,
        detrend="constant",
        scaling="density",
    )
    out["rect_constant_detrend_integral"] = float(p.sum() * df)
    # Hann + 50 % overlap Welch: integral approximates the variance
    f, p = sps.welch(
        x,
        fs=FS,
        window="hann",
        nperseg=int(2 * FS),
        noverlap=int(FS),
        detrend="constant",
        scaling="density",
    )
    out["hann_welch_integral"] = float(p.sum() * (f[1] - f[0]))
    # BRMS of a 100 Hz line (A = 2 V, RMS sqrt(2)) plus unit white noise
    xs = make_sine(64.0) + make_white(64.0)
    f, p = sps.welch(
        xs,
        fs=FS,
        window="hann",
        nperseg=int(4 * FS),
        noverlap=int(2 * FS),
        detrend="constant",
        scaling="density",
    )
    band = (f >= 90) & (f <= 110)
    out["brms_band_90_110"] = float(math.sqrt(p[band].sum() * (f[1] - f[0])))
    out["brms_expected"] = float(
        math.sqrt(SINE_A**2 / 2 + 2 * NOISE_SIGMA**2 / FS * 20.0)
    )
    return out


def csd_transfer_experiment() -> dict:
    """Argument order and phase sign of csd and transfer_function."""
    delay = 8  # samples
    gain = 0.5
    x = make_white(64.0)
    y = gain * np.roll(x, delay)  # circular delay, so the relation is exact
    tx, ty = _ts(x), _ts(y)
    f0 = 100.0
    k = int(round(f0 * 1.0))
    csd_xy = np.asarray(tx.csd(ty, fftlength=1.0, overlap=0.5, window="hann").value)[k]
    csd_yx = np.asarray(ty.csd(tx, fftlength=1.0, overlap=0.5, window="hann").value)[k]
    tf = np.asarray(
        tx.transfer_function(ty, fftlength=1.0, overlap=0.5, window="hann").value
    )[k]
    expected = float(np.angle(np.exp(-2j * np.pi * f0 * delay * DT)))
    return {
        "expected_phase": expected,
        "csd_xy_phase": float(np.angle(csd_xy)),
        "csd_yx_phase": float(np.angle(csd_yx)),
        "tf_phase": float(np.angle(tf)),
        "tf_abs": float(np.abs(tf)),
        "psd_x_unit_check": str(tx.psd(fftlength=1.0).unit),
    }


def collect() -> dict:
    """Run all numerical experiments and return a nested summary dict."""
    return {
        "sine": sine_experiment(),
        "noise": noise_experiment(),
        "enbw": enbw_experiment(),
        "averaging": averaging_experiment(),
        "zero_padding": zero_padding_experiment(),
        "parseval": parseval_experiment(),
        "csd_transfer": csd_transfer_experiment(),
        "transient": transient_experiment(),
    }


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def make_figures(outdir: Path) -> list[Path]:
    """Generate all four quantitative PNG figures in ``outdir``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    written = []
    colors = {2.0: "C0", 8.0: "C1", 32.0: "C2"}

    # Figure 1: sinusoid
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    for T in (2.0, 8.0):
        x = make_sine(T)
        f = np.fft.rfftfreq(len(x), DT)
        ax[0].plot(f, peak_amplitude_spectrum(x), color=colors[T], label=f"T = {T:g} s")
        ax[1].plot(f, asd_single_segment(x), color=colors[T], label=f"T = {T:g} s")
    ax[0].set_ylabel("Peak amplitude spectrum [V]")
    ax[1].set_ylabel(r"ASD [V/$\sqrt{\mathrm{Hz}}$]")
    for a in ax:
        a.set_xlim(90, 110)
        a.set_xlabel("Frequency [Hz]")
        a.grid(alpha=0.3)
        a.legend()
    ax[0].set_title("Sinusoid A = 2 V: peak is independent of T")
    ax[1].set_title(r"ASD peak grows as $A\sqrt{T/2}$")
    p = outdir / "spectral_conventions_sine.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    written.append(p)

    # Figure 2: white noise
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    for T in (2.0, 8.0, 32.0):
        x = make_white(T)
        f = np.fft.rfftfreq(len(x), DT)
        ax[0].loglog(
            f[1:],
            peak_amplitude_spectrum(x)[1:],
            color=colors[T],
            alpha=0.6,
            lw=0.6,
            label=f"T = {T:g} s",
        )
        ax[1].loglog(
            f[1:],
            asd_single_segment(x)[1:],
            color=colors[T],
            alpha=0.6,
            lw=0.6,
            label=f"T = {T:g} s",
        )
    ax[1].axhline(
        math.sqrt(2 * NOISE_SIGMA**2 / FS),
        color="k",
        ls="--",
        label=r"$\sqrt{2\sigma^2/f_s}$",
    )
    ax[0].set_ylabel("Peak amplitude spectrum [V]")
    ax[1].set_ylabel(r"ASD [V/$\sqrt{\mathrm{Hz}}$]")
    for a in ax:
        a.set_xlabel("Frequency [Hz]")
        a.grid(alpha=0.3, which="both")
        a.legend(loc="lower left")
    ax[0].set_title(r"Level falls as $1/\sqrt{T}$")
    ax[1].set_title("Level independent of T")
    p = outdir / "spectral_conventions_noise.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    written.append(p)

    # Figure 3: transient
    L = 1.0
    x = make_damped(L)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    t = np.arange(len(x)) * DT
    ax[0].plot(t, x, color="C0")
    ax[0].set_xlabel("Time from first sample [s]")
    ax[0].set_ylabel("x(t) [V]")
    ax[0].set_title(r"Damped oscillation, $\tau$ = 0.1 s, L = 1 s")
    ax[0].grid(alpha=0.3)
    for T, c in ((1.0, "C0"), (4.0, "C1"), (16.0, "C2")):
        pad = int(round((T - L) * FS))
        fs_t = _ts(x).fft(mode="transient", pad_right=pad)
        f = np.asarray(fs_t.frequencies.value)
        v = np.abs(np.asarray(fs_t.value))
        ax[1].plot(f, v, color=c, label=f"zero-padded to {T:g} s")
        ax[2].plot(f, v * T / 2.0, color=c, label=f"zero-padded to {T:g} s")
    for a in ax[1:]:
        a.set_xlim(30, 70)
        a.set_xlabel("Frequency [Hz]")
        a.grid(alpha=0.3)
        a.legend(loc="upper left", fontsize=8)
    ax[1].set_ylabel("|transient FFT| [V]")
    ax[1].set_title(r"$|c_k|$ shrinks as $1/T_{fft}$")
    ax[2].set_ylabel(r"$(T_{fft}/2)\,|c_k|$ [V/Hz]")
    ax[2].set_title("Invariant under zero padding")
    p = outdir / "spectral_conventions_transient.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    written.append(p)

    # Figure 4: bin width vs ENBW
    res = enbw_experiment()
    names = list(res)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    xs = np.arange(len(names))
    ax[0].bar(
        xs - 0.2, [1.0] * len(names), width=0.4, label=r"$\sqrt{\Delta f}$ factor"
    )
    ax[0].bar(
        xs + 0.2,
        [res[n]["sqrt_enbw_over_sqrt_df"] for n in names],
        width=0.4,
        label=r"$\sqrt{\mathrm{ENBW}}$ factor",
    )
    ax[0].scatter(
        xs + 0.2,
        [res[n]["measured_noise_ratio_over_sqrt_df"] for n in names],
        color="k",
        zorder=3,
        label="measured (white noise)",
    )
    ax[0].set_xticks(xs, names)
    ax[0].set_ylabel(r"Factor / $\sqrt{\Delta f}$")
    ax[0].set_title(r"sqrt(power spectrum) / ASD, in units of $\sqrt{\Delta f}$")
    ax[0].legend()
    ax[1].bar(
        xs - 0.2,
        [res[n]["line_peak_density_times_sqrt_df"] for n in names],
        width=0.4,
        label=r"ASD $\times\sqrt{\Delta f}$",
    )
    ax[1].bar(
        xs + 0.2,
        [res[n]["line_peak_density_times_sqrt_enbw"] for n in names],
        width=0.4,
        label=r"ASD $\times\sqrt{\mathrm{ENBW}}$",
    )
    ax[1].axhline(
        SINE_A / math.sqrt(2), color="k", ls="--", label=r"true RMS $A/\sqrt{2}$"
    )
    ax[1].set_xticks(xs, names)
    ax[1].set_ylabel("Recovered line RMS [V]")
    ax[1].set_title("100 Hz line, A = 2 V")
    ax[1].set_ylim(0, 2.0)
    ax[1].legend(loc="upper right", fontsize=8)
    p = outdir / "spectral_conventions_enbw.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    written.append(p)
    return written


def _fmt(d, indent=0):
    pad = "  " * indent
    for k, v in d.items():
        if isinstance(v, dict):
            print(f"{pad}{k}:")
            _fmt(v, indent + 1)
        elif isinstance(v, float):
            print(f"{pad}{k}: {v:.6g}")
        else:
            print(f"{pad}{k}: {v}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--figures", type=Path, default=None, help="directory for PNG output"
    )
    args = ap.parse_args()
    _fmt(collect())
    if args.figures is not None:
        for path in make_figures(args.figures):
            print("wrote", path)
