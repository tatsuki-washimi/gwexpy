"""Generate the tracked physics-validation tutorial artifacts.

This script is the source of truth for exactly three tracked outputs:

- ``docs/web/en/user_guide/tutorials/case_physics_validation.ipynb``
  (legacy notebook: pinned Colab install cell, then tagged EN/JA
  Markdown cells interleaved with the common lesson code cells)
- ``docs_redesign/how-to/case-studies/case_physics_validation.ipynb``
  (redesign notebook: English Markdown only, no install cell, same
  lesson code cells as the legacy notebook)
- ``docs_redesign/locales/ja/LC_MESSAGES/how-to/case-studies/``
  ``case_physics_validation.po`` (Japanese catalog for the redesign
  notebook; ``msgid`` values match the Sphinx-extracted strings)

Do not edit the outputs directly. Regenerate them with::

    python scripts/dev_tools/make_physics_validation_tutorial.py

Cell ids and catalog entry order are deterministic (no ``hash()``), so
repeated runs, including under different ``PYTHONHASHSEED`` values,
produce byte-identical outputs. The notebooks are written without
outputs or execution metadata.
"""

import hashlib
import json
from pathlib import Path

# Pinned Colab install cell, emitted only in the legacy notebook.
INSTALL_CODE = """\
# Install gwexpy with pinned versions of core dependencies for reproducibility on Colab

%pip install -q "gwexpy[all]" "gwpy<5.0.0" "numpy<2.0.0" "scipy<1.13.0" "astropy<7.0.0"
"""

INTRO_EN = """\
# Physical Validity Checking: Units, Floors, and Sanity Tests

One of gwexpy's design principles is **numerical safety for GW-scale
quantities**.  Gravitational-wave strain is ~10⁻²³ — close to the limits
of double-precision floating point — so naive computations can silently
produce wrong answers.

gwexpy provides `gwexpy.numerics.constants` and `gwexpy.numerics.scaling`
to handle:
- **Numerical floors** that prevent log(0) and division-by-zero
- **Dtype-aware epsilons** that adapt to float32 / float64
- **Safe log-scale visualisation** with a physical dynamic range

This tutorial demonstrates these tools through a series of **validation
exercises** that every GW analyst should perform on their data pipelines.

**What this tutorial covers:**
1. Why strain-scale quantities need special numerical care
2. Using `SAFE_FLOOR`, `EPS_PSD`, and `EPS_COHERENCE`
3. Unit-consistent ASD / PSD operations with `astropy.units`
4. Safe log-scale plotting with `safe_log_scale`
5. A checklist of physics sanity tests for an ASD pipeline
"""

INTRO_JA = """\
# 物理妥当性検証：単位・数値床・健全性テスト

gwexpy の設計原則のひとつは **GW スケール量に対する数値的安全性** です。
重力波歪みは ~10⁻²³ — 倍精度浮動小数点のマシンイプシロン（~2.2×10⁻¹⁶）の
わずか 7 桁上にあります。つまり、歪みを二乗して PSD を計算し、
ログ変換してプロットする操作が、適切なフロア処理なしには
**サイレントに誤った結果を生じさせる**可能性があります。

gwexpy の `gwexpy.numerics.constants` と `gwexpy.numerics.scaling` は
以下を提供します：
- **数値床**：log(0) とゼロ除算を防ぐ
- **dtype 対応イプシロン**：float32 / float64 に適応
- **安全な対数スケール可視化**：物理的な動的範囲で制限

**このチュートリアルで学ぶこと：**
1. 歪みスケール量が特別な数値的注意を必要とする理由
2. `SAFE_FLOOR`、`EPS_PSD`、`EPS_COHERENCE` の使い方
3. `astropy.units` による単位一貫性の確認
4. `safe_log_scale` による安全な対数スケールプロット
5. ASD パイプラインの物理健全性テストチェックリスト
"""

SETUP_EN = "## Setup"
SETUP_JA = "## セットアップ"

SETUP_CODE = """\
import warnings


import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

from gwexpy.frequencyseries import FrequencySeries
from gwexpy.numerics.constants import (
    EPS_COHERENCE,
    EPS_PSD,
    EPS_VARIANCE,
    SAFE_FLOOR,
    SAFE_FLOOR_STRAIN,
    eps_for_dtype,
)
from gwexpy.numerics.scaling import safe_log_scale
from gwexpy.timeseries import TimeSeries

print("Numerical floors:")
print(f"  SAFE_FLOOR        = {SAFE_FLOOR:.2e}  (absolute floor for log ops)")
print(f"  EPS_PSD           = {EPS_PSD:.2e}  (Welch estimator regularisation)")
print(f"  EPS_VARIANCE      = {EPS_VARIANCE:.2e}  (variance / power floor)")
print(f"  EPS_COHERENCE     = {EPS_COHERENCE:.2e}  (coherence denominator clip)")
print()
print(f"Machine epsilon (float64): {eps_for_dtype(np.float64):.2e}")
print(f"Machine epsilon (float32): {eps_for_dtype(np.float32):.2e}")
"""

S1_EN = """\
## 1. Why GW Strain Needs Special Care

Double-precision floating point has a machine epsilon of ~2.2×10⁻¹⁶.
GW strain is ~10⁻²³ — only 7 orders of magnitude above machine epsilon.
This means that **squaring strain to compute PSD, then taking log for
plotting, can lose significant bits without careful flooring**.
"""

S1_JA = """\
## 1. GW 歪みに特別な数値的注意が必要な理由

倍精度浮動小数点のマシンイプシロンは ~2.2×10⁻¹⁶ です。
GW 歪みは ~10⁻²³ — マシンイプシロンの 7 桁上。
これはつまり、**歪みを二乗して PSD を計算し、ログ変換する操作が
適切なフロアなしに大きなビット損失を引き起こす可能性がある**ことを意味します。
"""

S1_CODE = """\
# Demonstrate the problem: strain-scale PSD near machine precision
h_typical = 1e-23   # typical strain amplitude
h_tiny    = 1e-30   # below any physical source

psd_typical = h_typical**2   # 1e-46
psd_tiny    = h_tiny**2      # 1e-60

print(f"Typical PSD : {psd_typical:.2e} Hz⁻¹")
print(f"Tiny PSD    : {psd_tiny:.2e} Hz⁻¹")
print(f"SAFE_FLOOR  : {SAFE_FLOOR:.2e}")
print()

# Safe log: floor first, then log
def safe_log10(x, floor=SAFE_FLOOR):
    return np.log10(np.maximum(x, floor))

val_typical = safe_log10(psd_typical)
val_tiny    = safe_log10(psd_tiny)
val_zero    = safe_log10(0.0)    # would be -inf without floor

print(f"safe_log10(psd_typical) = {val_typical:.2f}")
print(f"safe_log10(psd_tiny)    = {val_tiny:.2f}  "
      f"(floored to {safe_log10(SAFE_FLOOR):.1f} dB)")
print(f"safe_log10(0.0)         = {val_zero:.2f}  (not -inf!)")
"""

S2_EN = """\
## 2. Numerical Floors in ASD Computation

gwexpy's Welch estimator uses `EPS_PSD` internally to prevent zero PSD
values.  Here we show explicitly what happens without vs. with flooring.
"""

S2_JA = "## 2. ASD 計算における数値床"

S2_CODE = """\
fs   = 4096.0
T    = 16.0
N    = int(T * fs)
rng  = np.random.default_rng(1)

# Create strain-scale data
freqs_n = np.fft.rfftfreq(N, 1.0/fs)[1:]
asd_model = 1e-23 * np.where(freqs_n < 100, (100/freqs_n)**2, 1.0)
fft = asd_model * np.exp(1j * rng.uniform(0, 2*np.pi, size=len(freqs_n)))
noise = np.fft.irfft(np.concatenate([[0.0], fft]), n=N)

ts = TimeSeries(noise, t0=1_300_000_000, sample_rate=fs,
                name="K1:LSC-DARM_STRAIN", unit="strain")

# Compute ASD
asd = ts.asd(fftlength=4.0, method="median")
freqs = asd.frequencies.value

print(f"ASD range: [{asd.value.min():.2e}, {asd.value.max():.2e}] strain/rtHz")
print(f"Any zeros in ASD? {np.any(asd.value == 0)}")
print(f"Any NaN in ASD?   {np.any(np.isnan(asd.value))}")

# Safe ASD magnitude for log plot
asd_safe = np.maximum(asd.value, SAFE_FLOOR_STRAIN)

fig, ax = plt.subplots(figsize=(9, 4))
ax.loglog(freqs[1:], asd.value[1:], color="steelblue", lw=1.5, label="ASD")
ax.loglog(freqs[1:], asd_model[:(len(freqs)-1)], "--", color="tomato",
          lw=1.5, label="True ASD model")
ax.axhline(SAFE_FLOOR_STRAIN, color="gray", ls=":", lw=1,
           label=f"SAFE_FLOOR = {SAFE_FLOOR_STRAIN:.0e}")
ax.set_xlabel("Frequency [Hz]")
ax.set_ylabel("ASD [strain/√Hz]")
ax.set_title("Strain-scale ASD with numerical floor")
ax.legend(fontsize=8)
ax.grid(True, which="both", alpha=0.4)
plt.tight_layout()
plt.show()
"""

S3_EN = """\
## 3. Unit-Consistent Operations with astropy.units

gwexpy uses `astropy.units` throughout. Physical validation means checking
that unit arithmetic is self-consistent: ASD² = PSD, and a PSD integrated
over frequency gives a variance. The PSD unit is strain² per hertz;
multiplying by a frequency bin width in hertz gives strain², whose square
root is a dimensionless RMS strain.

The median ASD computed above is for plotting. A median Welch estimate is
not expected to integrate exactly to the time-domain RMS, so the checks
below use `scipy.signal` estimators on the original samples. Check A is a
one-sided boxcar periodogram over 20-512 Hz, compared with the direct RMS
of the same FFT-bin projection; the two agree to round-off, so the
tolerance is 1e-10. Check B is a full-band one-sided Hann Welch PSD using
4 s segments with 50% overlap and an arithmetic mean, compared with the
direct RMS of all samples; the tolerance is 5% because Hann windowing
weights this finite record differently from the unwindowed direct RMS, so
check B is not an exact Parseval identity.
"""

S3_JA = """\
## 3. astropy.units による単位一貫性の確認

gwexpy は全体を通して `astropy.units` を使用します。物理的検証とは、単位の算術が自己整合的であること（ASD² = PSD など）を確認することです。PSD を周波数方向に積分すると分散が得られます。PSD の単位はひずみ²/Hz であり、周波数ビン幅（Hz）を掛けるとひずみ²となり、その平方根が無次元の RMS ひずみです。

上記の中央値 ASD はプロット用です。中央値 Welch 推定量が時間領域の RMS に厳密に積分できるとは限らないため、以下のチェックでは元のサンプルに対して `scipy.signal` 推定量を使用します。チェック A は 20-512 Hz の片側 boxcar ピリオドグラムを、同じ FFT ビン射影の直接 RMS と比較します。両者は丸め誤差の範囲で一致するため、許容値は 1e-10 です。チェック B は 4 秒セグメント・50% オーバーラップ・算術平均を用いた全帯域片側 Hann Welch PSD を、全サンプルの直接 RMS と比較します。Hann 窓はこの有限レコードに直接 RMS とは異なる重み付けをするため許容値は 5% であり、チェック B は厳密な Parseval 恒等式ではありません。
"""

S3_CODE = """\
# Build a unit-aware FrequencySeries. Physical strain is dimensionless in
# this tutorial, so the ASD unit is dimensionless per square-root hertz.
asd_u = FrequencySeries(
    asd.value * (u.dimensionless_unscaled / u.Hz**0.5),
    frequencies=freqs,
    name="DARM ASD",
)

# PSD = ASD^2. Its unit is (dimensionless)^2 per hertz; multiplying a PSD
# by a bin width in hertz gives a dimensionless variance (strain^2).
psd_u = asd_u**2
print(f"ASD unit : {asd_u.unit}")
print(f"PSD unit : {psd_u.unit}")

from scipy import signal

samples = noise  # the original seeded time series from section 2

# --- Check A: band-limited periodogram vs. same-band direct RMS ---
# scipy.signal.periodogram returns (frequencies, one-sided density) with
# density in strain^2/Hz for these dimensionless samples.
freqs_a, psd_a = signal.periodogram(
    samples, fs, window="boxcar", detrend=False, scaling="density"
)
band_a = (freqs_a >= 20.0) & (freqs_a <= 512.0)
df_a = freqs_a[1] - freqs_a[0]
psd_a_u = psd_a * (u.dimensionless_unscaled**2 / u.Hz)
variance_a = np.sum(psd_a_u[band_a] * (df_a * u.Hz))
rms_a_from_psd = float(np.sqrt(variance_a.value))

# Direct reference: RMS of the same FFT-bin projection (20-512 Hz).
freqs_direct = np.fft.rfftfreq(len(samples), d=1.0 / fs)
assert np.array_equal(freqs_a, freqs_direct), "frequency grids differ"
spectrum = np.fft.rfft(samples)
filtered = np.fft.irfft(np.where(band_a, spectrum, 0.0), n=len(samples))
rms_a_direct = float(np.sqrt(np.mean(filtered**2)))

assert np.isfinite(rms_a_direct) and rms_a_direct > 0, (
    f"direct RMS is not finite and positive: {rms_a_direct!r}"
)
rel_error_a = abs(rms_a_from_psd - rms_a_direct) / rms_a_direct
print("Check A (20-512 Hz periodogram):")
print(f"  RMS from PSD integral : {rms_a_from_psd:.4e} (dimensionless)")
print(f"  RMS direct (same band): {rms_a_direct:.4e} (dimensionless)")
print(f"  Relative error        : {rel_error_a:.3e} (tolerance 1e-10)")
assert rel_error_a < 1e-10, "periodogram RMS disagrees with direct RMS"
print("PASS: Check A agrees with the direct RMS to round-off")

# --- Check B: full-band Welch PSD vs. direct RMS ---
# One-sided Hann Welch PSD: 4 s segments, 50% overlap, arithmetic mean.
# All bins are summed, including DC and Nyquist.
freqs_b, psd_b = signal.welch(
    samples,
    fs,
    window="hann",
    nperseg=int(4 * fs),
    noverlap=int(4 * fs) // 2,
    detrend=False,
    scaling="density",
    average="mean",
)
df_b = freqs_b[1] - freqs_b[0]
psd_b_u = psd_b * (u.dimensionless_unscaled**2 / u.Hz)
variance_b = np.sum(psd_b_u * (df_b * u.Hz))
rms_b_from_psd = float(np.sqrt(variance_b.value))
rms_b_direct = float(np.sqrt(np.mean(samples**2)))

assert np.isfinite(rms_b_direct) and rms_b_direct > 0, (
    f"direct RMS is not finite and positive: {rms_b_direct!r}"
)
rel_error_b = abs(rms_b_from_psd - rms_b_direct) / rms_b_direct
print("Check B (full-band Welch):")
print(f"  RMS from PSD integral : {rms_b_from_psd:.4e} (dimensionless)")
print(f"  RMS direct (full band): {rms_b_direct:.4e} (dimensionless)")
print(f"  Relative error        : {rel_error_b:.3e} (tolerance 0.05)")
assert rel_error_b < 0.05, "Welch RMS disagrees with direct RMS"
print("PASS: Check B agrees with the direct RMS within 5%")

# Paired metrics: each check compares a PSD-derived RMS with its direct
# reference. The checks use separate axes because the band-limited RMS
# (20-512 Hz) is far smaller than the full-band RMS.
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
paired = (
    ("Check A: 20-512 Hz", rms_a_from_psd, rms_a_direct, rel_error_a, "1e-10"),
    ("Check B: full band", rms_b_from_psd, rms_b_direct, rel_error_b, "0.05"),
)
for ax, (title, from_psd, direct, rel_error, tolerance) in zip(axes, paired):
    ax.bar(["PSD integral", "direct"], [from_psd, direct], color="steelblue")
    ax.set_title(title)
    ax.set_ylabel("RMS [dimensionless strain]")
    ax.grid(True, axis="y", alpha=0.4)
    ax.text(
        0.05,
        0.95,
        f"relative error: {rel_error:.3e}\\n(tolerance {tolerance})",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
    )
plt.tight_layout()
plt.show()
"""

S4_EN = """\
## 4. Safe Log-Scale Plotting

`safe_log_scale()` converts an array to decibels with a configurable
dynamic range, preventing -inf from appearing in plots.
"""

S4_JA = "## 4. safe_log_scale による安全な対数スケールプロット"

S4_CODE = """\
# Compute coherence (some bins will be near zero)
ts2 = TimeSeries(noise * 0.6 + rng.normal(0, 1e-24, N),
                 t0=ts.t0.value, sample_rate=fs, name="witness")
coh = ts.coherence(ts2, fftlength=4.0)

# Raw log transform (problem: near-zero coherence → -inf)
with np.errstate(divide="ignore", invalid="ignore"):
    log_raw = 10 * np.log10(np.maximum(coh.value, 0))

# Safe version using gwexpy
log_safe = safe_log_scale(coh.value, dynamic_range_db=60.0)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)

ax1.semilogx(coh.frequencies.value[1:], log_raw[1:],
             color="tomato", lw=1.2, alpha=0.8, label="raw 10·log₁₀")
ax1.set_ylabel("Coherence [dB]")
ax1.set_title("Coherence in dB — raw vs. safe")
ax1.set_ylim(-200, 5)
ax1.legend(fontsize=9)
ax1.grid(True, which="both", alpha=0.3)

ax2.semilogx(coh.frequencies.value[1:], log_safe[1:],
             color="steelblue", lw=1.2, label="safe_log_scale (60 dB range)")
ax2.set_ylabel("Coherence [dB]")
ax2.set_xlabel("Frequency [Hz]")
ax2.legend(fontsize=9)
ax2.grid(True, which="both", alpha=0.3)

plt.tight_layout()
plt.show()
print(f"safe_log_scale range: [{log_safe.min():.1f}, {log_safe.max():.1f}] dB")
"""

S5_EN = """\
## 5. Physics Sanity Checklist

A systematic set of tests that every ASD pipeline should pass before
results are trusted or shared.

The RMS checks report both the PSD-derived and direct RMS values and
their actual relative errors. The near-zero demonstration at the end must
fail both RMS checks; a floor in the denominator must not turn a failed
comparison into a pass.
"""

S5_JA = """\
## 5. 物理健全性チェックリスト

結果が信頼され共有される前に、すべての ASD パイプラインが通過すべき体系的なテスト群です。

RMS チェックでは、PSD から得た RMS と直接 RMS の両方と、実際の相対誤差を表示します。最後のゼロ近傍の例は両方の RMS チェックに不合格になるべきです。分母にフロアを使うことで、不合格の比較が合格に変わってはいけません。
"""

S5_CODE = """\
from scipy import signal


def check_asd_pipeline(ts_data: TimeSeries, label: str = "ASD") -> dict:
    results = {}

    asd_check = ts_data.asd(fftlength=4.0, method="median")
    freqs_check = asd_check.frequencies.value
    vals = asd_check.value

    # --- Test 1: No NaN or Inf ---
    no_nan = not np.any(np.isnan(vals))
    no_inf = not np.any(np.isinf(vals))
    results["no_nan"]  = ("PASS" if no_nan  else "FAIL", no_nan)
    results["no_inf"]  = ("PASS" if no_inf  else "FAIL", no_inf)

    # --- Test 2: All values >= SAFE_FLOOR ---
    above_floor = np.all(vals >= SAFE_FLOOR_STRAIN)
    results["above_floor"] = ("PASS" if above_floor else "FAIL", above_floor)

    # --- Test 3: PSD integral gives finite RMS ---
    df_check = freqs_check[1] - freqs_check[0]
    rms_psd = np.sqrt((vals**2 * df_check).sum())
    finite_rms = np.isfinite(rms_psd) and rms_psd > 0
    results["finite_rms"] = ("PASS" if finite_rms else "FAIL", finite_rms)

    # --- Test 4a: Band-limited periodogram RMS vs. same-band direct RMS ---
    # The median ASD above is for plotting and is not used for this exact
    # check. The reference is the direct RMS of the same 20-512 Hz FFT-bin
    # projection of the original samples.
    samples_check = ts_data.value
    freqs_p, psd_p = signal.periodogram(
        samples_check, fs, window="boxcar", detrend=False, scaling="density"
    )
    band_p = (freqs_p >= 20.0) & (freqs_p <= 512.0)
    rms_p = float(np.sqrt(np.sum(psd_p[band_p]) * (freqs_p[1] - freqs_p[0])))
    freqs_d = np.fft.rfftfreq(len(samples_check), d=1.0 / fs)
    filtered_p = np.fft.irfft(
        np.where(
            (freqs_d >= 20.0) & (freqs_d <= 512.0),
            np.fft.rfft(samples_check),
            0.0,
        ),
        n=len(samples_check),
    )
    rms_p_direct = float(np.sqrt(np.mean(filtered_p**2)))
    rel_p = (
        abs(rms_p - rms_p_direct) / rms_p_direct
        if np.isfinite(rms_p_direct) and rms_p_direct > 0
        else np.inf
    )
    periodogram_agree = bool(np.isfinite(rel_p) and rel_p < 1e-10)
    results["rms_periodogram_agree"] = (
        "PASS" if periodogram_agree else "FAIL",
        periodogram_agree,
    )
    print(
        f"  rms_periodogram_agree [{label}]: PSD RMS={rms_p:.4e}, "
        f"direct RMS={rms_p_direct:.4e}, relative error={rel_p:.3e} "
        f"(tolerance 1e-10)"
    )

    # --- Test 4b: Full-band Welch RMS vs. direct RMS ---
    # The reference is sqrt(mean(samples**2)) on the original samples.
    # The 5% tolerance allows for the different Hann weighting on this
    # finite record; this is not an exact Parseval identity.
    freqs_w, psd_w = signal.welch(
        samples_check,
        fs,
        window="hann",
        nperseg=int(4 * fs),
        noverlap=int(4 * fs) // 2,
        detrend=False,
        scaling="density",
        average="mean",
    )
    rms_w = float(np.sqrt(np.sum(psd_w) * (freqs_w[1] - freqs_w[0])))
    rms_w_direct = float(np.sqrt(np.mean(samples_check**2)))
    rel_w = (
        abs(rms_w - rms_w_direct) / rms_w_direct
        if np.isfinite(rms_w_direct) and rms_w_direct > 0
        else np.inf
    )
    welch_agree = bool(np.isfinite(rel_w) and rel_w < 0.05)
    results["rms_welch_agree"] = (
        "PASS" if welch_agree else "FAIL",
        welch_agree,
    )
    print(
        f"  rms_welch_agree [{label}]: PSD RMS={rms_w:.4e}, "
        f"direct RMS={rms_w_direct:.4e}, relative error={rel_w:.3e} "
        f"(tolerance 0.05)"
    )

    # --- Test 5: ASD is monotonically plausible (no > 10x jump bin-to-bin) ---
    ratio = vals[1:] / np.maximum(vals[:-1], SAFE_FLOOR_STRAIN)
    no_spike = np.all((ratio < 20.0) & (ratio > 0.05))
    results["no_spike"] = ("PASS" if no_spike else "FAIL", no_spike)

    # --- Test 6: Nyquist bin is not dominant (no aliasing) ---
    nyq_idx = len(vals) - 1
    peak_idx = np.argmax(vals)
    no_nyq_alias = peak_idx != nyq_idx
    results["no_nyq_alias"] = ("PASS" if no_nyq_alias else "FAIL", no_nyq_alias)

    # Summary
    n_pass = sum(1 for v in results.values() if v[1])
    print(f"\\n=== Physics Sanity Checklist: {label} ===")
    for test, (status, _) in results.items():
        print(f"  [{status}] {test}")
    print(f"\\n  Score: {n_pass}/{len(results)}")

    return results

res = check_asd_pipeline(ts, label="K1:LSC-DARM_STRAIN")

# Demonstrate a failing case: ASD computed from near-zero data
ts_bad = TimeSeries(np.zeros(N) + 1e-310, t0=ts.t0.value,
                    sample_rate=fs, name="near-zero data", unit="strain")
res_bad = check_asd_pipeline(ts_bad, label="near-zero data (expected failures)")
"""

SUMMARY_EN = """\
## Summary

| Tool | Purpose | When to use |
|------|---------|-------------|
| `SAFE_FLOOR` | Absolute floor (1e-50) for log ops | Before any `log10(x)` call |
| `EPS_PSD` | Regularises Welch PSD denominator | Internal to `ts.asd()` |
| `EPS_COHERENCE` | Clips coherence denominator | Internal to coherence estimation |
| `eps_for_dtype(dtype)` | Machine epsilon for the working dtype | When mixing float32/float64 |
| `safe_log_scale(x, db)` | dB conversion with bounded dynamic range | All dB / log plots |
| `safe_epsilon(x)` | Data-relative epsilon | Adaptive thresholding |

**Physics sanity checklist for ASD pipelines:**
- [ ] No NaN or Inf in the output
- [ ] All bins ≥ `SAFE_FLOOR_STRAIN` (1e-50 strain/√Hz)
- [ ] PSD integral gives finite, positive RMS
- [ ] Periodogram RMS in 20-512 Hz and full-band Welch RMS agree with direct RMS (tolerances 1e-10 and 5%)
- [ ] No >20x amplitude jump between adjacent bins
- [ ] Nyquist bin is not the dominant peak (no aliasing)
"""

SUMMARY_JA = """\
## まとめ

| ツール | 目的 | 使用場面 |
|-------|------|---------|
| `SAFE_FLOOR` | 絶対フロア（1e-50） | `log10(x)` 前 |
| `EPS_PSD` | Welch PSD 分母の正則化 | `ts.asd()` 内部 |
| `EPS_COHERENCE` | コヒーレンス分母のクリッピング | コヒーレンス推定内部 |
| `eps_for_dtype(dtype)` | 作業 dtype のマシンイプシロン | float32/float64 混合時 |
| `safe_log_scale(x, db)` | 動的範囲制限付き dB 変換 | 全 dB/ログプロット |
| `safe_epsilon(x)` | データ相対イプシロン | 適応的閾値処理 |

**ASD パイプラインの物理健全性チェックリスト：**
- [ ] 出力に NaN または Inf がない
- [ ] 全ビンが `SAFE_FLOOR_STRAIN`（1e-50 strain/√Hz）以上
- [ ] PSD 積分が有限・正の RMS を与える
- [ ] 20-512 Hz のピリオドグラム RMS と全帯域 Welch RMS が直接 RMS と一致（許容値 1e-10 と 5%）
- [ ] 隣接ビン間に 20 倍超の振幅ジャンプがない
- [ ] ナイキストビンが支配的でない（折り返しなし）
"""

# (English Markdown, Japanese Markdown, common code source or None)
SECTIONS = [
    (INTRO_EN, INTRO_JA, None),
    (SETUP_EN, SETUP_JA, SETUP_CODE),
    (S1_EN, S1_JA, S1_CODE),
    (S2_EN, S2_JA, S2_CODE),
    (S3_EN, S3_JA, S3_CODE),
    (S4_EN, S4_JA, S4_CODE),
    (S5_EN, S5_JA, S5_CODE),
    (SUMMARY_EN, SUMMARY_JA, None),
]

PO_HEADER_MSGSTR = """\
Project-Id-Version: GWexpy
Report-Msgid-Bugs-To:
POT-Creation-Date: 2026-06-28 19:29+0000
PO-Revision-Date: YEAR-MO-DA HO:MI+ZONE
Last-Translator: FULL NAME <EMAIL@ADDRESS>
Language-Team: ja <LL@li.org>
Language: ja
MIME-Version: 1.0
Content-Type: text/plain; charset=utf-8
Content-Transfer-Encoding: 8bit
Plural-Forms: nplurals=1; plural=0;
Generated-By: Babel 2.18.0
"""

# Japanese translations for the redesign notebook. The msgid values are
# the Sphinx-extracted strings (heading text, joined paragraphs, list
# items and table cells). Unchanged entries keep their existing
# translations; only the section 3, section 5 and summary RMS entries
# were updated for the periodogram/Welch checks.
TRANSLATIONS = [
    (
        "Physical Validity Checking: Units, Floors, and Sanity Tests",
        "物理妥当性検証：単位・数値床・健全性テスト",
    ),
    (
        "One of gwexpy's design principles is **numerical safety for GW-scale quantities**.  Gravitational-wave strain is ~10⁻²³ — close to the limits of double-precision floating point — so naive computations can silently produce wrong answers.",
        "gwexpy の設計原則の一つは **GW スケール量に対する数値的安全性**です。重力波のひずみは ~10⁻²³ であり、倍精度浮動小数点の限界に近いため、素朴な計算は誤った答えを静かに生成しかねません。",
    ),
    (
        "gwexpy provides `gwexpy.numerics.constants` and `gwexpy.numerics.scaling` to handle:",
        "gwexpy は次に対応するために `gwexpy.numerics.constants` と `gwexpy.numerics.scaling` を提供します：",
    ),
    (
        "**Numerical floors** that prevent log(0) and division-by-zero",
        "log(0) やゼロ除算を防ぐ**数値フロア**",
    ),
    (
        "**Dtype-aware epsilons** that adapt to float32 / float64",
        "float32 / float64 に適応する **dtype を考慮したイプシロン**",
    ),
    (
        "**Safe log-scale visualisation** with a physical dynamic range",
        "物理的なダイナミックレンジを持つ**安全な対数スケール可視化**",
    ),
    (
        "This tutorial demonstrates these tools through a series of **validation exercises** that every GW analyst should perform on their data pipelines.",
        "このチュートリアルでは、すべての GW 解析者がデータパイプラインに対して行うべき一連の**検証演習**を通して、これらのツールを実演します。",
    ),
    ("**What this tutorial covers:**", "**このチュートリアルで学ぶこと：**"),
    (
        "Why strain-scale quantities need special numerical care",
        "なぜひずみスケールの量に特別な数値的配慮が必要なのか",
    ),
    (
        "Using `SAFE_FLOOR`, `EPS_PSD`, and `EPS_COHERENCE`",
        "`SAFE_FLOOR`、`EPS_PSD`、`EPS_COHERENCE` の使用",
    ),
    (
        "Unit-consistent ASD / PSD operations with `astropy.units`",
        "`astropy.units` による単位整合的な ASD / PSD 演算",
    ),
    (
        "Safe log-scale plotting with `safe_log_scale`",
        "`safe_log_scale` による安全な対数スケールプロット",
    ),
    (
        "A checklist of physics sanity tests for an ASD pipeline",
        "ASD パイプラインのための物理的妥当性テストのチェックリスト",
    ),
    ("Setup", "準備"),
    (
        "1. Why GW Strain Needs Special Care",
        "1\\. GW 歪みに特別な数値的注意が必要な理由",
    ),
    (
        "Double-precision floating point has a machine epsilon of ~2.2×10⁻¹⁶. GW strain is ~10⁻²³ — only 7 orders of magnitude above machine epsilon. This means that **squaring strain to compute PSD, then taking log for plotting, can lose significant bits without careful flooring**.",
        "倍精度浮動小数点のマシンイプシロンは ~2.2×10⁻¹⁶ です。 GW 歪みは ~10⁻²³ — マシンイプシロンの 7 桁上。 これはつまり、**歪みを二乗して PSD を計算し、ログ変換する操作が 適切なフロアなしに大きなビット損失を引き起こす可能性がある**ことを意味します。",
    ),
    ("2. Numerical Floors in ASD Computation", "2\\. ASD 計算における数値床"),
    (
        "gwexpy's Welch estimator uses `EPS_PSD` internally to prevent zero PSD values.  Here we show explicitly what happens without vs. with flooring.",
        "gwexpy の Welch 推定器は内部で `EPS_PSD` を使用して PSD 値がゼロになるのを防ぎます。ここでは、フロアリングなしの場合とありの場合に何が起こるかを明示的に示します。",
    ),
    (
        "3. Unit-Consistent Operations with astropy.units",
        "3\\. astropy.units による単位一貫性の確認",
    ),
    (
        "gwexpy uses `astropy.units` throughout. Physical validation means checking that unit arithmetic is self-consistent: ASD² = PSD, and a PSD integrated over frequency gives a variance. The PSD unit is strain² per hertz; multiplying by a frequency bin width in hertz gives strain², whose square root is a dimensionless RMS strain.",
        "gwexpy は全体を通して `astropy.units` を使用します。物理的検証とは、単位の算術が自己整合的であること（ASD² = PSD など）を確認することです。PSD を周波数方向に積分すると分散が得られます。PSD の単位はひずみ²/Hz であり、周波数ビン幅（Hz）を掛けるとひずみ²となり、その平方根が無次元の RMS ひずみです。",
    ),
    (
        "The median ASD computed above is for plotting. A median Welch estimate is not expected to integrate exactly to the time-domain RMS, so the checks below use `scipy.signal` estimators on the original samples. Check A is a one-sided boxcar periodogram over 20-512 Hz, compared with the direct RMS of the same FFT-bin projection; the two agree to round-off, so the tolerance is 1e-10. Check B is a full-band one-sided Hann Welch PSD using 4 s segments with 50% overlap and an arithmetic mean, compared with the direct RMS of all samples; the tolerance is 5% because Hann windowing weights this finite record differently from the unwindowed direct RMS, so check B is not an exact Parseval identity.",
        "上記の中央値 ASD はプロット用です。中央値 Welch 推定量が時間領域の RMS に厳密に積分できるとは限らないため、以下のチェックでは元のサンプルに対して `scipy.signal` 推定量を使用します。チェック A は 20-512 Hz の片側 boxcar ピリオドグラムを、同じ FFT ビン射影の直接 RMS と比較します。両者は丸め誤差の範囲で一致するため、許容値は 1e-10 です。チェック B は 4 秒セグメント・50% オーバーラップ・算術平均を用いた全帯域片側 Hann Welch PSD を、全サンプルの直接 RMS と比較します。Hann 窓はこの有限レコードに直接 RMS とは異なる重み付けをするため許容値は 5% であり、チェック B は厳密な Parseval 恒等式ではありません。",
    ),
    (
        "4. Safe Log-Scale Plotting",
        "4\\. safe_log_scale による安全な対数スケールプロット",
    ),
    (
        "`safe_log_scale()` converts an array to decibels with a configurable dynamic range, preventing -inf from appearing in plots.",
        "`safe_log_scale()` は配列を設定可能なダイナミックレンジでデシベルに変換し、プロットに -inf が現れるのを防ぎます。",
    ),
    ("5. Physics Sanity Checklist", "5\\. 物理健全性チェックリスト"),
    (
        "A systematic set of tests that every ASD pipeline should pass before results are trusted or shared.",
        "結果が信頼され共有される前に、すべての ASD パイプラインが通過すべき体系的なテスト群です。",
    ),
    (
        "The RMS checks report both the PSD-derived and direct RMS values and their actual relative errors. The near-zero demonstration at the end must fail both RMS checks; a floor in the denominator must not turn a failed comparison into a pass.",
        "RMS チェックでは、PSD から得た RMS と直接 RMS の両方と、実際の相対誤差を表示します。最後のゼロ近傍の例は両方の RMS チェックに不合格になるべきです。分母にフロアを使うことで、不合格の比較が合格に変わってはいけません。",
    ),
    ("Summary", "まとめ"),
    ("Tool", "ツール"),
    ("Purpose", "目的"),
    ("When to use", "使いどき"),
    ("`SAFE_FLOOR`", "`SAFE_FLOOR`"),
    ("Absolute floor (1e-50) for log ops", "絶対フロア（1e-50）"),
    ("Before any `log10(x)` call", "`log10(x)` 前"),
    ("`EPS_PSD`", "`EPS_PSD`"),
    ("Regularises Welch PSD denominator", "Welch PSD 分母の正則化"),
    ("Internal to `ts.asd()`", "`ts.asd()` 内部"),
    ("`EPS_COHERENCE`", "`EPS_COHERENCE`"),
    ("Clips coherence denominator", "コヒーレンス分母のクリッピング"),
    ("Internal to coherence estimation", "コヒーレンス推定内部"),
    ("`eps_for_dtype(dtype)`", "`eps_for_dtype(dtype)`"),
    ("Machine epsilon for the working dtype", "作業 dtype のマシンイプシロン"),
    ("When mixing float32/float64", "float32/float64 混合時"),
    ("`safe_log_scale(x, db)`", "`safe_log_scale(x, db)`"),
    ("dB conversion with bounded dynamic range", "動的範囲制限付き dB 変換"),
    ("All dB / log plots", "全 dB/ログプロット"),
    ("`safe_epsilon(x)`", "`safe_epsilon(x)`"),
    ("Data-relative epsilon", "データ相対イプシロン"),
    ("Adaptive thresholding", "適応的閾値処理"),
    (
        "**Physics sanity checklist for ASD pipelines:**",
        "**ASD パイプラインの物理健全性チェックリスト：**",
    ),
    ("No NaN or Inf in the output", "出力に NaN や Inf が含まれない"),
    (
        "All bins ≥ `SAFE_FLOOR_STRAIN` (1e-50 strain/√Hz)",
        "すべてのビンが `SAFE_FLOOR_STRAIN`（1e-50 strain/√Hz）以上",
    ),
    (
        "PSD integral gives finite, positive RMS",
        "PSD の積分が有限かつ正の RMS を与える",
    ),
    (
        "Periodogram RMS in 20-512 Hz and full-band Welch RMS agree with direct RMS (tolerances 1e-10 and 5%)",
        "20-512 Hz のピリオドグラム RMS と全帯域 Welch RMS が直接 RMS と一致（許容値 1e-10 と 5%）",
    ),
    (
        "No >20x amplitude jump between adjacent bins",
        "隣接ビン間で 20 倍を超える振幅ジャンプがない",
    ),
    (
        "Nyquist bin is not the dominant peak (no aliasing)",
        "ナイキストビンが支配的なピークでない（エイリアシングなし）",
    ),
]


def _lines(source):
    lines = source.splitlines(keepends=True)
    if source.endswith("\n") and lines:
        lines[-1] = lines[-1].rstrip("\n")
    return lines


def _legacy_id(index, cell_type, source):
    digest = hashlib.sha256(f"{index}:{cell_type}:{source}".encode())
    return digest.hexdigest()[:8]


def _markdown_cell(source, cell_id, language):
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {"tags": [f"lang-{language}"]},
        "source": _lines(source),
    }


def _code_cell(source, cell_id):
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": _lines(source),
    }


def _notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "generator": "scripts/dev_tools/make_physics_validation_tutorial.py",
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.9.0",
                "file_extension": ".py",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _build_legacy_cells():
    raw = [("code", INSTALL_CODE, None)]
    for en_source, ja_source, code_source in SECTIONS:
        raw.append(("markdown", en_source, "en"))
        raw.append(("markdown", ja_source, "ja"))
        if code_source is not None:
            raw.append(("code", code_source, None))
    cells = []
    for index, (cell_type, source, language) in enumerate(raw):
        cell_id = _legacy_id(index, cell_type, source)
        if cell_type == "markdown":
            cells.append(_markdown_cell(source, cell_id, language))
        else:
            cells.append(_code_cell(source, cell_id))
    ids = [cell["id"] for cell in cells]
    assert len(set(ids)) == len(ids), "legacy cell ids are not unique"
    return cells


def _build_redesign_cells():
    raw = []
    for en_source, _ja_source, code_source in SECTIONS:
        raw.append(("markdown", en_source))
        if code_source is not None:
            raw.append(("code", code_source))
    cells = []
    for index, (cell_type, source) in enumerate(raw):
        cell_id = f"case_physics_validation-{index:03d}"
        if cell_type == "markdown":
            cells.append(_markdown_cell(source, cell_id, "en"))
        else:
            cells.append(_code_cell(source, cell_id))
    return cells


def _write_notebook(cells, path):
    text = json.dumps(_notebook(cells), ensure_ascii=False, indent=1) + "\n"
    path.write_text(text, encoding="utf-8")
    print(f"Written: {path}")


def _po_string(value):
    return json.dumps(value, ensure_ascii=False)


def _write_po(path):
    lines = [
        "# Japanese translations for case_physics_validation.ipynb.",
        "# Generated by scripts/dev_tools/make_physics_validation_tutorial.py;",
        "# do not edit this catalog directly.",
        "# Copyright (C) 2026, GWexpy Developers",
        "# This file is distributed under the same license as the GWexpy package.",
        "# FIRST AUTHOR <EMAIL@ADDRESS>, 2026.",
        "#",
        "#, fuzzy",
        'msgid ""',
        'msgstr ""',
    ]
    for header_line in PO_HEADER_MSGSTR.splitlines(keepends=True):
        lines.append(_po_string(header_line))
    reference = "#: ../../how-to/case-studies/case_physics_validation.ipynb"
    for msgid, msgstr in TRANSLATIONS:
        lines.append("")
        lines.append(reference)
        lines.append(f"msgid {_po_string(msgid)}")
        lines.append(f"msgstr {_po_string(msgstr)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Written: {path}")


def main():
    root = Path(__file__).parents[2]
    _write_notebook(
        _build_legacy_cells(),
        root / "docs/web/en/user_guide/tutorials/case_physics_validation.ipynb",
    )
    _write_notebook(
        _build_redesign_cells(),
        root / "docs_redesign/how-to/case-studies/case_physics_validation.ipynb",
    )
    _write_po(
        root / "docs_redesign/locales/ja/LC_MESSAGES/how-to/case-studies/"
        "case_physics_validation.po"
    )


if __name__ == "__main__":
    main()
