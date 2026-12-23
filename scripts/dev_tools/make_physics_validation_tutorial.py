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
quantities**. Gravitational-wave strain is ~10⁻²³, which is far above the
smallest normal float64 numbers (~10⁻³⁰⁸), so small magnitude alone does
not lose relative precision. Errors arise instead from zeros and underflow,
from unit or normalization mistakes, and from applying log or division at
zero.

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

gwexpy の設計原則のひとつは **GW スケール量に対する数値的安全性** です。重力波歪みは ~10⁻²³ であり、float64 の最小の正規数（~10⁻³⁰⁸）よりはるかに大きいため、絶対値が小さいだけでは相対精度は失われません。誤りは、ゼロやアンダーフロー、単位や正規化の誤り、ゼロでの対数や除算から生じます。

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
print(f"  EPS_PSD           = {EPS_PSD:.2e}  (project PSD-scale constant)")
print(f"  EPS_VARIANCE      = {EPS_VARIANCE:.2e}  (variance / power floor)")
print(f"  EPS_COHERENCE     = {EPS_COHERENCE:.2e}  (project constant; not applied by ts.coherence)")
print()
print(f"Machine epsilon (float64): {eps_for_dtype(np.float64):.2e}")
print(f"Machine epsilon (float32): {eps_for_dtype(np.float32):.2e}")
"""

S1_EN = """\
## 1. Why GW Strain Needs Special Care

Double-precision floating point has a machine epsilon of ~2.2×10⁻¹⁶ **near 1**:
it is the relative spacing of numbers near 1, not an absolute smallest
value. A strain of 10⁻²³ and its square, 10⁻⁴⁶, are both normal float64
numbers with ~15-16 significant digits; squaring a strain below about
10⁻¹⁵⁴ underflows toward the subnormal range. A floor is therefore needed
for `log(0)` and display range, not because small normal numbers have
already lost bits.
"""

S1_JA = """\
## 1. GW 歪みに特別な数値的注意が必要な理由

倍精度浮動小数点のマシンイプシロンは **1 の近傍では** ~2.2×10⁻¹⁶ です。これは絶対的な最小値ではなく、1 の近傍での相対的な間隔です。10⁻²³ の歪みとその二乗 10⁻⁴⁶ はどちらも通常の float64 数であり、有効桁は約 15〜16 桁保持されます。約 10⁻¹⁵⁴ より小さい歪みを二乗すると非正規数の範囲にアンダーフローします。したがってフロアが必要なのは、`log(0)` と表示範囲のためであり、小さな正規数がすでにビットを失っているからではありません。
"""

S1_CODE = """\
# Small normal numbers keep relative precision; floors guard log(0).
# Dividing h^2 by a bandwidth in Hz gives a PSD; h^2 alone is not one.
h_typical = 1e-23   # typical strain amplitude
h_tiny    = 1e-30   # below any physical source

h2_typical = h_typical**2   # 1e-46
h2_tiny    = h_tiny**2      # 1e-60

print(f"Typical h^2 : {h2_typical:.2e} (dimensionless; not a PSD until /Hz)")
print(f"Tiny h^2    : {h2_tiny:.2e}")
print(f"SAFE_FLOOR  : {SAFE_FLOOR:.2e}")
print()

# Safe log: floor first, then log
def safe_log10(x, floor=SAFE_FLOOR):
    return np.log10(np.maximum(x, floor))

val_typical = safe_log10(h2_typical)
val_tiny    = safe_log10(h2_tiny)
val_zero    = safe_log10(0.0)    # would be -inf without floor

print(f"safe_log10(h2_typical) = {val_typical:.2f}")
print(f"safe_log10(h2_tiny)    = {val_tiny:.2f}  "
      f"(floored to {safe_log10(SAFE_FLOOR):.1f} dB)")
print(f"safe_log10(0.0)         = {val_zero:.2f}  (not -inf!)")
"""

S2_EN = """\
## 2. Numerical Floors in ASD Computation

The median ASD below is computed with `ts.asd(..., method="median")`; that
Welch path does not apply an `EPS_PSD` floor internally. We therefore apply
a floor explicitly, and only for the log-scale plot, so zeros or tiny bins
do not produce -inf. The arbitrary `irfft` coefficients used to synthesize
the fixture are not a normalized ASD and are not plotted as a reference
curve.
"""

S2_JA = """\
## 2. ASD 計算における数値床

以下の中央値 ASD は `ts.asd(..., method="median")` で計算します。この Welch 経路は内部で `EPS_PSD` フロアを適用しません。そのためフロアは明示的に適用し、対数スケールプロットのためだけに使用します。これによりゼロや微小なビンが -inf を生じません。フィクスチャ合成に用いた任意の `irfft` 係数は正規化された ASD ではなく、参照曲線としてプロットしません。
"""

S2_CODE = """\
fs   = 4096.0
T    = 16.0
N    = int(T * fs)
rng  = np.random.default_rng(1)

# Create strain-scale data. The irfft coefficients are an arbitrary
# fixture template on the full-record grid, not a normalized ASD.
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

# Explicit floor, applied only for the log plot (ts.asd does not floor it)
asd_safe = np.maximum(asd.value, SAFE_FLOOR_STRAIN)

fig, ax = plt.subplots(figsize=(9, 4))
ax.loglog(freqs[1:], asd_safe[1:], color="steelblue", lw=1.5, label="ASD (display floor)")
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
over frequency gives a mean-square power. For a full-band PSD with
`detrend=False`, the integral includes the DC bin, so it represents
the mean square of the
samples; it equals the variance only when the mean is zero. The PSD unit
is strain² per hertz; multiplying by a frequency bin width in hertz gives
strain², whose square root is a dimensionless RMS strain.

The median ASD computed above is for plotting. A median Welch estimate is
not expected to integrate exactly to the time-domain RMS, so the checks
below use `scipy.signal` estimators on the original samples. Check A is a
one-sided boxcar periodogram over 20-512 Hz, compared with the direct RMS
of the same FFT-bin projection; the two agree to round-off, so the
tolerance is 1e-10. Check B is a full-band one-sided Hann Welch PSD using
4 s segments with 50% overlap and an arithmetic mean, compared with the
direct RMS of all samples; its integral over all bins estimates the
mean-square power. The 5% tolerance is for this lesson: Hann
windowing weights this finite, stationary fixture differently from the
unwindowed direct RMS, so check B is not an exact Parseval identity, and
5% is not a universal gate for other records.
"""

S3_JA = """\
## 3. astropy.units による単位一貫性の確認

gwexpy は全体を通して `astropy.units` を使用します。物理的検証とは、単位の算術が自己整合的であること（ASD² = PSD など）を確認することです。PSD を周波数方向に積分すると平均二乗パワーが得られます。全帯域 PSD で `detrend=False` の場合、積分には DC ビンが含まれるため、これはサンプルの平均二乗を表し、平均がゼロの場合にのみ分散と一致します。PSD の単位はひずみ²/Hz であり、周波数ビン幅（Hz）を掛けるとひずみ²となり、その平方根が無次元の RMS ひずみです。

上記の中央値 ASD はプロット用です。中央値 Welch 推定量が時間領域の RMS に厳密に積分できるとは限らないため、以下のチェックでは元のサンプルに対して `scipy.signal` 推定量を使用します。チェック A は 20-512 Hz の片側 boxcar ピリオドグラムを、同じ FFT ビン射影の直接 RMS と比較します。両者は丸め誤差の範囲で一致するため、許容値は 1e-10 です。チェック B は 4 秒セグメント・50% オーバーラップ・算術平均を用いた全帯域片側 Hann Welch PSD を、全サンプルの直接 RMS と比較します。全ビンに対するその積分は平均二乗パワーの推定値です。このレッスンでは許容値を 5% とします。Hann 窓はこの有限で定常なフィクスチャに直接 RMS とは異なる重み付けをするため、チェック B は厳密な Parseval 恒等式ではなく、5% は他のレコードに対する普遍的なゲートではありません。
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
# by a bin width in hertz gives a dimensionless mean-square power
# (strain^2). With detrend=False this includes DC, so it is a variance
# only for a zero-mean series.
psd_u = asd_u**2
print(f"ASD unit : {asd_u.unit}")
print(f"PSD unit : {psd_u.unit}")

from scipy import signal

# Shared settings for the RMS checks here and in the section 5 checklist,
# so the band, estimator choices and tolerances cannot diverge.
BAND_LOW_HZ = 20.0
BAND_HIGH_HZ = 512.0
PERIODOGRAM_TOLERANCE = 1e-10
WELCH_SEGMENT_SECONDS = 4.0
WELCH_TOLERANCE = 0.05


def sample_rate_hz(ts_data):
    # Return the sampling rate of a TimeSeries in hertz.
    rate = ts_data.sample_rate
    return float(rate.to_value("Hz")) if hasattr(rate, "to_value") else float(rate)


def rms_relative_error(rms_from_psd, rms_direct):
    # Relative RMS error, or inf when the comparison is undefined.
    if np.isfinite(rms_direct) and rms_direct > 0 and np.isfinite(rms_from_psd):
        return abs(rms_from_psd - rms_direct) / rms_direct
    return np.inf


def periodogram_rms(samples, rate_hz):
    # Check A: band-limited periodogram vs same-band direct RMS.
    # The 20 Hz lower bound excludes DC, so this integrates band
    # mean-square power. No resolved band bins returns
    # (0.0, 0.0, inf): undefined, never a pass.
    frequencies, density = signal.periodogram(
        samples, rate_hz, window="boxcar", detrend=False, scaling="density"
    )
    band = (frequencies >= BAND_LOW_HZ) & (frequencies <= BAND_HIGH_HZ)
    if len(frequencies) < 2 or not np.any(band):
        return 0.0, 0.0, np.inf
    df_hz = frequencies[1] - frequencies[0]
    density_u = density * (u.dimensionless_unscaled**2 / u.Hz)
    mean_power_u = np.sum(density_u[band] * (df_hz * u.Hz))
    rms_from_psd = float(np.sqrt(mean_power_u.value))
    direct_frequencies = np.fft.rfftfreq(len(samples), d=1.0 / rate_hz)
    assert np.array_equal(frequencies, direct_frequencies), "frequency grids differ"
    band_direct = (direct_frequencies >= BAND_LOW_HZ) & (
        direct_frequencies <= BAND_HIGH_HZ
    )
    filtered = np.fft.irfft(
        np.where(band_direct, np.fft.rfft(samples), 0.0), n=len(samples)
    )
    rms_direct = float(np.sqrt(np.mean(filtered**2)))
    return rms_from_psd, rms_direct, rms_relative_error(rms_from_psd, rms_direct)


def welch_rms(samples, rate_hz):
    # Check B: full-band Welch vs direct RMS, all bins incl. DC/Nyquist.
    # Mean-square power as in check A. The 4 s segment is capped at the
    # record length and overlap is derived as 50% of the segment used;
    # the 16 s fixture uses full 4 s segments.
    if len(samples) == 0:
        return 0.0, 0.0, np.inf
    nperseg = min(int(WELCH_SEGMENT_SECONDS * rate_hz), len(samples))
    if nperseg < 2:
        return 0.0, 0.0, np.inf
    frequencies, density = signal.welch(
        samples,
        rate_hz,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend=False,
        scaling="density",
        average="mean",
    )
    df_hz = frequencies[1] - frequencies[0]
    density_u = density * (u.dimensionless_unscaled**2 / u.Hz)
    mean_power_u = np.sum(density_u * (df_hz * u.Hz))
    rms_from_psd = float(np.sqrt(mean_power_u.value))
    rms_direct = float(np.sqrt(np.mean(samples**2)))
    return rms_from_psd, rms_direct, rms_relative_error(rms_from_psd, rms_direct)


samples = noise  # the original seeded time series from section 2
rate_hz = sample_rate_hz(ts)

# --- Check A: band-limited periodogram vs. same-band direct RMS ---
rms_a_from_psd, rms_a_direct, rel_error_a = periodogram_rms(samples, rate_hz)
assert np.isfinite(rms_a_direct) and rms_a_direct > 0, (
    f"direct RMS is not finite and positive: {rms_a_direct!r}"
)
print("Check A (20-512 Hz periodogram):")
print(f"  RMS from PSD integral : {rms_a_from_psd:.4e} (dimensionless)")
print(f"  RMS direct (same band): {rms_a_direct:.4e} (dimensionless)")
print(f"  Relative error        : {rel_error_a:.3e} (tolerance 1e-10)")
assert rel_error_a < PERIODOGRAM_TOLERANCE, (
    "periodogram RMS disagrees with direct RMS"
)
print("PASS: Check A agrees with the direct RMS to round-off")

# --- Check B: full-band Welch PSD vs. direct RMS ---
rms_b_from_psd, rms_b_direct, rel_error_b = welch_rms(samples, rate_hz)
assert np.isfinite(rms_b_direct) and rms_b_direct > 0, (
    f"direct RMS is not finite and positive: {rms_b_direct!r}"
)
print("Check B (full-band Welch):")
print(f"  RMS from PSD integral : {rms_b_from_psd:.4e} (dimensionless)")
print(f"  RMS direct (full band): {rms_b_direct:.4e} (dimensionless)")
print(f"  Relative error        : {rel_error_b:.3e} (tolerance 0.05)")
assert rel_error_b < WELCH_TOLERANCE, "Welch RMS disagrees with direct RMS"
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

The bin-to-bin ratio and Nyquist-peak checks are diagnostic heuristics
only. A real narrow spectral line can trigger the ratio check, and a
Nyquist bin that is not the peak cannot rule out aliasing.
"""

S5_JA = """\
## 5. 物理健全性チェックリスト

結果が信頼され共有される前に、すべての ASD パイプラインが通過すべき体系的なテスト群です。

RMS チェックでは、PSD から得た RMS と直接 RMS の両方と、実際の相対誤差を表示します。最後のゼロ近傍の例は両方の RMS チェックに不合格になるべきです。分母にフロアを使うことで、不合格の比較が合格に変わってはいけません。

隣接ビン間の比とナイキストピークのチェックは診断用のヒューリスティクスにすぎません。実際の狭いスペクトル線が比のチェックに該当することがあり、ナイキストビンがピークでないことはエイリアシングを否定しません。
"""

S5_CODE = """\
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

    # --- Tests 4a/4b: RMS comparisons (shared helpers from section 3) ---
    # The helpers reuse this series' own samples and sampling rate, and
    # the same band, estimator settings and tolerances as section 3.
    # The median ASD above is for plotting and is not used here. With no
    # resolved band bins, or a nonpositive/nonfinite direct reference,
    # the relative error is undefined (inf) and the check fails.
    samples_check = ts_data.value
    rate_check_hz = sample_rate_hz(ts_data)

    rms_p, rms_p_direct, rel_p = periodogram_rms(samples_check, rate_check_hz)
    periodogram_agree = bool(np.isfinite(rel_p) and rel_p < PERIODOGRAM_TOLERANCE)
    results["rms_periodogram_agree"] = (
        "PASS" if periodogram_agree else "FAIL",
        periodogram_agree,
    )
    rel_p_text = f"{rel_p:.3e} (finite)" if np.isfinite(rel_p) else "undefined (inf)"
    print(
        f"  rms_periodogram_agree [{label}]: PSD RMS={rms_p:.4e}, "
        f"direct RMS={rms_p_direct:.4e}, relative error={rel_p_text} "
        f"(tolerance 1e-10)"
    )

    rms_w, rms_w_direct, rel_w = welch_rms(samples_check, rate_check_hz)
    welch_agree = bool(np.isfinite(rel_w) and rel_w < WELCH_TOLERANCE)
    results["rms_welch_agree"] = (
        "PASS" if welch_agree else "FAIL",
        welch_agree,
    )
    rel_w_text = f"{rel_w:.3e} (finite)" if np.isfinite(rel_w) else "undefined (inf)"
    print(
        f"  rms_welch_agree [{label}]: PSD RMS={rms_w:.4e}, "
        f"direct RMS={rms_w_direct:.4e}, relative error={rel_w_text} "
        f"(tolerance 0.05)"
    )

    # --- Test 5 (diagnostic heuristic): no >20x bin-to-bin jump ---
    # A real narrow line can trigger this; treat it as a prompt to
    # inspect the spectrum, not as proof of a pipeline error.
    ratio = vals[1:] / np.maximum(vals[:-1], SAFE_FLOOR_STRAIN)
    no_spike = np.all((ratio < 20.0) & (ratio > 0.05))
    results["no_spike"] = ("PASS" if no_spike else "FAIL", no_spike)

    # --- Test 6 (diagnostic heuristic): Nyquist bin is not the peak ---
    # This cannot rule out aliasing: aliased power need not peak at
    # Nyquist, and the peak bin is only a rough aliasing hint.
    nyq_idx = len(vals) - 1
    peak_idx = np.argmax(vals)
    nyquist_not_peak = peak_idx != nyq_idx
    results["nyquist_not_peak"] = (
        "PASS" if nyquist_not_peak else "FAIL",
        nyquist_not_peak,
    )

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
| `EPS_PSD` | Project PSD-scale constant (not applied inside `ts.asd()`) | Explicit scale-appropriate PSD regularisation only |
| `EPS_COHERENCE` | Project constant for coherence-denominator clipping | Not applied by `ts.coherence()` in this lesson |
| `eps_for_dtype(dtype)` | Machine epsilon for the working dtype | When mixing float32/float64 |
| `safe_log_scale(x, dynamic_range_db=db)` | dB conversion with bounded dynamic range | All dB / log plots |
| `safe_epsilon(x)` | Data-relative epsilon | Adaptive thresholding |

**Physics sanity checklist for ASD pipelines:**
- [ ] No NaN or Inf in the output
- [ ] All bins ≥ `SAFE_FLOOR_STRAIN` (1e-50 strain/√Hz)
- [ ] PSD integral gives finite, positive RMS
- [ ] Periodogram RMS in 20-512 Hz and full-band Welch RMS agree with direct RMS (tolerances 1e-10 and 5%)
- [ ] No >20x amplitude jump between adjacent bins (diagnostic heuristic; real lines can trigger it)
- [ ] Nyquist bin is not the dominant peak (diagnostic only; does not rule out aliasing)
"""

SUMMARY_JA = """\
## まとめ

| ツール | 目的 | 使用場面 |
|-------|------|---------|
| `SAFE_FLOOR` | 絶対フロア（1e-50） | `log10(x)` 前 |
| `EPS_PSD` | プロジェクトの PSD スケール定数（`ts.asd()` 内部では適用されない） | 明示的でスケールに適した PSD 正則化のみ |
| `EPS_COHERENCE` | コヒーレンス分母クリッピング用のプロジェクト定数 | このレッスンの `ts.coherence()` では適用されない |
| `eps_for_dtype(dtype)` | 作業 dtype のマシンイプシロン | float32/float64 混合時 |
| `safe_log_scale(x, dynamic_range_db=db)` | 動的範囲制限付き dB 変換 | 全 dB/ログプロット |
| `safe_epsilon(x)` | データ相対イプシロン | 適応的閾値処理 |

**ASD パイプラインの物理健全性チェックリスト：**
- [ ] 出力に NaN または Inf がない
- [ ] 全ビンが `SAFE_FLOOR_STRAIN`（1e-50 strain/√Hz）以上
- [ ] PSD 積分が有限・正の RMS を与える
- [ ] 20-512 Hz のピリオドグラム RMS と全帯域 Welch RMS が直接 RMS と一致（許容値 1e-10 と 5%）
- [ ] 隣接ビン間に 20 倍超の振幅ジャンプがない（診断用ヒューリスティクス。実際の線で該当しうる）
- [ ] ナイキストビンが支配的でない（診断のみ。エイリアシングを否定しない）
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
        "One of gwexpy's design principles is **numerical safety for GW-scale quantities**. Gravitational-wave strain is ~10⁻²³, which is far above the smallest normal float64 numbers (~10⁻³⁰⁸), so small magnitude alone does not lose relative precision. Errors arise instead from zeros and underflow, from unit or normalization mistakes, and from applying log or division at zero.",
        "gwexpy の設計原則のひとつは **GW スケール量に対する数値的安全性** です。重力波歪みは ~10⁻²³ であり、float64 の最小の正規数（~10⁻³⁰⁸）よりはるかに大きいため、絶対値が小さいだけでは相対精度は失われません。誤りは、ゼロやアンダーフロー、単位や正規化の誤り、ゼロでの対数や除算から生じます。",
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
        "Double-precision floating point has a machine epsilon of ~2.2×10⁻¹⁶ **near 1**: it is the relative spacing of numbers near 1, not an absolute smallest value. A strain of 10⁻²³ and its square, 10⁻⁴⁶, are both normal float64 numbers with ~15-16 significant digits; squaring a strain below about 10⁻¹⁵⁴ underflows toward the subnormal range. A floor is therefore needed for `log(0)` and display range, not because small normal numbers have already lost bits.",
        "倍精度浮動小数点のマシンイプシロンは **1 の近傍では** ~2.2×10⁻¹⁶ です。これは絶対的な最小値ではなく、1 の近傍での相対的な間隔です。10⁻²³ の歪みとその二乗 10⁻⁴⁶ はどちらも通常の float64 数であり、有効桁は約 15〜16 桁保持されます。約 10⁻¹⁵⁴ より小さい歪みを二乗すると非正規数の範囲にアンダーフローします。したがってフロアが必要なのは、`log(0)` と表示範囲のためであり、小さな正規数がすでにビットを失っているからではありません。",
    ),
    ("2. Numerical Floors in ASD Computation", "2\\. ASD 計算における数値床"),
    (
        'The median ASD below is computed with `ts.asd(..., method="median")`; that Welch path does not apply an `EPS_PSD` floor internally. We therefore apply a floor explicitly, and only for the log-scale plot, so zeros or tiny bins do not produce -inf. The arbitrary `irfft` coefficients used to synthesize the fixture are not a normalized ASD and are not plotted as a reference curve.',
        '以下の中央値 ASD は `ts.asd(..., method="median")` で計算します。この Welch 経路は内部で `EPS_PSD` フロアを適用しません。そのためフロアは明示的に適用し、対数スケールプロットのためだけに使用します。これによりゼロや微小なビンが -inf を生じません。フィクスチャ合成に用いた任意の `irfft` 係数は正規化された ASD ではなく、参照曲線としてプロットしません。',
    ),
    (
        "3. Unit-Consistent Operations with astropy.units",
        "3\\. astropy.units による単位一貫性の確認",
    ),
    (
        "gwexpy uses `astropy.units` throughout. Physical validation means checking that unit arithmetic is self-consistent: ASD² = PSD, and a PSD integrated over frequency gives a mean-square power. For a full-band PSD with `detrend=False`, the integral includes the DC bin, so it represents the mean square of the samples; it equals the variance only when the mean is zero. The PSD unit is strain² per hertz; multiplying by a frequency bin width in hertz gives strain², whose square root is a dimensionless RMS strain.",
        "gwexpy は全体を通して `astropy.units` を使用します。物理的検証とは、単位の算術が自己整合的であること（ASD² = PSD など）を確認することです。PSD を周波数方向に積分すると平均二乗パワーが得られます。全帯域 PSD で `detrend=False` の場合、積分には DC ビンが含まれるため、これはサンプルの平均二乗を表し、平均がゼロの場合にのみ分散と一致します。PSD の単位はひずみ²/Hz であり、周波数ビン幅（Hz）を掛けるとひずみ²となり、その平方根が無次元の RMS ひずみです。",
    ),
    (
        "The median ASD computed above is for plotting. A median Welch estimate is not expected to integrate exactly to the time-domain RMS, so the checks below use `scipy.signal` estimators on the original samples. Check A is a one-sided boxcar periodogram over 20-512 Hz, compared with the direct RMS of the same FFT-bin projection; the two agree to round-off, so the tolerance is 1e-10. Check B is a full-band one-sided Hann Welch PSD using 4 s segments with 50% overlap and an arithmetic mean, compared with the direct RMS of all samples; its integral over all bins estimates the mean-square power. The 5% tolerance is for this lesson: Hann windowing weights this finite, stationary fixture differently from the unwindowed direct RMS, so check B is not an exact Parseval identity, and 5% is not a universal gate for other records.",
        "上記の中央値 ASD はプロット用です。中央値 Welch 推定量が時間領域の RMS に厳密に積分できるとは限らないため、以下のチェックでは元のサンプルに対して `scipy.signal` 推定量を使用します。チェック A は 20-512 Hz の片側 boxcar ピリオドグラムを、同じ FFT ビン射影の直接 RMS と比較します。両者は丸め誤差の範囲で一致するため、許容値は 1e-10 です。チェック B は 4 秒セグメント・50% オーバーラップ・算術平均を用いた全帯域片側 Hann Welch PSD を、全サンプルの直接 RMS と比較します。全ビンに対するその積分は平均二乗パワーの推定値です。このレッスンでは許容値を 5% とします。Hann 窓はこの有限で定常なフィクスチャに直接 RMS とは異なる重み付けをするため、チェック B は厳密な Parseval 恒等式ではなく、5% は他のレコードに対する普遍的なゲートではありません。",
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
    (
        "The bin-to-bin ratio and Nyquist-peak checks are diagnostic heuristics only. A real narrow spectral line can trigger the ratio check, and a Nyquist bin that is not the peak cannot rule out aliasing.",
        "隣接ビン間の比とナイキストピークのチェックは診断用のヒューリスティクスにすぎません。実際の狭いスペクトル線が比のチェックに該当することがあり、ナイキストビンがピークでないことはエイリアシングを否定しません。",
    ),
    ("Summary", "まとめ"),
    ("Tool", "ツール"),
    ("Purpose", "目的"),
    ("When to use", "使いどき"),
    ("`SAFE_FLOOR`", "`SAFE_FLOOR`"),
    ("Absolute floor (1e-50) for log ops", "絶対フロア（1e-50）"),
    ("Before any `log10(x)` call", "`log10(x)` 前"),
    ("`EPS_PSD`", "`EPS_PSD`"),
    (
        "Project PSD-scale constant (not applied inside `ts.asd()`)",
        "プロジェクトの PSD スケール定数（`ts.asd()` 内部では適用されない）",
    ),
    (
        "Explicit scale-appropriate PSD regularisation only",
        "明示的でスケールに適した PSD 正則化のみ",
    ),
    ("`EPS_COHERENCE`", "`EPS_COHERENCE`"),
    (
        "Project constant for coherence-denominator clipping",
        "コヒーレンス分母クリッピング用のプロジェクト定数",
    ),
    (
        "Not applied by `ts.coherence()` in this lesson",
        "このレッスンの `ts.coherence()` では適用されない",
    ),
    ("`eps_for_dtype(dtype)`", "`eps_for_dtype(dtype)`"),
    ("Machine epsilon for the working dtype", "作業 dtype のマシンイプシロン"),
    ("When mixing float32/float64", "float32/float64 混合時"),
    (
        "`safe_log_scale(x, dynamic_range_db=db)`",
        "`safe_log_scale(x, dynamic_range_db=db)`",
    ),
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
        "No >20x amplitude jump between adjacent bins (diagnostic heuristic; real lines can trigger it)",
        "隣接ビン間に 20 倍超の振幅ジャンプがない（診断用ヒューリスティクス。実際の線で該当しうる）",
    ),
    (
        "Nyquist bin is not the dominant peak (diagnostic only; does not rule out aliasing)",
        "ナイキストビンが支配的でない（診断のみ。エイリアシングを否定しない）",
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
