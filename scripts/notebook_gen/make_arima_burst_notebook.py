"""Generate both ``case_arima_burst_search`` notebooks from one source.

* ``docs_redesign`` (published site): English only; Japanese comes from gettext.
* ``docs/web/en`` (legacy input): paired English/Japanese markdown cells.

Outputs are not stored; the documentation build executes the notebooks.
"""

import json
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent.parent
WEB_PATH = REPO_ROOT / "docs/web/en/user_guide/tutorials/case_arima_burst_search.ipynb"
REDESIGN_PATH = (
    REPO_ROOT / "docs_redesign/how-to/case-studies/case_arima_burst_search.ipynb"
)

INSTALL_CODE = """# Install gwexpy with pinned versions of core dependencies for reproducibility on Colab

%pip install -q "gwexpy[all]" "gwpy<5.0.0" "numpy<2.0.0" "scipy<1.13.0" "astropy<7.0.0"
"""

SETUP_CODE = """import warnings

with warnings.catch_warnings():

    import matplotlib.pyplot as plt
    import numpy as np
    import sklearn.utils.validation

    # Monkeypatch for pmdarima compatibility with scikit-learn >= 1.6
    _orig_check_array = sklearn.utils.validation.check_array

    def _patched_check_array(*args, **kwargs):
        kwargs.pop("force_all_finite", None)
        return _orig_check_array(*args, **kwargs)

    sklearn.utils.validation.check_array = _patched_check_array

    warnings.filterwarnings(
        "ignore", message=r".*force_all_finite.*", category=FutureWarning
    )
    warnings.filterwarnings("ignore", category=FutureWarning, module=r"sklearn\\..*")
    warnings.filterwarnings("ignore", category=FutureWarning, module=r"pmdarima\\..*")

    from gwexpy.frequencyseries import FrequencySeries
    from gwexpy.noise.wave import from_asd
    from gwexpy.timeseries import TimeSeries
"""

NOISE_CODE = """# === Parameters ===
sample_rate = 4096  # Hz
duration = 16  # seconds
seed = 42

# === Noise amplitude spectral density ===
try:
    from gwexpy.noise.gwinc_ import from_pygwinc

    # aLIGO design sensitivity
    asd = from_pygwinc("aLIGO", fmin=10.0, fmax=sample_rate / 2, df=1.0 / duration)
    noise_model_name = "aLIGO (pygwinc)"
except ImportError:
    # Fallback if pygwinc is not installed: a simple analytic detector-like curve
    freqs = np.arange(0.0, sample_rate / 2 + 1.0 / duration, 1.0 / duration)
    values = 4e-24 * np.sqrt(
        1 + (50 / np.maximum(freqs, 10.0)) ** 4 + (freqs / 300) ** 2
    )
    values[freqs < 10.0] = 0.0
    asd = FrequencySeries(values, f0=0.0, df=1.0 / duration, unit="strain / Hz(1/2)")
    noise_model_name = "Analytic detector-like noise"

noise = from_asd(
    asd, duration=duration, sample_rate=sample_rate, seed=seed, name="detector_noise"
)

print(f"Noise model: {noise_model_name}")
print(f"Sample count: {len(noise)}, dt={noise.dt}, duration={duration}s")
print(f"Noise standard deviation: {noise.value.std():.3g}")

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(noise.times.value, noise.value)
ax.set_xlabel("Time from the start of the data [s]")
ax.set_ylabel("Noise [strain]")
ax.set_title(f"Simulated Detector Noise: {noise_model_name}")
ax.grid(True, alpha=0.3)
plt.show()
"""

INJECTION_CODE = """def make_sine_gaussian(duration, sample_rate, t_center, freq, tau, amplitude, t0=0.0):
    \"\"\"Generate a Sine-Gaussian pulse\"\"\"
    t = np.arange(0, duration, 1.0 / sample_rate)
    envelope = amplitude * np.exp(-((t - t_center) ** 2) / (2 * tau**2))
    signal = envelope * np.sin(2 * np.pi * freq * (t - t_center))
    return TimeSeries(
        signal, sample_rate=sample_rate, t0=t0, name=f"SG_burst_f{freq}_tau{tau}"
    )


def optimal_snr(signal):
    \"\"\"Matched-filter (optimal) SNR of a signal against the noise ASD.\"\"\"
    dt = signal.dt.value
    spectrum = np.fft.rfft(signal.value) * dt
    freqs = np.fft.rfftfreq(len(signal), dt)
    band = freqs >= 10.0
    noise_asd = np.interp(freqs[band], asd.frequencies.value, asd.value)
    power = np.abs(spectrum[band] / noise_asd) ** 2
    return float(np.sqrt(4 * np.sum(power) * (freqs[1] - freqs[0])))


# === Burst signal parameters ===
burst_time = 12.0  # injection time (in the second half)
burst_freq = 250.0  # Hz
burst_tau = 0.002  # seconds
burst_snr = 12.0  # matched-filter SNR

reference = make_sine_gaussian(
    duration, sample_rate, burst_time, burst_freq, burst_tau, 1e-21
)
burst_amp = 1e-21 * burst_snr / optimal_snr(reference)
burst = make_sine_gaussian(
    duration, sample_rate, burst_time, burst_freq, burst_tau, burst_amp
)
print(f"Burst peak amplitude: {burst_amp:.3g} (matched-filter SNR {burst_snr:g})")

# === Injection ===
data_with_signal = TimeSeries(
    noise.value + burst.value,
    sample_rate=sample_rate,
    t0=noise.t0,
    unit="strain",
    name="data_with_burst",
)

# === Visualization ===
fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
axes[0].plot(noise.times.value, noise.value, label="Noise only", color="gray")
axes[0].legend(loc="upper right")
axes[1].plot(burst.times.value, burst.value, label="Burst signal", color="tab:red")
axes[1].legend(loc="upper right")
axes[2].plot(
    data_with_signal.times.value,
    data_with_signal.value,
    label="Noise + Burst",
    color="tab:green",
)
axes[2].legend(loc="upper right")
for ax in axes:
    ax.set_ylabel("Strain")
axes[2].set_xlabel("Time from the start of the data [s]")
plt.suptitle("Data Preparation: Noise and Signal Injection")
plt.tight_layout()
plt.show()
"""

TRAINING_CODE = """# === Low-pass filter and downsample (4096 Hz -> 1024 Hz) ===
# resample() applies an anti-aliasing filter. The new Nyquist frequency (512 Hz)
# is well above the 250 Hz burst.
analysis_rate = 1024
data = data_with_signal.resample(analysis_rate)

# === Normalize to order unity ===
# The first 8 seconds contain no burst. Skip the filter edge at the start.
train_raw = data.crop(0.5, 8.0)
offset = float(train_raw.value.mean())
scale = float(np.std(np.diff(train_raw.value)))  # rough size of the driving noise
normalized = TimeSeries((data.value - offset) / scale, t0=data.t0, dt=data.dt)
train_data = normalized.crop(0.5, 8.0)

print(f"Training data: {len(train_data)} samples, Fs={train_data.sample_rate}")
print(f"Scale factor: {scale:.3g}")

# fit_arima: select the order with Auto-ARIMA (may take some time)
# Limited search range for speed. Falls back to a fixed order if pmdarima is not available.
try:
    result = train_data.fit_arima(
        auto=True, auto_kwargs={"max_p": 3, "max_q": 3, "seasonal": False}
    )
    print("\\nARIMA Fit Summary (Auto-ARIMA):")
except ImportError:
    print("\\npmdarima not found. Falling back to fixed order (16, 0, 0).")
    result = train_data.fit_arima(order=(16, 0, 0), trend="c")
    print("\\nARIMA Fit Summary (Fixed Order):")

# Keep the model summary and diagnostics, including the sample range and
# condition number. The date and time refer only to when the table was printed.
summary = result.summary()
for row in summary.tables[0]:
    for label, value in zip(row, row[1:]):
        if str(label.data).strip() in ("Date:", "Time:"):
            label.data = value.data = ""
print(summary)
"""

RESIDUAL_CODE = """# === Apply the trained model (without refitting) ===
analysis = normalized.crop(0.5, 15.5)
applied = result.res.apply(analysis.value)

# Restore the original amplitude and unit
residuals = TimeSeries(
    np.asarray(applied.resid) * scale,
    t0=analysis.t0,
    dt=analysis.dt,
    unit=data_with_signal.unit,
)

# The first residuals have no past samples to predict from: discard them
warmup = 64
residuals = residuals[warmup:]

# === Threshold (5 sigma of the signal-free training residuals) ===
sigma = float(residuals.crop(end=8.0).value.std())
threshold = 5.0 * sigma
test_resid = residuals.crop(start=8.0)

trigger_mask = np.abs(test_resid.value) > threshold
trigger_times = test_resid.times.value[trigger_mask]
print(f"Residual sigma: {sigma:.3g}")
print(f"Triggered samples in the test segment: {trigger_mask.sum()} / {len(test_resid)}")
if trigger_mask.any():
    print(f"Trigger times: {trigger_times.min():.4f} to {trigger_times.max():.4f} s")

# === Visualization ===
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(test_resid.times.value, test_resid.value, label="Residuals", color="gray")
ax.axhline(threshold, color="red", ls="--", label="Detection Threshold (5 sigma)")
ax.axhline(-threshold, color="red", ls="--")
ax.scatter(
    trigger_times,
    test_resid.value[trigger_mask],
    color="tab:red",
    s=40,
    zorder=5,
    label="Trigger Detected",
)
ax.set_xlabel("Time [s]")
ax.set_ylabel(f"Residual [{test_resid.unit}]")
ax.set_title("Search Results: Residuals and Triggers")
ax.legend(loc="upper right")
ax.grid(True, alpha=0.3)
plt.show()
"""

EVALUATION_CODE = """# === Monte Carlo evaluation ===
snr_values = [4, 5, 6, 7, 8, 10, 12]
thresholds = [4, 5]  # in units of sigma
n_trials = 200


def residual_in_sigma(values):
    \"\"\"|residual| / sigma of a 4 s trial, processed like the data above.\"\"\"
    trial = TimeSeries(values, sample_rate=sample_rate, t0=0.0)
    trial = trial.resample(analysis_rate).crop(0.5, 3.5)
    resid = result.res.apply((trial.value - offset) / scale).resid
    resid = np.asarray(resid)[warmup:] * scale
    return np.abs(resid) / sigma, trial.times.value[warmup:]


# Independent noise realizations with fixed seeds
trials = [
    from_asd(asd, duration=4, sample_rate=sample_rate, seed=1000 + i).value
    for i in range(n_trials)
]

# False alarms: noise-only trials with any sample above the threshold
noise_peaks = np.array([residual_in_sigma(x)[0].max() for x in trials])

unit_burst = make_sine_gaussian(4, sample_rate, 2.0, burst_freq, burst_tau, 1e-21)
unit_snr = optimal_snr(unit_burst)

# Detections: a sample above the threshold within 10 ms of the injection
signal_peaks = []
for snr in snr_values:
    signal = unit_burst.value * snr / unit_snr
    peaks = []
    for x in trials:
        resid, times = residual_in_sigma(x + signal)
        peaks.append(resid[np.abs(times - 2.0) <= 0.01].max())
    signal_peaks.append(np.array(peaks))

false_alarm = {k: float(np.mean(noise_peaks > k)) for k in thresholds}
detection = {k: [float(np.mean(p > k)) for p in signal_peaks] for k in thresholds}

print("SNR     " + "".join(f"{snr:>7g}" for snr in snr_values))
for k in thresholds:
    print(f"{k} sigma " + "".join(f"{rate:7.1%}" for rate in detection[k]))
for k in thresholds:
    print(
        f"False-alarm fraction at {k} sigma: {false_alarm[k]:.1%} "
        f"of {n_trials} noise-only trials (about 3 s each)"
    )

plt.figure(figsize=(8, 4))
for k in thresholds:
    plt.plot(snr_values, detection[k], "o-", label=f"{k} sigma threshold")
plt.xlabel("Injected matched-filter SNR")
plt.ylabel("Detection Rate")
plt.title("Sensitivity Curve")
plt.ylim(-0.05, 1.05)
plt.legend()
plt.grid(True)
plt.show()
"""

TITLE_EN = """# ARIMA-Based Burst Detection
# Idea sketch for burst gravitational-wave searches
"""
TITLE_JA = """# ARIMA を用いたバーストイベント検出
# バースト重力波探索のアイデアスケッチ
"""
BADGE_EN = """
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tatsuki-washimi/gwexpy/blob/main/docs/web/en/user_guide/tutorials/case_arima_burst_search.ipynb)
"""
BADGE_JA = """
[![Colab で開く](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tatsuki-washimi/gwexpy/blob/main/docs/web/en/user_guide/tutorials/case_arima_burst_search.ipynb)
"""

INTRO_EN = """
## Introduction
Detector data are dominated by approximately stationary background noise, while burst gravitational waves (for example from core-collapse supernovae) appear as short, non-stationary transients embedded in that noise.

This notebook demonstrates the idea of using an **autoregressive model (ARIMA)** to learn the stationary background and make burst-like residuals stand out. It is a simple example of an unmodeled search strategy that does not rely on waveform templates.

### References
- Autoregressive Search of Gravitational Waves: Denoising (ARIMA_DeNoise.pdf)
- BEACON: Autoregressive Search for Unmodeled transients (BEACON.pdf)
- Sparkler: Autoregressive Search of Unmodeled GW (Sparkler_1min.pdf)
"""
INTRO_JA = """
## はじめに
検出器データは近似的に定常な背景ノイズに支配されており、バースト重力波（例：コアコラプス超新星由来）はそのノイズ中に埋め込まれた短時間の非定常過渡現象として現れます。

本ノートブックでは、**自己回帰モデル（ARIMA）** を用いて定常背景を学習し、バースト的な残差を際立たせるアイデアを示します。これは波形テンプレートに依存しない、アンモデルド探索戦略の基本的な例です。

### 参考文献
- Autoregressive Search of Gravitational Waves: Denoising (ARIMA_DeNoise.pdf)
- BEACON: Autoregressive Search for Unmodeled transients (BEACON.pdf)
- Sparkler: Autoregressive Search of Unmodeled GW (Sparkler_1min.pdf)
"""

SECTIONS = {
    "noise": (
        """## 1. Generate detector noise
First we simulate detector background noise. When available we use the aLIGO design sensitivity; otherwise we fall back to a simple analytic detector-like curve. The numbers quoted in the summary are for the aLIGO case.
""",
        """## 1. 検出器ノイズの生成
まず検出器の背景ノイズをシミュレートします。利用できる場合は aLIGO の設計感度を使用し、利用できない場合は検出器に似た簡単な解析曲線にフォールバックします。まとめに示す数値は aLIGO の場合のものです。
""",
    ),
    "injection": (
        """## 2. Inject a burst signal
We inject a sine-Gaussian burst into the second half of the data and use it as the test segment. The amplitude is set by the matched-filter signal-to-noise ratio (SNR), the value an ideal search with a known waveform would reach.
""",
        """## 2. バースト信号の注入
サイン・ガウスバーストをデータの後半に注入し、それをテストセグメントとして使用します。振幅は整合フィルタの信号対雑音比（SNR）で指定します。これは波形が既知の理想的な探索で得られる値です。
""",
    ),
    "training": (
        """## 3. Learn the background with ARIMA
We fit an ARIMA model on the first 8 seconds, where no burst is present, so that the model captures the stationary background statistics. Two preparations are needed:

- **Downsample with a low-pass filter.** Taking every n-th sample without a filter folds high-frequency noise into the analysis band. A signal near the new Nyquist frequency can also be largely lost, depending on where the samples fall.
- **Normalize the data.** ARIMA fitting in gwexpy depends on the data amplitude and can return wrong results without a warning for strain-sized values. We fit data of order unity and multiply the residuals by the scale factor afterwards.
""",
        """## 3. ARIMA による背景学習
バーストが存在しない最初の 8 秒間のデータに ARIMA モデルをフィットし、定常背景の統計的特性をモデルに学習させます。その前に 2 つの準備が必要です。

- **低域通過フィルタを通して間引きます。** フィルタを通さずに n 点ごとのサンプルを取り出すと、高周波の雑音が解析帯域に折り返します。また、新しいナイキスト周波数に近い信号は、サンプルを取る位置によっては大部分が失われます。
- **データを正規化します。** gwexpy の ARIMA の当てはめはデータの大きさに依存し、strain の大きさの値では警告なしに誤った結果を返すことがあります。大きさが 1 程度のデータに当てはめ、後で残差に尺度を掛けて戻します。
""",
    ),
    "residual": (
        """## 4. Compute residuals and detect anomalies
We apply the trained model, without refitting it, and inspect the residuals. Stationary noise should leave small residuals, while an unmodeled burst produces a localized excess.
""",
        """## 4. 残差の計算と異常検出
学習したモデルを再適合せずに適用し、残差を調べます。定常ノイズでは残差が小さく収まりますが、モデル化されていないバーストが存在すると局所的な過剰が生じます。
""",
    ),
    "evaluation": (
        """## 5. Evaluate performance versus SNR
Finally we repeat the injection for several SNR values and many noise realizations, and count false alarms on noise alone with the same thresholds.
""",
        """## 5. SNR に対する性能評価
最後に、複数の SNR と多数のノイズ実現でバースト注入を繰り返し、同じしきい値でノイズのみの場合の誤警報も数えます。
""",
    ),
}

SUMMARY_EN = """## Summary

### What this example shows
With the aLIGO noise model and the fixed random seeds used here:

- **Threshold 5 sigma**: none of the 200 noise-only trials raised a false alarm. A burst of SNR 5 was found in only a few percent of the trials, SNR 8 in about two thirds, and SNR 10 or more in nearly all of them.
- **Threshold 4 sigma**: the detection rate is higher (about 55% at SNR 6), but about one noise-only trial in six raised a false alarm.
- **Limits**: weak bursts (SNR 5 and below) are mostly missed. The ARIMA residual only approximately whitens the noise and uses no information about the waveform. Zero false alarms in 200 short trials does not determine the false-alarm rate of a long observation.

### Key ideas behind ARIMA-based burst searches
1. **Background suppression**: model and subtract stationary noise to improve the visibility of transients.
2. **Residual analysis**: monitor deviations from the expected residual distribution to identify unmodeled events.

Production pipelines such as BEACON extend this idea to multiple channels and coherence checks, but this notebook captures the core intuition in a compact example.
"""
SUMMARY_JA = """## まとめ

### この例で分かること
ここで使った aLIGO ノイズモデルと固定した乱数の種では、次の結果になります。

- **しきい値 5 sigma**: ノイズのみの 200 試行で誤警報はありませんでした。SNR 5 のバーストが見つかる試行は数 % にとどまり、SNR 8 では約 3 分の 2、SNR 10 以上ではほぼすべてで検出できます。
- **しきい値 4 sigma**: 検出率は上がりますが（SNR 6 で約 55%）、ノイズのみの試行の約 6 回に 1 回で誤警報が出ます。
- **限界**: 弱いバースト（SNR 5 以下）はほとんど見逃されます。ARIMA の残差はノイズを近似的に白色化するだけで、波形の情報を使いません。短い 200 試行で誤警報がゼロでも、長時間観測の誤警報率は定まりません。

### ARIMA を用いたバースト探索の核心的なアイデア
1. **背景抑制**: 定常ノイズをモデル化・差し引きすることで、過渡現象の視認性を向上させる。
2. **残差解析**: 期待される残差分布からの逸脱を監視し、モデル化されていないイベントを同定する。

BEACON などの本番パイプラインはこのアイデアを複数チャンネルおよびコヒーレンスチェックへと拡張していますが、本ノートブックはその核心的な直観をコンパクトな例で示しています。
"""

# (markdown (en, ja), following code cell)
BODY = [
    (SECTIONS["noise"], NOISE_CODE),
    (SECTIONS["injection"], INJECTION_CODE),
    (SECTIONS["training"], TRAINING_CODE),
    (SECTIONS["residual"], RESIDUAL_CODE),
    (SECTIONS["evaluation"], EVALUATION_CODE),
]

# Cell ids of the bilingual notebook (each English/Japanese pair shares one id)
WEB_MARKDOWN_IDS = [
    "62922156",
    "07da087d",
    "44439882",
    "1905efcc",
    "3e3d1a92",
    "c1c71550",
    "45c9d34c",
]
WEB_CODE_IDS = [
    "54f63b5c",
    "766f835a",
    "2dc3ff90",
    "9bbff842",
    "923def24",
    "999f76a6",
]


def _markdown(cell_id, source, language):
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {"tags": [f"lang-{language}"]},
        "source": source.rstrip("\n").splitlines(keepends=True),
    }


def _code(cell_id, source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": source.rstrip("\n").splitlines(keepends=True),
    }


def _notebook(cells, display_name, version):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": display_name,
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": version,
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def redesign_notebook():
    pages = [(TITLE_EN + INTRO_EN, SETUP_CODE)]
    pages += [(markdown[0], code) for markdown, code in BODY]
    sources = []
    for markdown, code in pages:
        sources += [("markdown", markdown), ("code", code)]
    sources.append(("markdown", SUMMARY_EN))

    cells = []
    for index, (kind, source) in enumerate(sources):
        cell_id = f"case_arima_burst_search-{index:03d}"
        if kind == "markdown":
            cells.append(_markdown(cell_id, source, "en"))
        else:
            cells.append(_code(cell_id, source))
    return _notebook(cells, "Python 3", "3.11.15")


def web_notebook():
    intro = (TITLE_EN + BADGE_EN + INTRO_EN, TITLE_JA + BADGE_JA + INTRO_JA)
    pairs = [intro] + [markdown for markdown, _ in BODY]
    codes = [SETUP_CODE] + [code for _, code in BODY]

    cells = [_code("d34d2428", INSTALL_CODE)]
    for index, (english, japanese) in enumerate(pairs):
        cell_id = WEB_MARKDOWN_IDS[index]
        cells.append(_markdown(cell_id, english, "en"))
        cells.append(_markdown(cell_id, japanese, "ja"))
        cells.append(_code(WEB_CODE_IDS[index], codes[index]))
    cells.append(_markdown(WEB_MARKDOWN_IDS[-1], SUMMARY_EN, "en"))
    cells.append(_markdown(WEB_MARKDOWN_IDS[-1], SUMMARY_JA, "ja"))
    return _notebook(cells, "gwexpy", "3.12.12")


def make_notebooks():
    for path, notebook in (
        (WEB_PATH, web_notebook()),
        (REDESIGN_PATH, redesign_notebook()),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"
        path.write_text(text, encoding="utf-8")
        print(f"Notebook generated: {path}")


if __name__ == "__main__":
    make_notebooks()
