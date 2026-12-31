# ノイズ生成 (Noise)

<!-- reference-summary:start -->

**安定性:** 安定

## 主な用途

Noise ヘルパは検出器ノイズモデル、合成 ASD、時間領域ノイズや波形の生成に使います。

## 代表的なシグネチャ

```python
from_pygwinc(model, frequencies=None, quantity="strain", **kwargs)
gaussian(duration, sample_rate, std=1.0, mean=0.0, ...)
```

## 最小例

```python
from gwexpy.noise.wave import gaussian

noise = gaussian(duration=1.0, sample_rate=1024, std=0.1)
```

## 関連理論

- [Validated Algorithms](../user_guide/validated_algorithms.md)

## 関連チュートリアル

- [Tutorial Index](../user_guide/tutorials/index.rst)
- [Getting Started](../user_guide/getting_started.md)

## API リファレンス

詳細な生成済み API はこのページの下部に続きます。

<!-- reference-summary:end -->


検出器および環境ノイズモデル用のユーティリティ。ASDヘルパーと時間領域の合成機能を含みます。
`gwexpy.noise` モジュールは以下の2つのサブモジュールに分かれています：

- `gwexpy.noise.asd`: 振幅スペクトル密度 (`FrequencySeries`) を返す関数
- `gwexpy.noise.wave`: 時系列波形 (`TimeSeries`) を返す関数

## gwexpy.noise.asd

振幅スペクトル密度を生成する関数。すべての関数は `FrequencySeries` を返します。

### 検出器ノイズモデル

| 関数 | 説明 |
|------|------|
| `from_pygwinc(model, frequencies=None, quantity='strain', **kwargs)` | pyGWINC 検出器ノイズモデル (aLIGO, AdV など) から ASD を生成。`frequencies` を指定しない場合の周波数配列は、キーワード引数 `fmin` (既定 10.0)、`fmax` (4000.0)、`df` (1.0) で決まる |
| `from_obspy(model, frequencies=None, quantity='acceleration')` | ObsPy 地震ノイズモデル (NLNM, NHNM) から ASD を生成 |

### カラードノイズ ASD

| 関数 | 説明 |
|------|------|
| `power_law(exponent, amplitude=1.0, f_ref=1.0, frequencies=...)` | べき乗則 ASD (f^-exponent) を生成 |
| `white_noise(amplitude, frequencies=...)` | ホワイトノイズ ASD (フラットスペクトル) |
| `pink_noise(amplitude, f_ref=1.0, frequencies=...)` | ピンクノイズ ASD (1/f^0.5) |
| `red_noise(amplitude, f_ref=1.0, frequencies=...)` | レッド/ブラウニアンノイズ ASD (1/f) |

### 地磁気ノイズモデル

| 関数 | 説明 |
|------|------|
| `schumann_resonance(frequencies=None, modes=None, amplitude_scale=1.0, **kwargs)` | シューマン共振モデル (~7.83 Hz とより高次のモード)。`frequencies` は必須 |
| `geomagnetic_background(frequencies=...)` | 背景地磁気ノイズモデル |

`geomagnetic_background` の既定の出力単位は pT/Hz^(1/2) です。`unit` を指定しない場合、`amplitude_1hz` が 1e-9 未満なら Tesla とみなして 1e12 倍します。既定値 `10e-12` は 10 pT/Hz^(1/2) になります。`unit` を指定すると換算しません。あいまいさを避けるには、`amplitude_1hz=10.0, unit="pT / Hz^(1/2)"` のように、`amplitude_1hz` と `unit` を一緒に指定してください。`unit="pT / Hz^(1/2)"` だけを指定すると、既定値 `10e-12` がそのまま使われ、1e-11 pT/Hz^(1/2) になります。

### スペクトル線形状

| 関数 | 説明 |
|------|------|
| `lorentzian_line(f0, amplitude, Q=None, gamma=None, frequencies=...)` | ローレンツ線形状 (ASD)。`Q` か `gamma` を指定します。`gamma` は半電力の半幅で、`f0 ± gamma` で `amplitude/√2` |
| `gaussian_line(f0, amplitude, sigma, frequencies=...)` | ガウス線形状 |
| `voigt_line(f0, amplitude, sigma, gamma, frequencies=...)` | フォークトプロファイル (ガウスとローレンツの畳み込み) |

2 つの `gamma` は定義が違います。`voigt_line` の `gamma` は ASD のローレンツ成分の半値半幅で、`sigma` を 0 に近づけると `f0 ± gamma` で ASD は `amplitude/2` になります。`lorentzian_line` では同じ点で `amplitude/√2` です。

## gwexpy.noise.wave

時系列波形を生成する関数。すべての関数は `TimeSeries` を返します。

### ノイズジェネレータ

| 関数 | 説明 |
|------|------|
| `gaussian(duration, sample_rate, std=1.0, mean=0.0, ...)` | ガウス (正規) ホワイトノイズ |
| `uniform(duration, sample_rate, low=-1.0, high=1.0, ...)` | 一様ホワイトノイズ |
| `colored(duration, sample_rate, exponent, amplitude=1.0, ...)` | べき乗則カラードノイズ |
| `white_noise(duration, sample_rate, amplitude=1.0, ...)` | ホワイトノイズ (exponent=0) |
| `pink_noise(duration, sample_rate, amplitude=1.0, ...)` | ピンクノイズ (1/f^0.5 スペクトル) |
| `red_noise(duration, sample_rate, amplitude=1.0, ...)` | レッド/ブラウニアンノイズ (1/f スペクトル) |
| `from_asd(asd, duration, sample_rate, ...)` | ASD からカラードノイズを生成 |

### 周期波形

| 関数 | 説明 |
|------|------|
| `sine(duration, sample_rate, frequency, ...)` | サイン波 |
| `square(duration, sample_rate, frequency, amplitude=1.0, phase=0.0, duty=0.5, ...)` | 矩形波 |
| `sawtooth(duration, sample_rate, frequency, amplitude=1.0, phase=0.0, width=1.0, ...)` | のこぎり波 |
| `triangle(duration, sample_rate, frequency, ...)` | 三角波 |
| `chirp(duration, sample_rate, f0, f1, t1=None, method='linear', ...)` | 周波数掃引コサイン (チャープ) |

### 過渡信号

| 関数 | 説明 |
|------|------|
| `step(duration, sample_rate, t_step=0.0, amplitude=1.0, ...)` | ステップ (ヘビサイド) 関数 |
| `impulse(duration, sample_rate, t_impulse=0.0, amplitude=1.0, ...)` | インパルス信号 |
| `exponential(duration, sample_rate, tau, amplitude=1.0, t_start=0.0, decay=True, ...)` | 指数関数 (減衰/成長) |

## 使用例

```python
import numpy as np

from gwexpy.noise.wave import sine, gaussian, chirp, from_asd
from gwexpy.noise.asd import from_pygwinc, schumann_resonance

# サイン波
wave = sine(duration=1.0, sample_rate=1024, frequency=10.0)

# ガウスノイズ
noise = gaussian(duration=1.0, sample_rate=1024, std=0.1)

# チャープ (周波数掃引サイン波)
sweep = chirp(duration=1.0, sample_rate=1024, f0=10, f1=100)

# pyGWINC からの検出器歪み ASD
asd = from_pygwinc('aLIGO', quantity='strain', fmin=4.0, fmax=1024.0, df=0.01)
noise = from_asd(asd, duration=128, sample_rate=2048, t0=0)

# シューマン共振モデル
sch_asd = schumann_resonance(frequencies=np.arange(1.0, 50.0, 0.1))
```
