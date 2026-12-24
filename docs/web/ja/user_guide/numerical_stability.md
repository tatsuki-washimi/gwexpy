---
myst:
  html_meta:
    description: "GWexpy の数値安定性ガイドです。whiten の eps 処理、安全な対数表示、NaN / Inf の失敗モード、調整が必要な場面を整理します。"
---

# 数値的安定性と精度

**ページ種別:** ガイド

:::{note}
**このページを読むべき方**:
以下の状況に該当する場合は、この詳細ガイドを参照してください。
- プロット結果に `NaN` や `Inf` による「穴」や「異常な色」が現れた場合
- 非常に微小な信号（$10^{-23}$以下）や、逆に 1 を超える巨大な信号を同時に扱う場合
- 解析アルゴリズムの数値的な挙動を深く理解し、詳細パラメータ（`eps`, `tol`）を調整したい場合
:::

`gwexpy` は、白色化、安全な対数変換、ICA などの処理に安定化を組み込み、非常に小さい振幅や大きい振幅を扱えるようにしています。
すべての手法に当てはまるわけではありません。ARIMA の当てはめはデータの大きさに依存し、警告なしに誤った結果を返すことがあります（{ref}`既知の制限 <timeseries-arima-amplitude-ja>`）。非線形モデルの `fit_series()` も、データの大きさに合わせた入力が必要です（{ref}`スケールの条件 <validated-algorithms-validation-criteria-ja>`）。

**検索のヒント:** `numerical stability`, `NaN`, `Inf`, `whiten`, `eps`, `safe log`, `tol`

## このページでわかること

| 項目 | 内容 |
| --- | --- |
| **ページ種別** | ガイド |
| **対象読者** | `NaN` / `Inf` に悩んでいる利用者、極端に小さい信号や大きい信号を同時に扱う利用者 |
| **前提** | 基本的な FFT / ASD / ホワイトニングの意味を知っていること |
| **こんなときに読む** | プロットに穴が空く、`eps` や `tol` の調整理由を知りたい、数値安定化の設計を把握したい |
| **検索キーワード** | numerical stability, `NaN`, `Inf`, `whiten`, `eps`, safe log, `tol` |

## このページの近道

- [まず結論だけ知りたい方へ](#まず結論だけ知りたい方へ)
- [可視化における安定化の効果](#可視化における安定化の効果-before--after)
- [主な安定化手法と API](#主な安定化手法と-api)
- [各機能の解説とコード例](#各機能の解説とコード例)
- [ユーザーへの推奨事項](#ユーザーへの推奨事項)

(numerical-stability-ja-tldr)=
## まず結論だけ知りたい方へ

- 通常の解析では、まず `gwexpy` のデフォルト設定をそのまま使ってください。
- 明確な理由がない限り、プロット前に `+ 1e-20` のような手動オフセットを足さないでください。
- 調整が必要なのは、`NaN` / `Inf` が見える、極端に小さい信号を扱う、アルゴリズム検証をしたい場合に限られます。

(numerical-stability-ja-impact)=
## 可視化における安定化の効果 (Before & After)

標準的な手法（単純な `log10` や 固定 `eps`）と、`gwexpy` の数値安定化アルゴリズムを適用した結果の比較です。

![Numerical stabilization comparison: Noisy visualization with NaN/Inf artifacts (Left) vs. Clean gravitational-wave signal (Right)](../../../_static/images/numerical_stability_comparison.png)

| 項目 | 一般的な経路 | GWexpy の経路 |
| :--- | :--- | :--- |
| **ゼロ値の扱い** | `log10(0)` により `-inf` が発生し、図が白く抜ける | `safe_log_scale()` がデータに応じたフロアを適用してから dB に変換 |
| **微小信号** | 固定 `eps=1e-12` 等で丸められ、信号消失 | **適応的なチャンネル間ホワイトニング** (`eps="auto"`) は入力の分散に追従。振幅が大きく異なるチャンネルは先に標準化 |
| **計算不能点** | `NaN` が伝播し、全領域が計算不能になる | 演算前後のバリデーションにより属性を保護 |

---

(numerical-stability-ja-methods)=
## 主な安定化手法と API

| 対策手法 | 対象 API | 解決する問題 | 設定のヒント |
| :--- | :--- | :--- | :--- |
| **適応ホワイトニング** | `TimeSeriesMatrix.whiten_channels()`、`whiten_matrix()`、`gwexpy.signal.preprocessing.whiten()` | ゼロ除算・信号埋没 | `eps="auto"` を推奨 |
| **Safe Log** | `gwexpy.numerics.safe_log_scale()` | dB 変換時のゼロ値による `-inf` | `dynamic_range_db` で調整可能 |
| **内部標準化 (ICA)** | `ica_fit()` | 振幅依存による不収束 | 入力振幅を気にせず実行可能 |
| **相対許容誤差** | `ica_fit()` | スケール違いによる早期終了 | 内部で標準化したデータに `tol="auto"` を適用 |

### eps の契約

チャンネル間ホワイトニング API では、`eps="auto"` と `eps=None` がデータ相対の正則化を選びます。
`TimeSeries.whiten()` に `eps` 引数はありません（後述）。
偏相関の `eps=None` は追加 ridge 項を使わない従来の挙動を維持し、`eps="auto"` は共分散相対の ridge 項を選びます。
明示値は有限かつ非負でなければなりません。
共分散に基づく演算で `eps=0` は追加する ridge 項だけを無効にし、shrinkage と疑似逆行列の扱いは独立しています。
Laplace の sigma ごとの正規化では、自動モードが有限かつ非ゼロの分母をそのまま使い、ゼロ振幅スライスはゼロのままです。

---

(numerical-stability-ja-examples)=
## 各機能の解説とコード例

### 1. 適応的ホワイトニング (`whiten_channels(eps="auto")`)

**目的:** 固定 `eps` による信号消失を避ける。
**入力:** 極小信号を含む `TimeSeriesMatrix`。
**出力:** 自動スケーリングされたホワイトニング済み行列。

標準的なホワイトニングは、ゼロ除算を防ぐために固定の正規化パラメータ（`eps`）を使用しますが、これが大きすぎると微小な信号が埋もれます。

#### ❌ 悪い例: 固定 eps による信号消失
```python
# 1e-12 程度の固定 eps では 1e-21 の信号は 0 に丸められてしまう
whitened = data / (asd + 1e-12) 
```

#### ✅ 良い例: GWexpy の `eps="auto"`
`gwexpy` は入力の分散に合わせて `eps` を相対的に調整し、`SAFE_FLOOR` (1e-50) で特異点を防ぎます。適応的な `eps` は `TimeSeriesMatrix.whiten_channels()`、`whiten_matrix()`、`gwexpy.signal.preprocessing.whiten()` で使えます。

```python
from gwexpy.timeseries import TimeSeriesMatrix
import numpy as np

tsm = TimeSeriesMatrix(np.random.randn(3, 1, 1000) * 1e-21, sample_rate=1024)
whitened, model = tsm.whiten_channels(eps="auto")
```

`eps="auto"` は行列全体の分散から決まる 1 つの値で、全チャンネルに共通です。振幅が桁違いのチャンネルを混ぜると、小さいほうのチャンネルは白色化されません。先にチャンネルごとに標準化してください。

```python
x = np.random.randn(2, 1, 4096)
x[0] *= 1e-18
x[1] *= 1e-24
mixed = TimeSeriesMatrix(x, sample_rate=1024)
whitened_mixed, _ = mixed.standardize(axis="time").whiten_channels(eps="auto")
```

#### `TimeSeries.whiten()` に `eps` はありません

`TimeSeries.whiten()` は GWpy から継承した ASD ベースのフィルタです。上記のチャンネル間ホワイトニング API とは別のメソッドで、`eps` 引数はありません。追加のキーワード引数は ASD の推定にだけ渡されます。

| 呼び出し方 | 使われる ASD | `eps="auto"` を渡した場合 |
| :--- | :--- | :--- |
| `asd` を渡さない | `fftlength`、`overlap`、`method`、`window` に従ってデータから推定 | `TypeError` |
| `asd=...` を渡す | 渡した ASD。`fftlength`、`overlap`、`method` は効果なし | 効果なし（警告なく無視） |

どちらの場合も、ASD のゼロ値に対する保護はありません。渡した ASD にゼロのビンがある場合や、全区間ゼロのデータから ASD を推定する場合は、`RuntimeWarning` とともに非有限値が出力されます（`highpass` より下のビンがゼロの場合は、出力が有限になることがあります）。結果は `np.isfinite()` で確認してください。

```python
from gwexpy.timeseries import TimeSeries
import numpy as np

data = TimeSeries(np.random.randn(4096) * 1e-21, sample_rate=256)

# データから ASD を推定
whitened = data.whiten(fftlength=1.0, overlap=0.5, fduration=0.5)

# 呼び出し側が ASD を指定
asd = data.asd(fftlength=1.0, overlap=0.5, method="median")
whitened_with_asd = data.whiten(asd=asd, fduration=0.5)
```

### 2. 安全な対数スケーリング (`safe_log_scale()`)

**目的:** `log10(0)` 由来の `-inf` による描画破綻を避ける。
**入力:** ゼロや静穏区間を含む ASD / PSD。
**出力:** 動的フロアを適用したデシベル値の配列。`plot()` はこの変換を自動では適用しません。

スペクトログラム等の可視化において、ゼロや極小値による `-inf` の発生を防ぎます。

#### ❌ 悪い例: 手動変換による数値エラー
```python
psd_db = 10 * np.log10(psd)  # 0 があると -inf になりプロットが崩れる
```

#### ✅ 良い例: 明示的な安全な対数変換
`safe_log_scale()` は `10 * log10` を返すため、PSD などのパワー量を渡します。ASD は先に 2 乗してください。

値の下限は `max(SAFE_FLOOR, 最大値 * 10**(-dynamic_range_db / 10))` で、`SAFE_FLOOR` は 1e-50 です。strain の PSD のように値がこれに近いデータは、先に基準値で割ってください。

```python
from gwexpy.numerics import safe_log_scale
from gwexpy.timeseries import TimeSeries
import numpy as np

data = TimeSeries(np.random.randn(4096) * 1e-21, sample_rate=256)
psd = data.psd(fftlength=1.0)
psd_db = safe_log_scale(psd.value / psd.value.max(), dynamic_range_db=120.0)  # dB re max
```

### 3. 計算機イプシロンへの配慮

パッケージ全体で使用される数値定数は、浮動小数点型（float32 vs float64）の機械精度（イプシロン）に基づいて導出されており、最適な精度を保証します。

---

(numerical-stability-ja-recommendations)=
## ユーザーへの推奨事項

- **手動オフセットの回避**: `data + 1e-20` のような恣意的な値を足さず、ゼロを含み得るデータの変換には `safe_log_scale()` を使ってください。
- **デフォルトを信頼する**: `whiten_channels()` や `ica_fit()` のデフォルト値は、数値的な安全性を考慮して調整されています。
- **出力を確認する**: `TimeSeries.whiten()` は ASD のゼロ値を保護しないため、結果が有限値であることを確認してください。

## 次に読む

- [信号処理 API リファレンス](../reference/api/signal.rst)
- [検証済みアルゴリズム](validated_algorithms.md)
- [用語集](glossary.rst) — `NaN/Inf propagation` 等の用語定義
- [前提条件と規約](prerequisites_and_conventions.md) — FFT と数値計算の前提を先に整理する
