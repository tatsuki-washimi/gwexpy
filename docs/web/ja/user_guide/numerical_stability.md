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

`gwexpy` は、白色化、`safe_log_scale()`、ICA など一部の処理に安定化を用意しています。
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
| **ゼロ値の扱い** | `log10(0)` により `-inf` が発生し、呼び出し側で処理が必要 | `safe_log_scale()` がデータに応じたフロアを適用して dB に変換 |
| **小さい分母** | 固定 `eps` がデータの大きさに合わないことがある | チャンネル白色化の入口は `eps="auto"` を受け付ける |
| **非有限の入力** | 数値演算が定義できないことがある | 各 API が、文書の契約に従って検証または拒否する |

---

(numerical-stability-ja-methods)=
## 主な安定化手法と API

| 対策手法 | 対象 API | 解決する問題 | 設定のヒント |
| :--- | :--- | :--- | :--- |
| **適応ホワイトニング** | `TimeSeriesMatrix.whiten_channels()`、`whiten_matrix()`、`gwexpy.signal.preprocessing.whiten()` | 小さい分母 | `eps="auto"` を使う |
| **Safe Log** | `gwexpy.numerics.safe_log_scale()` | dB 変換でゼロ値から生じる `-inf` | `dynamic_range_db` を指定 |
| **内部標準化 (ICA)** | `ica_fit()` | 振幅依存による不収束 | 入力を 1000、1e-3、1e-21 倍した確認で結果が整合 |
| **相対許容誤差** | `ica_fit()` | スケール違いによる早期終了 | 内部で標準化したデータに `tol="auto"` を適用 |

### eps の契約

ホワイトニングでは、`eps="auto"` と `eps=None` がデータ相対の正則化を選びます。
偏相関の `eps=None` は追加 ridge 項を使わない従来の挙動を維持し、`eps="auto"` は共分散相対の ridge 項を選びます。
明示値は有限かつ非負でなければなりません。
共分散に基づく演算で `eps=0` は追加する ridge 項だけを無効にし、shrinkage と疑似逆行列の扱いは独立しています。
Laplace の sigma ごとの正規化では、自動モードが有限かつ非ゼロの分母をそのまま使い、ゼロ振幅スライスはゼロのままです。

---

(numerical-stability-ja-examples)=
## 各機能の解説とコード例

### 1. 適応的ホワイトニング (`eps="auto"`)

**目的:** 固定 `eps` による信号消失を避ける。
**入力:** 極小信号を含む `TimeSeries`。
**出力:** 自動スケーリングされたホワイトニング結果。

標準的なホワイトニングは、ゼロ除算を防ぐために固定の正規化パラメータ（`eps`）を使用しますが、これが大きすぎると微小な信号が埋もれます。

#### ❌ 悪い例: 固定 eps による信号消失
```python
# 1e-12 程度の固定 eps では 1e-21 の信号は 0 に丸められてしまう
whitened = data / (asd + 1e-12) 
```

#### ✅ 良い例: GWexpy の `eps="auto"`
`gwexpy` はデータのスケールに合わせて `eps` を相対的に調整し、かつ `SAFE_FLOOR` (1e-50) で特異点を防ぎます。適応 `eps` を使えるのは、チャンネル白色化の入口である `TimeSeriesMatrix.whiten_channels()`、関数 `whiten_matrix()`、`gwexpy.signal.preprocessing.whiten()` です。`TimeSeries.whiten()` は `eps` を受け付けません。

```python
from gwexpy.timeseries import TimeSeriesMatrix
import numpy as np

tsm = TimeSeriesMatrix(np.random.randn(3, 1, 1000) * 1e-21, sample_rate=1024)
whitened, model = tsm.whiten_channels(eps="auto")  # 適応 eps（行列とモデルを返す）
```

### 2. 安全な対数スケーリング (`safe_log_scale()`)

**目的:** `log10(0)` 由来の `-inf` による描画破綻を避ける。
**入力:** ゼロや静穏区間を含む ASD / PSD。
**出力:** 動的フロア付きの安定した可視化。

スペクトログラム等の可視化において、ゼロや極小値による `-inf` の発生を防ぎます。

#### ❌ 悪い例: 手動変換による数値エラー
```python
asd_db = 10 * np.log10(asd.value)  # 0 があると -inf になりプロットが崩れる
```

#### ✅ 良い例: safe_log_scale() で明示的に変換する
`safe_log_scale()` は、有限なデータ最大値と指定したダイナミックレンジから下限を計算し、デシベル値を返します。`plot()` が自動で適用することはありません。

```python
import numpy as np
from gwexpy.numerics import safe_log_scale
from gwexpy.timeseries import TimeSeries

data = TimeSeries(np.random.randn(4096) * 1e-21, sample_rate=1024)
asd = data.asd(fftlength=1)
asd_db = safe_log_scale(asd.value, dynamic_range_db=120.0)
```

下限は `SAFE_FLOOR`（1e-50）より低くなりません。そのため、データの最大値が非常に小さいと、表示範囲が指定より狭くなります。既定の 200 dB では、最大値が 1e-46 のデータに残る範囲は 40 dB です。

### 3. 計算機イプシロンへの配慮

数値定数は `gwexpy.numerics.constants` で定義しています。

---

(numerical-stability-ja-recommendations)=
## ユーザーへの推奨事項

- **手動オフセットの回避**: `data + 1e-20` のような恣意的な値を足さないでください。dB への変換には `safe_log_scale()` を使います。
- **まず既定値を使う**: 既定のパラメータの `TimeSeries.whiten()` と `ica_fit()` は、入力を 1000、1e-3、1e-21 倍した確認で結果が整合しました。
- **結果を確認する**: 不安定な操作のすべてで `gwexpy` が警告するわけではありません。出力が有限で妥当かを確認してください。

## 次に読む

- [信号処理 API リファレンス](../reference/api/signal.rst)
- [検証済みアルゴリズム](validated_algorithms.md)
- [用語集](glossary.rst) — `NaN/Inf propagation` 等の用語定義
- [前提条件と規約](prerequisites_and_conventions.md) — FFT と数値計算の前提を先に整理する
