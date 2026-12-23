# TimeSeries

<!-- reference-summary:start -->

**安定性:** 安定

## 主な用途

`TimeSeries` は単一の等間隔サンプリング時系列を扱うための基本クラスで、GWexpy の信号処理・モデリング・相互運用拡張を含みます。

## 予測の不確実性と HDF5

`forecast(..., percentiles=[10, 50, 90])` は `quantiles=[0.1, 0.5, 0.9]` と同等です。両引数を同時には指定できません。結果の `result.percentiles[90]` と `result.quantiles[0.9]` は同じ系列です。

HDF5 には代表値と不確実性を別々のデータセットとして保存し、統計的な役割をルートの付帯情報に記録します。GWexpy は時間範囲を指定した読み込みでも関係を復元します。参照先が欠損または不正な場合はエラーになり、付帯情報のないファイルは従来どおり読み込まれます。外部ツールによる編集で関係が壊れた場合の自動修復には対応していません。

不確実性を置き換えるときは主系列を更新してください。GWexpy から付属データセットを直接上書きしようとすると、古い統計的関係が残らないようにエラーになります。

主系列が一つと付属系列だけのファイルでは、GWexpy は主系列を自動選択できます。GWpy の `TimeSeries.read` は複数データセットのファイルに `path=` を必要とし、`TimeSeriesDict.read` は各データセットをフラットなキーで返します。

## 代表的なシグネチャ

```python
TimeSeries(data, unit=None, t0=None, dt=None, sample_rate=None, times=None, ...)
TimeSeries.fft(fftlength=None, overlap=0, window="hann", ...)
```

## 最小例

```python
from gwexpy.timeseries import TimeSeries
import numpy as np

ts = TimeSeries(np.random.randn(1024), sample_rate=1024, unit="strain")
psd = ts.psd(fftlength=1.0)
```

## 関連理論

- [Physics Models](../user_guide/physics_models.md)
- {ref}`トランジェント FFT の検証 <validated-ja-transient-fft>` - トランジェント FFT モードの振幅規約と前提条件
- {ref}`ARIMA 予測時刻の検証 <validated-ja-arima-forecast>` - 予測延長時の GPS 時刻前提
- {ref}`MCMC / GLS 尤度の検証 <validated-ja-mcmc-gls>` - 時系列データをフィットに渡す際の尤度前提
- [FFT_Conventions](FFT_Conventions.md)
- [前提条件と規約](../user_guide/prerequisites_and_conventions.md)

## 関連チュートリアル

- [GWpy Migration Guide](../user_guide/gwexpy_for_gwpy_users_ja.md)
- [Signal Extraction](../../en/user_guide/tutorials/case_signal_extraction.ipynb)
- [Advanced ARIMA](../../en/user_guide/tutorials/advanced_arima.ipynb)

## API リファレンス

詳細な生成済み API はこのページの下部に続きます。

<!-- reference-summary:end -->


**継承元:** [`gwpy.timeseries.TimeSeries`](https://gwpy.readthedocs.io/en/latest/reference/gwpy.timeseries.TimeSeries/)

すべての gwexpy 機能を備えた拡張 TimeSeries。

## 物理コンテキスト

`TimeSeries` は「単一チャネルの時間領域信号」を表します。重力波ひずみ `strain`、地面速度、電圧、制御誤差信号、マイク出力のように、**各サンプルが一つの時刻に対応する量**を保持する場合の入口です。

- **時間軸の意味**: `t0`, `dt`, `sample_rate`, `times` は解析窓の物理時刻を決めます。特に `fetch()` / `fetch_open_data()` の戻り値は GPS 時刻を前提に後段のセグメント解析やイベント同期解析へ渡されます。
- **単位の意味**: `unit` は単なる飾りではなく、フィルタ・微積分・フィッティング・外部変換時の解釈に効きます。`strain`、`m/s`、`V` などを明示しておくと、周波数領域へ変換した後の `1/Hz` 系の量とも整合を取りやすくなります。
- **等間隔サンプリング前提**: `TimeSeries` は等間隔サンプル列を想定します。不規則サンプリングやイベント表は `SegmentTable` / table 系、複数チャネル同時解析は `TimeSeriesMatrix` / `TimeSeriesDict` を使う方が自然です。

## 解析上の注意点

### FFT・PSD に入る前

`fft()`, `psd()`, `asd()`, `spectrogram()` は時間領域データを周波数領域へ写像します。このとき重要なのは、配列値そのものよりも「**窓長・オーバーラップ・窓関数・平均化単位**」です。

- 定常雑音の代表量を見たいなら `psd()` / `asd()` を使う
- 短いバーストや chirp を追いたいなら `spectrogram()` / `q_transform()` を使う
- 振幅規約や transient mode の扱いは [FFT_Conventions](FFT_Conventions.md) と検証済みアルゴリズム側の根拠を参照する

`TimeSeries.spectrogram2(fftlength, overlap=..., window=...)` は periodogram を使う
**非平均化**スペクトログラムです。`spectrogram()` と異なり、FFT の平均化方式を選ぶ
`method` 引数には対応しません。追加キーワード引数は `scipy.signal.periodogram` に
渡されます。`scipy.signal.periodogram` には `method` 引数がないため、`method='mean'` などを指定すると
`TypeError` が発生します。GWpy 4.0.1 では、`nproc` に 1 より大きい値を指定すると `AttributeError` が発生します。既定値の `nproc=1` を使用してください。平均化方式を選びたい場合は、
`spectrogram(stride=..., method='welch')`（または `'median'`）を使ってください。

### 前処理の意味

`detrend()`, `highpass()`, `whiten()`, `standardize()`, `impute()` は、単に見た目を整える操作ではなく、**どの物理成分を保持し、どの系統誤差を落とすか**を決める操作です。

- `detrend()` / `highpass()` は低周波ドリフトを除きたいときに使う
- `whiten()` は検出・時刻周波数可視化・相関解析の前に広帯域比較をしやすくする
- `impute()` は欠損を埋めるが、埋めた区間を物理信号そのものとして解釈してはいけない

### どこで誤読しやすいか

1. サンプル値だけを見て `sample_rate` や `t0` を無視する
2. 前処理後の系列を「元の物理量そのもの」とみなす
3. `fft()` 結果の単位や振幅規約を確認せずに別手法と比較する
4. 単一チャネル系列に多チャネル因果や空間構造の意味を持たせすぎる

(timeseries-arima-amplitude-ja)=
### 既知の制限：ARIMA の結果はデータの大きさに依存する

`fit_arima()`、`arima()`、`ar()`、`ma()`、`arma()` は、データを定数倍すると結果が定数倍になるとは限りません。
系列を駆動する雑音の標準偏差（おおよそ残差の標準偏差）が 1 から離れると、係数、予測、信頼区間、標準誤差、尤度、AIC が誤ることがあります。
警告は出ません。

- 単位振幅の結果との一致を確かめた範囲は、残差の標準偏差がおよそ 0.1〜100 のときです。MA と ARMA の予測は 0.01 でもわずかにずれ、strain の大きさ（1e-21）では区間と `sigma2` が何桁も違います。
- 雑音の大きさが 1 程度でも、オフセットが大きいと同じことが起きます。`d=1` で、大きさ 1 の雑音に 1e9 のオフセットを加えた場合は AR 係数が誤りました。
- `model.res.mle_retvals["converged"]` では、誤った当てはめと正しい当てはめを区別できません。
- `method="burg"` でも避けられません。AR(1) の確認では係数は正しいままでしたが、その標準誤差は雑音の大きさ 1e-4 で、予測区間は 9e-7 で、予測と残差は 1e-7 で誤りました。
- `auto=True` は別の次数を選ぶことがあります。

当てはめる前にデータを正規化し、結果の大きさと単位を戻してください。

```python
import numpy as np
from gwexpy.timeseries import TimeSeries


def forecast_normalized(series, steps, order=(1, 0, 0), **arima_options):
    offset = series.value.mean()
    scale = np.std(np.diff(series.value))  # 駆動雑音のおおよその大きさ
    normalized = TimeSeries(
        (series.value - offset) / scale, t0=series.t0, dt=series.dt
    )
    model = normalized.arima(order=order, **arima_options)

    residual_std = np.std(model.residuals().value[order[1] :])
    if not 0.1 < residual_std < 100:
        raise ValueError(f"scale を調整してください（残差の標準偏差 {residual_std:g}）")

    def restore(part):
        values = part.value * scale + offset
        return TimeSeries(values, t0=part.t0, dt=part.dt, unit=series.unit)

    forecast, interval = model.forecast(steps=steps)
    return restore(forecast), restore(interval["lower"]), restore(interval["upper"])


rng = np.random.default_rng(0)
values = np.zeros(2000)
for i in range(1, values.size):
    values[i] = 0.7 * values[i - 1] + rng.standard_normal()

unit_amplitude = TimeSeries(values, t0=0, sample_rate=256, unit="strain")
strain = TimeSeries(1e-21 * values, t0=0, sample_rate=256, unit="strain")

reference = forecast_normalized(unit_amplitude, steps=5)
result = forecast_normalized(strain, steps=5)

# 予測と区間の上下限は、入力の大きさに比例する
for expected, got in zip(reference, result):
    np.testing.assert_allclose(got.value / 1e-21, expected.value, rtol=1e-4)
```

`d > 0` のときは `trend="n"` を渡してください。`d=1` でドリフトを含める場合は `trend="t"` を使います（既定の定数項は指定できません）。

正規化したデータに当てはめたモデルの、ほかの結果は次のように戻します（季節項のない場合で確かめています）。

| 結果 | 元の単位での値 |
| --- | --- |
| 予測、区間、`predict()` | `value * scale + offset` |
| 残差 | `value * scale`（`offset` は足さない） |
| AR と MA の係数 | 変わらない |
| `sigma2` | `sigma2 * scale**2` |
| 定数項（`d=0`） | `offset + scale * const` |
| 線形トレンド（`trend="ct"`、`d=0`）、ドリフト（`trend="t"`、`d=1`） | `scale * slope`（`offset` は足さない） |

尤度と AIC は正規化後のデータに対する値です。

## どのページへ進むか

- 時間領域から周波数領域への規約確認: [FFT_Conventions](FFT_Conventions.md)
- 観測データ取得や direct I/O: [I/O Formats](../user_guide/io_formats.md)
- GWpy からの移行観点: [GWpy Migration Guide](../user_guide/gwexpy_for_gwpy_users_ja.md)
- 時間周波数解析の比較: [時間-周波数解析: 手法比較ガイド](../user_guide/tutorials/time_frequency_comparison.md)
- ARIMA や予測系: [Advanced ARIMA](../../en/user_guide/tutorials/advanced_arima.ipynb)

## 主な拡張機能 (Key Extensions)

### 統計と相関

- **`correlation(other, method="pearson", ...)`**
  他の TimeSeries との相関を計算します。
  手法: `"pearson"`, `"kendall"`, `"mic"`, `"distance"`.
- **`partial_correlation(other, controls=None, ...)`**
  第三変数の影響を除いた偏相関を計算します。
- **`fastmi(other, grid_size=128)`**
  FastMI (FFTベース) 推定器を用いて相互情報量を計算します。
- **`granger_causality(other, maxlag=5)`**
  時系列間の因果関係（Granger Causality）を検定します。

### 信号処理

- **`hilbert()` / `envelope()`**
  解析信号とその振幅包絡線を計算します。
- **`mix_down(f0)`**
  特定の搬送周波数で信号を復調します。
- **`fft(mode="steady"|"transient", ...)`**
  ゼロパディングやウィンドウ管理のオプションを備えた拡張FFT。

### モデリングと前処理

- **`arima(order=(p,d,q))`**
  ARIMA 時系列モデルを適合します。結果はデータの大きさに依存します（{ref}`既知の制限 <timeseries-arima-amplitude-ja>`）。
- **`forecast(backend="chronos", horizon=..., quantiles=(0.1, 0.5, 0.9))`**
  optional な学習済みバックエンド（`backend="chronos"`: `pip install "gwexpy[chronos]"`、`backend="timesfm"`: `pip install "gwexpy[timesfm]"`）でゼロショット予測を行います。`horizon` は最終サンプルからの時間長（秒または Astropy 時間 `Quantity`、予測点数 `N_pred = floor(horizon / dt)`）で指定します。中央値（0.5 分位点）を本体とする `TimeSeries` を直接返し、不確かさ属性（`.lower`, `.upper`, `.quantiles`, `.center_kind == "median"`, `.uncertainty_kind == "predictive"`, `.interval_levels`, `.estimate_mean is None`）を付与します。手動伝播や GWpy 連携には `.to_timeseriesdict()` で展開できます。`backend="timesfm"` では分位点は `(0.1, 0.2, ..., 0.9)` の部分集合、予測点数は `N_pred <= 1024` が上限です。

  `backend="chronos-bolt"` は Chronos の extra を使用します。`backend="timestral"` は Python 3.10 以上が必要で、上流パッケージを `pip install git+https://github.com/mistralai/timestral.git` で導入します。Timestral のコードは Apache-2.0 ですが、モデル重みは利用制限付きの別ライセンス（Modified MIT）です。利用前に[固定モデルのライセンス](https://huggingface.co/mistralai/Timestral-209M/blob/9874d252ab0aae16f7f7c999f98f98d6ad7d8365/LICENSE)を確認してください。入力の全サンプルが非負のとき、Timestral の予測は物理単位で 0 以上にクリップされます。これは観測された入力に基づくヒューリスティックであり、物理量が非負であることを保証するものではありません。
- **`impute(method="interpolate")`**
  データ内の欠損値 (NaN) を処理します。
- **`standardize(method="zscore")`**
  平均 0、分散 1 になるようにデータを再スケーリングします。

## 使用例

```python
from gwexpy.timeseries import TimeSeries
ts = TimeSeries.fetch_open_data('H1', 1126259446, 1126259478)

# 非線形相関を計算
mic_score = ts.correlation(other_ts, method="mic")

# 標準化して包絡線を計算
env = ts.standardize().envelope()
```

## Pickle / shelve の可搬性

:::{admonition} warning
:class: warning

信頼できないデータを `pickle` / `shelve` で読み込まないでください。ロード時に任意コード実行が起こり得ます。
:::

gwexpy の pickle は可搬性を優先しており、unpickle 時に **GWpy 型**を返す設計です
（読み込み側に gwexpy が無くても、gwpy があれば復元できます）。

## 全メソッド一覧

| カテゴリ | メソッド |
|---|---|
| **スペクトル** | `fft`, `psd`, `asd`, `spectrogram`, `q_transform`, `cwt`, `cepstrum` |
| **信号処理** | `filter`, `bandpass`, `highpass`, `lowpass`, `notch`, `resample`, `detrend`, `whiten`, `taper` |
| **解析** | `find_peaks`, `instantaneous_phase`, `rolling_mean` |
| **相互運用** | `to_pandas`, `to_torch`, `to_tensorflow`, `to_xarray` |
| **入出力** | `read`, `write`, `get`, `fetch` |
