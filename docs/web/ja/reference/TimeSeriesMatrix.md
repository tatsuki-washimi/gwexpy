# TimeSeriesMatrix

<!-- reference-summary:start -->

**安定性:** 安定

## 主な用途

`TimeSeriesMatrix` は全チャンネルが同じ時間軸を共有する場合に使い、行列単位で FFT・PSD・コヒーレンス・前処理を適用できます。

## 代表的なシグネチャ

```python
TimeSeriesMatrix(data, times=None, dt=None, t0=None, sample_rate=None, ...)
TimeSeriesMatrix.psd(fftlength=None, overlap=0, ...)
```

## 最小例

```python
from gwexpy.timeseries import TimeSeriesMatrix
import numpy as np

mat = TimeSeriesMatrix(np.random.randn(2, 2, 256), sample_rate=256)
coh = mat.coherence(mat)
```

## 関連理論

- [Physics Models](../user_guide/physics_models.md)
- [Validated Algorithms](../user_guide/validated_algorithms.md)
- [FFT_Conventions](FFT_Conventions.md)

## 関連チュートリアル

- [GWpy Migration Guide](../user_guide/gwexpy_for_gwpy_users_ja.md)
- [Tutorial Index](../user_guide/tutorials/index.rst)
- [Getting Started](../user_guide/getting_started.md)

## API リファレンス

詳細な生成済み API はこのページの下部に続きます。

<!-- reference-summary:end -->


**継承元:** PhaseMethodsMixin, TimeSeriesMatrixCoreMixin, TimeSeriesMatrixAnalysisMixin, TimeSeriesMatrixSpectralMixin, TimeSeriesMatrixInteropMixin, SeriesMatrix

**共通の時間軸を共有する複数の TimeSeries オブジェクト用の 2D 行列コンテナ。**

このクラスは、各要素が TimeSeries データストリームに対応する 2 次元配列（行 x 列）を表します。**行列内のすべての要素は同じ時間配列を共有します**（同じ `t0`, `dt`, サンプル数）。グリッド構造で整理された多変量時系列のように振る舞います。

## 主要プロパティ

| プロパティ | 説明 |
|-----------|------|
| `dt` | 時間間隔 |
| `t0` | 開始時刻 |
| `times` | 時間配列 |
| `sample_rate` | サンプリングレート |
| `duration` | 継続時間 |
| `N_samples` | サンプル数 |
| `channel_names` | 要素名のフラットなリスト |
| `channels` | 各要素のチャンネル識別子の2D配列 |

## スペクトル変換

| メソッド | 説明 |
|---------|------|
| `fft()` | 各要素の FFT を計算。FrequencySeriesMatrix を返す |
| `psd()` | 各要素の PSD を計算。FrequencySeriesMatrix を返す |
| `asd()` | 各要素の ASD を計算。FrequencySeriesMatrix を返す |
| `q_transform()` | 各要素の Q 変換を計算。SpectrogramMatrix を返す |

## 信号処理

| メソッド | 説明 |
|---------|------|
| `filter()` / `bandpass()` / `highpass()` / `lowpass()` / `notch()` | 要素ごとのフィルタ適用 |
| `resample()` | 要素ごとのリサンプル |
| `detrend()` | 要素ごとのトレンド除去 |
| `lock_in()` | 要素ごとのロックイン増幅 |

## 統計・解析

| メソッド | 説明 |
|---------|------|
| `mean()` / `std()` / `rms()` / `max()` / `min()` / `median()` | 統計量計算（[縮約の軸と戻り値](#縮約の軸と戻り値)） |
| `rolling_mean()` / `rolling_std()` / `rolling_max()` / `rolling_min()` | ローリング統計 |
| `pca()` / `ica()` | PCA/ICA 分解 |
| `impute()` | 欠損値の補完 |
| `correlation_vector()` | ターゲット時系列と全チャンネルの相関（`method="pearson"` は高速なベクトル化パスあり） |
| `partial_correlation_matrix(eps="auto")` | 全チャンネルの偏相関行列。`"auto"` は共分散スケールの ridge 項を選び、`None` と `0` は従来どおり追加 ridge 項を無効にする。有限の `eps > 0` は明示指定として使う。 |
| `whiten_channels(eps="auto")` | チャンネル間ホワイトニング。`None` も自動値を選び、有限の `eps >= 0` は明示指定として使う。 |
| `coherence()` / `csd()` | コヒーレンス/クロススペクトル計算 |

## 線形代数

| メソッド | 説明 |
|---------|------|
| `det()` | 各サンプル点での行列式 |
| `inv()` | 各サンプル点での逆行列 |
| `trace()` | 対角要素の和 |
| `schur()` | シュア補行列 |
| `diagonal()` | 対角要素の抽出 |

## 変換・相互運用

| メソッド | 説明 |
|---------|------|
| `to_pandas()` | pandas DataFrame に変換 |
| `to_dict()` / `to_list()` | TimeSeriesDict / TimeSeriesList に変換 |
| `to_torch()` / `to_tensorflow()` / `to_jax()` / `to_cupy()` | ML フレームワークへ変換 |
| `from_neo()` | neo.AnalogSignal から作成 |

## 入出力

| メソッド | 説明 |
|---------|------|
| `read()` | ファイルから行列を読み込む |
| `write()` | 行列をファイルに書き込む |
| `to_hdf5()` / `to_zarr()` | HDF5/Zarr 形式で保存 |

`hdf.ndscope` は行列の公式 direct I/O の対象外です。`TimeSeriesMatrix.read` でも
読めますが、単位は失われます。また、サンプルレート・開始時刻・長さが違うチャネルを、
警告なしに最も低いレートの1つの格子へそろえます。速いチャネルは間引かれ
（アンチエイリアスなし）、範囲は共通部分に切り詰められ、対応する標本がない格子点は
NaN になります。`channels=` には `channels=["K1:B"]` のようにリストを渡します。
単位と標本を保つには `TimeSeriesDict.read` で読んでください。

## データ操作

| メソッド | 説明 |
|---------|------|
| `crop()` | GPS 開始/終了時刻でクロップ。gwexpy.time.to_gps がサポートする形式を使用可能 |
| `append()` / `prepend()` | サンプル軸に沿って別の行列を追加 |
| `interpolate()` | 新しいサンプル軸に補間 |
| `pad()` | サンプル軸に沿ってパディング |
| `reshape()` | 行・列の形を変更 |

## 縮約の軸と戻り値

- `rms()`、`min()`、`max()`、`mean()`、`std()` の `axis` の既定は `"time"`（サンプル軸）です。`"channel"` は軸 0（行だけを縮約し、形は `(列数, サンプル数)`）です。整数、整数のタプル、`None`（全要素）も指定できます。
- `var()` と `median()` の `axis` の既定は `None` で、`"time"` や `"channel"` などの軸名は `TypeError` になります。
- 複素数の `rms()` は絶対値を取らず、`sqrt(mean(x**2))` の複素数を返します。大きさの RMS は `matrix.abs().rms()` で計算します。
- `keepdims=True` は縮約した軸を長さ 1 で残します。
- NaN は既定で伝播します。`ignore_nan=True` で除外します。
- 戻り値は NumPy の配列またはスカラーで、単位、行・列キー、時間軸を持ちません。`min()` と `max()` は入力の dtype を保ちます。`rms()` は整数入力で `float64`、`float32` 入力で `float32` になります。

## 位相

`radian(unwrap=False)` と `degree(unwrap=False)` は、格納している値の偏角（`np.angle`）を返します。解析信号は計算せず、`unwrap` 以外の引数は受け付けません。実数データの結果は 0 か π（0° か 180°）です。実信号の瞬時位相には `matrix.hilbert().radian()` を使います。

## 出力のキーとメタデータ

- `resample()`（サンプリングレート指定と `"1s"` などの時間ビン指定の両方）は、各セルの単位、名前、チャンネルと、行列の epoch を保ちます。
- `lock_in()` は各セルを同じ行・列の位置に置き、名前、チャンネル、単位はスカラーの `TimeSeries.lock_in` の結果と同じです。
- どちらも行・列キーは `row0, row1, …` と `col0, col1, …` に作り直し、行・列のメタデータは初期化し、行列の `name` と `attrs` は空になります。
- `lock_in()` は行列の `epoch` を引き継ぎません。出力の `epoch` は 0 になります（`t0` と時間軸は、要素ごとに `TimeSeries.lock_in` を呼んだ結果と同じです）。

## reshape

`reshape(*shape, order="C", copy=None)` の `shape` は `(行数, 列数)` か、現在のサンプル数を含む `(行数, 列数, サンプル数)` です。セルは `order`（既定は C 順序の `"C"`、ほかに `"F"`）で並べます。`order="A"` は使わないでください。サンプルが Fortran 順に配置されていると、セルの名前・単位と値の対応が崩れます。

- `copy=True` はサンプルをコピーします。`copy=None`（既定）と `copy=False` は、NumPy がビューを返せる場合にサンプルを元の行列と共有します。並べ替えが必要な場合（C 順序のデータに `order="F"` など）は、`copy=False` でもコピーになります。
- サンプル軸、要素ごとのメタデータ、`attrs` は元の行列から独立しています。
- 行・列キーとメタデータは、`(行数, 列数)` が変わらない場合だけ保ちます。変わる場合はキーを作り直します。`name` と `epoch` は保ちます。

## HDF5 のファイル状オブジェクト

`read(f, format="hdf5")` は、`"rb"` で開いたファイルや `io.BytesIO` も読めます。`format="hdf5"` は明示してください。`read()` はオブジェクトを閉じないので、呼び出し元で閉じます。読み込み後のストリーム位置は元に戻りません。
