# TimeSeriesList

<!-- reference-summary:start -->

**安定性:** 安定

## 主な用途

`TimeSeriesList` は複数の `TimeSeries` をチャンネル単位で整理し、メタデータを保ったまま一括処理するために使います。

## 代表的なシグネチャ

```python
TimeSeriesList(data: list[TimeSeries])
TimeSeriesList.to_matrix(align="intersection")
```

## 最小例

```python
from gwexpy.timeseries import TimeSeries, TimeSeriesList
import numpy as np

lst = TimeSeriesList([
    TimeSeries(np.random.randn(128), sample_rate=128),
    TimeSeries(np.random.randn(128), sample_rate=128),
])
mat = lst.to_matrix()
```

## 関連理論

- [Validated Algorithms](../user_guide/validated_algorithms.md)
- [FFT_Conventions](FFT_Conventions.md)

## 関連チュートリアル

- [GWpy Migration Guide](../user_guide/gwexpy_for_gwpy_users_ja.md)
- [Tutorial Index](../user_guide/tutorials/index.rst)
- [Getting Started](../user_guide/getting_started.md)

## API リファレンス

詳細な生成済み API はこのページの下部に続きます。

<!-- reference-summary:end -->


**継承元:** PhaseMethodsMixin, TimeSeriesList

TimeSeries オブジェクトのリスト。

## メソッド

### `__init__`

```python
__init__(self, *items)
```

新しいリストを初期化します。

### `EntryClass`

TimeSeries を作成するためのエントリクラス。

### `analytic_signal` / `hilbert`

各アイテムに解析信号変換を適用します。

### `angle`

```python
angle(self, unwrap: bool = False, deg: bool = False, **kwargs: Any) -> Any
```

`phase(unwrap=unwrap, deg=deg)` のエイリアス。

### `asd` / `psd`

リスト内の各 TimeSeries の ASD/PSD を計算します。FrequencySeriesList を返します。

### `coalesce`

このリストの連続する要素を単一オブジェクトにマージします。

### `coherence` / `coherence_matrix`

コヒーレンス/コヒーレンス行列を計算します。

### `crop`

```python
crop(self, start=None, end=None, copy=False) -> 'TimeSeriesList'
```

リスト内の各 TimeSeries をクロップします。gwexpy.time.to_gps がサポートするあらゆる時刻形式を受け付けます。

### `csd` / `csd_matrix`

CSD/CSD 行列を計算します。

### `decimate` / `resample`

各 TimeSeries をデシメート/リサンプルします。

### `degree` / `radian`

各アイテムの瞬時位相（度/ラジアン）を計算します。

### `detrend`

各 TimeSeries のトレンドを除去します。

### `envelope`

各アイテムのエンベロープを計算します。

### `fft`

各 TimeSeries に FFT を適用します。FrequencySeriesList を返します。

### `filter` / `notch` / `gate`

各 TimeSeries にフィルタ/ノッチ/ゲートを適用します。

### `heterodyne` / `baseband` / `mix_down` / `lock_in`

各アイテムに信号処理メソッドを適用します。

### `ica` / `pca`

チャンネル間で ICA/PCA 分解を実行します。

### `impute`

```python
impute(self, *, method='interpolate', limit=None, axis='time', max_gap=None, **kwargs)
```

各 TimeSeries の欠損データ（NaN）を補完します。

### `instantaneous_frequency` / `instantaneous_phase`

各アイテムの瞬時周波数/位相を計算します。

### `join`

```python
join(self, pad=None, gap=None)
```

このリストのすべての要素を単一オブジェクトに連結します。

パラメータ
----------
pad : `float`, optional
    ソースデータのギャップを埋める値。デフォルトではギャップは `ValueError` になります。
gap : `str`, optional
    ギャップがある場合の処理: ``'raise'``, ``'ignore'``, ``'pad'``

### `phase`

```python
phase(self, unwrap: bool = False, deg: bool = False, **kwargs: Any) -> Any
```

データの位相を計算します。

### `plot` / `plot_all`

すべてのシリーズをプロットします。

### `write`

```python
write(self, target: str, *args: Any, **kwargs: Any) -> Any
```

TimeSeriesList をファイルに書き込みます。

CSV/TXT 出力は多チャンネル用の「ディレクトリ出力」です（各要素を個別ファイルに保存）。

```python
tsl.write("out_dir", format="txt")  # out_dir/ に series ごとの TXT を保存
```

HDF5 出力では `layout` を指定できます（デフォルトは GWpy 互換の dataset-per-entry）。

```python
tsl.write("out.h5", format="hdf5")               # GWpy互換（既定）
tsl.write("out.h5", format="hdf5", layout="group")  # 旧形式（group-per-entry）
```

:::{admonition} warning
:class: warning

信頼できないデータを `pickle` / `shelve` で読み込まないでください。ロード時に任意コード実行が起こり得ます。
:::

pickle 可搬性メモ: gwexpy の `TimeSeriesList` は unpickle 時に **GWpy の `TimeSeriesList`** を返します
（読み込み側に gwexpy は不要です）。

### `mean` / `std` / `rms` / `min` / `max`

各要素の統計値を計算し、形状 `(n, 1)` の ndarray を返します。行はリストの順です。
結果は単位を持たないため、単位は各要素から取得してください。`std` の既定は `ddof=0` です。計算の前に `to_matrix()` と同じ
時刻合わせを行います。使うのは全要素に共通する時刻範囲だけで、最も粗いサンプル間隔で
補間せずに取り出すため、該当するサンプルがない点は NaN になります。整数と浮動小数点の
入力は float64 で計算します。

**既知の制限:** 時間軸が同一で欠損がなくても、統計値が NaN になることがあります。
サンプル間隔が2進数で正確に表せない場合（10、100、1000 Hz など）、格子の末尾にデータの
外の点が 1 つ増えることがあり（`t0=0` でも起きます）、GPS 時刻では実在するサンプルも
照合に失敗します。格子の時刻とサンプルの時刻を浮動小数点のまま照合する（許容差 1 ns）
ためです。

NaN がなくても、結果が正しいとは限りません。GPS 時刻のように時刻が大きく、サンプル間隔が
このような値の場合、長い系列では別のサンプルの値が警告なしに入ります。
`to_matrix(method=...)`（`"pad"`、`"ffill"`、`"bfill"`）では短い系列でも起こることがあります
（`"nearest"` は高いサンプルレートや長い系列で起こります）。`to_matrix(fill_value=...)` は照合できなかった点をその値で埋めるため、統計が
大きく誤ることがあります。2のべき乗のレート（1、256、16384 Hz など）で格子がそろう場合は
起きません。代わりに要素ごとに計算してください。

```python
means = [ts.value.mean() for ts in tsl]
```

全要素に共通する時刻範囲が必要で、要素のサンプル間隔と格子がそろっている場合は、
サンプルの添字で切り出してください。`crop` は、時刻が2進数で正確に表せないと
`t0=0` でも 1 サンプルずれることがあります（GWpy の `TimeSeries.crop` と同じ挙動です）。

```python
start = max(ts.t0.value for ts in tsl)
end = min(ts.span[1] for ts in tsl)
dt = tsl[0].dt.value
n = round((end - start) / dt)
if n <= 0:
    raise ValueError("no common time range")
means = []
for ts in tsl:
    i = round((start - ts.t0.value) / dt)
    means.append(ts.value[i : i + n].mean())
```

float32 の小さい振幅のデータで `std` や `rms` を計算するときは、これらの例で
`ts.value.astype(float)` を使ってください。

`ignore_nan=True` は回避策になりません。NaN になったサンプルを黙って捨てるため、誤った値を返すことがあります。

### `q_transform`

各 TimeSeries の Q 変換を計算します。SpectrogramList を返します。

### `rolling_mean` / `rolling_median` / `rolling_std` / `rolling_min` / `rolling_max`

各要素にローリング統計を適用します。

### `spectrogram` / `spectrogram2`

各 TimeSeries のスペクトログラムを計算します。SpectrogramList を返します。

### `stlt`

各アイテムに STLT を適用します。TimePlaneTransform のリストを返します。

補足
-----
引数はすべて `TimeSeries.stlt()` に転送されます。特に `frequencies`（Hz）を指定すると、
FFT グリッドではなく任意周波数点で STLT を評価できます。

### `to_matrix`

```python
to_matrix(self, *, align='intersection', **kwargs)
```

リストをアライメント付きで TimeSeriesMatrix に変換します。

パラメータ
----------
align : str, optional
    アライメント戦略（'intersection', 'union' など）。デフォルトは 'intersection'。

時刻の浮動小数点の照合で、実際にあるサンプルが NaN になったり、別のサンプルの値が入ったり
することがあります（上の `mean` の既知の制限を参照）。

### `to_pandas`

pandas DataFrame に変換します。各要素は列になります。共通の時間軸を前提とします。

### `write`

```python
write(self, target: str, *args: Any, **kwargs: Any) -> Any
```

TimeSeriesList をファイル（HDF5, ROOT など）に書き込みます。
