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

全要素の `t0` と `dt` が 1 つのサンプル格子に乗るときは、サンプル番号で対応させます。
条件は、どの `dt` も最小の `dt` の整数倍で最も粗い `dt` を割り切ることと、どの `t0` も
格子の最初の時刻から最小の `dt` の整数倍だけ離れていることです。この判定には、float64 に
記録された開始時刻を使います。浮動小数点の分解能（2 ULP。現在の GPS 時刻で約 0.5 µs、
2^31 ≤ |t| < 2^32 秒となる 2048 年以降は約 1 µs）以下の端数は 0 とみなします。float64 に
丸める前の時刻では、差がこれより大きい場合があります（GPS 1.3e9 で 0.71 µs の例を実測）。
その場合、時刻の照合では空欄になるセルに、警告なしでサンプルが入ることがあります。粗い要素の
サンプルが格子の時刻の間に落ちる場合、その点は NaN のままです。このほかの条件は
`align_timeseries_collection` の docstring を参照してください。

格子は、対象範囲の終了時刻の手前で終わります。全要素が等間隔で、`.times` から読み戻した値に
見える `dt` がなく（下記）、浮動小数点の分解能が出力の `dt` の 1/8 以下の場合は、丸め誤差だけで
増えた末尾の行を出力しません。それ以外では、この行が残ることがあります（GPS 時刻の MHz の
レートなど）。判定に使うのは末尾の行の時刻です。この時刻と終了時刻の差が分解能（ここでは、
対象範囲の開始時刻と終了時刻のうち絶対値が大きいほうの 2 ULP）以下なら、終了時刻と同じと
みなし、行を出力しません。その行にサンプルがあれば、そのサンプルも出力に含まれません。この
とき結果は 1 行短くなるだけで、値が別の行に移ることはありません。

全要素が 1 つのサンプル格子に乗らないときや、分解能が最小の `dt` の 1/8 を超えるとき
（現在の GPS 時刻で約 260 kHz より上）は、`TimeSeries.asfreq` と同じく全要素を時刻の値で
照合します。
このとき、サンプル間隔が 2 進数で正確に表せない場合（10、100、1000 Hz など）は、特に
GPS 時刻で、サンプルが欠けたり別のサンプルの値が入ったりすることがあります。その場合は
`UserWarning` が、欠けた値または別のサンプルから取った値のおおよその個数と、該当する要素を
知らせます。ただし、`method` や `tolerance` がサンプルの間に埋める値は調べません。また、
すべての場合を検出できるわけではありません（下記）。

**既知の制限:** `.times` を読むと（プロットや時刻合わせでも読みます）、浮動小数点の精度に
丸めた時刻が保存され、その後に作り直した系列（スライス、`crop`、`copy()`、`impute()`、
`standardize()` など）は `t0` と `dt` をその時刻から引き継ぎます。`times=` の配列から作った
系列も同様の場合があります。GPS 時刻ではこうした系列がサンプル格子から外れ、`crop` は
1 サンプルずれた位置から始まることもあります。`dt` が `.times` から読み戻した値に見える要素が
あると（標本間隔 3/2048 秒が 2 進数で正確に表せる 2048/3 Hz のようなレートの一部もそう
見えます）、全要素を時刻の値で
照合します。このとき、値が NaN になったり別のサンプルの値に
なったりすることがあります。すべてが警告されるわけではなく、特に `method=` や `tolerance=`
を指定した場合や、サンプルレートが互いに整数倍でない場合は、警告が出ないことがあります。
代わりに、元の系列 `ts` からサンプル番号で切り出してください（`rate` はサンプルレート [Hz]、
`n` はサンプル数）:

```python
i = round((start - ts.t0.value) * rate)
part = TimeSeries(
    ts.value[i : i + n],
    t0=ts.t0.value + i / rate,
    sample_rate=rate,
    unit=ts.unit,
    name=ts.name,
)
```

それでも警告が出る場合は、新しい開始時刻が、ほかの要素の丸められた時刻と一致しています。
そのときは全要素の `t0` を共通の基準時刻からの相対値にしてください。たとえば、この部分は
`t0=i / rate`、ほかの要素は `t0=ts.t0.value - reference` とします。

GPS 時刻の CSV・TXT から読んだ系列も `dt` が丸まります。開始時刻の違うファイルを並べると
列がすべて NaN になることがあります。ファイルが等間隔で、レートが別に分かっている場合は、
`TimeSeries(x.value, t0=x.t0.value, sample_rate=rate, name=x.name, unit=x.unit)` で
作り直してください。`channel=x.channel` など、自分で追加した情報も渡してください。

警告が出た結果は、`ignore_nan=True` では直りません。欠けたサンプルを黙って除くため、誤った
値を返すことがあります。`to_matrix(fill_value=...)` は欠けた点をその値で埋めるため、統計値が
大きく誤ることがあります。要素ごとの時刻範囲で統計を取るなら、時刻合わせは不要です:

```python
means = [ts.value.mean() for ts in tsl]
```

float32 の小さい振幅のデータで `std` や `rms` を計算するときは、この例で
`ts.value.astype(float)` を使ってください。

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

1 つのサンプル格子に乗る系列は、サンプル番号で対応させます。それ以外では値が欠けたり
別のサンプルの値が入ったりすることがあります（警告と既知の制限は上の `mean` を参照）。

### `to_pandas`

pandas DataFrame に変換します。各要素は列になります。共通の時間軸を前提とします。

### `write`

```python
write(self, target: str, *args: Any, **kwargs: Any) -> Any
```

TimeSeriesList をファイル（HDF5, ROOT など）に書き込みます。
