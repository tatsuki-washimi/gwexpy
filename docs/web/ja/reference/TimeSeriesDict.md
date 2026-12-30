# TimeSeriesDict

<!-- reference-summary:start -->

**安定性:** 安定

## 主な用途

`TimeSeriesDict` は複数の `TimeSeries` をチャンネル単位で整理し、メタデータを保ったまま一括処理するために使います。

## 予測の不確実性と HDF5

`forecast` には `(0, 1)` の quantile または `(0, 100)` の percentile を指定できます。不確実性付き HDF5 の読み込み直後は、主系列の属性とフラットな付属キーが系列オブジェクトを共有します。例えば `result["DARM.P90"] is result["DARM"].percentiles[90]` です。`names=` で主系列だけを選択しても不確実性を復元します。フラットな付属キーを置き換えると主系列との統計的関係は解除され、代入した辞書要素は残ります。

GWpy は数値データセットをフラットなキーとして読み込み、GWexpy の不確実性の関係は復元しません。`DARM.lower` や `DARM.P90` などの付属系列名は、既存名と衝突すると接尾辞が付きます。

## 代表的なシグネチャ

```python
TimeSeriesDict(data: dict[str, TimeSeries])
TimeSeriesDict.to_matrix(align="intersection")
```

## 最小例

```python
from gwexpy.timeseries import TimeSeries, TimeSeriesDict
import numpy as np

ts0 = TimeSeries(np.random.randn(128), sample_rate=128)
ts1 = TimeSeries(np.random.randn(128), sample_rate=128)
dct = TimeSeriesDict({"A": ts0, "B": ts1})
mat = dct.to_matrix()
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


**継承元:** PhaseMethodsMixin, TimeSeriesDict

TimeSeries オブジェクトの辞書。

## メソッド

### `forecast(backend="chronos", horizon=..., quantiles=..., targets=None)`

`targets=None` では各系列を独立に予測します。`backend="chronos"` では `targets` で共同予測する系列を指定でき、残りの系列は過去共変量として使われます。全入力の時間軸と時間参照は一致する必要があります。他のバックエンドは `targets` を受け付けません。`horizon` は秒または Astropy 時間 `Quantity` で指定し、予測点数は `floor(horizon / dt)` です。結果は指定順のキーと不確かさ付き中央値を持つ `TimeSeriesDict` です。Chronos と Chronos-Bolt は `pip install "gwexpy[chronos]"`、TimesFM は `pip install "gwexpy[timesfm]"` で導入します。Timestral は上流パッケージの別途インストールが必要です。

### `EntryClass`

TimeSeries を作成するためのエントリクラス。

### `analytic_signal` / `hilbert`

各アイテムに解析信号/ヒルベルト変換を適用します。

### `angle`

```python
angle(self, unwrap: bool = False, deg: bool = False, **kwargs: Any) -> Any
```

`phase(unwrap=unwrap, deg=deg)` のエイリアス。

### `append` / `prepend`

```python
append(self, other, copy=True, **kwargs) -> 'TimeSeriesDict'
prepend(self, other, **kwargs) -> 'TimeSeriesDict'
```

`append` は TimeSeries のマッピングまたは単一の TimeSeries を **in-place** で追加し、
`self` を返します。マッピングでは既存キーの系列を延長し、新しいキーを追加します。
`copy=True` は新規キーに格納する系列をコピーする指定であり、辞書自体の
コピーを返す指定ではありません。

`prepend` は TimeSeries のマッピングをキーごとに **in-place** で先頭側に追加し、
`self` を返します。`other` にだけあるキーは、コピーではなく `other` の系列そのものが
格納されるため、後でその系列に in-place の `append` をすると `other` 側も変わります。

どちらも `inplace=False` を指定しても新しいコレクションは返しません（GWpy と同じ）。
`self` が返り、既存キーに追加するはずのデータは捨てられ、`other` にだけあるキーは
`self` に追加されます。元を変えたくない場合は、先に `copy()` してください。

```python
joined = data.copy()
joined.append(new)  # data は変わらない

joined = later.copy()
joined.prepend(earlier)  # later は変わらない
```

`copy()` は読み込み時の来歴（GWDama HDF5 の root・dataset 属性など）を引き継がないため、
その後の書き出しでは警告なしにそれらの属性が失われます。

### `asd` / `psd`

```python
asd(self, *args, **kwargs)
psd(self, *args, **kwargs)
```

辞書内の各 TimeSeries の ASD/PSD を計算します。FrequencySeriesDict を返します。

### `coherence` / `coherence_matrix`

コヒーレンスまたはコヒーレンス行列を計算します。

### `crop`

```python
crop(self, start=None, end=None, *, copy=False) -> 'TimeSeriesDict'
```

辞書内の各 TimeSeries をクロップします。gwexpy.time.to_gps がサポートするあらゆる時刻形式を受け付けます。
この辞書自体を **in-place** で更新して `self` を返します。各要素はクロップ後の系列に
置き換わり、以前から保持していた系列オブジェクトは変更されません。`copy` はサンプル
バッファだけに関する指定で、`copy=False` では新しい系列が元の系列とデータを共有します。
辞書単位の読み込み来歴は残りますが、要素ごとの読み込み来歴はクロップ後の系列に
引き継がれません。

### `csd` / `csd_matrix`

クロススペクトル密度/CSD行列を計算します。

### `decimate` / `resample`

各 TimeSeries をデシメート/リサンプルします。

### `degree` / `radian`

各アイテムの瞬時位相（度/ラジアン）を計算します。

### `detrend`

各 TimeSeries のトレンドを除去します。

### `envelope`

各アイテムのエンベロープを計算します。

### `fft`

各 TimeSeries に FFT を適用します。FrequencySeriesDict を返します。

### `filter` / `notch` / `gate`

各 TimeSeries にフィルタ/ノッチ/ゲートを適用します。

### `from_control` / `from_mne` / `from_pandas` / `from_polars`

python-control、MNE、pandas、polars から TimeSeriesDict を作成します。

### `heterodyne` / `baseband` / `mix_down` / `lock_in`

各アイテムに信号処理メソッドを適用します。

### `hht`

各アイテムに Hilbert-Huang 変換を適用します。

### `ica` / `pca`

チャンネル間で ICA/PCA 分解を実行します。

### `impute`

各アイテムの欠損データを補完します。

### `instantaneous_frequency` / `instantaneous_phase`

各アイテムの瞬時周波数/位相を計算します。

### `mean` / `std` / `rms` / `min` / `max`

各要素の統計値を計算し、形状 `(n, 1)` の ndarray を返します。行はキーの挿入順です。
結果は単位を持たないため、単位は各要素から取得してください。`std` の既定は
`ddof=0` です。

計算の前に `to_matrix()` と同じ時刻合わせを行います。使うのは全要素に共通する時刻範囲
だけで、最も粗いサンプル間隔で補間せずに取り出すため、該当するサンプルがない点は
NaN になります。整数と浮動小数点の入力は float64 で計算します。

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
means = {key: ts.value.mean() for key, ts in tsd.items()}
```

float32 の小さい振幅のデータで `std` や `rms` を計算するときは、この例で
`ts.value.astype(float)` を使ってください。

### `phase`

```python
phase(self, unwrap: bool = False, deg: bool = False, **kwargs: Any) -> Any
```

データの位相を計算します。

### `plot` / `plot_all`

すべてのシリーズをプロットします。gwexpy.plot.Plot に委譲します。

### `q_transform`

各 TimeSeries の Q 変換を計算します。SpectrogramDict を返します。

### `spectrogram` / `spectrogram2`

各 TimeSeries のスペクトログラムを計算します。

### `stlt`

各アイテムに STLT を適用します。TimePlaneTransform の辞書を返します。

補足
-----
引数はすべて `TimeSeries.stlt()` に転送されます。特に `frequencies`（Hz）を指定すると、
FFT グリッドではなく任意周波数点で STLT を評価できます。

### `to_matrix`

TimeSeriesMatrix に変換します。1 つのサンプル格子に乗る系列は、サンプル番号で対応させます。それ以外では値が欠けたり
別のサンプルの値が入ったりすることがあります（警告と既知の制限は上の `mean` を参照）。

### `to_pandas` / `to_polars` / `to_mne`

pandas DataFrame / polars DataFrame / MNE Raw に変換します。

### `write`

```python
write(self, target: str, *args: Any, **kwargs: Any) -> Any
```

TimeSeriesDict をファイル（HDF5, ROOT など）に書き込みます。

CSV/TXT 出力は多チャンネル用の「ディレクトリ出力」です（各要素を個別ファイルに保存）。

```python
tsd.write("out_dir", format="csv")  # out_dir/ に ch ごとの CSV を保存
```

HDF5 出力では `layout` を指定できます（デフォルトは GWpy 互換の dataset-per-entry）。

```python
tsd.write("out.h5", format="hdf5")               # GWpy互換（既定）
tsd.write("out.h5", format="hdf5", layout="group")  # 旧形式（group-per-entry）
```

HDF5 のデータセット名（GWpy の `path=` 用）:
- キーは HDF5 で安全な名前にサニタイズされます（例: `H1:TEST` -> `H1_TEST`）。
- サニタイズ後の名前が衝突する場合、`__1` のようなサフィックスが付与されます。
- 元のキーはファイル属性に保存され、gwexpy の `read()` は元キーを復元します。

:::{admonition} warning
:class: warning

信頼できないデータを `pickle` / `shelve` で読み込まないでください。ロード時に任意コード実行が起こり得ます。
:::

pickle 可搬性メモ: gwexpy の `TimeSeriesDict` は unpickle 時に **GWpy の `TimeSeriesDict`** を返します
（読み込み側に gwexpy は不要です）。
