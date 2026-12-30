# トラブルシューティング (Troubleshooting)

GWexpy の利用時に遭遇しやすい問題とその解決策をまとめます。

## まずここを見る

症状から逆引きする場合は、次を起点にしてください。

- 最小構成は入ったが、あとから NDS2 / FrameLIB / そのほかバイナリ依存が必要になった: [インストールガイド](installation.md#コンダ環境-recommended--gw-analysis) の Conda 前提手順に戻る
- [クイックスタート](quickstart.md) の最初の例が import や描画で失敗する: 下の該当項目を確認してから、もう一度最小例を実行する
- `pip` と Conda を何度か混在させて環境が壊れた気がする: [インストールガイド](installation.md#コンダ環境-recommended--gw-analysis) の専用 Conda 環境を作り直す
- Jupyter や IPython で GPS 時刻軸の図が非常に遅い: 下の項目 6 を確認する
- GWF ファイルを `start` / `end` 指定で読むと、データがあるのに "does not cover requested interval" になる: 下の項目 7 を確認する
- `start` / `end` を指定した `TimeSeriesMatrix.read` が HDF5 ファイル全体を返す: 下の項目 8 を確認する

## インストール関連

### 1. `nds2` / `framel` がインストールできない
`[gw]` エクストラで使用されるバイナリライブラリは `pip` ではインストールできません。

**解決策:**
Conda (Miniforge 等) で専用環境を作成し、その中で依存関係と GWexpy 本体を順に入れてください。
```bash
conda create -n gwexpy python=3.11
conda activate gwexpy
conda install -c conda-forge python-nds2-client python-framel ldas-tools-framecpp
pip install "gwexpy[gw,analysis,fitting]"
```

関連ページ: [インストールガイド](installation.md#コンダ環境-recommended--gw-analysis)

### 2. Apple Silicon (M1/M2/M3) Mac でのエラー
一部の GW 解析用パッケージが Intel (x86_64) 版としてビルドされており、そのままでは動作しない場合があります。

**解決策:**
`conda-forge` チャンネルからインストールしたものに関しては、ネイティブ (arm64) 対応が進んでいます。常に最新版に更新してください。
```bash
conda update -c conda-forge --all
```

### 3. `minepy` (MIC計算) のコンパイルエラー
`pip install minepy` が C 拡張のコンパイルで失敗することがあります。

**解決策:**
リポジトリに含まれる自動ビルドスクリプトを実行してください。
```bash
python scripts/dev_tools/install_minepy.py
```

最小構成から段階的に機能を足していて発生した場合は、[インストールガイド](installation.md#3-オプション依存関係-extras-の詳細) の extras も見直してください。

## 描画・可視化関連

### 4. プロットが表示されない / `Tcl_AsyncDelete` エラー
Jupyter Notebook や GUI アプリで Matplotlib のバックエンドに関する不整合が起こっている可能性があります。

**解決策:**
バックエンドを明示的に指定して試してください。
```python
import matplotlib
matplotlib.use('Qt5Agg')  # または 'Agg', 'TkAgg'
```

### 5. 地図 (`GeoMap`) が表示されない
`pygmt` のインストール状況と、GMT (Generic Mapping Tools) 本体がパスに含まれているか確認してください。

**解決策:**
Conda で `pygmt` を再インストールすることを推奨します。
```bash
conda install -c conda-forge pygmt
```

[クイックスタート](quickstart.md) の最小インストールには `pygmt` は含まれません。地図描画だけ追加で必要になった場合は、Conda 管理の環境で導入してください。

### 6. Jupyter や IPython で GPS 時刻軸の図が非常に遅い
こうした図の描画は、下記の設定で付け替えを無効にした場合と比べて、数倍から数十倍遅くなることがあります。遅くなる度合いは、図の内容と `/tmp` があるディスクによって変わります。`/tmp` がメモリ上 (tmpfs) にある場合、差はずっと小さくなります。
原因は、IPython では LALSuite が標準出力と標準エラーを付け替えるため、LAL の呼び出しのたびに `/tmp` の一時ファイルが同期されることです。

**解決策:**
LALSuite (`lal`) がインストールされている場合は、Notebook やセッションの最初で付け替えを無効にしてください。
```python
import lal
lal.swig_redirect_standard_output_error(False)
```

無効にすると、LAL のエラーメッセージの表示先が変わることがあります（Python の例外には影響しません）。

## データ読み込み関連

### 7. GWF を区間指定で読むと "does not cover requested interval" になる
ファイルにデータがあっても、GWF ファイルの `TimeSeries.read(..., start=..., end=...)` がこの例外になることがあります。

```text
# end が標本点に乗らない場合 (256 Hz)
ValueError: TimeSeries with span [1400000015.3984375 ... 1400000017.3984375) does not cover requested interval [1400000015.4 ... 1400000017.4)
# 両端が標本点に乗る場合 (256 Hz)
ValueError: TimeSeries with span [1400000000.0039062 ... 1400000001.0039062) does not cover requested interval [1400000000.0039062 ... 1400000001.0039062)
```

GWexpy は、読み出した標本が要求した区間にわずかでも（1 標本未満でも）足りないと、この例外を出します。`end` が標本点に乗らないとき（例: イベント時刻 ±1 秒）に起きます。端が標本点に乗っていても、GPS 時刻の丸めの差で起きることがあります。

**解決策:**
整数の GPS 秒で始まり、整数の GPS 秒で終わる広めの区間を読んでから、切り出してください。ファイルが整数の GPS 秒から始まり、広げた区間がファイル内に収まることが前提です。例外を消すために `gap="ignore"` を使わないでください。本当にデータが欠けている場合も分からなくなります。

ある時刻の前後を切り出す場合:
```python
import math

from gwexpy.timeseries import TimeSeries

# t: イベント時刻（GPS 秒）
x = TimeSeries.read(
    "data.gwf", "K1:A", start=math.floor(t - 1), end=math.ceil(t + 1)
).crop(t - 1, t + 1)
```

両端は `crop` の結果に従うため、どちらも 1 標本早くなることがあります。先頭の標本が `t - 1` の少し前になり、`t + 1` の直前の標本が含まれないことがあります。

標本を番号で取り出す場合、ファイルがメモリに載るなら、全体を読んで添字で切ります。
```python
from gwexpy.timeseries import TimeSeries

# k 番目の標本から n 個を取り出す（ファイル先頭の標本が 0 番）
full = TimeSeries.read("data.gwf", "K1:A")
if not 0 <= k <= k + n <= len(full):
    raise ValueError("要求した標本がファイル内にありません")
part = full[k : k + n]
```

大きいファイルでは、整数秒で読んでから添字で切ります。
```python
import math

from gwexpy.timeseries import TimeSeries

# t0: ファイル先頭の標本の GPS 時刻（整数）、rate: サンプルレート (Hz)
# k, n: k 番目の標本から n 個を取り出す（ファイル先頭の標本が 0 番）
x = TimeSeries.read(
    "data.gwf",
    "K1:A",
    start=t0 + math.floor(k / rate),
    end=t0 + math.ceil((k + n) / rate),
)
i = k - round((x.t0.value - t0) * rate)
part = x[i : i + n]
if len(part) != n:
    raise ValueError("要求した標本がファイル内にありません")
```

HDF5 ファイルでも、100 Hz や 1000 Hz などのサンプルレートでは同じ例外が出ることがあります。上のコードはファイル名を変えれば HDF5 にも使えます。

### 8. `TimeSeriesMatrix.read` が HDF5 ファイルの `start` / `end` を無視する
`TimeSeriesMatrix.write` で書き出した HDF5 ファイルでは、`TimeSeriesMatrix.read(..., start=..., end=...)` は例外も警告も出さずに行列全体を返します。HDF5 の行列読み込みは、これらの引数を使わないためです。

**解決策:**
行列全体を読んでから、値を添字で取り出してください。
```python
from gwexpy.timeseries import TimeSeries, TimeSeriesMatrix

# start, end: 取り出したい区間の GPS 時刻、rate: サンプルレート (Hz)
full = TimeSeriesMatrix.read("matrix.h5")
i0 = round((start - full.t0.value) * rate)
i1 = round((end - full.t0.value) * rate)
if not 0 <= i0 <= i1 <= full.shape[-1]:
    raise ValueError("要求した区間がファイル内にありません")
values = full.value[:, :, i0:i1]  # (rows, columns, samples)

# 要素を 1 つ、時間軸を付けた TimeSeries にする
meta = full.meta[0, 0]
part = TimeSeries(
    values[0, 0],
    t0=full.t0.value + i0 / rate,
    sample_rate=rate,
    unit=meta.unit,
    name=meta.name,
    channel=meta.channel,
)
```

`i0` と `i1` は `start` と `end` に最も近い標本の番号です。`i1` 番目の標本は含まれません。`rate` は自分で指定してください。GPS 時刻では、1000 Hz などのサンプルレートで、`full.sample_rate` や行列を切り出した結果の時間軸が正確でないことがあります。

---

## 解決しない場合

軽量な不具合報告や機能追加リクエストは
[フィードバックフォーム](https://forms.gle/c8jJaf9UCs5tb5cC8) から送れます。
再現性があり public に追跡したい技術的な問題は、GitHub の
[Issues](https://github.com/tatsuki-washimi/gwexpy/issues) にエラーログを添えて報告してください。
個人情報、認証情報、セキュリティ脆弱性の詳細はフォームや public issue に含めず、
リポジトリのセキュリティポリシーに従ってください。
報告時には以下の情報を含めていただけるとスムーズです：
* OS バージョン
* Python バージョン
* 実行したコマンドと詳細なトレースバック (Traceback)
