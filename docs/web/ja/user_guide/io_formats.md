---
myst:
  html_meta:
    description: "GWexpy の direct I/O ガイドです。対応フォーマット、読み書きの可否、fetch 系の入口、format= を明示すべき場面を整理します。"
---

<a id="io-formats-ja-top"></a>

# ファイル I/O 対応フォーマットガイド

Virgo の frame と dataDisplay product は [Virgo データアクセスガイド](virgo_data_access.md)を参照してください。

> **ページ種別:** ガイド

gwexpy の利用者向け I/O ガイドです。
このページでは、ユーザーが直接使う `.read()` / `.write()` / `fetch()` 系 API による読み書き・取得だけを扱います。

`to_*()` / `from_*()` による変換や、xarray / ROOT object / Zarr array との橋渡しは、このページでは扱いません。質問が「このオブジェクトを別ライブラリや別コンテナへどう変換するか」であれば、それは interop 側の話です。必要な場合は [他ライブラリ連携チュートリアル](../../en/user_guide/tutorials/intro_interop.ipynb) や [Interop API リファレンス](../reference/api/interop) を参照してください。

## このページでわかること

| 項目 | 内容 |
| --- | --- |
| **対象読者** | `gwexpy` オブジェクトの直接的な読み書きやネットワーク取得の入口を選びたい利用者 |
| **前提** | `TimeSeries` / `TimeSeriesDict` の基本、拡張子による形式判定、direct I/O と interop の違い |
| **こんなときに読む** | 対応形式を選びたい、`format=` を明示すべき場面を知りたい、読み込み専用かどうかを確認したい |
| **検索キーワード** | file I/O, direct I/O, `read`, `write`, `fetch`, HDF5, GWF, MiniSEED, Zarr, NDS2, GWOSC |

**検索ヒント:** file I/O, direct I/O, `read`, `write`, `fetch`, HDF5, GWF, MiniSEED, Zarr, NDS2, GWOSC

:::{warning}
**セキュリティ警告: Pickle 形式の取り扱い**

**Pickle** (:term:`Pickle`) は便利ですが、信頼できないソースから受け取った Pickle ファイルを読み込むことは危険です。悪意のあるファイルにより、実行環境で任意のコードが実行される可能性があります。

共同研究者との共有や長期保存には、**HDF5**、**GWF**、**Zarr** のような構造化された形式を優先してください。
:::

:::{warning}
**データの警告: 以前のリリースが FrameL で書いた GWF ファイル**

frameCPP がインストールされていない場合、既定のバックエンドは FrameL です。以前のリリースは FrameL での書き込みで、次の配列をエラーを出さずに違う値で保存していました。

- 逆順の配列: `filter()`、`bandpass()`、`lowpass()`、`highpass()`、`notch()`、`zpk()` の既定の設定での出力と、`resample(..., ftype="iir")` の出力
- 飛び飛びの配列: `ts[::2]`、複素数の系列の `.real` / `.imag` など
- 非 native バイト順の配列: FITS ファイルのデータや、big-endian で値を保存している HDF5・netCDF ファイルのデータなど

**逆順の配列から書いたファイルは、系列の値が正しい位置にあるのは先頭の1点だけで、残りは配列の外のメモリから読まれています。書き込んだプロセスの無関係なデータが含まれている可能性があるため、元のデータから書き直し、古いファイルは共有しないでください。** これは合成データで確認した動作です。実際のファイルから情報が漏れた事例は確認していません。

その他の配列から書いたファイルは、元のデータと比べて確かめてください。`StateVector.write()`、`StateVectorDict.write()`、GWpy のクラスを直接使う書き込みは、今も以前のリリースと同じ動作です。

`StateVector.write()`、`StateVectorDict.write()`、GWpy のクラスを直接使う書き込みでは、今も逆順の配列から無関係なメモリがファイルに入りえます。先に `.astype(sv.dtype.newbyteorder("="))` で変換してください。
:::

## まず最初に: 判断ルール

- **まず保存形式を選ぶ**なら、GW 系データは **HDF5**、観測網の既存資産は **MiniSEED / SAC / WIN / ATS**、汎用交換は **CSV / NetCDF4 / Zarr**、ロガー固有データは **GBD / TDMS / SDB / WAV / Audio** を起点に考えると整理しやすいです。**MTH5** については、現時点の public direct-I/O は **`ats.mth5` の単一路だけ** で、汎用の standalone **`format="mth5"`** はまだ公開していません。
- **自動判別でよい**のは、拡張子から reader が一意に決まる場合です。
- GWpy-backed の **`TimeSeries`** と **`TimeSeriesDict`** は、`.h5` / `.hdf5` の native HDF5 を自動判別します。構造が NDScope に一致するファイルは、汎用の native 経路より先に選択されます。その他の曖昧な HDF5 ファミリ、または GWexpy-only のクラスでは **`format="hdf5"` を明示**してください。
- **`format=` を明示する**のは、`.xml` のように経路が複数ありうる場合、独自拡張子を使っている場合、または実験データで自動判別が不安な場合です。
- **`timezone` を必ず指定する**のは、タイムゾーンを記録しない GBD と WIN/WIN32 の暦時刻です。
- **Read only / Write only に注意する**: 表の `○ / ×` は「読めるが書けない」「書けるが読めない」を意味します。
- Series 以外の direct I/O では、まず **HDF5** の `Spectrogram` / `Histogram` / `EventTable` を基準に考えてください。地形 Field は[地形 Field の入出力](#地形-field-の入出力)を参照してください。Field 全体の入出力契約は監査中です。

## セクション移動

- <a href="#io-formats-ja-quick">クイック判定表</a>
- <a href="#io-formats-ja-basic">基本的な使い方</a>
- <a href="#io-formats-ja-a">A. GW標準</a>
- <a href="#io-formats-ja-b">B. 地震・地球物理観測</a>
- <a href="#io-formats-ja-c">C. 汎用・解析用</a>
- <a href="#io-formats-ja-d">D. 計測機器・ロガー</a>
- <a href="#io-formats-ja-dev">開発者向け補足</a>

<a id="io-formats-ja-quick"></a>

## クイック判定表

| グループ | まず見る場面 | 最初の形式 | このページで扱う形式 |
|---|---|---|---|
| **A. GW標準** | GW 系の標準保存、共有、取得経路を使いたい | **HDF5** | GWF, HDF5, hdf.ndscope, xml.diaggui, NDS2, GWOSC |
| **B. 地震・地球物理観測** | 既存の地震・電磁気観測フォーマットを読む | **mseed** | mseed, SAC, GSE2, K-NET, WIN / WIN32, ATS, ATS.MTH5（MTH5 standalone は状況注記のみ） |
| **C. 汎用・解析用** | 汎用保存、外部解析、交換をしたい | **CSV / TXT** または **Zarr** | CSV / TXT, NetCDF4, Zarr, ROOT |
| **D. 計測機器・ロガー** | ロガーや機材固有の時系列を読む | **GBD** または **TDMS** | GBD, TDMS, SDB, WAV, MP3, FLAC, OGG, M4A |

> **補足**: `NDS2` と `GWOSC` はファイル形式ではなく取得経路ですが、GW 系の代表的な入口なので **A. GW標準** に含めています。表では `ネットワーク経由` として扱います。

<a id="io-formats-ja-basic"></a>

## `.read()` / `.write()` / `fetch()` の基本

- 目的: 形式ごとの細かい違いを見る前に、direct I/O の基本入口を確認する
- 入力: ファイルパス、必要に応じた `format=`、またはネットワーク取得の問い合わせ
- 出力: `TimeSeries`、`TimeSeriesDict` などの direct I/O の返り値

```python
from gwexpy.timeseries.collections import TimeSeriesDict
from gwexpy.timeseries import TimeSeries

# 拡張子から自動判別
tsd = TimeSeriesDict.read("path/to/data.mseed")

# format を明示
tsd = TimeSeriesDict.read("path/to/data.dat", format="mseed")

# 書き出し
tsd.write("output.h5", format="hdf5")

# ネットワーク経由
ts = TimeSeries.fetch_open_data("H1", 1126259446, 1126259478)
```

- `.read()` / `.write()` は gwpy の I/O レジストリを利用します。
- `.xml` は用途が曖昧なので、**DiagGUI XML では `format="xml.diaggui"` を明示**してください。
- `NDS2` と `GWOSC` はネットワーク経由の取得経路なので、データの取得には `.read()` ではなく `fetch()` / `fetch_open_data()` を使います。手元の GWOSC HDF5 strain ファイルは `TimeSeries.read(path, format="hdf5.gwosc")`（GWpy の reader）で読めます。format の指定は必須です。

(io-formats-ja-supported-classes)=
## 対応クラスの早見表

「単一チャネルなのか、複数チャネルなのか」で入口を迷いやすい形式を先に整理すると、次のようになります。

| 形式 / 系統 | 単一 | 複数 | そのほかの対応 |
|---|---|---|---|
| **GWF / mseed / SAC / GSE2 / K-NET / WIN / WIN32 / ATS / SDB / WAV / Audio** | `TimeSeries` | `TimeSeriesDict` | end-user 向け direct I/O の基本形 |
| **CSV** | `TimeSeries` | `TimeSeriesDict` | `TimeSeriesDict` は manifest 付き collection directory にも対応 |
| **TXT** | `TimeSeries` | `TimeSeriesDict` | 複数チャネルの direct I/O は collection directory を使う |
| **nc / Zarr / GBD / TDMS** | `TimeSeries` | `TimeSeriesDict`, `TimeSeriesMatrix` | 行列系まで含む direct I/O |
| **HDF5** | `TimeSeries`, `FrequencySeries` など | `TimeSeriesDict` など | `Spectrogram`, `Histogram`, `EventTable` を含む主保存先 |
| **hdf.ndscope** | - | `TimeSeriesDict` | ndscope 互換スキーマ。alias: `ndscope-hdf5`, `ndscope_hdf5`, `ndscopehdf5`, `hdf5.ndscope` |
| **hdf.gwdama** | - | `TimeSeriesDict` | GWDama 階層 HDF5。alias: `gwdama`, `gwdama-hdf5`。基本依存の `h5py` のみ使用 |
| **xml.diaggui** | - | `TimeSeriesDict` | `products` 必須。旧 alias: `dttxml` |
| **root.datadisplay** | - | `TimeSeriesDict`, `FrequencySeriesDict`, `SpectrogramDict` | Virgo dataDisplay のプロットを読み込み専用で扱います。`uproot` が必要です |
| **NDS2 / GWOSC** | `TimeSeries` | - | `fetch()` / `fetch_open_data()` を使う |
| **ATS.MTH5** | `TimeSeries` | - | 一部対応の単一路 |
| **ROOT** | `EventTable` | - | EventTable の直 I/O のみ |

- **まず迷ったら** `TimeSeries` と `TimeSeriesDict` を基準に考えてください。
- **`TimeSeriesMatrix` が出てくるのは主に** `NetCDF4`, `Zarr`, `GBD`, `TDMS` です。
- **Series 以外もまとめて保持したい** 場合は、まず **HDF5** を検討してください。

## オプション依存関係の対応表

多くの direct I/O 経路は GWexpy の基本インストールで利用できます。次の形式は optional package または optional metadata helper に依存します。

| 形式 / 系統 | オプション依存関係 | GWexpy extra | 未導入時の挙動 |
|---|---|---|---|
| **WAV metadata** | `tinytag` | `audio` | `.read(..., extract_metadata=True)` は警告を出し、metadata を省略します。[インストールガイド](installation.md) の `audio` または `all` extra で追加してください。通常の WAV 読み書きは利用できます。 |
| **MP3 / FLAC / OGG / M4A** | `pydub`, `tinytag` | `audio` | 音声の読み書きは `ImportError` を送出します。一部 codec は外部の `ffmpeg` / `libav` も必要です。 |
| **TDMS** | `nptdms` | `io` | reader は必要な `io` extra の案内付きで `ImportError` を送出します。 |
| **mseed / SAC / GSE2 / K-NET** | `obspy` | `seismic` | 登録済みの reader / writer は必要な `seismic` extra の案内付きで `ImportError` を送出します。 |
| **WIN / WIN32** | `obspy` | `seismic` | 条件付き登録です。ObsPy がない環境では `win` / `win32` の registry entry 自体が存在しない場合があります。 |
| **ATS.MTH5** | `mth5` (>=0.6.8) | `seismic` | reader は必要な `seismic` extra の案内付きで `ImportError` を送出します。 |
| **nc / NetCDF4** | `xarray`, `netCDF4` | `netcdf4` | reader / writer は必要な `netcdf4` extra の案内付きで `ImportError` を送出します。 |
| **Zarr** | `zarr` | `zarr` | reader / writer は必要な `zarr` extra の案内付きで `ImportError` を送出します。 |
| **root.datadisplay** | `uproot` | `root` | reader は必要な `root` extra の案内付きで `ImportError` を送出します。 |
| **GeoTIFF** | `rasterio`（投影には `pyproj`） | `geospatial` | `ScalarField.read()` と `.write()` には geospatial extra が必要です。 |

## Field を HDF5 に保存するときの注意

> **警告:** `ScalarField`、`VectorField`、`TensorField`、`FieldDict` の `.write(path, format="hdf5")` は、**既存のファイルを確認なしに上書きし**、中身はすべて失われます。`append=True`、`mode="a"`、`path=`、`compression=` などの認識されないキーワードは、黙って無視されます。別のデータがあるファイルには書き込まないでください。`overwrite=False` を指定すると、ファイルがある場合は `FileExistsError` になります。

1 つのファイルに複数の Field を保存するには、`FieldDict` にまとめて一度で書き込みます。`FieldDict.read()` には、読み込む Field の名前を指定する必要があります。

```python
import numpy as np
from astropy import units as u
from gwexpy.fields import FieldDict, ScalarField

pressure = ScalarField(np.ones((8, 2, 2, 2)), unit=u.Pa)
temperature = ScalarField(np.ones((8, 2, 2, 2)), unit=u.K)

FieldDict({"pressure": pressure, "temperature": temperature}).write(
    "fields.h5", format="hdf5", overwrite=False
)
restored = FieldDict.read("fields.h5", ["pressure", "temperature"], format="hdf5")
```

## 地形 Field の入出力

`ScalarField.read(source, name, format="gsi-dem")` は国土地理院 FGD DEM の GML タイルまたは ZIP を読みます。パスの列を渡すとモザイク化します。欠損標高は `NaN` のまま保持します。結果は `(1, nx, ny, 1)` 形状で、経緯度軸にはピクセル中心を度単位で格納し、緯度の北から南への順序を保持します。`axis_order="ascending"` は値と軸を同時に反転します。

`ScalarField.read(source, name, format="geotiff", unit="m")` は GeoTIFF の標高バンドを読みます。先に `gwexpy[geospatial]` を導入してください。複数バンドのファイルでは、バンド名か `band=` を指定します。読み取れない単位タグには `unit=` で単位を指定します。単位タグのないバンドの値は、既定で無次元として扱います。`ScalarField.write(path, format="geotiff")` は、有効な地理参照があり、時間軸と鉛直軸がともに単一点の 2 次元 Field を書き出します。

欠損ピクセルを埋める場合は明示的に `field.fill_missing()` を呼び、距離に基づく空間処理の前に `field.to_local_cartesian()` または `field.to_projected("EPSG:...")` を使います。元の CRS と処理履歴は `field.geo` で確認できます。

<a id="io-formats-ja-a"></a>

## A. GW標準

GW 系の標準保存・交換・取得経路です。
迷ったらまず **HDF5**、外部標準との互換が必要なら **GWF**、診断ツール出力なら **DTTXML** を見てください。

| 形式 / 経路 | 読 / 写 | 主な入口 | 用途 | 備考 |
|---|:---:|---|---|---|
| **GWF** (`.gwf`) | ○ / ○ | `TimeSeries.read()`, `TimeSeriesDict.read()`, `.write()` | LIGO/KAGRA の標準交換 | 標準形式。gwpy 経由 |
| **HDF5** (`.h5`, `.hdf5`) | ○ / ○ | `TimeSeries.read()` / `.write()`, `TimeSeriesDict.read()` / `.write()`。その他のクラスは `format="hdf5"` を使用 | 長期保存、メタデータ保持 | native time-series HDF5 は自動判別。その他のファミリは明示を推奨 |
| **hdf.ndscope** (`.h5`, `.hdf5`) | ○ / ○ | `TimeSeriesDict.read(..., format="hdf.ndscope")`, `.write(..., format="hdf.ndscope")` | ndscope 互換 | 公式対応は `TimeSeriesDict` です。`TimeSeries.read` と `TimeSeriesMatrix.read` でも読めますが、公式対応の範囲外です。`channels=` には `channels=["K1:B"]` のようにリストを渡します。省略すると `TimeSeries.read` は名前順で先頭のチャネルを返します。`TimeSeriesMatrix.read` は単位を失い、サンプルレート・開始時刻・長さが違うチャネルを、警告なしに最も低いレートの1つの格子へそろえます。速いチャネルは間引かれ（アンチエイリアスなし）、範囲は共通部分に切り詰められ、対応する標本がない格子点は NaN になります。writer は `rate_hz` を使用し、reader は外部データの `sample_rate` も受理します。データを持つ group にどちらの属性もない場合は、黙って読み飛ばさず group 名を含む `ValueError` を送出します。別名: `ndscope-hdf5`, `ndscope_hdf5`, `ndscopehdf5`, `hdf5.ndscope` |
| **hdf.gwdama** (`.h5`, `.hdf5`) | ○ / ○ | `TimeSeriesDict.read(..., format="hdf.gwdama", group="run1")`, `.write(..., format="hdf.gwdama")` | GWDama 階層 HDF5 | HDF5 拡張子を共有するため `format` を明示します。入れ子の group に対応し、標本化情報がなければ `ValueError`、`t0` がなければ警告して 0.0 を使用します。未知の属性も再保存できます。`gwdama` パッケージは不要です。 |
| **xml.diaggui** (`.xml`, `.xml.gz`) | ○ / × | `TimeSeriesDict.read(..., format="xml.diaggui", products="...")` | DiagGUI / DTT 出力 | `products` 必須。旧 alias: `dttxml` |
| **root.datadisplay** (`.root`) | ○ / × | `TimeSeriesDict.read(..., format="root.datadisplay")`, `FrequencySeriesDict.read(...)`, `SpectrogramDict().read(...)` | Virgo dataDisplay のプロット（TIME / FFT / FFTTIME） | `uproot`（`root` extra）が必要です。自動判別はしません |
| **NDS2** | ○ / × | `TimeSeries.fetch()` | 検出器データサーバ取得 | ネットワーク経由 |
| **GWOSC** | ○ / × | `TimeSeries.fetch_open_data()` | オープンデータ取得 | ネットワーク経由 |

- 目的: GW 系で代表的な direct I/O とネットワーク取得の入口を比較する
- 入力: HDF5, GWF, DTTXML, または検出器 / オープンデータ取得の条件
- 出力: `TimeSeries`, `TimeSeriesDict`, または取得した open data

```python
from gwexpy.timeseries.collections import TimeSeriesDict
from gwexpy.timeseries import TimeSeries

tsd = TimeSeriesDict.read("data.h5")  # native HDF5 を自動判別
frame = TimeSeriesDict.read("data.gwf", format="gwf")
merged = TimeSeriesDict.read(["part0.gwf", "part1.gwf"], "H1:STRAIN", pad=float("nan"))
dtt = TimeSeriesDict.read("diag.xml", format="xml.diaggui", products="TS")
open_data = TimeSeries.fetch_open_data("H1", 1126259446, 1126259478)
```

- **HDF5** は安全で構造化しやすく、GW 系で最も無難な保存先です。
- **`EventTable` の HDF5:** 列の単位・説明・mask を残すには、`events.write("events.h5", format="hdf5", path="events", serialize_meta=True)` のように `write()` に `serialize_meta=True` を渡してください。指定しないと Astropy が警告を出し、単位と説明は失われ、mask された要素は通常の値として読み戻されます（mask は別の `<列名>.mask` 列に保存されます）。出力ファイル名は `str` で渡してください。`format="hdf5"` を指定した場合、`Path("events.h5")` のようにディレクトリ部分を持たない `Path` は、書き出しで `TypeError` になります。
- **GWF** は `TimeSeries`、`TimeSeriesDict`、`StateVector`、`StateVectorDict` で `.gwf` ファイルの list / tuple 入力に対応します。ファイル名順ではなく、decode 後 payload の実際の時刻 span 順で結合し、同じ span は入力順を維持します。連続 span はそのまま結合し、ギャップは既定で失敗します。`pad=<値>` または `gap="pad"` で埋められ、`gap="ignore"` では埋めずに連結します。オーバーラップする span は既定または `gap="raise"` で失敗しますが、`gap="ignore"` では decode 後 span 順に連結し、オーバーラップの連結を許可します。`start` / `end` が実データの外側に伸びる場合も、既定の `gap="raise"` では失敗します。外側区間を埋めるには `pad=<値>` または `gap="pad"` を使ってください。`gap="pad"` を明示的な `pad=` なしで使うと、ギャップおよび外側区間は `NaN` で充填されます（`SeriesMatrix.append` と同じ挙動）。非浮動小数点チャンネルをこの方法で読むと `ValueError` になるため、整数チャンネルでは明示的に `pad=` を渡してください。`gap="ignore"` は内部ギャップも外側の `start` / `end` 区間も padding しません。複数ファイルでは `TimeSeries` と `TimeSeriesDict` は先頭 source から channel を自動検出できますが、multi-worker の `StateVector` と `StateVectorDict` には明示的な channel selector が必要です。
- **FrameL での GWF 書き込み:** `TimeSeries.write()` と `TimeSeriesDict.write()` は、飛び飛び・逆順・非 native バイト順の配列を、連続で native バイト順のコピーにして FrameL に渡すため、系列の値のとおりに保存します。メモリ上のデータは変えません。FrameL が保存できない dtype（`bool`、`int8`、`float16` など）は、ファイルを開く前に `TypeError` になります。先に `.astype()` で変換してください。`StateVector.write()`、`StateVectorDict.write()`、GWpy のクラスを直接使う書き込みは対象外です。連続かつ native バイト順になる `sv.astype(sv.dtype.newbyteorder("="))` を渡してください。時間軸を反転した系列（`ts[::-1]`、負の `dt`）は、書けますが読み戻せません（以前と同じです）。GWpy と同じく、種類（`type=` 引数、指定がなければ channel の `_ctype`）が `proc`、`adc`、`sim`（大文字・小文字は問いません）のどれでもないチャンネルは書き込まれず、エラーにもなりません。以前のリリースで書いたファイルについては、このページ冒頭の警告を参照してください。
- **GWF parallel read:** 4 種の reader は `parallel=` と互換 alias の `nproc=` を受け取ります。`None`、`False`、`1` は serial、`True` は `min(CPU 数, source 数, 8)` worker、明示値は 2〜8 の整数です。両方を指定すると file/backend I/O 前に `TypeError` になります。実際に複数 worker を使う場合は個別の local `.gwf` frame path の list / tuple（`str`、`bytes`、`os.PathLike`）が必要です。public parallel boundary では各 `PathLike` を `os.fspath` で一度だけ immutable な `str` / `bytes` snapshot に変換し、その同じ snapshot を validation、scheduling、spawn worker に渡します。そのため `os.fspath` の例外は I/O 前に伝播し、`PathLike` が後から resolver / worker source を変えることはできません。existence で受理するのは local regular file（symlink を含む）に解決する正確な元の `os.fspath` spelling だけであり、percent-decode した counterpart を resolver / worker source に置換しません。未解決 spelling はまず raw token 化し、GWF/path/URI-like final token を持つ LAL cache-shaped 3〜5 token record を拒否します。header field に slash、backslash、drive、UNC-like text があっても同様です。続いて最大 4 回の percent decode の各段階で、cache、token boundary の URI（`//` なしの `file:` / `http:` を含む）、composite hazard を span/backend I/O 前に検査します。query/composite source、glob、file-like object も拒否されます。parallel mode では、2 つの `.gwf` 名を `+`、`|`、`;`、`@`、空白で連結した式（percent-encoding を含む）も意図的に拒否します。判定は path component 単位なので、これらの文字は通常の単一 filename または directory component 内では使用できます。Windows の drive / UNC の単一 path 表記は構造的に受理されます。ファイル名に時刻 segment がない場合、preflight は選択済み local backend に scheduling validation のためだけに問い合わせます。結合順は引き続き decode 後 payload span で決まります。spawn-safe process の backend 例外（`ImportError` を含む）はそのまま伝播し、daemon process からは preflight で拒否されます。これは既存の gwpy-style unified reader interface に対する GWF 固有の拡張です。
- **DTTXML** は `products` によって出力型が変わります。public direct read は `TimeSeriesDict.read(..., format="xml.diaggui", products=...)` に揃えます。
- **root.datadisplay** は Virgo dataDisplay が保存した ROOT ファイルを PyROOT なしで読み込みます（`root` extra を導入してください）。canvas 形式（`gDDCanvas` 内の `VDyPlot` / `VDyPlot2`）と、`<plot>_<UTC 秒>` という名前の素の `TH1F` / `TH2F` コピーの両方に対応します。タイトル `<channel>__TIME`、`__FFT`、`__FFTTIME` は、それぞれ `TimeSeriesDict`、`FrequencySeriesDict`、`SpectrogramDict().read(...)` に対応します。
  - 保存された軸と数値はそのまま保持し、サンプリング周波数の丸め、DC ビンの補完、スペクトルの再正規化は行いません。
  - `FrequencySeries` の epoch は、dataDisplay が使った最新データの**終端**時刻で、開始時刻ではありません。
  - `<unit>/Hz` 表記のスペクトルは、dataDisplay の `hertz` モードの出力です。既定では拒否し、次の 2 つの明示的なオプション（同時指定は不可）のどちらかを指定したときだけ読み込めます。
    - `allow_unverified_normalization=True`：保存された数値と単位表記を、警告付きでそのまま保持します。
    - `assume_bin_rms_amplitude=True`：保存値を `sqrt(df)`（`df` は保存されたビン幅）で割り、単位を `<unit>/sqrt(Hz)` にします。保存値が周波数 bin あたりの RMS 振幅（ASD × √df）であるという仮定に基づきます。この仮定は 1 つのサンプルで数値的に確認しましたが（下記）、dataDisplay や Frv のソースでは確認できていないため、警告を出します。変換前の単位表記、仮定、変換係数は provenance（`_gwexpy_io["conversion"]`）に保持します。`/Hz` 表記でないプロットはそのまま読み込みます。
  - PSD への変換は行いません。dB 表示と中央値正規化のプロットは拒否します。
  - dataDisplay の `FFTTIME` の値ラベルは、`hertz` オプションで計算が変わる場合でも常に `<unit>/sqrt(Hz)` で、ファイルにはこのオプションが記録されません。そのため `FFTTIME` の正規化はファイルから確認できません。`FFTTIME` を読み込むたびに `UserWarning` を出し、provenance に `label_only_hertz_option_unrecorded` を記録します。保存値はそのまま返します。
  - 同じチャンネルのプロットが複数あると `ValueError` になります。ヒストグラム名をキーにするには `key="name"` を指定してください。
  - 素のヒストグラムのコピーでは時刻原点が整数の UTC 秒しか残っていないため、reader は警告を出します。
  - 2 つのサンプルファイル（ROOT 6 と ROOT 5 が 1 つずつ）で、同じファイルの `TIME` から再計算したスペクトルと比べた結果：
    - ROOT 6 サンプルの `Pa/sqrt(Hz)` スペクトルは、Hann 窓の片側 ASD でした。`FFTTIME` の各列は再計算した ASD と一致し（比の中央値 1.01〜1.04、対数スペクトルの相関 0.99。Hann 窓・2 区間の平均で比較）、`FFT` と `FFTTIME` は分解能が違っても約 1% 以内で一致します。
    - ROOT 5 サンプルの `nT/Hz` の `FFT` は、`TIME` から同じ分解能で再計算した ASD に √df を掛けた値と一致しました（50 Hz と 100 Hz のラインで比 0.123〜0.128、√df = 0.125）。これが `assume_bin_rms_amplitude` の根拠で、サンプルは 1 つだけです。
    - ROOT 5 サンプルの `FFTTIME` は再現できていません。周波数軸（df = 0.1 Hz、0.1〜128.2 Hz、最上位の bin は `TIME` のナイキスト周波数）と（時間, 周波数）の配列方向は整合しています。しかし、`TIME` と時間が重なる列は再計算した ASD と帯域ごとにしか一致せず（比の中央値は 1〜10 Hz で約 0.4、10〜45 Hz で約 1.2、55〜120 Hz で約 0.4）、`TIME` の間ずっと安定している 50 Hz ラインは再計算値の約 450 分の 1 で、最後の列は直前の列と完全に同一でした。原因は未解明で、そのため `FFTTIME` は警告付きで保存値のまま返します。
    - このサンプルでは `FFT` の epoch が 64 秒の `TIME` 区間のちょうど中央に当たるため、3 つのプロットのデータ区間の関係はファイルから分かりません。

```python
from gwexpy.frequencyseries import FrequencySeriesDict
from gwexpy.spectrogram import SpectrogramDict
from gwexpy.timeseries import TimeSeriesDict

time = TimeSeriesDict.read("gDDCanvas.root", format="root.datadisplay")
spectra = FrequencySeriesDict.read("gDDCanvas.root", format="root.datadisplay")
specgram = SpectrogramDict().read("gDDCanvas.root", format="root.datadisplay")
```
- 周波数領域の DTTXML direct shim と registry adapter は implementation-only で、public direct-I/O contract には含めません。複素 transfer function を扱う高度な内部利用では `native=True` を優先できます。
- **NDS2 / GWOSC** はファイル形式ではないため、ページ中では A に置きつつ備考で `ネットワーク経由` と明示します。

<a id="io-formats-ja-b"></a>

## B. 地震・地球物理観測

地震観測・電磁気観測の既存フォーマットです。
既存資産をまず読めることが重要なグループで、MiniSEED を起点に考えると分かりやすいです。

| 形式 | 読 / 写 | 主な入口 | 用途 | 備考 |
|---|:---:|---|---|---|
| **mseed** (`.mseed`) | ○ / ○ | `TimeSeriesDict.read(..., format="mseed")`, `.write(..., format="mseed")` | 地震波形の標準交換 | `gap` でギャップ処理を指定。旧 alias: `miniseed` |
| **SAC** (`.sac`) | ○ / ○ | `TimeSeriesDict.read(..., format="sac")`, `.write(..., format="sac")` | 地震波形解析 | ObsPy 経由 |
| **GSE2** (`.gse2`) | ○ / ○ | `TimeSeriesDict.read(..., format="gse2")`, `.write(..., format="gse2")` | 地震波形交換 | ObsPy 経由 |
| **K-NET** (`.knet`) | ○ / × | `TimeSeriesDict.read(..., format="knet")` | K-NET 強震記録 | 読み込み専用 |
| **WIN / WIN32** (`.win`, `.cnt`) | ○ / × | `TimeSeriesDict.read(..., format="win", timezone="Asia/Tokyo")` | 国内 WIN データ | タイムゾーンの明示が必要、読み込み専用 |
| **ATS** (`.ats`) | ○ / × | `TimeSeries.read(..., format="ats")`, `TimeSeriesDict.read(..., format="ats")` | Metronix 観測データ | ネイティブ binary reader |
| **ATS.MTH5** (`format="ats.mth5"`) | ○ / × | `TimeSeries.read(..., format="ats.mth5")` | MTH5 経由の単一路 | 対応済みの限定 route。`mth5>=0.6.8` |
| **MTH5 standalone** (`.h5`) | 対応中 | 専用 `format="mth5"` は未整備 | 今後の汎用 MTH5 direct I/O | **現時点では public direct-I/O 対応ではありません**。使える direct path は `ats.mth5` のみ |

- 目的: 地震・地球物理系 reader の違いを、MTH5 を過大評価せずに比較する
- 入力: MiniSEED, WIN/WIN32, または限定公開中の `ats.mth5` 経路
- 出力: reader に応じた `TimeSeries` または `TimeSeriesDict`

```python
from gwexpy.timeseries.collections import TimeSeriesDict
from gwexpy.timeseries import TimeSeries

tsd = TimeSeriesDict.read("data.mseed", format="mseed", gap="pad")
win = TimeSeriesDict.read("data.cnt", format="win32", timezone="Asia/Tokyo")
ats = TimeSeries.read("data.atss", format="ats.mth5")
```

- **MiniSEED** はギャップがある場合、既定では `NaN` パディングされます。`gap="raise"` で失敗させることもできます。
- **K-NET**, **WIN / WIN32** は表のとおり読み込み専用です。K-NET は
  ObsPy がヘッダの JST を UTC へ正規化し logger correction も適用済みのため、
  gwexpy の `t0` は K-NET ヘッダの Record Time より 15 秒早い値です。
  gwexpy 境界で K-NET の時刻は absolute UTC です。
- **WIN ヘッダ時刻にはタイムゾーンの明示が必要です。**
  ヘッダ自体は timezone-naive です。
- **WIN packet の時刻は1秒ずつ連続する必要があります。**
  packet 時刻の重複、逆行、global gap は `ValueError` になります。
- **WIN channel は先頭packetより遅く始まることも、最終packetより早く終わることもできます。**
  各channelの最初のpacketが、そのchannel固有の `t0` になります。
  channel開始後の内部gapと再出現、同一packet内の重複block、sample rateの変更は `ValueError` になります。
- **不正なWIN payloadはfail-closedで拒否します。**
  packet長、channel長、decode後のsample数を上限内で検証するため、truncatedまたはoverlongなpayloadによる過大readを避けます。
  累積deltaはint32境界でwrapせず、BCD年が `99` から `00` へ変わる場合だけcenturyを進めます。
- **ATS (`format="ats"`) は圧縮ファイルを展開しません。**
  `.gz`・`.bz2`・`.xz` の path や、`gzip`・`bz2`・`lzma` のファイルオブジェクトを渡すと、誤ったサンプルを返すか（警告が出ないこともあります）、エラーになります。先に `.ats` ファイルへ展開してください。
- **ATS.MTH5** は対応済みの限定 direct path です。
  `mth5.read_file(..., file_type="metronix")` を使い、1次元で空でない channel
  data、start/rate/component/unit metadata を要求します。raw value は rescale
  せず、Ex/Ey は mV/km、Hx/Hy/Hz は nT へ対応付けます。入口は
  `TimeSeries.read` だけで、`TimeSeriesDict` route は明示的に拒否します。
  source の時刻と単位を正本とし、reader override は無視せず拒否します。
- **MTH5 standalone** は設計・公開整理中です。**「MTH5 は対応済み」ではなく、「`ats.mth5` のみ一部対応」** と読んでください。

<a id="io-formats-ja-c"></a>

## C. 汎用・解析用

解析ノート、外部解析、交換に向いた形式です。
このグループでは「保存形式として選ぶ話」と「他ライブラリへ変換する話」を混ぜないのが重要です。

| 形式 | 読 / 写 | 主な入口 | 用途 | 備考 |
|---|:---:|---|---|---|
| **CSV** (`.csv`) | ○ / ○ | `TimeSeries.read("data.csv")`, `TimeSeriesDict.read("data.csv")`, `TimeSeriesDict.write(..., format="csv")` | 軽量な交換、目視確認 | `.csv` は自動判定されます。単純な CSV 交換は metadata-light です |
| **TXT** (`.txt`) | ○ / ○ | `TimeSeries.read(..., format="txt")`, `TimeSeriesDict.read(dir, format="txt")`, `TimeSeriesDict.write(dir, format="txt")` | プレーンテキスト交換 | 複数チャネルの direct I/O は collection directory を使う |
| **nc** (`.nc`) | ○ / ○ | `TimeSeries.read(..., format="nc")`, `TimeSeriesDict.read(..., format="nc")`, `TimeSeriesMatrix.read(..., format="nc")`, `.write(..., format="nc")` | 時系列系の科学データ保存 | direct I/O は TimeSeries 系中心。旧 format alias: `netcdf4` |
| **Zarr** (`.zarr`) | ○ / ○ | `TimeSeries.read(..., format="zarr")`, `TimeSeriesDict.read(..., format="zarr")`, `TimeSeriesMatrix.read(..., format="zarr")`, `.write(..., format="zarr")` | chunked 保存、並列処理 | direct I/O は TimeSeries 系中心 |
| **ROOT** (`.root`) | ○ / ○ | `EventTable.read("events.root")`, `EventTable.write(..., format="root")` | EventTable の入出力 | `.root` は自動判定されます。直 I/O は EventTable のみで、`uproot` が必要です |

- 目的: 汎用交換向けの direct I/O を、interop 専用の橋渡しと混同せず整理する
- 入力: CSV, Zarr, ROOT などの汎用形式
- 出力: `TimeSeriesDict`, `TimeSeriesMatrix`, または `EventTable`

```python
from gwexpy.timeseries.collections import TimeSeriesDict
from gwexpy.table import EventTable

ascii_data = TimeSeriesDict.read("data.csv")
chunked = TimeSeriesDict.read("data.zarr", format="zarr")
events = EventTable.read("events.root")
```

- **CSV** は素朴ですが、共有や確認には依然として有用です。単純な CSV ファイルは metadata-light と考えてください。`name`、`channel`、`unit` まで保持したい場合は HDF5、GWF、Zarr、NetCDF、または manifest 付き collection directory を使います。
- CSV の component 列は naive civil time で、設定した `timezone` により
  localize します。夏時間の ambiguous fold と nonexistent gap は、offset を
  暗黙選択せず物理行番号付き `ValueError` で拒否します。
  数値時刻と生成 sample-index 経路では `timezone` を無視し、トップレベル
  read ごとに1回警告します。数値時刻は absolute、生成 index は relative の
  ままです。
- CSV は数値時刻と設定済み component 列の source cadence を、要求された resampling より前に検証します。
- 重複、逆行、欠落、または過大な gap は `ValueError` となり、不正な source row には物理 CSV 行番号が含まれます。
- component instant は連続 GPS timeline 上で比較します。UTC 閏秒をまたぐ1秒
  cadence が `second=60` 行を表現できず欠落させた場合は、missing sample として
  fail-closed になります。
- 有限かつ正の `sample_rate` は source cadence を宣言し、単一行でも使われます。
- `sample_rate` が無い単一行では従来の1秒 fallback を維持します。
- `resample=` も有限かつ正でなければならず、target cadence だけを宣言します。
- resampling後の値は厳密なtarget grid上で評価し、source sampleへ異なる `dt` を付け替えません。
- UTC component の cadence は連続 GPS instant で検証し、leap-second gap を fail-closed にします。
- 絶対 float64 軸は、丸め誤差と spacing がそれぞれ cadence の半分未満の場合だけ受理します。
- 10,000,000個の上限は、top-level の単一または multi-file read 全体で、要求された channel の resampling 出力を allocation 前に合計します。
- CSV の数値時刻は従来どおり GPS 秒として解釈します。
- 数値 CSV 時刻には `time_scale="gps"`、`"unix"`、`"relative"` と、`"ms"` などの `time_unit` を指定できます。`epoch` を省略すると相対時刻のまま、指定すると絶対時刻になります。設定済み数値列では scale が必須で、自動検出時の省略は非推奨警告付きで従来の GPS 秒として扱います。
- WIN/WIN32 の暦ヘッダにはタイムゾーンがありません。読み込み時に `timezone="UTC"`、`"Asia/Tokyo"`、またはオフセットを指定してください。
- **TXT** の direct I/O はより限定的で、単一 series は `format="txt"` 明示、複数チャネルは collection directory 前提です。
- **Pickle** の可搬性メモは各クラスの reference に残していますが、このページでは Pickle を public direct `.read()` / `.write()` 形式としては扱いません。
- **NetCDF4 / Zarr** はこのページでは **TimeSeries 系の direct I/O** としてだけ扱います。Field と xarray の橋渡しは interop 側を見てください。NetCDF の `netcdf4` は `nc` の旧 format token alias であり、`.netcdf4` は公開された自動判定 extension alias ではありません。
- **Zarr** の direct I/O では、配列ごとの timing metadata を明示的に要求します。`sample_rate` を優先し、`dt` は fallback として受け付けます。どちらも無い場合は `ValueError` を送出し、legacy store を意図的に救済したい場合だけ `sample_rate_override=...` または `dt_override=...` を指定してください。
- **Zarr** は、`t0`/`dt` で完全に再現できない時間軸（不規則な軸や、GWpy は規則的と判定するがアフィンではない軸）を、`sample_rate`、`dt`、`t0` を書かずに明示的な `xindex`/`xunit` 属性として保存し、そのまま読み戻します。規則的な軸は従来の `sample_rate`/`t0`/`dt` の形式のままです。明示的な軸を持つチャンネルを `TimeSeriesMatrix` として読むには全チャンネルの座標が一致している必要があり、一致しない場合は `TimeSeriesDict` として読んでください。
- Zarr と直接 HDF5 コレクションの読み込みでは、`start` / `end` で指定した区間に対して `gap="raise"`、`"ignore"`、`"pad"` と `pad=` を指定できます。保持される不確かさ系列にも同じ補完値を使います。この値は新たな不確かさの推定値ではありません。
- **ROOT** の object-level 変換はここでは扱いません。I/O ガイドでは `uproot` を必要とする EventTable の直 I/O のみ扱います。

<a id="io-formats-ja-d"></a>

## D. 計測機器・ロガー

ロガーや機材固有の時系列です。
時刻の扱い、単位、音声の `t0` など、フォーマットごとの注意点が比較的重要です。

| 形式 | 読 / 写 | 主な入口 | 用途 | 備考 |
|---|:---:|---|---|---|
| **GBD** (`.gbd`) | ○ / × | `TimeSeries.read(..., format="gbd", timezone=...)`, `TimeSeriesDict.read(..., format="gbd", timezone=...)`, `TimeSeriesMatrix.read(..., format="gbd", timezone=...)` | GRAPHTEC ロガー | public read では `timezone` 必須 |
| **TDMS** (`.tdms`) | ○ / × | `TimeSeries.read(..., format="tdms")`, `TimeSeriesDict.read(..., format="tdms")`, `TimeSeriesMatrix.read(..., format="tdms")` | National Instruments | 読み込み専用。`nptdms` が必要 |
| **SDB** (`.sdb`) | ○ / × | `TimeSeries.read(..., format="sdb")`, `TimeSeriesDict.read(..., format="sdb")` | WeeWX 等の蓄積データ | 読み込み専用。`usUnits` があれば全行が整数 `1` である必要あり |
| **WAV** (`.wav`) | ○ / ○ | `TimeSeries.read(..., format="wav")`, `TimeSeriesDict.read(..., format="wav")`, `TimeSeries.write(..., format="wav")` | 非圧縮音声 | public write は単一路のみ。絶対時刻は保持しない |
| **MP3 / FLAC / OGG / M4A** | ○ / ○ | `TimeSeries.read(..., format="mp3" / "flac" / "ogg" / "m4a")`, `TimeSeriesDict.read(..., format=...)`, `.write(...)` | 圧縮音声 | `pydub`、一部形式は `ffmpeg` が必要 |

- 目的: ロガー系・音声系 format で注意すべき条件をまとめる
- 入力: ロガーデータ、SDB アーカイブ、音声ファイル
- 出力: `TimeSeries`, `TimeSeriesDict`, または `TimeSeriesMatrix`

```python
from gwexpy.timeseries.collections import TimeSeriesDict

logger = TimeSeriesDict.read("data.gbd", timezone="Asia/Tokyo")
weather = TimeSeriesDict.read("archive.sdb", format="sdb")
audio = TimeSeriesDict.read("sound.flac", format="flac")
```

- **GBD** は `timezone` を省略できません。
- **TDMS** は optional dependency の `nptdms` が必要です。
  チャネル時刻がない場合、現在の reader は root の独自 `DateTime` を UTC の開始時刻と
  仮定して使い、それもなければ相対時刻 `t0=0` を返します。取得時刻の根拠が必要な
  場合は `epoch=` を指定してください。チャネルの `unit_string` は自動で単位に
  反映されないため、既知の単位は `unit=` で指定してください。従来の provenance
  `unit_source=tdms` は単位をファイルから読み取った証拠にはなりません。
- **HDF5 histogram collection** の `layout="dataset"` は、manifest に
  `dataset-per-entry` と記録される一方で、現在の実体は entry group です。
  v0.2.5 ではこの既知の不整合を維持し、物理的な dataset-per-entry histogram
  schema は認定対象に含めません。
- **MP3 / FLAC / OGG / M4A** は optional dependency の `pydub` が必要で、MP3/M4A は `ffmpeg` も必要になることが多いです。
- **SDB** は `format="sdb"` と `.sdb` の自動判定だけを受け付けます。
- `usUnits` 列がある場合は全行が整数 `1` でなければならず、列が無い archive は従来どおり US customary 単位を仮定します。
- 整数 Unix 秒の `dateTime` は database storage order で regular cadence でなければならず、重複、逆行、欠落、または過大な gap は `ValueError` になります。
- **WAV / 圧縮音声形式** は絶対時刻を持たないため、読み込み時は便宜上 `t0=0.0` として扱います。「絶対時刻がある」という意味ではありません。

<a id="io-formats-ja-dev"></a>

## 開発者向け補足

通常の利用ではこの節は読み飛ばして構いません。
未掲載実装や placeholder をまとめて確認したい場合だけ見てください。

### 設計上は管理するが、公開ページでは主表示しないもの

| 形式 | 状態 | 補足 |
|---|---|---|
| `hdf.ndscope` | 実装済み（未掲載） | HDF5 スキーマ。公式対応は `TimeSeriesDict`。別名は `ndscope-hdf5`, `ndscope_hdf5`, `ndscopehdf5`, `hdf5.ndscope` |
| `hdf.gwdama` | 実装済み（形式を明示） | `TimeSeriesDict` の GWDama HDF5 読み書き。入れ子の group と `group=` 選択に対応。alias は `gwdama`, `gwdama-hdf5` |
| `ATS.MTH5` | 実装済み（一部対応） | MTH5 経由の current public direct path |
| `MTH5 standalone` | 対応中 | 専用 `format="mth5"` は未整備。public direct-I/O としては未公開 |

### 未実装フォーマット (Stubs)

以下は placeholder reader があるだけで、一般ユーザー向けの実用形式ではありません。`.read()` は未実装として失敗します。

#### 時系列 stub

| 形式 | 状態 |
|---|---|
| `orf` | 対応予定 |
| `mem` | 対応予定 |
| `wvf` | 対応予定 |
| `wdf` | 対応予定 |
| `taffmat` | 対応予定 |
| `lsf` | 対応予定 |
| `li` | 対応予定 |

#### 周波数系列 stub

| 形式 | 状態 |
|---|---|
| `win` | 対応予定 |
| `win32` | 対応予定 |
| `sdb` | 対応予定 |
| `orf` | 対応予定 |
| `mem` | 対応予定 |
| `wvf` | 対応予定 |
| `wdf` | 対応予定 |
| `taffmat` | 対応予定 |
| `lsf` | 対応予定 |
| `li` | 対応予定 |

## 関連ページ

- [他ライブラリ連携チュートリアル](../../en/user_guide/tutorials/intro_interop.ipynb)
- [Interop API リファレンス](../reference/api/interop)
- [検証と品質の見方](verification_and_quality.md)
- [インストールガイド](installation)

## 次に読む

- [Interop / 変換ガイド](interop) で `to_*()` / `from_*()` による橋渡しを確認する
- [GPS 時刻ユーティリティ](time_utilities) で時刻文字列やタイムゾーンの扱いを確認する
- [インストールガイド](installation) で形式ごとの依存関係を確認する

## ページ末尾ナビゲーション

- <a href="#io-formats-ja-quick">クイック判定表へ戻る</a>
- <a href="#io-formats-ja-basic">基本的な使い方へ戻る</a>
- <a href="#io-formats-ja-top">トップへ戻る</a>
