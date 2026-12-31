---
myst:
  html_meta:
    description: "GWexpy の GPS 時刻ユーティリティガイドです。to_gps、from_gps、tconvert、LIGOTimeGPS の使い分け、ベクトル入力、タイムゾーンや閏秒の注意点を整理します。"
---

# GPS 時刻ユーティリティ (`gwexpy.time`)

GWexpy は GWpy の時刻ユーティリティを拡張し、GWpy が対応するスカラーの文字列・datetime に加えて、pandas・NumPy・Astropy オブジェクトに対するベクトル演算をサポートします。

## このページでわかること

| 項目 | 内容 |
| --- | --- |
| **ページ種別** | ガイド |
| **対象読者** | GPS 時刻と UTC 変換を安全に扱いたい利用者、`gwexpy.time` の入口を探している利用者 |
| **前提** | Python の `datetime`、タイムゾーン、GW 解析で GPS 時刻を使う前提の理解 |
| **こんなときに読む** | `to_gps` / `from_gps` / `tconvert` の使い分けを知りたい、閏秒やタイムゾーンの罠を避けたい |
| **検索キーワード** | GPS 時刻, `to_gps`, `from_gps`, `tconvert`, `LIGOTimeGPS`, 閏秒, timezone |

**検索ヒント:** GPS 時刻, `to_gps`, `from_gps`, `tconvert`, `LIGOTimeGPS`, 閏秒, timezone

## このページの近道

- [重要な注意事項](#クイックガイド-重要な注意事項-faq)
- [関数選択早見表](#関数選択早見表)
- [基本的な使用例](#基本的な使用例-examples)
- [`to_gps`](#to_gps--日時--gps-秒)
- [`from_gps`](#from_gps--gps-秒--日時)
- [`tconvert`](#tconvert--自動判定変換)
- [`LIGOTimeGPS`](#ligotimegps--高精度-gps-時刻)
- [TimeSeries との連携](#timeseries-との連携)

```python
from gwexpy.time import to_gps, from_gps, tconvert, LIGOTimeGPS
```

(time-utils-ja-faq)=
## クイックガイド: 重要な注意事項 (FAQ)

変換を行う前に、以下の基本特性を理解しておくことが重要です。

### 閏秒 (Leap Seconds) の扱い
- **GPS 時刻**: 1980年1月6日 00:00:00 UTC を起点（0秒）とし、閏秒を含まない連続した秒数としてカウントされます。
- **変換**: UTC との変換時には、`astropy.time` が保持する最新の IERS 閏秒テーブルが自動的に適用されます。
- **注意**: 未来の時刻や、直近で追加された閏秒を含む変換を行う場合は、`astropy` のデータ更新が必要になる場合があります。

### タイムゾーンのない文字列の扱い
- `"2015-09-14 09:50:45"` のようにタイムゾーンが指定されていない文字列を `to_gps` や `tconvert` に渡すと、**デフォルトで UTC** として解釈されます。
- ローカルタイムとして品質の高い変換を行いたい場合は、必ずタイムゾーン名（例: `"Asia/Tokyo"`）を文字列に含めるか、タイムゾーン付きの `datetime` オブジェクトを渡してください。

### よくある失敗とエラー条件
- `to_gps("not-a-time")` や `tconvert("not-a-time")` のように日時として解釈できない文字列は、`ValueError` で失敗します。
- `from_gps("abc")` のように GPS 秒として数値化できない入力は、`ValueError` で失敗します。
- UTC の閏秒内にある GPS instant は Python `datetime` で表現できないため、
  `from_gps` はその scalar、またはそれを含む配列全体を `ValueError` で拒否します。
  `23:59:60` が必要な場合は `astropy.time.Time` を直接使用してください。
- `to_gps(..., timezone="Asia/Tokyo")` のような未対応キーワード引数は、この実装では受け付けず `TypeError` になります。タイムゾーンは文字列本体または timezone-aware `datetime` で指定してください。
- naive な `datetime` は UTC として扱われます。ローカル時刻を表したい場合は、timezone-aware `datetime` を使ってください。
- naive civil time を localize する reader 経路では、夏時間の fold と gap を
  ambiguous / nonexistent として拒否します。境界時刻では UTC オフセット付き
  文字列または明示的な timezone-aware `datetime` を使用してください。

## 関数選択早見表

目的に応じて最適な関数を選択してください。

| 目的 | 使う関数 | 主な入力型 | 出力 | 主要引数 |
| :--- | :--- | :--- | :--- | :--- |
| **日時 → GPS秒** | `to_gps` | `str`, `datetime`, `datetime64`, `Time`, `Series` | `LIGOTimeGPS` / `ndarray`; `dtype=float` で f8 | — |
| **GPS秒 → 日時** | `from_gps` | `int`, `float`, `LIGOTimeGPS`, `Time`, `ndarray` | UTC-aware `datetime` / object `ndarray` | — |
| **相互変換 (自動判定)** | `tconvert` | 上記すべて + `"now"` | 文脈に応じた型 (Scalar 優先) | — |
| **高精度オブジェクト** | `LIGOTimeGPS` | `seconds`, `nanoseconds` | `LIGOTimeGPS` (秒+ナノ秒保持) | — |

---

## 基本的な使用例 (Examples)

### 1. 単一時刻の相互変換

- 目的: 1 つの日時文字列と GPS 秒の相互変換を確認する
- 入力: UTC 文字列と GPS 秒スカラー
- 出力: `LIGOTimeGPS` / `datetime` / `tconvert` の返り値

```python
from gwexpy.time import to_gps, from_gps, tconvert

# 日本語の日時文字列を GPS 秒へ（デフォルト UTC）
gps = to_gps("2015-09-14 09:50:45.391")
# → 1126259462.391

# GPS 秒を datetime オブジェクトへ
dt = from_gps(1126259462.391)
# → datetime.datetime(2015, 9, 14, 9, 50, 45, ...)

# tconvert による型自動判別
tconvert("now")     # 現在の GPS 秒
tconvert(1126259462) # 固定文字列（"September 14 2015, ..."）
```

### 2. ベクトル演算 (Vectorized Operations)

リストや NumPy 配列を渡すと、内部的に最適化されたベクトル変換が行われます。

- 目的: 複数時刻をまとめて変換する
- 入力: 日時文字列のリストや GPS 秒の NumPy 配列
- 出力: 数値 `numpy.ndarray` または UTC-aware `datetime` の object 配列

```python
import numpy as np

# リストや配列の一括変換
gps_list = to_gps(["2015-09-14 09:50:00", "2015-09-14 09:51:00"])
# → array([1126259417., 1126259477.])

# GPS 秒配列を UTC-aware datetime の配列へ変換
times = from_gps(np.arange(1126259400, 1126259410))
# → array([datetime.datetime(..., tzinfo=datetime.timezone.utc), ...])
```

### 3. タイムゾーンと言号（Leap Second）の注意点

- 目的: タイムゾーン未指定入力と timezone-aware `datetime` の違いを確認する
- 入力: 文字列または `datetime`
- 出力: 解釈の違いが分かる GPS 秒変換

```python
# 明示的なタイムゾーン指定（推奨）
to_gps("2024-01-01 09:00:00 JST") 

# タイムゾーンなしは UTC とみなされるため注意
to_gps("2024-01-01 09:00:00") # UTC 09:00:00
```

```python
# naive datetime は UTC として扱われる
from datetime import datetime
to_gps(datetime(2024, 1, 1, 9, 0, 0))

# ローカル時刻なら timezone-aware datetime を使う
from zoneinfo import ZoneInfo
to_gps(datetime(2024, 1, 1, 9, 0, 0, tzinfo=ZoneInfo("Asia/Tokyo")))
```

### 4. 異常入力の扱い

- 目的: どの入力が `ValueError` / `TypeError` になるかを先に把握する
- 入力: 不正文字列、非数値 GPS、未対応キーワード引数
- 出力: 代表的な例外条件

```python
# 日時として解釈できない文字列
to_gps("not-a-time")  # -> ValueError

# 数値化できない GPS 入力
from_gps("abc")       # -> ValueError

# 未対応キーワード引数
to_gps("2024-01-01 09:00:00", timezone="Asia/Tokyo")  # -> TypeError
```

(time-utils-ja-to-gps)=
## `to_gps` — 日時 → GPS 秒

**Signature**: `to_gps(t, *args, dtype=None, **kwargs)`

さまざまな時刻表現を GPS 秒に変換します。単一の値（スカラー）だけでなく、リストや配列に対しても効率的なベクトル演算を行います。

### 文字列・datetime オブジェクト

- 目的: 単一の日時入力を GPS 秒へ変換する
- 入力: 文字列または `datetime`
- 出力: `LIGOTimeGPS` などのスカラー GPS 表現

```python
from gwexpy.time import to_gps

# ISO 8601 文字列（タイムゾーン指定なしの場合は UTC として扱われます）
to_gps("2015-09-14 09:50:45.391 UTC")
# → LIGOTimeGPS(1126259462, 391000000)

# Python datetime（タイムゾーン付き推奨）
from datetime import datetime, timezone
to_gps(datetime(2015, 9, 14, 9, 50, 45, 391000, tzinfo=timezone.utc))
```

### 出力型の選択

デフォルトでは GWpy に合わせ、スカラー入力は `LIGOTimeGPS` を返します。
特定の表現が必要な場合は `dtype` を指定します。

```python
from gwexpy.time import to_gps

to_gps("2015-09-14 09:50:45.391 UTC", dtype=float)
# -> 1126259462.391

gps = to_gps("2015-09-14 09:50:45.391 UTC", dtype="quantity")
# -> <Quantity 1126259462.391 s>
```

`dtype="quantity"` は、GWpy/GWexpy の時刻軸と直接比較・差分計算したい場合に使えます。

```python
threshold = to_gps("2015-09-14 09:50:45.391 UTC", dtype="quantity")
mask = ts.times > threshold
offset = ts.times - threshold
```

### Astropy Time

```python
from astropy.time import Time

t = Time("2015-09-14T09:50:45.391", format="isot", scale="utc")
to_gps(t)
# → 1126259462.391
```

スカラー `Time` は GWpy と同じく、マイクロ秒に丸めた `LIGOTimeGPS` を返します。
`Time` の配列は `float64` 配列を返します（現在の GPS 値では刻みが約 0.24 µs）。
どちらもナノ秒は保たれません。ナノ秒が必要な場合は `datetime64[ns]`（UTC）で
渡してください。

### pandas Series / DatetimeIndex（ベクトル対応）

- 目的: 複数時刻をまとめて変換する
- 入力: pandas の `Series`
- 出力: 既定では exact な object 配列、`dtype=float` では float 配列

```python
import pandas as pd

dates = pd.Series(pd.to_datetime(["2015-09-14", "2015-09-15", "2015-09-16"]))
gps_array = to_gps(dates)
# → array([LIGOTimeGPS(...), ...], dtype=object)

gps_float = to_gps(dates, dtype=float)
# → numpy array([1126224017., 1126310417., 1126396817.])
```

### NumPy datetime64 配列（ベクトル対応）

`datetime64[s]` / `[ms]` / `[us]` / `[ns]` は、各 dtype が表す instant の
まま変換します。nanosecond scalar を Unix epoch 整数へ変換しないため、
sub-microsecond precision を失いません。既定の `dtype=None` では、
datetime64 vector も exact な `LIGOTimeGPS` の object 配列を返し、binary64
境界の丸めで別 instant に分類されることを防ぎます。float 配列と ULP 程度の
精度制限を許容できる場合だけ `dtype=float` を指定してください。

```python
import numpy as np

instant = np.datetime64("2017-01-01T00:00:00.123456789", "ns")
to_gps(instant)
# → LIGOTimeGPS(1167264018, 123456789)

to_gps(np.asarray([instant]))
# → array([LIGOTimeGPS(1167264018, 123456789)], dtype=object)

to_gps(np.asarray([instant]), dtype=float)
# → array([1.16726402e+09])
```

---

(time-utils-ja-from-gps)=
## `from_gps` — GPS 秒 → 日時

**Signature**: `from_gps(t, *args, **kwargs)`

GPS 秒を UTC-aware な Python `datetime` に変換します。scalar 入力と
Astropy scalar 入力は1つの `datetime`、vector 入力は `datetime` を格納した
NumPy object 配列を返します。

- 単一の `int` / `float` / `LIGOTimeGPS` / scalar `Time`: UTC-aware `datetime.datetime`
- リスト・NumPy 配列・pandas 系・vector `Time`: UTC-aware datetime を含む `numpy.ndarray[object]`

```python
from gwexpy.time import from_gps

# スカラー → datetime
from_gps(1126259462)
# → datetime.datetime(2015, 9, 14, 9, 50, 45, tzinfo=datetime.timezone.utc)

# リスト → UTC-aware datetime の object 配列
from_gps([1126259462, 1126259472, 1126259482])
```

UTC 閏秒そのものは Python `datetime` の `second=60` で表現できないため、
1要素でも含まれていれば配列を部分的に返さず `ValueError` で失敗します。

---

(time-utils-ja-tconvert)=
## `tconvert` — 自動判定変換

**Signature**: `tconvert(t=None, *args, **kwargs)`

`tconvert` は入力の型を自動判定し、`to_gps` または `from_gps` に振り分けます。
GWpy の `tconvert` と同様の動作に加え、配列入力に対応しています。
NumPy `datetime64` の scalar / vector は、`to_gps` と同じ exact 変換契約を
使用します。

- 目的: 入力型が混在する場面で 1 つの関数から変換する
- 入力: 日時表現、GPS 秒、または `"now"`
- 出力: 入力に応じた GPS 秒または UTC 側の表現

```python
from gwexpy.time import tconvert

# 文字列 / datetime → GPS 秒
tconvert("2015-09-14 09:50:45 UTC")
# → 1126259462

# GPS 秒 → UTC 文字列
tconvert(1126259462)
# → "September 14 2015, 09:50:45 UTC"

# 現在時刻を GPS 秒で取得
tconvert("now")
```

---

(time-utils-ja-ligotimegps)=
## `LIGOTimeGPS` — 高精度 GPS 時刻

`LIGOTimeGPS` は GPS 時刻をナノ秒精度（整数秒 + 整数ナノ秒）で保持します。
LIGO データアクセスライブラリで標準的に使用される表現形式です。

- 目的: 秒とナノ秒を分けて高精度に保持する
- 入力: 整数秒と、必要に応じて整数ナノ秒
- 出力: `LIGOTimeGPS` オブジェクト

```python
from gwexpy.time import LIGOTimeGPS

t = LIGOTimeGPS(1126259462, 391000000)   # GW150914 合体時刻

print(t.gpsSeconds)      # 1126259462
print(t.gpsNanoSeconds)  # 391000000
print(float(t))          # 1126259462.391

# 算術演算
print(t + 10)    # LIGOTimeGPS(1126259472, 391000000)
print(t - 5)     # LIGOTimeGPS(1126259457, 391000000)
```

---

(time-utils-ja-timeseries)=
## TimeSeries との連携

GWexpy の多くのメソッドは、文字列・datetime・GPS 数値などの時刻指定を直接受け付けます。
内部で `gwexpy.time.to_gps` が自動的に呼び出されます。

- 目的: 日常的な `TimeSeries` 操作の中で時刻ユーティリティがどう使われるかを見る
- 入力: `to_gps()` が受け付ける時刻文字列、`datetime`、GPS 数値
- 出力: 取得済みまたは切り出した `TimeSeries`

```python
import gwexpy

ts = gwexpy.TimeSeries.fetch("H1:GDS-CALIB_STRAIN",
                             "2015-09-14 09:50:40",
                             "2015-09-14 09:51:00")

# .crop() は to_gps() が対応するあらゆる形式を受け付けます
segment = ts.crop("2015-09-14 09:50:44", "2015-09-14 09:50:50")
```

---

(time-utils-ja-time-reference)=
## 相対原点 0 と絶対 GPS エポック 0 の区別 (`time_reference`)

GWexpy のコンテナ（`TimeSeries`、`FrequencySeries`、`Spectrogram`、各 `Matrix` クラス、および `ScalarField`）は、時間原点が絶対 GPS 時刻か相対オフセットかを読み取り専用の `time_reference` プロパティで保持します。

| コンストラクタの `t0` / `epoch` / `x0` | `time_reference` | 意味 |
| --- | --- | --- |
| 省略 | `"absolute"` | GWpy 互換の既定動作（`t0` は `0 s`、`FrequencySeries.epoch` は GPS 指定がなければ `None` のまま）。 |
| 明示的な `None`、`NaN` | `"relative"` | 絶対 GPS 時刻が未定であることを明示。GWpy 互換のため公開 `t0` は有限値（例: `0 s`）を保ちます。 |
| 有限値（`0.0` を含む） | `"absolute"` | 既知の GPS 時刻（`0.0` は GPS エポック `1980-01-06 00:00:00 UTC`）。 |
| `+Inf` / `-Inf` | `ValueError` | 無限大の時刻原点は拒否されます。 |

`ScalarField` は「省略」の行が当てはまりません。`epoch` を省略すると、`axis0` に GPS 時刻を渡していても `"relative"` です。

状態を持つオブジェクトを、原点を指定せずに同じクラスへそのまま渡すと状態を引き継ぎます（`ScalarField` を除く）。系列から Matrix を直接作ると引き継がないので、`TimeSeriesDict` や `TimeSeriesList` の `to_matrix()` を使ってください。

`relative` なオブジェクトでも GWpy 互換のため `t0` が `0.0 s` を返す場合があるため、相対原点 `0` と GPS エポック `0` を区別するときは `t0 == 0` ではなく `.time_reference` を参照してください。

### `with_epoch()` による明示的な時刻アンカー

`relative` なデータに明示的な GPS エポックを与えるには `.with_epoch(gps)` を使用します。スライス等で生じた非ゼロの相対オフセットは保持されます（例: 相対軸 `[3, 3.25, ...] s` は `[gps + 3, gps + 3.25, ...] s` になります）。

```python
import numpy as np
from gwexpy.timeseries import TimeSeries

rel = TimeSeries(np.arange(20.0), dt=0.25, t0=None)
assert rel.time_reference == "relative"

sliced = rel[12:]  # 相対オフセット 3.0 s
anchored = sliced.with_epoch(1_400_000_000.0)
assert anchored.time_reference == "absolute"
assert anchored.t0.value == 1_400_000_003.0
```

`dt` が指定した GPS エポックの 10 float64 ULP 未満である場合、`with_epoch()` は座標丸めに関する `UserWarning` を出力して処理を継続します。

### 絶対時刻専用エクスポータでの制約

GWF、ObsPy（miniSEED / SAC / GSE2）、ndscope HDF5 など絶対 GPS / UTC 時刻のみを扱うエクスポータは、`relative` なデータを暗黙に GPS `0`（`1980-01-06`）として出力せず `ValueError` で拒否します。出力前に `.with_epoch(epoch)` で絶対時刻へアンカーしてください。

### 素の GWpy HDF5 リーダーでの互換性（ダウングレード時の挙動）

GWexpy は `time_reference` を HDF5 の sidecar 属性（`_gwexpy_time_reference_v1`）に保存し、素の GWpy リーダーとの読込互換性を維持しています。sidecar を解釈しない読み手は公開されている有限座標（例: `t0 = 0 s`）のみを参照するため、`relative` なデータを素の GWpy で開いた場合は GPS `0`（`1980-01-06`）として解釈されます。

---

## 次に読む

- [API リファレンス](../reference/api/time.rst) — `gwexpy.time` の完全な API リファレンス
- [GWpy からの移行](gwexpy_for_gwpy_users_ja.md) — GWexpy の全拡張機能の概要
- [前提条件と規約](prerequisites_and_conventions.md) — GPS 時刻・タイムゾーン・FFT の共通前提をまとめて確認する
