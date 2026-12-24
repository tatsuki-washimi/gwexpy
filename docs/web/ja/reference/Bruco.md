# BruCo

<!-- reference-summary:start -->

**安定性:** 安定

## 主な用途

`Bruco` はターゲットチャンネルと多数の補助チャンネルのコヒーレンスを走査し、ノイズ寄与の候補を順位付けするために使います。

## 代表的なシグネチャ

```python
Bruco(target_channel, aux_channels, excluded_channels=None)
Bruco.compute(
    start=None, duration=None, fftlength=2.0, overlap=1.0,
    parallel=4, batch_size=100, top_n=5, block_size=None,
    target_data=None, aux_data=None, preprocess_batch=None,
)
```

## 最小例

```python
from gwexpy.analysis import Bruco

bruco = Bruco("H1:TARGET", ["H1:AUX1", "H1:AUX2"])
result = bruco.compute(start=0, duration=64, fftlength=4.0, overlap=2.0)
```

## 関連理論

- [Physics Models](../user_guide/physics_models.md)
- [Validated Algorithms](../user_guide/validated_algorithms.md)
- [FFT_Conventions](FFT_Conventions.md)

## 関連チュートリアル

- [Tutorial Index](../user_guide/tutorials/index.rst)
- [Getting Started](../user_guide/getting_started.md)

## API リファレンス

詳細な生成済み API はこのページの下部に続きます。

<!-- reference-summary:end -->


`Bruco` は、ターゲットチャンネル（重力波チャンネルなど）と多数の補助チャンネルとの間の**「総当たりコヒーレンス（Brute force coherence）」**を計算し、ノイズ源を特定するためのツールです。
指定された周波数帯域、時間帯において、ターゲットと高いコヒーレンスを持つ補助チャンネルをランキング形式で提示し、そのノイズ寄与（Noise Projection）を推定します。

オリジナルの BruCo 実装は以下で公開されています。設計詳細や CLI の挙動を確認したい場合はこちらを参照してください。
- https://github.com/mikelovskij/BruCo


## 主な機能

1. **バッチ処理による高速スキャン**: 数千のチャンネルを効率的に処理するために、指定サイズごとのバッチでデータを取得・計算します。
2. **トップNランク保持**: 全帯域での最大コヒーレンスだけでなく、**周波数ビンごとに**コヒーレンスの高いチャンネルを上位N個保持します。
3. **並列処理**: マルチプロセス (`concurrent.futures`) を用いてコヒーレンス計算を高速化します。
4. **ノイズプロジェクション**: 補助チャンネルがターゲットチャンネルのノイズにどれだけ寄与しているかを推定し、スペクトルとして描画します。
5. **HTMLレポート**: 解析結果をまとめたHTMLレポートと画像を生成します。

---

## 使い方

### 1. 初期化

まず、解析対象のターゲットチャンネルと、スキャンしたい補助チャンネルのリストを指定して `Bruco` インスタンスを作成します。

```python
from gwexpy.analysis import Bruco

# ターゲットチャンネル名
target = "K1:CAL-CS_PROC_DARM_DISPLACEMENT_DQ"

# 補助チャンネルリスト (通常はNDSなどから取得)
aux_channels = [
    "K1:PEM-ACC_MC_TABLE_SENS_Z_OUT_DQ",
    "K1:PEM-MIC_BS_BOOTH_SENS_Z_OUT_DQ",
    "K1:IMC-MCL_SERVO_SUM_OUT_DQ",
    # ... 他多数
]

# オプション: 除外したいチャンネル（キャリブレーション信号など）
excluded = ["K1:CAL-CS_PROC_DARM_DISPLACEMENT_DQ", "K1:GRD-LSC_LOCK_STATE_N"]

# インスタンス作成
bruco = Bruco(target, aux_channels, excluded_channels=excluded)
```

### 2. 解析の実行 (Compute)

データソースに応じて、以下の4つのパターン（Case）を利用できます。

#### Case 1: 自動データ取得 (スタンダード)
チャンネル名と時間を指定するだけで、自動的にデータ（NDS2やフレームファイル）を取得・解析します。

```python
# 解析設定
start_gps = 1234567890
duration = 64  # 秒

# 計算実行
result = bruco.compute(
    start=start_gps,
    duration=duration,
    batch_size=50,     # 一度に取得するチャンネル数
    parallel=4         # 並列ジョブ数
)
```

#### Case 2: データの直接指定 (マニュアル)
外部で用意した `TimeSeries` オブジェクトを使って解析します。シミュレーションデータや、特殊な方法で取得したデータを使う場合に便利です。
データに含まれる時刻情報（`t0`, `duration`）を使用するため、`start`, `duration` 引数は省略可能です。

**A. 辞書で渡す (全データロード済)**
```python
from gwexpy.timeseries import TimeSeries, TimeSeriesDict

aux_dict = TimeSeriesDict.read(..., channels=my_channels)
result = bruco.compute(
    aux_data=aux_dict  # 辞書を渡す (start, durationは自動推定)
)
```

**B. ジェネレータで渡す (メモリ効率重視)**
大量のチャンネルを扱う場合、ジェネレータを使ってデータを受け渡すことができます。
※ジェネレータ使用時は推定が難しいため `start`, `duration` の指定が推奨されますが、`target_data` がある場合はそこから推定されます。

```python
start = start_gps
end = start + duration

def data_stream(channels):
    for ch in channels:
        yield TimeSeries.get(ch, start, end)

result = bruco.compute(
    start, duration,                   # ジェネレータの場合は指定推奨
    aux_data=data_stream(my_channels), # ジェネレータを渡す
    batch_size=100                     # 100個溜まるごとに並列解析してメモリ解放
)
```

#### Case 3: 自動取得 + 前処理 (ハイブリッド)
データ取得は `Bruco` に任せつつ、解析前にフィルタリングやチャンネル間の演算（掛け算など）を行いたい場合、コールバック関数を利用できます。

```python
def my_preprocessing(batch_data: TimeSeriesDict) -> TimeSeriesDict:
    # バッチごとのデータを受け取り、加工して返す
    for ch, ts in batch_data.items():
        batch_data[ch] = ts.highpass(10)  # 例: 10Hzハイパスフィルター
    return batch_data

result = bruco.compute(
    start, duration,
    preprocess_batch=my_preprocessing  # コールバック指定
)
```
これにより、「自動取得の利便性」と「カスタム処理の柔軟性」を両立しつつ、並列処理の恩恵も受けられます。

#### Case 4: 混合モード (NDS + マニュアル)
`Bruco` 初期化時に指定したチャンネル（自動取得）と、`compute()` で渡す `aux_data`（マニュアル）を **同時に** 解析することも可能です。
両方のデータソースが順番に処理され、結果は統合されます。

```python
# 1. 自動取得したいチャンネルで初期化
bruco = Bruco(target, ["K1:NDS-CHANNEL-1", ...])

# 2. 手動データの辞書を作成
manual_dict = TimeSeriesDict(...) 

# 3. 両方を指定して実行
# 注意: manual_dict の時間は start/duration と一致している必要があります。
result = bruco.compute(
    start, duration,
    aux_data=manual_dict
)
```
**注意**: `start` と `duration` は `target_data` や `aux_data` を切り出しません。サンプルは時刻ではなく、各系列の先頭から数えた位置で対応づけられます。すべての系列を解析区間に切り出し、開始時刻をそろえてから渡してください。

`compute()` が `aux_data` の区間を確認するのは一部だけです（許容誤差 0.1 秒）。

- 辞書: 確認するのは先頭の要素だけです。`start` より後に始まるか、`start + duration` より前に終わる場合は `ValueError` になります。
- ジェネレータ: 系列が解析区間を覆わず、**かつ** `fftlength` より短い場合にだけ `ValueError` になります。

それ以外の場合、この確認ではエラーになりません。ターゲットより短い系列は、その長さの分だけで比較されるため、コヒーレンスが高めに出ます（FFT 区間が 1 個なら全周波数で 1）。開始時刻が異なる系列は、誤ったコヒーレンス値になります。辞書の2番目以降の要素が `fftlength` より短い場合、そのチャンネルは結果に含まれません。

### 3. 結果の表示と保存

`compute()` は `BrucoResult` オブジェクトを返します。このオブジェクトを使って結果を可視化したり、レポートを作成したりできます。

#### ステップ 3.1 コヒーレンスのプロット
各周波数で最もコヒーレンスが高かったチャンネルを色分けして表示します。

```python
fig_coh = result.plot_coherence()
fig_coh.show()
```

デフォルトでは、**コヒーレンスの最大値が高い上位チャンネル（Top-K）**ごとのコヒーレンススペクトルが表示されます。
以前の「Rank（ランク）」ごとの表示を行いたい場合は、`ranks=[0, 1, ...]` を指定してください。

#### ステップ 3.2 ノイズプロジェクションのプロット
ターゲットのASDと、各補助チャンネルからの寄与（Noise Projection）を重ねて表示します。
`asd` 引数（ブール値）を指定することで、ASD（デフォルト）またはPSDで表示できます。

```python
# ASDで表示 (デフォルト, asd=True)
fig_proj = result.plot_projection()
fig_proj.show()

# PSDで表示
fig_proj_psd = result.plot_projection(asd=False)
fig_proj_psd.show()
```

#### ステップ 3.3 HTMLレポート作成
結果をまとめたディレクトリを作成し、HTMLレポートを出力します。

```python
# 'BruCo_report' ディレクトリに出力
result.generate_report(output_dir="BruCo_report")
```

---

## アーキテクチャと注意点

- **データの取得**: `TimeSeriesDict.get()` を使用してデータを取得します。バッチ内で一部のチャンネル取得に失敗した場合、自動的に個別取得モードに切り替えて有効なチャンネルのみを解析します。
- **リサンプリング**: ターゲットと補助チャンネルのサンプリングレートが異なる場合、遅い方のレートに合わせて自動的にダウンサンプリングされます。
- **内部はPSD基準**: 解析の内部表現は PSD で統一し、ASD 表示は描画時のみ変換します。`coherence_threshold` は `asd=True` のとき振幅コヒーレンス基準で適用されます。
- **メモリ管理**: 非常に多くのチャンネルを扱う場合、`batch_size` と `block_size` を調整してメモリ使用量をコントロールしてください。

### Top-N更新のブロックサイズ

`BrucoResult` の Top-N 更新は、チャンネルをブロック単位で処理します。
ブロックサイズは以下の順で決まります。

1. `block_size` 引数（`int` または `"auto"`）
2. `GWEXPY_BRUCO_BLOCK_SIZE` 環境変数（`int` または `"auto"`）
3. デフォルト `256`

`"auto"` の場合は `GWEXPY_BRUCO_BLOCK_BYTES` を使って以下の式で推定します。

```
max_cols = (block_bytes // (n_bins * 8)) - top_n
block_size = clamp(max_cols, 16, 1024)
```

目標の `block_size` を決めたい場合は以下を目安に設定します。

```
block_bytes ~= (top_n + block_size) * n_bins * 8
```

例: `n_bins=20000`, `top_n=5`, `block_size=256` の場合

```bash
export GWEXPY_BRUCO_BLOCK_SIZE=auto
export GWEXPY_BRUCO_BLOCK_BYTES=41760000
```

### ベンチマーク

`scripts/benchmarks/bruco_bench.py` で `update_batch` の簡易ベンチが実行できます。

```bash
python scripts/benchmarks/bruco_bench.py --n-bins 20000 --n-channels 300 --top-n 5 --block-size auto
```

参考値 (環境依存):

```
[gwexpy_native]
  mean_time_s=0.200429  std=0.003525
  peak_rss_mb=623.9
  block_size_resolved=414
```

## API リファレンス

### `Bruco`

**`__init__(self, target_channel: str, aux_channels: List[str], excluded_channels: List[str] = None)`**
- `target_channel`: 解析対象のメインチャンネル名。
- `aux_channels`: 比較対象の補助チャンネル名のリスト。
- `excluded_channels`: 解析から除外するチャンネル名のリスト。

**`compute(self, start=None, duration=None, fftlength=2.0, overlap=1.0, parallel=4, batch_size=100, top_n=5, block_size=None, ...) -> BrucoResult`**
- `start`: GPS開始時刻。データ（`target_data` または `aux_data`辞書）から推定できる場合は省略可能。
- `duration`: 解析データの長さ（秒）。推定できる場合は省略可能。
- `fftlength`: スペクトル計算のFFT長（秒）。
- `overlap`: オーバーラップ長（秒）。
- `parallel`: データ読み込みとコヒーレンス計算の並列ジョブ数。
- `batch_size`: 一度にデータを取得するチャンネル数。
- `top_n`: 各周波数ビンで保持する上位チャンネル数。
- `block_size`: Top-N 更新のブロックサイズ（`int` または `"auto"`）。
- `target_data`: (`TimeSeries`) 事前に取得したターゲットデータ。
- `aux_data`: (`TimeSeriesDict` or `Iterable`) 事前に取得した補助チャンネルデータ。
- `preprocess_batch`: (`Callable`) バッチ前処理用コールバック関数。

### `BrucoResult`

**`plot_coherence(self, ranks=None, channels=None, max_channels=3, asd=True, coherence_threshold=0.0, save_path=None)`**
- コヒーレンススペクトルをプロットします。
- **デフォルト動作**: `channels` も `ranks` も指定しない場合、コヒーレンスの最大値が高い上位チャンネルを自動選択して描画します。
- `channels`: 特定のチャンネル名を指定して描画します。
- `ranks`: 特定のランク（0=最大）を指定して描画します（旧動作）。
- `asd=True`: 振幅コヒーレンス ($\sqrt{C_{xy}^2}$) を表示。
- `asd=False`: 二乗コヒーレンス ($C_{xy}^2$) を表示。
- `coherence_threshold`: 指定した値の位置に、変換せずに水平線を引きます。`asd=True` のときは振幅コヒーレンス、`asd=False` のときは二乗コヒーレンスで指定してください。`0.0` では線を引きません。

**`plot_projection(self, ranks=None, channels=None, max_channels=3, asd=True, coherence_threshold=0.0, save_path=None)`**
- ターゲットASDとノイズプロジェクションをプロットします。
- **デフォルト動作**: `channels` も `ranks` も指定しない場合、コヒーレンスの最大値が高い上位チャンネルを自動選択して描画します。
- `channels`: 特定のチャンネル名を指定して描画します。
- `ranks`: 特定のランクを指定して描画します（旧動作）。
- `asd=True`: ASD (振幅スペクトル密度) で表示。 `False` で PSD。
- `coherence_threshold`: この値未満のコヒーレンスを持つ周波数の寄与を `NaN` としてマスクします（プロット上で途切れます）。`asd=True` のときは振幅コヒーレンス、`asd=False` のときは二乗コヒーレンスです。

**`generate_report(self, output_dir, max_rows=2000, coherence_threshold=0.5, plot_ranks=3, asd=True) -> str`**
- 指定したディレクトリにレポート（`index.html`、`projection.png`、`coherence.png`）を生成し、`index.html` のパスを返します。
- `output_dir`: 出力先ディレクトリ（必須）。
- `max_rows`: 周波数ごとの表の最大行数。
- `coherence_threshold`: プロット、プロジェクション、有意なピークの一覧に使うコヒーレンスの閾値。`asd=True` のときは振幅コヒーレンスです。
- `plot_ranks`: プロットするランク数。
- `asd`: `True` は ASD と振幅コヒーレンス、`False` は PSD と二乗コヒーレンス。
