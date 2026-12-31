# Virgo データアクセス

GWexpy は GWpy 互換データの解析レイヤーであり、dataDisplay や DAQ、リアルタイム制御の代替ではありません。channel データには frame file を主に使い、channel 探索や目視確認、運用上の描画には dataDisplay を利用できます。

## Frame データ

単一の `.gwf` またはファイルのリストを読みます。リストは時刻順に結合でき、gap・overlap を制御できます。複数 channel の commissioning には `TimeSeriesDict`、単一 channel には `TimeSeries` を使います。

```python
from gwexpy.timeseries import TimeSeriesDict

channels = ["V1:ENV_CEB_MIC", "V1:Hrec_hoft_20000Hz"]
data = TimeSeriesDict.read(["frame1.gwf", "frame2.gwf"], channels, format="gwf")
```

channel 名は Virgo の training material にある例であり、可用性は GPS 時刻、データ種別、site 環境に依存します。解析前に各結果の `t0`、`dt`、`unit`、`channel`、name、span を確認してください。raw、trend、reduced data は内容やサンプリングが異なるため、適切なデータを選びます。

Virgo の `.ffl` は frame 一覧です。GWpy 4.0.2 と GWexpy 0.2.10 を用いた合成データの検証では直接読み込みが失敗したため、通常の `.ffl` は展開してから渡します。

```python
from gwpy.io.cache import read_cache
frames = read_cache("frames.ffl")
data = TimeSeriesDict.read(frames, channels, format="gwf")
```

ネストした `.ffl` の展開は未検証です。site のパスと channel の可用性は環境に依存します。

## dataDisplay の plot product

**ROOT ファイルは加工済み plot product であり、raw channel data と同一とは限りません。** フィルタ、リサンプリング、窓、平均化が適用されている場合があります。

`pip install 'gwexpy[root]'` で導入し、`format="root.datadisplay"` を明示します。TIME は `TimeSeries` または `TimeSeriesDict`、FFT は `FrequencySeries` または `FrequencySeriesDict`、FFTTIME は `Spectrogram` または `SpectrogramDict` に対応します。他の plot type は未対応です。canvas 形式は ROOT 5/6 の実サンプルで確認済みですが、plain histogram は合成データのみで検証しています。

```python
from gwexpy.timeseries import TimeSeriesDict
plots = TimeSeriesDict.read("plots.root", format="root.datadisplay")
```

FFT の `/Hz` ラベルは正規化が未確定のため既定で拒否します。`allow_unverified_normalization=True` は警告の上で値とラベルを保持し、代わりに `assume_bin_rms_amplitude=True` は未検証の bin RMS 仮定の下で `sqrt(df)` で割ります。両方の指定はできません。FFTTIME は常に正規化未検証の警告を出して値を保持します。dB と median 正規化は拒否します。plain histogram の時刻は小数秒が失われ、同一 channel の重複には `key="name"` が必要です。

[I/O formats](io_formats.md)、[interop](interop.md)、[Fourier Transform and Spectral Conventions](https://github.com/tatsuki-washimi/gwexpy/blob/main/docs_redesign/explanation/spectral_conventions.md)も参照してください。dataDisplay の自動操作、shared memory や dataSender への接続、リアルタイム制御への介入は対象外です。Virgo の script 生成 HDF5 の schema は未確認です。
