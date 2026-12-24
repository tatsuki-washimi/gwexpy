# ScalarField

<!-- reference-summary:start -->

**安定性:** 実験的

## 主な用途

`ScalarField` は物理単位・軸ドメイン・FFT 後の整合性を保ちながら場データを扱うためのクラスです。

## 代表的なシグネチャ

```python
ScalarField(data, axis0_domain="time", space_domain="real", ...)
ScalarField.fft_time(nfft=None)
ScalarField.fft_space(axes=None, n=None)
```

## 最小例

```python
from gwexpy.fields import ScalarField
import numpy as np
from astropy import units as u

field = ScalarField(
    np.random.randn(16, 4, 4, 4),
    axis0=np.arange(16) * 0.1 * u.s,
    axis1=np.arange(4) * 0.5 * u.m,
    axis2=np.arange(4) * 0.5 * u.m,
    axis3=np.arange(4) * 0.5 * u.m,
    axis0_domain="time",
    space_domain="real",
)
field_f = field.fft_time()
```

## 関連理論

- [Physics Models](../user_guide/physics_models.md)
- {ref}`k-space 計算の検証 <validated-ja-k-space>` - `ScalarField.fft_space()` の前提条件と検証根拠
- [FFT_Conventions](FFT_Conventions.md)
- [前提条件と規約](../user_guide/prerequisites_and_conventions.md)

## 関連チュートリアル

- [Field API 入門](../../en/user_guide/tutorials/field_scalar_intro.ipynb)
- [ScalarField のスライス](../user_guide/scalarfield_slicing.md)

## API リファレンス

詳細な生成済み API はこのページの下部に続きます。

<!-- reference-summary:end -->


**継承:** `FieldBase`, `Array4D`, `AxisApiMixin`, `StatisticalMethodsMixin`, `GwpyArray`

明示的なドメインメタデータを持つ4次元スカラー場クラスです。軸構造は常に `(axis0, x, y, z)` を保持し、スライスしても軸は削除されず長さ1のまま残ります。時間/周波数と位置/波数のドメインを軸ごとに保持し、FFT操作後もドメインと単位の整合性を検証します。

## 特徴

- **明示的なドメイン保持**: `axis0_domain ∈ {time, frequency}` と `space_domain` 引数を通じた空間軸ごとの `{real, k}` を明示的に保持。
- **物理整合性を保つスライス**: インデクシング操作を行っても4次元構造が維持され、軸メタデータが欠落しません。
- **単位とドメインの検証**: コンストラクタおよび FFT 操作後にドメインと単位の整合性を自動検証。
- **信号処理機能**: PSD、コヒーレンス、相互相関などの解析機能を内蔵。

## 主要メソッド

### FFT 操作

正規化や符号の定義などの数学的詳細は、[FFTの仕様とコンベンション](FFT_Conventions.md) を参照してください。

#### `fft_time(nfft=None)`

時間軸の FFT を実行し、ドメインを `frequency` に更新。GWpy `TimeSeries.fft()` と同じ正規化（rfft/nfft + 非DC/非Nyquistの倍増）を適用。

#### `ifft_time(nout=None)`

`fft_time` の逆操作。`axis0_domain='time'` に戻し、保存された `_axis0_offset` を用いて時間軸を正確に復元。

#### `fft_space(axes=None, n=None)`

空間軸に対して符号付き両側 FFT を実行。ドメインを `real → k` に、軸名を `x → kx` などに更新。波数は $k = 2\pi/\lambda$ として計算。

#### `ifft_space(axes=None, n=None)`

`k` ドメインの空間軸を実空間に戻し、`real` ドメインを復元。

### 信号処理（インスタンスメソッド）

#### `filter(*args, **kwargs)`

時間軸（axis 0）に対してデジタルフィルタを適用します。`gwpy.signal.filter_design` で設計したフィルタを受け取ります。デフォルトでは位相歪みを防ぐため `filtfilt` を使用します。読み取るキーワード引数は `analog`、`unit`、`normalize_gain`、`filtfilt` だけです。GWpy の `inplace` を含む他の引数は、警告なしに無視します。結果は常に新しいフィールドです。

#### `resample(rate, **kwargs)`

フィールドを時間軸方向にリサンプリングします。内部的に `scipy.signal.resample` を使用し、すべての軸メタデータと単位を保持します。

### 信号処理解析 (High-level API)

以下の関数が `gwexpy.fields` から利用可能です：

- `compute_psd(field, point_or_region, ...)`: 指定した空間点または領域での Welch PSD 推定。
- `coherence_map(field, ref_point, ...)`: 基準点と断面内の各点とのコヒーレンスマップ。
- `compute_xcorr(field, point_a, point_b, ...)`: 2点間の相互相関関数。
  正のラグは、`point_b` の信号が `point_a` の信号より先行することを示します。
- `time_delay_map(field, ref_point, ...)`: 相関に基づく推定遅延マップの作成。

### デモデータ生成

- `make_demo_scalar_field(...)`: 汎用的な4Dデモフィールドの生成。
- `make_propagating_gaussian(...)`: 伝播するガウス波パケットのシミュレーション。
- `make_sinusoidal_wave(...)`: 平面波のシミュレーション。

## スライス操作

`ScalarField` は、インデクシング操作を行っても常に4次元構造を維持します。これはNumPy配列やGWpyの標準的な挙動とは異なります。

詳細は [{doc}`スライス操作ガイド <../user_guide/scalarfield_slicing>`] を参照してください。

## コレクション

複数の ScalarField を扱う場合は `gwexpy.fields.FieldList` / `FieldDict` を利用してください。
