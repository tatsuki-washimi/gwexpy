# トラブルシューティング (Troubleshooting)

GWexpy の利用時に遭遇しやすい問題とその解決策をまとめます。

## まずここを見る

症状から逆引きする場合は、次を起点にしてください。

- 最小構成は入ったが、あとから NDS2 / FrameLIB / そのほかバイナリ依存が必要になった: [インストールガイド](installation.md#コンダ環境-recommended--gw-analysis) の Conda 前提手順に戻る
- [クイックスタート](quickstart.md) の最初の例が import や描画で失敗する: 下の該当項目を確認してから、もう一度最小例を実行する
- `pip` と Conda を何度か混在させて環境が壊れた気がする: [インストールガイド](installation.md#コンダ環境-recommended--gw-analysis) の専用 Conda 環境を作り直す
- Jupyter や IPython で GPS 時刻軸の図が非常に遅い: 下の項目 6 を確認する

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
