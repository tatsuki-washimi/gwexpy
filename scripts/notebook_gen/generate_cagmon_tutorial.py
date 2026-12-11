import copy
from pathlib import Path

import nbformat as nbf


def create_cagmon_tutorial():
    nb = nbf.v4.new_notebook()

    # --- Title and Intro ---
    nb.cells.append(
        nbf.v4.new_markdown_cell(
            "# Multi-Channel Noise Diagnostics with GWexpy: A CAGMon-Inspired Approach\n\n"
            "このチュートリアルでは、**CAGMon** (Jung et al. 2022) の核心的なアイデアを **GWexpy** で体験します。\n\n"
            "### なぜマルチチャネル解析が必要か？\n"
            "重力波検出器は数千もの補助チャネル（環境モニター、装置ステータス）を持っています。メインの GW チャネルに混入するノイズの原因を特定し、その物理的な性質（線形か非線形か）を理解することは、感度向上のために不可欠です。\n\n"
            "### 本チュートリアルのポイント\n"
            "1.  **物理モデルに基づくノイズ生成**: `gwinc`, `obspy`, `schumann_resonance` を使用し、リアルなデータを合成します。\n"
            "2.  **線形 vs 非線形カップリングの整理**: Pearson 相関係数 (PCC) と Maximal Information Coefficient (MIC) を並べて見ます。MIC が使えない環境ではフォールバックがあり、後段の分類ラベルはこの例の閾値による整理にすぎず、線形・非線形の識別を保証しません。\n"
            "3.  **Granger 予測依存の確認**: Granger テストで、指定した向きの予測への寄与を探索的に見るだけであり、物理的な因果や伝搬を証明しません。本例は合成データです。",
            id="c1b55c30",
        )
    )

    # --- Theory ---
    nb.cells.append(
        nbf.v4.new_markdown_cell(
            "## CAGMon で用いられる相関統計量\n\nCAGMon では、線形・非線形を問わずカップリングを特定するために複数の統計量を組み合わせて評価します。\n\n"
            "### 1. Pearson Correlation Coefficient (PCC)\n"
            "線形相関の強度を測る指標です。$-1 \\le r \\le 1$ の値をとります。PCC が小さいことは非線形依存の存在も非存在も証明せず、符号と大きさはこの有限標本・この実行での線形関連の目安にすぎません。\n\n"
            "$$ r = \\frac{\\sum_{i=1}^n (x_i - \\bar{x})(y_i - \\bar{y})}{\\sqrt{\\sum_{i=1}^n (x_i - \\bar{x})^2} \\sqrt{\\sum_{i=1}^n (y_i - \\bar{y})^2}} $$\n\n"
            "### 2. Kendall's Rank Correlation Coefficient ($\\tau$)\n"
            "データ値の大小関係（順位）に注目するノンパラメトリックな指標です。単調な非線形関係にも対応でき、外れ値に強い特徴があります。\n\n"
            "$$ \\tau = \\frac{2}{n(n-1)} \\sum_{i < j} \\text{sgn}(x_i - x_j) \\text{sgn}(y_i - y_j) $$\n\n"
            "### 3. Maximal Information Coefficient (MIC)\n"
            "散布図上に描いたグリッドの相互情報量 $I(X;Y)$ の最大値を求める手法です（$0 \\le MIC \\le 1$）。ただし実行環境に依存し、利用できない環境があります。本例ではその場合 `NaN` とし、後段では Pearson へフォールバックします。入手できた場合も、値は有限標本での依存の目安であり、あらゆる関係を検出できる保証はありません。\n\n"
            "$$ MIC(x, y) = \\max_{|X||Y| < B} \\frac{I(X; Y)}{\\log_2(\\min(|X|, |Y|))} $$\n\n"
            "CAGMon では **PCC が低いのに MIC が高い** パターンを探しますが、本チュートリアルでは後段の閾値でチャネルを整理するだけであり、非線形カップリングを特定したとはみなしません。\n\n"
            "### 4. Granger Causality (グレンジャー因果性)\n"
            "GWexpy の実装では `self` を応答、`other` を予測変数として扱い、`GrangerResult`（最小 $p$ 値・最良ラグ・ラグごとの $p$ 値）を返します。「時間的な遅れ (ラグ) $p$ を考慮したとき、$X$ の過去の値が $Y$ の将来の予測に役立つか」を自己回帰 (AR) モデルを通して探索します。これは仮定の下での予測上の依存であり、物理的な因果関係やノイズの伝搬を証明しません。最小 $p$ 値は探索した最大5ラグについての未補正の最小値です。\n\n"
            "1. **制限モデル (Restricted Model)**: $Y$ の過去の値のみで $Y$ を予測\n"
            "$$ Y_t = a_0 + \\sum_{i=1}^p a_i Y_{t-i} + e_t $$\n"
            "2. **非制限モデル (Unrestricted Model)**: $Y$ の過去の値に加えて、$X$ の過去の値も使って $Y$ を予測\n"
            "$$ Y_t = c_0 + \\sum_{i=1}^p c_i Y_{t-i} + \\sum_{j=1}^p d_j X_{t-j} + \\epsilon_t $$\n\n"
            "F検定等を用いて、「係数 $d_j$ がすべてゼロである」という帰無仮説に対する最小 $p$ 値がこの例の基準を下回った場合に、その限定的な意味で「$X$ が $Y$ の予測に寄与する」と読みます。物理的な因果や伝搬の主張には使いません。",
            id="968d0e5f",
        )
    )

    # --- Setup ---
    nb.cells.append(
        nbf.v4.new_markdown_cell(
            "## 1. Setup & Imports\n\nまずは必要なライブラリをインポートし、GWexpy を初期化します。",
            id="0ca78938",
        )
    )
    nb.cells.append(
        nbf.v4.new_code_cell(
            "import matplotlib.pyplot as plt\nimport numpy as np\n\nimport gwexpy\nfrom gwexpy.analysis.stat_info import association_edges, build_graph\nfrom gwexpy.noise import asd, wave\nfrom gwexpy.timeseries import TimeSeries, TimeSeriesDict, TimeSeriesMatrix\n\n# 可視化スタイルの設定\nplt.rcParams['figure.figsize'] = (10, 6)\nplt.rcParams['font.size'] = 12",
            id="d6dffe13",
        )
    )

    # --- Data Generation ---
    nb.cells.append(
        nbf.v4.new_markdown_cell(
            "## 2. 合成データの生成\n\n物理的なノイズモデルから 5 つのチャネルを生成します。\n\n"
            "| チャネル | ノイズ源 | 性質 |\n"
            "|:---|:---|:---|\n"
            "| **DARM** | aLIGO 検出器モデル | メイン GW チャネル |\n"
            "| **ACC_X** | 地震ノイズ (NHNM 加速度) | **線形結合** |\n"
            "| **MIC_1** | 超低周波音圧 (IDCH) | **非線形（二乗）結合** |\n"
            "| **MAG_Y** | シューマン共鳴 | **無相関** |\n"
            "| **TEMP** | 1日周期 sine + WN | **弱い線形結合** |\n\n"
            "「性質」はこの合成で意図した注入の形であり、後段の解析から推定された分類ではありません。",
            id="69a003a6",
        )
    )

    nb.cells.append(
        nbf.v4.new_code_cell(
            "from astropy import units as u\n\nfs = 1024  # サンプリングレート [Hz]\ndur = 32   # 長さ [s]\nfreqs = np.arange(1, fs//2 + 1, 1.0)\n\n# 1. ASD (Amplitude Spectral Density) の取得\nasd_darm = asd.from_pygwinc('aLIGO', quantity='darm', fmin=1, fmax=fs//2, df=1)\nasd_acc  = asd.from_obspy('NHNM', quantity='acceleration', frequencies=freqs)\nasd_mic  = asd.from_obspy('IDCH', frequencies=freqs)  # 超低周波音圧ノイズ\nasd_mag  = asd.schumann_resonance(frequencies=freqs)\n\n# 2. ASD から時系列波形を生成\ndarm_base = wave.from_asd(asd_darm, duration=dur, sample_rate=fs, name='DARM_base')\nacc_x     = wave.from_asd(asd_acc,  duration=dur, sample_rate=fs, name='ACC_X')\nmic_raw   = wave.from_asd(asd_mic,  duration=dur, sample_rate=fs, name='MIC_raw')\nmag_y     = wave.from_asd(asd_mag,  duration=dur, sample_rate=fs, name='MAG_Y')\n\n# 3. 温度チャネル (1日周期の正弦波 + ホワイトノイズ)\n# 単位を °C と明示します\ntemp_sine = wave.sine(dur, fs, frequency=1/86400, amplitude=1.0, unit='deg_C', name='TEMP_base')\ntemp      = temp_sine + wave.white_noise(dur, fs, amplitude=1e-3, unit='deg_C')\ntemp.name = 'TEMP'\n\n# 4. カップリングの注入 (DARM = base + Linear(ACC) + NonLinear(MIC) + WeakLinear(TEMP))\n# 単位を合わせて加算します\nalpha = 5e-11 * u.Unit('s^2')           # [m] / [m/s^2]\nbeta  = 1e-15 * u.Unit('m/Pa^2')        # [m] / [Pa^2]\ngamma = 0.005e-10 * u.Unit('m/deg_C')     # [m] / [deg_C]\n\ndarm = darm_base + alpha * acc_x.lowpass(50) + beta * (mic_raw.highpass(100) ** 2) + gamma * temp.lowpass(1)\ndarm.name = 'DARM'\nmic_1 = mic_raw\nmic_1.name = 'MIC_1'\n\n# TimeSeriesDict にまとめる\ndata = TimeSeriesDict({'DARM': darm, 'ACC_X': acc_x, 'MIC_1': mic_1, 'MAG_Y': mag_y, 'TEMP': temp})\nprint('Generated 5 channels.')",
            id="fb633c9d",
        )
    )

    # --- Visualization ---
    nb.cells.append(
        nbf.v4.new_markdown_cell(
            "## 3. 可視化と基本統計量\n\n生成されたデータをプロットしてみます。",
            id="e94b4180",
        )
    )
    nb.cells.append(
        nbf.v4.new_code_cell(
            "data.plot(separate=True, geometry=(5, 1), figsize=(12, 12), sharex=True)\nplt.tight_layout()",
            id="8ddd7747",
        )
    )
    nb.cells.append(
        nbf.v4.new_markdown_cell(
            "周波数領域でも確認します。次セルは合成にそのまま使った成分（base、lowpass 50 Hz の ACC、二乗する前の highpass 100 Hz の MIC、lowpass 1 Hz の TEMP）をそれぞれ ASD 化し、共通の実周波数グリッド [Hz]（0 を除く有限な正値のみ、対数表示）で合計 DARM と比べます（単位 [m/√Hz]）。\n\n"
            "続く図は各成分 ASD を合計 ASD で割った無次元振幅比です。有限記録では異なる複素寄与同士が部分的に相殺しうるため、比は 1 を超えることもあり、1 で上限が抑えられる量でも、合計に対する割合（パワー分率）でもありません。合計パワーには成分間の交差項（相関）が現れるため、二乗した比を足しても 1 にはなりません。",
            id="7cae84b5",
        )
    )
    nb.cells.append(
        nbf.v4.new_code_cell(
            "# ASD of the total and of exactly the synthesized components.\ndef _freq_hz(asd_series):\n    freq = asd_series.frequencies\n    if hasattr(freq, 'to_value'):\n        return np.asarray(freq.to_value(u.Hz), dtype=float)\n    return np.asarray(freq, dtype=float)\n\ndef _asd_values(asd_series):\n    target = u.m / u.Hz**0.5\n    vals = asd_series.value\n    if hasattr(vals, 'to_value'):\n        return np.asarray(vals.to_value(target), dtype=float)\n    assert asd_series.unit.is_equivalent(target)\n    return np.asarray(vals, dtype=float)\n\n_total_asd_series = darm.asd()\nfreq_hz = _freq_hz(_total_asd_series)\ntotal_asd = _asd_values(_total_asd_series)\ncomponents = [\n    ('DARM base', darm_base, dict(linestyle='--', alpha=0.5)),\n    ('ACC_X', alpha * acc_x.lowpass(50), dict(alpha=0.7)),\n    ('MIC_1', beta * (mic_raw.highpass(100) ** 2), dict(alpha=0.7)),\n    ('TEMP', gamma * temp.lowpass(1), dict(alpha=0.7)),\n]\ncomp_asd = {}\nfor label, series in [(label, series) for label, series, _ in components]:\n    comp = series.asd()\n    assert np.allclose(_freq_hz(comp), freq_hz, rtol=1e-12, atol=1e-12)  # common grid\n    comp_asd[label] = _asd_values(comp)\n\nplt.figure(figsize=(11, 6))\nfor label, values, style in [('DARM (Total)', total_asd, dict(color='black', alpha=0.8))] + [\n        (label, comp_asd[label], style) for label, _, style in components]:\n    mask = np.isfinite(freq_hz) & (freq_hz > 0) & np.isfinite(values) & (values > 0)\n    assert mask.any(), label\n    plt.loglog(freq_hz[mask], values[mask], label=label, **style)\nplt.xlabel('Frequency [Hz]')\nplt.ylabel('ASD [m/√Hz]')\nplt.legend(bbox_to_anchor=(1.02, 1.0), loc='upper left')\nplt.subplots_adjust(right=0.80)\nplt.grid(True, which='both', linestyle=':')\nplt.title('DARM and synthetic components')\n\n# Dimensionless amplitude ratio to the total ASD (not a power share).\n# Values above one are kept: complex components can partly cancel in the\n# total of this finite record, and cross terms enter the combined power.\nplt.figure(figsize=(11, 4))\nfor label, values in comp_asd.items():\n    mask = (np.isfinite(freq_hz) & (freq_hz > 0) & np.isfinite(total_asd)\n            & (total_asd > 0) & np.isfinite(values) & (values > 0))\n    assert mask.any(), label\n    plt.loglog(freq_hz[mask], values[mask] / total_asd[mask], label=label, alpha=0.7)\nplt.axhline(1.0, color='black', linewidth=0.8, linestyle='--')\nplt.xlabel('Frequency [Hz]')\nplt.ylabel('Component ASD / Total ASD [-]')\nplt.legend(bbox_to_anchor=(1.02, 1.0), loc='upper left')\nplt.subplots_adjust(right=0.85)\nplt.grid(True, which='both', linestyle=':')\nplt.title('Component-to-total ASD ratios')",
            id="0e83ee4e",
        )
    )

    # --- Pairwise Correlation ---
    nb.cells.append(
        nbf.v4.new_markdown_cell(
            "## 4. ペアワイズ相関解析 (Pearson vs MIC)\n\nDARM と各補助チャネルの PCC と MIC（利用可能な場合）を計算します。後段の `categorize` はこの例の任意の閾値（0.2、0.8 倍）によるヒューリスティックな整理であり、線形・非線形の分類を保証しません。MIC が使えない環境では PCC だけが得られ、行は `MIC unavailable` になります。\n\n"
            "- **PCC (Pearson)**: 線形な相関の目安。\n"
            "- **MIC (Maximal Information)**: 依存の目安（環境により利用不可、その場合は欠損）。",
            id="0ad74713",
        )
    )

    nb.cells.append(
        nbf.v4.new_code_cell(
            "channels = ['ACC_X', 'MIC_1', 'MAG_Y', 'TEMP']\nresults = []\n\nfor ch in channels:\n    target = data[ch]\n    pcc = darm.pcc(target)\n    try:\n        mic = darm.mic(target)\n    except ImportError:\n        mic = np.nan\n    results.append({'channel': ch, 'PCC': pcc, 'MIC': mic})\n\nimport pandas as pd\n\ndf_res = pd.DataFrame(results)\n\n# 例示用の任意閾値による整理（分類の保証ではない）\ndef categorize(row):\n    if pd.isna(row['MIC']):\n        return 'MIC unavailable'\n    if row['MIC'] < 0.2:\n        return 'Uncorrelated'\n    if abs(row['PCC']) > 0.8 * row['MIC']:\n        return 'Linear'\n    return 'Non-Linear'\n\ndf_res['Relation'] = df_res.apply(categorize, axis=1)\ndisplay(df_res)",
            id="9770e864",
        )
    )

    nb.cells.append(
        nbf.v4.new_markdown_cell(
            "**結果の読み方（この合成例に限る）**:\n"
            "- 合成では ACC の線形結合、MIC の二乗結合、TEMP の弱い線形結合を意図しましたが、上のラベルは任意閾値による整理にすぎず、実際にその形を同定できたことの証明ではありません。\n"
            "- MIC が使えない環境では全行が `MIC unavailable` となり、PCC の値だけから線形・非線形を区別できません。\n"
            "- 埋め込んだ結合が有限標本で目立たないこともあり得ます。表示された数値と欠損の有無を、断定ではなくこの実行の観測として読んでください。",
            id="29dd200d",
        )
    )

    # --- Batch Analysis ---
    nb.cells.append(
        nbf.v4.new_markdown_cell(
            "## 5. TimeSeriesMatrix による一括解析とグラフ化\n\n多チャネルを扱う場合は `TimeSeriesMatrix` が便利です。MIC を試み、利用できない環境では Pearson へフォールバックします。その場合、図題の `score_label` が示すとおり辺の重みは MIC ではなく Pearson のスコアであり、閾値 0.1 もこの例の任意の基準です。",
            id="1e567f0d",
        )
    )
    nb.cells.append(
        nbf.v4.new_code_cell(
            "matrix = data.to_matrix()\n\n# MIC が無い環境では Pearson にフォールバック\ntry:\n    edges = association_edges(darm, matrix, method='mic', threshold=0.1)\n    score_label = 'MIC'\nexcept ImportError:\n    edges = association_edges(darm, matrix, method='pearson', threshold=0.1)\n    score_label = 'Pearson'\n\ndisplay(edges[['target', 'score']])\n\n# ネットワーク図の構築 (重要ノードの可視化)\ng = build_graph(edges, weight='score', backend='networkx')\n\nimport networkx as nx\n\nplt.figure(figsize=(8, 6))\npos = nx.spring_layout(g, seed=42)\nnx.draw(g, pos, with_labels=True, node_color='skyblue', node_size=2000, font_size=10, font_weight='bold')\nedge_labels = {(u, v): f\"{d['weight']:.2f}\" for u, v, d in g.edges(data=True)}\nnx.draw_networkx_edge_labels(g, pos, edge_labels=edge_labels)\nplt.title(f'Coupling Network ({score_label} scores)')",
            id="c43de151",
        )
    )

    # --- Granger Causality ---
    nb.cells.append(
        nbf.v4.new_markdown_cell(
            "## 6. Granger による予測依存の探索\n\n相関だけでは向きは分かりません。ここでは `self` を応答、`other` を予測変数とする GWexpy の実装で、指定した向きの予測への寄与を探索します。返り値は `GrangerResult` で、表示する $p$ 値は最大5ラグについて探索した最小値です。これは仮定内での予測上の依存の目安であり、物理的な因果関係や伝搬を示すものではありません。",
            id="453b2545",
        )
    )
    nb.cells.append(
        nbf.v4.new_code_cell(
            '# self=DARM (response), other=ACC_X (predictor): exploratory prediction only\nres1 = darm.granger_causality(acc_x, maxlag=5)  # GrangerResult: min over tested lags\nprint(f"ACC_X -> DARM: p-value = {res1.min_p_value:.2e} (Lag {res1.best_lag})")\n\n# 逆方向も同じ意味で探索するだけです（物理的な因果の主張ではありません）\nres2 = acc_x.granger_causality(darm, maxlag=5)\nprint(f"DARM -> ACC_X: p-value = {res2.min_p_value:.2f}")\n\nif res1.min_p_value < 0.05:\n    print(\'ACC_X lags improved DARM prediction under the tested model.\')',
            id="5ba06c52",
        )
    )

    # --- Conclusion ---
    nb.cells.append(
        nbf.v4.new_markdown_cell(
            "## 7. まとめ\n\nこのチュートリアルでは、以下の GWexpy の機能を活用しました：\n- **物理ベースのノイズ生成**: `gwinc`, `obspy` などから ASD を取得し時系列化。\n- **相関指標の併用**: PCC と MIC（利用可能な場合）を並べ、任意閾値で整理しました。MIC が無い環境では欠損／Pearson フォールバックになります。\n- **バッチ解析 & グラフ化**: `TimeSeriesMatrix` と `association_edges` による多チャネル処理。\n- **Granger 予測依存**: `granger_causality`（`GrangerResult`、探索ラグでの最小 $p$ 値）による探索的な予測寄与の確認に限定し、物理的な因果や伝搬は主張しません。\n\n本例は合成データであり、観測された数値・欠損・ラベルはこの実行とこの例の範囲で読む必要があります。",
            id="7fde462f",
        )
    )

    # --- Save ---
    repo_root = Path(__file__).parent.parent.parent
    tutorial_path = (
        repo_root / "examples" / "case-studies" / "case_cagmon_noise_diagnostics.ipynb"
    )
    tutorial_path.parent.mkdir(parents=True, exist_ok=True)
    # Preserve notebook metadata and per-cell metadata from the tracked
    # notebook, matched by the stable cell IDs bound above; cell sources
    # above are the content source of truth and outputs remain blank.
    if tutorial_path.exists():
        existing = nbf.read(str(tutorial_path), as_version=4)
        nb.metadata = copy.deepcopy(existing.metadata)
        nb.nbformat = existing.nbformat
        nb.nbformat_minor = existing.nbformat_minor
        existing_by_id = {
            old_cell["id"]: old_cell
            for old_cell in existing.cells
            if old_cell.get("id")
        }
        for cell in nb.cells:
            old_cell = existing_by_id.get(cell.get("id"))
            if old_cell is not None:
                assert old_cell.cell_type == cell.cell_type
                cell.metadata = copy.deepcopy(old_cell.metadata)
    with open(tutorial_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    print(f"Successfully created {tutorial_path}")


if __name__ == "__main__":
    create_cagmon_tutorial()
