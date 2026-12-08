# 静止画 DIV2K（720p）における空間統合と 5 ノード局所 `PC-ALM` の実験計画

2026-12-07 作成。Walking Tours による Stage 0〜3（[../PLAN.md](../PLAN.md)、[../results/README.md](../results/README.md)）で 3 段・5 ノード局所 `PC-ALM` の等価性（BP との差 `< 0.001`）と第 2 段 PA の有効性を確認した一方、内部状態からの全画面復元（`scene_val_rel`）は全腕で `> 1.0` にとどまった。本計画では時間変化のない高解像度静止画 `DIV2K`（`1280×720`）へ主軸を戻し、評価系（`eval.py`）の過学習の修正と空間スロット記憶 `SpatialSlotMinGRU` の導入によって、`scene_val_rel < 1.0` の達成・4 走査ポリシーの再現性・5 ノード局所 `PC-ALM` の実測等価性を検証する。

---

## 1. 目的と背景

### 1.1 S0〜S3 の到達点と残された課題

Walking Tours（`854×480`、10 fps）を用いた Stage 0〜3 では、以下の事実が確定した（[../results/README.md](../results/README.md)）。

- 3 段・5 ノード構成の局所 `PC-ALM`（`VAENode -> [PAEncoderNode ⇄ PAPredictorNode] -> [WorldModelNode ⇄ ActionPredictorNode]`、段間 credit ゼロ）は、48,000 s の連続動画上で BP との差 `|Δ val_rel| < 0.001`（`uniform 0.00043`, `r2 0.00088`, `fixation_saccade 0.00004`）を達成し、表現崩壊（`used = 8.0`, `pa_val_rel = 0.657〜0.662`, `wm_rank = 9.09〜14.95`）も生じなかった。
- 第 2 段 PA の有効性（H4 支持）も確認した。PA なしの `no_pa` と比べ、PA ありの `uniform` は `val_rel`（`0.8861` vs `0.9442`）、`glimpse_val_rel`（`0.0694` vs `0.1263`）、`scene_val_rel`（`1.1331` vs `1.1872`）のすべてで上回り、文字構造の復元でも差が出た。

一方、次の 2 つの課題が残った。

1. 大域シーン復元 `scene_val_rel` が全腕で `> 1.0` にとどまった。S1（静止フレーム）では `1.1331〜1.3207`、S2 3 周（`144,000 s`）でも最良の `r2` が `1.0674`、`uniform` が `1.1147` となり、定数予測（`1.0`）を下回れなかった。
2. S1 の文脈曲線（`t = 1..32`）が平坦だった。`fixation_saccade`（`-0.0184`）を除く全腕で、`t = 1` から `t = 32` までの誤差低下が `0.003` 未満にとどまった。

### 1.2 静止画 DIV2K 720p へ戻る理由と 2 つの原因仮説

`scene_val_rel` が `1.0` を下回れなかった原因は、次の 2 点にあると考える（[../../../memory/project_saccade_static_next.md](../../../memory/project_saccade_static_next.md)）。

1. 評価側（`eval.py`）が過学習しており、検証手段も不足していた。従来の `evaluate_checkpoint` は学習サンプル数を `min(256, ...)` に制限し、約 `1.3M` パラメータの `SceneDecoder` を `weight_decay = 0`・早期終了なしの Adam で `1000` ステップ学習していた。これでは 256 枚の訓練クリップに過学習してしまい、held-out 上の `scene_val_rel` が `1.0` を超えやすい。また、線形プローブ基準（Ridge 回帰）がないため、表現に大域情報がないのか、非線形デコーダが過学習しているのかを切り分けられなかった。
2. 単一ベクトル `d = 512` の記憶では空間情報の上書きが起きやすい。`StatefulMinGRUStack` は各グリンプスの $8\times 8$ 特徴を入口で単一ベクトルに圧縮してから 1 つの $d = 512$ 状態へ書き込むため、$K = 32$ 回のサッカードを重ねるうちに過去の注視領域が上書きされやすい。さらに `filling` モードの $480\text{ p}$ では 1 枚の周辺圧縮でも画面の多くが収まってしまい、複数回見る利点が表れにくかった。

そこで本フェーズでは時間変化のない高解像度静止画 `DIV2K`（`1280×720`）に焦点を戻し、上記 2 点を同時に解決する。なお、`MinGRUTrace`（BPTT なし）は $L = 1$ における未来クエリ勾配遮断の構造的課題が切り分け済みであるため本フェーズでは保留とし、`PC-ALM` は Triton による Python 3.14t での GIL 再有効化を避けるため `compile_model=False` を維持する。

---

## 2. 用語集

| 用語 | 定義 |
| --- | --- |
| `SpatialSlotMinGRU` | 行動空間 $[-1, 1]^2$ を $G_h \times G_w$（既定 $4 \times 4 = 16$）の固定空間スロット中心 $p_m$ で分割し、注視点 $a_t$ との距離に応じたガウス書き込み重み $w_m(a_t)$ で各スロットの残差 minGRU 状態を局所更新する $O(1)$ 状態世界モデル。 |
| `StatefulMinGRUStack` | 空間スロットを持たない単一ベクトル（既定 $d = 512$、4 層）の残差 minGRU 世界モデル。S1〜S3 の主軸であり、本実験では構造対照として比較する。 |
| `CausalWindowViT` | 直近 $W = 16$ ステップを因果窓で処理する 2 ブロック `HybridNorm` ViT 世界モデル。S1 の窓型対照。 |
| `ActionPredictor` | 内部状態 $b$ とクエリ $(a_q, \Delta t)$ からターゲット観測の PA 空間特徴 $\hat{E}_q$ を予測する 1 ブロック Cross-Attention 予測器（幅 256）。`SpatialSlotMinGRU` 時は `mem_proj` で $M$ スロットを 1 対 1 でメモリトークンへ射影する。 |
| `SceneDecoder` | 凍結した内部状態 $b_t$ 単体から、$128\times 128$ に縮小した元画像全体を復元する評価専用の 5 段アップサンプリング CNN デコーダ。 |
| `SceneRidge` | 標準化した $b_t$ から縮小済み全画面（$3 \times 128 \times 128 = 49{,}152$ 次元）を `float64` 閉形式で直接線形回帰する L2 正則化評価ベースライン。過学習の余地がない線形情報量の指標として用いる。 |
| `scene_val_rel` | held-out `DIV2K_valid_HR` 上における `SceneDecoder` の再構成 MSE を、評価対象画像の定数平均予測の分散で割った相対誤差。`1.0` 未満が定数予測を上回ることを意味する（各深さ $d$ 版は `scene_val_rel_t{d}`）。 |
| `scene_lin_val_rel` | held-out `DIV2K_valid_HR` 上における `SceneRidge` の相対復元誤差（各深さ $d$ 版は `scene_lin_val_rel_t{d}`）。 |
| `val_rel` | 第 3 段の保留クエリ $(a_q, \Delta t)$ に対する行動条件付き予測 $\hat{E}_q$ の MSE をターゲット分散で割った相対誤差。対照は `init`（未学習）・`no_action`（$a_q = 0$ の盲目予測）・`copy`（直前特徴 $E_t$ の複製）。 |
| `ref_fixed_val_rel` / `fixed_val_rel` | `fixed_val_rel` は各 run 自身の第 1 段 VAE 潜在 $y_q$ をターゲットに $\hat{E}_q$ から線形 Ridge 射影で予測したときの相対誤差。`ref_fixed_val_rel` は全腕で共通の凍結参照 VAE（D1 `uniform` seed 0）の潜在 $y_q$ をターゲットにし、共通固定クエリ上で評価した相対誤差であり、ポリシー間でターゲット空間の難易度を揃える指標。 |
| `glimpse_val_rel` | 凍結した PA 特徴 $E_t$ から局所グリンプス $o_t$（$128\times 128$）を復元する `GlimpseDecoder` の held-out 相対 MSE。 |
| `PC-ALM` | ノード間 `.backward()` や全体同期を使わず、`mujou.run_manually` により 5 ノード（`VAENode -> [PAEncoderNode ⇄ PAPredictorNode] -> [WorldModelNode ⇄ ActionPredictorNode]`）を局所・非同期に同時更新する学習則。 |
| `pa_val_rel` | 第 2 段 PA において空間矩形マスク（面積 25〜75%）領域を予測したときの相対 MSE。`1.0` 未満で第 2 段の表現学習が成立していることを示す。 |
| `wm_rank` | 第 3 段世界モデル状態 $b_t$ 群の有効ランク（effective rank）。`> 1` が表現崩壊していない必要条件。 |
| `used` | 第 1 段 `PatchVAE` において事後分布が事前分布から有意に情報を持つ潜次元数（KL 閾値を超えた次元数）。`> 0` が崩壊なしの条件。 |
| `retention_radius` ($r$) | 中心窩ワープで元の画素倍率（$d\rho/dd = 1$）を 1:1 保持する中心円の半径（`1280×720` では既定 $r = 32.0\text{ px}$）。 |
| `cutoff_radius` ($R$) | 中心窩ワープの周辺指数圧縮で観測 $o_t$ に収容する最大半径（`1280×720` では既定 $R = 720.0\text{ px}$）。これより外は切り捨てる。 |
| `K=32` | 静止画 1 枚あたりに割り当てるサッカード歩数（`static_steps = 32`）。$K$ 歩ごとにエピソード境界の完全リセットを行う。 |
| `L=16` | `MinGRU.scan` による時間方向 truncated BPTT のチャンク長（`chunk_size = 16`）。1 枚の画像（$K=32$）は連続する 2 チャンクで処理される。 |
| `720/80` 内部分割 vs held-out `DIV2K_valid_HR` | `DIV2K_train_HR`（`800` 枚）を画像単位で決定的に `90% / 10%`（`720` 枚 / `80` 枚）へ分割し、前者を `SceneDecoder`・`SceneRidge` の学習、後者を早期終了と $\alpha$ 選択のみに使う方式。`DIV2K_valid_HR`（`100` 枚）はモデル・デコーダ・ハイパラ選択のすべてから厳密に隔離する。 |

---

## 3. 固定設計と不変条件

実験間の比較可能性と `mujou-exp` の設計原則を保つため、以下を不変条件として固定する。

1. 静止画専用スコープ（`DIV2K` のみ）
   - 本フェーズでは動画ストリーム実験を行わない。全学習・評価に静止画 `DIV2K`（`DIV2K_train_HR` 800 枚、held-out `DIV2K_valid_HR` 100 枚）のみを用いる。
   - `DIV2K_valid_HR`（100 枚）は本体モデルの学習、早期終了、`SceneDecoder` 学習、`SceneRidge` の正則化係数 $\alpha$ 選択、ハイパーパラメータ調整のいずれにも一切使わない。
2. 時間学習則と `compile_model` の制約
   - `MinGRUTrace`（`use_trace=True`）は保留とし、チャンク長 $L = 16$ の `linear_scan` / `MinGRU.scan`（画像間で厳密リセット）のみを用いる。
   - `PC-ALM` は `compile_model=False` で実行する（Linux Python 3.14t 環境で Triton / Inductor が並列ワーカースレッド上の GIL を再有効化する速度低下を回避するため）。BP 腕は `compile_model=True` を用いる。
3. 3 段・5 ノード構成と段間 credit 遮断
   - `VAENode -> [PAEncoderNode ⇄ PAPredictorNode] -> [WorldModelNode ⇄ ActionPredictorNode]` の 5 ノード構成を維持する。
   - 段 1→2 および段 2→3 の出力（$y_t = \mu_t.\mathrm{detach}()$, $E_t = H_t.\mathrm{detach}()$）は厳密な単方向ポートとし、段間 credit は一切流さない。`PC-ALM` 実行は `mujou.run_manually` を使う。
4. 最適化と精度
   - `torch.optim` は一切 import しない（`torch._dynamo` 経由の GIL 再有効化を防ぐため）。`mujou.pc.optim` と `exp.lib.optim`（`RMSProp`, `ScaledLR`, `TimeScaled`, `StepAdamW`）のみを使う。
   - 学習時は時定数 `RMSProp`（$\tau = 10^5\text{ s}, \tau_v = 300\text{ s}$）+ $\mu$P `ScaledLR` + `TimeScaled` を使う。
   - 学習精度は `bf16`（ELBO・PC-ALM 状態 $(r, \lambda)$・Optimizer 更新は FP32 保持）。
   - データ読み込み・モデル構築・`compile_model=False` 評価を通じて Python 3.14t の `sys._is_gil_enabled() == False` を維持する。
5. 非過学習 `eval.py` プロトコルとメモリ上限
   - `evaluate_checkpoint` における `min(256, ...)` / `min(64, ...)` の上限を撤廃し、`posthoc_train_clips = 800`, `posthoc_eval_clips = 100` を既定とする。
   - `DIV2K_train_HR` 800 枚を画像 ID 単位で `720 / 80`（`EVAL_SEED + 30`）に分割してから各深さ $t$ のプローブを展開する。標準化の平均・標準偏差 $(\mu, \sigma)$ も内部 train 720 枚のみから算出する。
   - `SceneDecoder` は `exp.lib.optim.StepAdamW`（`lr = 3e-4`, `weight_decay = 1e-2`, `cosine` 減衰, `clip = 1.0`, 既定 `3000` ステップ）で学習し、内部 val 80 枚の MSE が改善するたびにパラメータを `detach().clone()` で退避して最良重みを復元する。
   - `SceneRidge` は内部 train 720 枚からチャンク分割で $X_{\text{aug}}^\top X_{\text{aug}}$ と $X_{\text{aug}}^\top Y$（`float64`）を集計し、$\alpha \in \{10^{-3}, \dots, 10^4\}$（切片は無罰則）を内部 val 80 枚で選んだうえで全 800 枚で再学習する。
   - `1280×720` の `float32` ワープ中間テンソルがホスト RAM を圧迫しないよう、`_warp_glimpses` 内でバッチサイズ $\le 32$ 枚ごとにスライスしてワープする（ピーク中間メモリ $\le 32 \times 3 \times 720 \times 1280 \times 4\text{ B} \approx 354\text{ MB}$）。
6. リポジトリ隔離
   - `mujou/` submodule は変更しない（`just mujou-status` 通過必須）。`exp/saccade/` から `exp.vision` を import しない。既存の S0〜S3 設定・テスト・`report.html` の後方互換性を維持する。

---

## 4. データ仕様と中心窩ジオメトリの導出

### 4.1 `DIV2K` 統一キャンバス（`1280×720`）とロスレス `u8` mmap

`std-00` ホスト上の `/nas/datasets/div2k` にある元画像は以下の仕様を持つ。

- `DIV2K_train_HR`: `800` 枚の RGB PNG（`0001.png`–`0800.png`、横長 713 枚・縦長 87 枚、`W = 1116..2040`, `H = 648..2040`）。
- `DIV2K_valid_HR`: `100` 枚の RGB PNG（`0801.png`–`0900.png`、横長 90 枚・縦長 10 枚、`W = 1356..2040`, `H = 816..2040`）。

縦横比の歪みをなくし、かつ全 900 枚のテンソル形状を `1280×720` に揃えるため、前処理スクリプト `exp/saccade/prep_div2k.py`（ホスト Python 3.12 互換、標準ライブラリ + `PIL` + `numpy` のみ）で以下を実行する。

1. 各 PNG を `"RGB"` へ変換する。
2. 等倍縮小率 `scale = min(1280.0 / src_w, 720.0 / src_h)` を計算する（全 DIV2K HR 画像で `scale < 1.0`）。
3. 縮小後サイズ `new_w = max(1, min(1280, round(src_w * scale)))`, `new_h = max(1, min(720, round(src_h * scale)))` へ `Image.Resampling.LANCZOS` で縮小する。
4. 黒背景 `(720, 1280, 3)` `uint8` キャンバスの中央（`pad_x = (1280 - new_w) // 2`, `pad_y = (720 - new_h) // 2`）に配置し、`(3, 720, 1280)` C-contiguous `uint8` として書き出す。

`torchvision.io.decode_jpeg` による GIL 再有効化と動画コーデックの色度劣化を避けるため、保存形式には既存の `U8Writer` / `U8Reader` 互換の非圧縮バイナリ（`frames.u8` + `sha256` 付き `index.json`）を採用する。

- `train`（800 枚）: $800 \times 3 \times 720 \times 1280 = 2{,}211{,}840{,}000\text{ B} \approx 2.06\text{ GiB}$
- `valid`（100 枚）: $100 \times 3 \times 720 \times 1280 = 276{,}480{,}000\text{ B} \approx 0.26\text{ GiB}$
- 合計容量: `2.32 GiB`（`2.49 GB`）

`torch.from_file(..., shared=False, dtype=torch.uint8)` によるゼロコピー mmap により、$O(1)$ のランダムシーク・ロスレス供給・Python 3.14t での `GIL=off` を同時に満たす。データバージョン名は `index.json` の SHA-256 先頭 12 桁を用いて `div2k-720p-<hash12>` とし、全 5 ホスト（`std-00..03`, `mini-00`）のローカル NVMe（`/data/geson/mujou-exp/.fleet/data/`）へ配布して `sha256` を検証する。

### 4.2 `1280×720` 向け中心窩ジオメトリの校正

`1280×720` は Walking Tours `854×480` のちょうど $1.5$ 倍の空間スケールであり、元画像の半対角線長は $\frac{1}{2}\sqrt{1280^2 + 720^2} \approx 734.3\text{ px}$ である。出力グリンプス寸法 `out_size = 128×128` における出力半対角線長は $\rho_{\text{out}} = \frac{\sqrt{2}}{2} \cdot 127 \approx 89.80\text{ px}$ となる。`filling` モード（$0 \le r < \rho_{\text{out}} < R$ かつ $G(R) = \rho_{\text{out}}$）のもとで、以下の通り校正する。

- 保持半径 `retention_radius` = `32.0` px: 1:1 保持円板の直径は $64\text{ px}$（幅 $1280$ の $5.0\%$、高さ $720$ の $8.9\%$）であり、面積 $\pi \cdot 32^2 \approx 3{,}217\text{ px}^2$ は $128\times 128$ 出力画素の $19.6\%$ を占める。$480\text{ p}$ の $r = 28.0\text{ px}$（対高さ比 $5.8\%$）よりやや広い中央高精細域を確保し、DIV2K の細部テクスチャを捉える。
- カットオフ半径 `cutoff_radius` = `720.0` px: 元画像の半対角線 $734.3\text{ px}$ より小さく $0 \le r < \rho_{\text{out}} < R$ を満たしつつ、画面中央 $a_t = (0, 0)$ からの注視時に `1280×720` 画面のほぼ全域を周辺圧縮で収容する。
- 減衰率 $\beta$: `ExponentialFoveation.filling(32.0, 720.0, 89.80)` により閉形式 $G(720) = r + \frac{1 - e^{-\beta(R-r)}}{\beta} = \rho_{\text{out}}$ を二分法で解くと、**$\beta \approx 0.01725\text{ px}^{-1}$** が一意に求まる。
- 行動座標: $a_t = (x_t, y_t) \in [-1, 1]^2$ を `action_to_focus(a_t, (1280, 720))` で $[0, 1279] \times [0, 719]$ へ写像する。縦長画像の上下・左右の黒余白も統一キャンバスの座標系として `fovea.py`・`policies.py`・`SceneDecoder` の間で整合させる。

### 4.3 静止画エピソード供給と予算設計（`K = 32`, `L = 16`, 15 epochs）

- ストリーム仕様: `data.source = "div2k"`, `static_steps = 32`（`K = 32`）, `chunk_size = 16`（`L = 16`）, `s_max = 64`, `time.frame = 0.1 s`（`dt_chunk = 1.6 s`）。
- 厳密な画像間リセット: `DIV2K_train_HR` の各画像を $K = 32$ ステップ（連続 2 チャンク）静止保持する。ステップ $0$ では `reset = True`, `seg_id` インクリメント, FIFO `_ring` クリア, `policy.reset(policy_gen)`, `query_valid = False`（自己コピー漏れ防止）とする。ステップ $1..31$ では `reset = False`, `delta_t = 0`, `query_valid = True` とし、同一画像セグメント内のみの過去/未来混合クエリを学習する。1 エポックは決定的順序（`0..799`）で全 800 枚を 1 周する。
- 時間・予算換算
  - `1 epoch` = $800 \times 32 = 25{,}600$ ステップ = $1{,}600$ チャンク = `2,560.0 s`
  - 標準 run 時間: `duration = 38,400.0 s`（15 epochs = $24{,}000$ チャンク = $384{,}000$ フレーム）
  - 評価・保存周期: `every = 3,840.0 s`（`DIV2K_valid_HR` 全 100 枚 $\times 16$ クエリのオンライン評価を計 10 回）、`ckpt_every = 19,200.0 s`（中間・最終の 2 回）、`resume_every = 3,840.0 s`、`viz_every = 19,200.0 s`、`log_every = 32.0 s`。
  - 最終 posthoc: `posthoc_final = true`, `posthoc_steps = 3000`, `posthoc_batch = 64`, `posthoc_train_clips = 800`, `posthoc_eval_clips = 100`。
  - D1〜D3 の `duration` を `38,400.0 s` で統一することで、D1 の `SpatialSlotMinGRU` `uniform`（seed 0）を D2 の seed 0 兼凍結参照 VAE、および D3 の BP 基準としてそのまま再利用できる。

---

## 5. `SpatialSlotMinGRU` の設計と数式定式化

単一ベクトル $d = 512$ での空間上書きを抑えつつ、厳密な $O(1)$ 再帰状態サイズ、リセット対応 `linear_scan`、5 ノード `PC-ALM` との float64 `< 1e-10` 完全等価性を両立するため、`SpatialSlotMinGRU` を導入する。

### 5.1 空間メモリスロット配置とガウス書き込み重み

行動空間 $[-1, 1]^2$ を $G_h \times G_w$（既定 $4 \times 4$、計 $M = 16$ スロット）の格子に分割し、スロット $m$（行 $i \in \{0..G_h-1\}$、列 $j \in \{0..G_w-1\}$）の中心座標 $p_m = (c_{x,j}, c_{y,i}) \in [-1, 1]^2$ を次式で固定する（$4 \times 4$ のとき $\{-0.75, -0.25, +0.25, +0.75\}^2$、格子間隔 $0.5$）。

$$c_{x,j} = -1 + \frac{2j + 1}{G_w}, \qquad c_{y,i} = -1 + \frac{2i + 1}{G_h}$$

時刻 $t$ の注視点 $a_{b,t} \in [-1, 1]^2$ と帯域幅 $\sigma > 0$（既定 `wm_slot_sigma = 0.4`）に対し、スロット $m$ への**非正規化ガウス書き込み重み** $w_{b,t,m}(a_{b,t}) \in (0, 1]$ を次式で定義する。

$$w_{b,t,m}(a_{b,t}) = \exp\!\left(-\frac{\|a_{b,t} - p_m\|_2^2}{2\sigma^2}\right)$$

総和 1 の softmax にせず $(0, 1]$ のままゲートへ乗じるのは、注視点から遠いスロットの更新ゲート $g_{t,m}$ を $0$ 付近に抑え、既知領域の記憶を保持するためである。実際、$\sigma = 0.4$ のとき距離 $d = 0$ で $w_m = 1.0$、隣接セル（$d = 0.5$）で $0.458$、2 セル先（$d = 1.0$）で $0.044$、対角端（$d = 1.5$）で $< 10^{-3}$ となり、遠方スロットでは $g_{t,m} \approx 0 \implies s_{t,m} \approx s_{t-1,m}$ となって過去の記憶が保たれる。

### 5.2 相対ルーティングとスロット別入力生成

1. 共通入口圧縮: `entry_conv: Conv2d(d_in_pa, 128, kernel_size=2, stride=2)` による `compress_entry` で $u_t \in \mathbb{R}^{B \times T \times d_{\text{entry}}}$（$d_{\text{entry}} = 128 \cdot 16 + 2 = 2050$）を得て、共通射影 `entry_fc: Linear(d_entry, d_hidden)`（既定 `wm_entry_hidden = 512`）に通す。

$$u_{\text{hid}} = \mathrm{GELU}(\mathrm{entry\_fc}(u_t)) \in \mathbb{R}^{B \times T \times d_{\text{hidden}}}$$

2. 注視-スロット相対位置による入力分岐: スロット $m$ ごとに相対位置 $\Delta p_{b,t,m} = a_{b,t} - p_m \in \mathbb{R}^2$ を算出し、$[u_{\text{hid}}, \Delta p_{b,t,m}, p_m] \in \mathbb{R}^{d_{\text{hidden}} + 4}$ を連結して各スロット入力 $z_{\text{in}} \in \mathbb{R}^{B \times T \times M \times d_{\text{slot}}}$（既定 `wm_d_slot = 64`）へ射影する。

$$z_{\text{in}, b,t,m} = \mathrm{GELU}\!\left(\mathrm{slot\_mix}\big([u_{\text{hid}, b,t}, \, a_{b,t} - p_m, \, p_m]\big)\right) + e^{\text{slot}}_m$$

ここで $e^{\text{slot}} \in \mathbb{R}^{1 \times 1 \times M \times d_{\text{slot}}}$ は `trunc_normal_(std=INIT_STD)` で初期化する学習可能スロット埋め込みである。相対位置 $a_t - p_m$ が非線形射影 $\mathrm{GELU}(\mathrm{slot\_mix}(\cdot))$ を通ることで、各スロットは中心窩グリンプスのうち自身の担当領域 $p_m$ に対応する特徴を選択的に抽出できる。

### 5.3 リセット対応・スロット別残差 minGRU スキャン（$O(1)$ 状態）

状態タプルは全 $L_{\text{wm}} = 4$ 層それぞれで固定形状 $S_l \in \mathbb{R}^{B \times M \times d_{\text{slot}}}$ を持ち、系列長 $T$ に対し厳密に $O(1)$ のメモリ量となる。既定の $M = 16, d_{\text{slot}} = 64$ では平坦化後の表現次元は $d_{\text{belief}} = M \cdot d_{\text{slot}} = 1024$ となる。$z_{\text{in}}$ を $(B, M, T, d_{\text{slot}})$、$w$ を $(B, M, T, 1)$ へ転置し、`resets[:, None, :, None]` をブロードキャストして各層を並列プレフィックススキャンする。

- 第 0 層（`first: MinGRU(d_slot, d_slot)`）

$$g_0 = w \odot \sigma(\mathrm{first.gate}(z_{\text{in}})), \qquad c_0 = \mathrm{first.candidate}(z_{\text{in}})$$

$$a_0 = \begin{cases} 0 & \text{if } \mathrm{reset}_{b,t} \\ 1 - g_0 & \text{otherwise} \end{cases}, \qquad y = \mathrm{linear\_scan}(a_0, \, g_0 \odot c_0, \, S_0)$$

- 残差層 $l = 1 \dots L_{\text{wm}} - 1$（`rest[l-1]: ResidualMinGRU(d_slot)`）

$$z_l = \mathrm{GELU}(y), \qquad g_l = w \odot \sigma(\mathrm{cell}_l.\mathrm{gate}(z_l)), \qquad c_l = \mathrm{cell}_l.\mathrm{candidate}(z_l)$$

$$a_l = \begin{cases} 0 & \text{if } \mathrm{reset}_{b,t} \\ 1 - g_l & \text{otherwise} \end{cases}, \qquad h_l = \mathrm{linear\_scan}(a_l, \, g_l \odot c_l, \, S_l), \qquad y \leftarrow y + h_l$$

出力 $y \in \mathbb{R}^{B \times M \times T \times d_{\text{slot}}}$ を $(B, T, M, d_{\text{slot}})$ へ転置してから平坦化し、`b_seq: (B, T, d_belief)` とする。逐次実行 `step_forward(step_in, states, reset=None)` でも、`ResidualMinGRU.forward`（$w_t$ を含まない）を直接呼ばずに $g_l = w_t \odot \sigma(\mathrm{cell}_l.\mathrm{gate}(z_l))$ を明示計算することで、`float64` において `scan` と `< 1e-12` で一致する。

### 5.4 `ActionPredictor` の 1 対 1 スロット接続と $\mu$P スケーリング

- 1 対 1 スロット整合: `ActionPredictor` に `mem_grid` と `slot_dim` を設け、`slot_dim = 64` の場合は `d_belief == M * slot_dim` を検証したうえで `mem_proj: Linear(slot_dim, width)`（$64 \to 256$）を用いる。`forward(b, a_q, delta_t)` 内で `b.reshape(N, M, slot_dim)` を `mem_proj` に通して `mem_pos` を加えることで、スロット $m$ と Cross-Attention の第 $m$ メモリトークンが空間位置を含め 1 対 1 に対応する。同時に外部入出力 `b: (N, d_belief)` は従来の 2 次元テンソル規約を保つため、`WMActivity`・`_HistoryRing`・`ActionPredictorNode`・`BPState` の通信契約を変更せずに済む。
- $\mu$P 学習率スケーリング（`exp/saccade/optim.py`）: 基準幅 `_SLOT_BASE_WIDTH = 64`、`_WM_BASE_WIDTH = 256` とし、各パラメータに以下を割り当てる（`mup_mults` で 100% カバーを検証）。
  - `entry_conv`, `entry_fc`（`weight`, `bias`）: `1.0`
  - `slot_mix.weight`: `1.0 / (d_hidden / _WM_BASE_WIDTH)`（`d_hidden = 512` のとき `0.5`） / `slot_mix.bias`, `slot_emb`: `1.0`
  - `first`, `rest` 各 `MinGRU(d_slot, d_slot)`: `gate.weight`, `candidate.weight` に `1.0 / (d_slot / _SLOT_BASE_WIDTH)`、バイアスに `1.0`
  - `ActionPredictor`（`slot_dim is not None`）: `mem_proj.weight` に `1.0 / (slot_dim / _SLOT_BASE_WIDTH)`、`mem_proj.bias` に `1.0`、初期化標準偏差は `INIT_STD * ((slot_dim / _SLOT_BASE_WIDTH) ** -0.5)`

---

## 6. 事前登録仮説（`H_D1` 〜 `H_D5`）と反証・合格基準

実験実行前に、以下の 5 つの仮説と定量的な判定基準を登録する。最終判定は学習・モデル選択・デコーダ早期終了・Ridge $\alpha$ 選択から完全に隔離した held-out `DIV2K_valid_HR`（`100` 枚）で行う。

### `H_D1`（Goal A: 空間スロット記憶と非過学習評価による大域シーン復元の達成）
- 仮説: `SpatialSlotMinGRU` と非過学習 `eval.py`（全 `800` 枚の `720/80` 内部分割 + `StepAdamW` wd=`1e-2` 早期終了 + `SceneRidge`）を組み合わせることで、S1〜S3 で解消できなかった `scene_val_rel > 1.0` を改善し、`scene_val_rel < 1.0` を達成する。
- 合格基準: held-out `DIV2K_valid_HR` において `SpatialSlotMinGRU` が `scene_val_rel < 1.0` と `scene_lin_val_rel < 1.0` の両方を達成し、かつ同条件（`uniform`, `38,400 s`）の単一ベクトル `StatefulMinGRUStack` と `CausalWindowViT` を `scene_val_rel`・`scene_lin_val_rel` で上回る（目視確認でも元画像の主要配置・色彩・明暗構造が再現される）。
- 反証条件: `SpatialSlotMinGRU` の最良腕でも `scene_val_rel >= 1.0` かつ `scene_lin_val_rel >= 1.0` にとどまる、または `StatefulMinGRUStack` を上回らない場合は仮説 `H_D1` を棄却する。

### `H_D2`（Goal B-1: 層 1 行動条件付き予測と文脈ステップ $t \in \{1, 2, 4, 8, 16, 32\}$ に伴う改善）
- 仮説: 空間スロット記憶はサッカード回数が増えるほど未観測領域の曖昧さを減らすため、S1 で平坦だった文脈統合曲線が明確な右肩下がりを示す。
- 合格基準: 層 1 `val_rel` が 3 対照（`init`, `no_action`, `copy`）を有意に下回り、かつ層 2a の $t \in \{1, 2, 4, 8, 16, 32\}$ において `val_rel(t)`・`scene_val_rel(t)`・`scene_lin_val_rel(t)` が $t$ の増加とともに改善し、`t = 32` が `t = 1` を明確に下回る（単調減少または顕著な改善傾向）。
- 反証条件: 行動条件付き予測が `no_action` を下回らない、または `t = 32` と `t = 1` の差が S1 と同様の平坦水準（`< 0.01`）にとどまる場合は、文脈統合が機能していないと判定して仮説 `H_D2` を棄却する。

### `H_D3`（Goal B-2: 静止画 DIV2K 720p における 4 走査ポリシーの序列と 3-seed 再現性）
- 仮説: 静止画（$K = 32$）では空間網羅効率と偏りの小ささがスロット記憶の充実とポリシー非依存の予測精度を左右するため、広域均等走査である `r2` と `uniform` が `roomba` および局所停留の強い `fixation_saccade` を `scene_val_rel`・`scene_lin_val_rel`・`ref_fixed_val_rel` で上回る。また上位 3 ポリシーの順位は 3 seed で再現する。
- 合格基準: 上位 3 ポリシー × 3 seed（計 9 本）の `mean ± std` で `r2`・`uniform` と他ポリシー間の順位が seed をまたいで再現し、最良群が `scene_val_rel < 1.0`・`scene_lin_val_rel < 1.0` を満たす。なお、S1 のように own-policy `val_rel` では `fixation_saccade` が低く出る可能性があるため、ポリシー非依存指標（`ref_fixed_val_rel`, `scene_val_rel`, `scene_lin_val_rel`）と own-policy `val_rel` を分離して判定する。
- 反証条件: 3 seed 間で上位ポリシーの序列がばらつき（`mean ± std` が重なり逆転）、網羅効率と大域表現の相関が確認できない場合は仮説 `H_D3` を棄却する。

### `H_D4`（Goal B-3: 第 2 段 PA 特徴量抽出の有効性、`use_pa` vs `no_pa`）
- 仮説: `SpatialSlotMinGRU` を用いた静止画 `DIV2K` 上でも、第 2 段 PA による空間特徴 $E_t$ を渡す構成（`use_pa=True`）は、第 1 段 VAE 潜在 $y_t$ を直接渡す構成（`use_pa=False`）より表現の質が高い。
- 合格基準: `uniform`（seed 0, `38,400 s`）の直接比較で、`use_pa=True` が `no_pa` を `ref_fixed_val_rel`・`glimpse_val_rel`・`scene_val_rel` の主要指標で上回り、目視のグリンプス再構成も鮮明である。
- 反証条件: `no_pa` が `ref_fixed_val_rel` と `scene_val_rel` の両方で `use_pa=True` と同等以上になる場合は、720p 静止画での PA の寄与について仮説 `H_D4` を棄却する。

### `H_D5`（Goal C: `SpatialSlotMinGRU` を含む 5 ノード局所 `PC-ALM` の等価性と非崩壊）
- 仮説: `SpatialSlotMinGRU` とスロット対応 `ActionPredictor` を組み込んだ 5 ノード局所 `PC-ALM`（`mujou.run_manually`, `compile_model=False`）は、単体・GPU 本学習の両方で BP と等価に学習できる。
- 合格基準は次の 2 点とする。
  1. float64 単体テストにおいて 5 ノード `SaccadePC` が `bp_chunk_step` と `< 1e-10` で一致する（`L=4`, `L=1`, チャンク内リセット, `N_valid=0`, `RMSProp`/`AdamW`, `pa`/`no_pa`）。
  2. フル GPU `DIV2K` 学習（`38,400 s`, seed 0）で `uniform`・`r2`（およびこれらと異なる場合は最良ポリシー）のすべてが同一 seed-0 BP に対し held-out `DIV2K_valid_HR` 上で `|Δ val_rel| < 0.05` かつ `scene_val_rel < 1.0` を達成し、全段で崩壊がない（`used > 0`, `pa_val_rel < 1.0`, `wm_rank > 1`）。
- 反証条件: float64 一致が `>= 1e-10`、または GPU 学習で `|Δ val_rel| >= 0.05` となるか表現崩壊が生じた場合は、仮説 `H_D5` を棄却し、原因（`bf16` 感度・`learn_interval`・局所スケーリング）を調査する。

---

## 7. Stage D0〜D3 実行計画と失敗時の切り分け

### 7.1 ステージ別実行計画

| Stage | 目的 | 実行内容と本数 | 次へ進む基準（合格条件） |
| --- | --- | --- | --- |
| **Stage D0** | DIV2K 720p 準備、5 ホスト配布、I/O・`GIL=off` 検証、Canary | 1. `std-00` ホストで `prep_div2k.py` を実行し NAS へ書き出し<br>2. 5 ホスト（`std-00..03`, `mini-00`）のローカル NVMe へ配布し `sha256` 検証<br>3. コンテナ内で `U8FrameSource` 1/6-worker I/O と `_is_gil_enabled() == False` を計測<br>4. Canary（`+experiment=div2k_s1`, `320.0 s`, 必要に応じ `div2k_pc` スモークも実施） | 全 5 ホストで `sha256` 一致、`GIL=off` 確認、Canary が `completed` で終了し全指標が有限で `scene_val_rel` / `scene_lin_val_rel` / PNG 出力が正常に生成されること |
| **Stage D1** | 構造比較（`SpatialSlotMinGRU` vs `StatefulMinGRUStack` vs `CausalWindowViT`）と 4 ポリシー比較（BP, seed 0, `38,400 s`） | バッチ `div2k-d1-v1`（計 6 本）:<br>- `SpatialSlotMinGRU` × `uniform`, `r2`, `roomba`, `fixation_saccade`（4 本）<br>- 対照 `StatefulMinGRUStack`（`model.backbone=mingru`, `uniform`, 1 本）<br>- 対照 `CausalWindowViT`（`model.backbone=window_vit`, `uniform`, 1 本）<br>（※ `SpatialSlotMinGRU` `uniform` seed 0 を D2 の seed 0 兼凍結参照 VAE、D3 の BP 基準に再利用） | 全腕 `used > 0`, `pa_val_rel < 1.0`, `wm_rank > 1`、層 1 が 3 対照を上回り、`SpatialSlotMinGRU` で `scene_val_rel < 1.0` & `scene_lin_val_rel < 1.0`、層 2a の $t=1..32$ 改善、全画像 PNG 目視確認 |
| **Stage D2** | 3-seed 再現性検証 + `no_pa` アブレーション + 凍結参照 VAE 評価 | バッチ `div2k-d2-v1`（`SpatialSlotMinGRU`, `38,400 s`, 計 7 本新規）:<br>- 上位 3 ポリシー（基本 `uniform`, `r2`, `fixation_saccade`。D1 で `roomba` が上位 3 位に入れば差し替え）× `seeds=1,2`（6 本 + D1 `seed=0` で計 9 本）<br>- `no_pa` 対照（`model.use_pa=false`, `uniform`, `seed=0`, 1 本）<br>- 全腕に対し `--ref-vae <D1_uniform_s0_ckpt>` で posthoc 再評価し共通分母の `ref_fixed_val_rel` を確定 | 3 seed の `mean ± std` でポリシー順位が再現し、`use_pa=True` が `no_pa` を `ref_fixed_val_rel`・`glimpse_val_rel`・`scene_val_rel` で上回ること |
| **Stage D3** | 5 ノード局所 `PC-ALM`（`compile_model=False`）実測検証 | バッチ `div2k-d3-v1`（`+experiment=div2k_pc`, `38,400 s`, `seed=0`）:<br>- `SpatialSlotMinGRU` × `uniform`, `r2`（および D1/D2 最良ポリシーがこれらと異なる場合はそれを追加、計 2〜3 本） | 対応 BP（seed 0）と `|Δ val_rel| < 0.05`、`scene_val_rel < 1.0`、全段崩壊なし（`used > 0`, `pa_val_rel < 1.0`, `wm_rank > 1`） |

### 7.2 失敗時の切り分けと対処方針

いずれの場合も `DIV2K_valid_HR` を探索・調整に使わず、単体テスト・学習ログ・`DIV2K_train_HR` 内部 `720/80` 指標のみで原因を切り分ける。

1. `SpatialSlotMinGRU` でも `scene_val_rel >= 1.0` となる場合
   - まず `scene_lin_val_rel` と `scene_val_rel_internal`（`720/80` 内部 val）を見比べる。`scene_lin_val_rel < 1.0` なのに `scene_val_rel >= 1.0` なら `SceneDecoder` の過学習・学習設定が原因であり、`posthoc_weight_decay` の引き上げや `SceneRidge` の主指標化で切り分ける。
   - 逆に `scene_lin_val_rel >= 1.0` のままなら、世界モデル側に大域情報が残っていない。`wm_rank`、`val_rel_t32 - val_rel_t1`、`pa_val_rel` を点検し、`entry_fc`（$2050 \to 512$）の圧縮・`wm_slot_sigma`（`0.4` が広すぎて上書きが起きているか、狭すぎて周辺情報が届かないか）・15 epochs の学習長不足を切り分ける。
2. 層 1 で `val_rel >= no_action`、または層 2a で `val_rel(t)` が `t = 1..32` で下がらない場合
   - `ActionPredictor` の `mem_proj` の $\mu$P スケーリング（`slot_dim` 基準幅）と、`slot_mix` における相対座標 $a_t - p_m$ の勾配の流れを確認する。
3. `PC-ALM`（`compile_model=False`）で `|Δ val_rel| >= 0.05` または崩壊が起きる場合
   - 実 config 形状で `SaccadePC` vs `bp_chunk_step` の `float64` `< 1e-10` 一致が保たれているかを即座に再検証したうえで、`bf16` 下での `SpatialSlotMinGRU` ゲート積 $w \odot \sigma(\cdot)$ の丸め誤差、または `time.learn_interval` の設定を切り分ける。
4. I/O 速度低下や `GIL=off` 違反が検出された場合
   - 該当ホストの Python 実行環境（`3.14t`）、`torch.optim` の誤 import の有無、ローカル NVMe `/data/geson/mujou-exp/.fleet/data/` への配置（NAS 直接読みになっていないか）を点検する。
