# saccade: 中心窩センサーと厳密因果ストリームによる視覚行動世界モデル

2026-12-04 計画起草（2026-12-06 改訂: 第 2 段 PA・5 ノード構成・7 項目確定反映）。進行中の `exp/vision`（VAE → PA 連続ストリーム）から独立した実験パッケージ `exp/saccade/` として、`main` から分岐したブランチ `exp/2026-12-06/saccade-policies` 上で設計・実装を進める。

## 0. 背景と統合する 3 つの資産

本実験は、以下の 3 つの設計・成果を 1 つの一貫した枠組みへ統合する。

| 資産 | 引き継ぐ本質 | 本実験での役割 |
| --- | --- | --- |
| [focus-resize](https://github.com/Geson-anko/focus-resize) | 注視点 $P=(x,y)$ 周辺半径 $r$ を 1:1 保持し、外側を指数減衰 $d\rho/dd = e^{-\beta(d-r)}$（$C^1$ 連続）で圧縮・半径 $R$ でカットする中心窩ワープ。閉形式の順逆写像 $G(d) \leftrightarrow f(\rho)$（往復誤差 $\sim 10^{-13}$） | 高解像度映像（480p: 854×480）を常に小さな固定予算 $s' \times s'$（既定 128×128）へ落としつつ、中心の 1:1 細部と周辺の大域文脈を 1 枚の観測に同居させるセンサー |
| [saccade-world-model-exp](https://github.com/Geson-anko/saccade-world-model-exp) | 行動・観測系列 $(a_1, o_1, \dots, a_t, o_t)$ から次行動 $a_{t+1}$ の観測潜在を予測し、固定長内部状態（belief $b_t$）にシーン全体の表現を統合する定式化。評価専用の detached デコーダと「文脈枚数 vs 予測誤差曲線」 | 視覚行動世界モデルの課題設計と 2 層の評価軸（層 1: 行動条件付き予測、層 2: 大域 belief 復元） |
| `exp/vision`（`v2s4`〜`v2s6`・`pa_stream.py`） | (1) 局所 ELBO のみ・上流 credit ゼロの第 1 段 VAE による高周波抑圧と表現崩壊防止（SIGReg / EMA なし）、(2) `HybridNorm` + 薄い予測器 + `bf16` + `torch.compile`、(3) 未来参照ゼロの厳密因果 FIFO ストリームと連続チャンク `c` の等価性、(4) ステップ数非依存の時定数 `RMSProp` / `AdamW` + μP `ScaledLR` + `TimeScaled`、(5) `exp/vision` で実証された 3 ノード局所・非同期 `PC-ALM`（`mujou.run_manually`） | ストリーム学習の最適化基盤・表現崩壊しない 3 段（`VAE -> PA -> 世界モデル`）5 ノード局所 `PC-ALM` 構成への拡張・`mujou.pc` による厳密局所学習 |

### `saccade-world-model-exp` からの主な進化点

1. **矩形クロップから中心窩センサー（`focus-resize`）へ**: 単純切り出しでは注視点外の文脈が完全に消えるが、`focus-resize` の `filling` モードなら 1 枚の 128×128 観測の中に中心 1:1 の細部と周辺文脈が滑らかに共存する。
2. **SIGReg 同時学習から 3 段・5 ノード `VAE -> PA -> 世界モデル` へ**: `exp/vision`（`v2s2`〜`v2s6`）で実証された通り、第 1 段 VAE を局所 ELBO のみで独立学習（下流からの credit ゼロ）、第 2 段 PA で空間特徴 $E_t$ を抽出し（第 3 段からの credit ゼロ）、第 3 段で行動条件付き予測を行う 3 段構成は、表現崩壊・SIGReg のハイパラ調整・EMA の時間追従を不要にし、かつ `VAENode -> [PAEncoderNode ⇄ PAPredictorNode] -> [WorldModelNode ⇄ ActionPredictorNode]` の 5 ノード局所 `PC-ALM` と完全に整合する。
3. **静止画エピソードから連続動画ストリームへ**: Walking Tours（854×480、10 本・約 48,000 秒）の上で、まずは準静的フレームで空間統合を切り分けた上で、カメラ／世界の時間変化と自分の眼球運動が同時に走る厳密因果オンラインストリームへ進む。

---

## 1. 中心的な問いと仮説（事前登録）

**中心的な問い**:
高解像度の連続映像（854×480）を、常に小さな固定サイズ（128×128）の中心窩観測 $o_t$ の系列だけで受け取りながら、厳密因果の単一ストリーム上で 3 段・5 ノードの行動条件付き世界モデルを局所・非同期な `PC-ALM`（`mujou.pc`）で同時学習できるか。また、複数回のサッカードを統合した内部表現（belief $b_t$ / 因果窓表現 $h_t$）は、未注視領域の細部とシーン全体の構造を保持できるか。

- **H1（行動条件付き潜在予測の成立 — 層 1）**: 行動 $a_q$ を条件にした次グリンプス PA 特徴予測 $\hat{E}_q$（および第 1 段 VAE 潜在 $y_q$ への固定ターゲット交差予測）は、未学習モデル `init`・行動を隠した盲目予測（$a_q$ なし）・直前観測コピー `copy` のすべてを held-out `Zurich` 上で有意に上回る。
- **H2（文脈統合と大域 belief の完備性 — 層 2）**: 同一場面でのグリンプス数 $t$ を $1 \to 2 \to 4 \to 8 \to 16 \to 32$ と増やすにつれ、未観測注視点 $a_q$ に対する潜在予測誤差が単調に低下し、評価専用の detached デコーダで内部状態 $b_t$ 単体から元フレーム全体を再構成した際の誤差も $t$ とともに低下する。
- **H3（時間変化と眼球運動の分離）**: 連続動画ストリーム（10 fps、フレームを止めない）上で学習したモデルは、同一フレーム内の別注視点予測（純空間）と、同一注視点の未来予測（純時間）と、両方が同時に動く予測のすべてで対照を上回る。
- **H4（第 2 段 PA 特徴量抽出の有効性）**: 第 1 段 VAE の潜在 $y_t$ を直接第 3 段へ入れる構成（`no_pa`）に比べ、第 2 段 PA を同時学習して抽出した空間特徴 $E_t \in \mathbb{R}^{64 \times 384}$ を渡す構成は、行動条件付き潜在予測・固定ターゲット交差予測・全体復元（層 2b）で上回る。
- **H5（5 ノード局所 `PC-ALM` と時定数ストリームの整合性）**: `VAENode -> [PAEncoderNode ⇄ PAPredictorNode] -> [WorldModelNode ⇄ ActionPredictorNode]` の 5 ノード局所 `PC-ALM`（`mujou.run_manually`）は、単体テスト（float64）で BP と機械精度（$< 10^{-10}$）で一致し、時定数 `RMSProp`（および S1 校正対照 `AdamW`）+ μP `ScaledLR` + `TimeScaled` による連続ストリーム学習でも BP と同等の性能（`val_rel` 差 $< 0.05$）を達成する。

---

## 2. センサーとデータ設計

### 2.1 データソース（確定：480p から供給）

- **Walking Tours 16:9 ワイド（全 10 本を `854×480` に統一、10 fps、1 フレーム / ステップ = 0.1 s、held-out = `Zurich`）**から直接供給する（128×128 縮小版からのプロトタイプは挟まない）。既存 `exp/lib/tours/manifest.json` の 10 本（学習 9 本で約 48,000 秒、`Zurich` 約 3,900 秒）のうち、`640×360` の `Wildlife` も `854×480` へ bicubic リサイズして統一する。
- 480p 全フレームを非圧縮 u8 で置くと約 637 GB となり一部ホストのローカル容量を超えるため、S0 で (a) 既存 mp4 からのオンザフライ decode（`ffmpeg` パイプ）、(b) 10 fps 事前トランスコード mp4、(c) シャード JPEG-Pack の I/O 速度・容量・厳密シークを計測し、480p 供給の具体的フォーマットを確定する。

### 2.2 中心窩観測（確定：`focus-resize` 実装を持ち込み、行動は 2 次元から開始）

フレーム $I_t \in [0, 1]^{3 \times H \times W}$ に対し、行動 $a_t$ で固定サイズ $o_t \in [0, 1]^{3 \times s' \times s'}$（既定 $s' = 128$、出力半対角線 $\rho_{\text{out}} = \frac{\sqrt{2}}{2} s' \approx 90.51$）を得る。

- **基本行動空間（S1〜S3、確定）**:
  - $a_t = (x_t, y_t) \in [-1, 1]^2$（フレーム中心 $(W/2, H/2)$ からの正規化注視点座標 $P_t = ((x_t + 1) W / 2, (y_t + 1) H / 2)$）。
  - `filling` モード：`retention_radius` $r = 28$ px（中心直径 56 px を 1:1 保持）、`cutoff_radius` $R = 480$ px（854×480 画面の大部分を周辺圧縮で収容）。$G(R) = \rho_{\text{out}}$ から減衰率 $\beta$ を一意決定（$r < \rho_{\text{out}} < R$ を満たす）。
- **拡張行動空間（S4：今後の発展）**:
  - 問題を段階的に解くため、ズーム（$r_t$ の可変化：$a_t = (x_t, y_t, r_t)$）および `spotlight` モード比較は S4（今後の発展）へ送る。
- **センサー実装（確定：リポジトリ内へ持ち込み）**:
  - 外部パッケージ依存にせず、`focus-resize` の数理仕様（閉形式 $d = f(\rho) = r - \frac{1}{\beta}\ln(1 - \beta(\rho - r))$ と二分法による $\beta$ 決定）を `exp/saccade/` 配下に純 PyTorch（`F.grid_sample(..., mode="bilinear", padding_mode="zeros", align_corners=False)`、GPU バッチ並列対応）で直接実装する。これにより、実験中に境界処理やパラメータ化に問題が見つかった場合もその場で修正できる（他実験でも使う段階で `exp/lib/` へ昇格）。
  - 単体テストでは理論オラクル（順逆写像の往復誤差 $f(G(d)) = d$、$d = r$ での $C^1$ 連続性、$G(R) = \rho_{\text{out}}$、中心 $d \le r$ での 1:1 恒等性、および `focus-resize` 既知入出力との数値一致）で正確性を保証する。

### 2.3 外生サッカード方策（S1〜S3）

S1〜S3 では「どこを見るか」の能動ポリシーは扱わず、外生の確率過程で行動列 $\{a_t\}$ を生成する。8 種の事前計測（[policy-viz.html](policy-viz.html)）をもとに、動きの性質が直交する 4 種（`uniform`・`r2`・`roomba`・`fixation_saccade`）を比較する詳細計画を [plans/policy-comparison.md](plans/policy-comparison.md) に定めた。

---

## 3. アーキテクチャと PC-ALM ノード構成

### 3.1 3 段・5 ノード同時学習：`VAE -> PA -> Action-Conditioned World Model`

```text
o_t (3x128x128, 1 フレーム / 0.1 秒)
  │
  ▼
[段 1] VAENode  (空間パッチ VAE p8c8 / 局所 β-ELBO のみ / 下流から credit ゼロ)
  │  y_t = detach(μ_t)  (64×32)
  ▼
[段 2] PAEncoderNode ⇄ PAPredictorNode  (単一観測の空間マスク予測 / 段 3 から credit ゼロ)
  │  E_t = detach(H_t)  (64×384)
  ▼
[段 3] WorldModelNode ⇄ ActionPredictorNode
       入口圧縮 (8×8→4×4→1 ベクトル) + a_t → 状態 b_t (d=512)
       クエリ (b, a_q, Δt) → 1 ブロック Cross-Attention → Ê_q vs detach(E_q)

[評価専用・detached]  E_t ──► GlimpseDecoder ──► ô_t  (段 1 は PatchVAE.decode(μ_t))
                     b_t ──► SceneDecoder   ──► Î_t  (全画面復元)
```

1. **段 1: `VAENode`（観測の滑らかな符号化）**
   - 単一グリンプス $o_t \in \mathbb{R}^{3 \times 128 \times 128}$（1 フレーム = 3ch）を空間パッチ VAE（`p8c8`: 幅 64、$8 \times 8 \to 8\text{ ch}$、入口 $2 \times 2$ 統合で $64 \times 32$ トークン）で符号化する。各トークンは自分のパッチ画素のみの閉包関数（漏れゼロ）。
   - 目的関数は局所 $\beta$-ELBO（既定 $\beta = 1.0$）のみ。下流へは $y_t = \mu_t.\mathrm{detach}()$ を単方向ポートで渡し、下流から VAE への credit は一切返さない。

2. **段 2: `PAEncoderNode ⇄ PAPredictorNode`（Predictive Architecture による特徴量抽出）**
   - `exp/vision` の成果（`HybridNorm` ViT 幅 384・6 ブロック + `--enc-mask-token` + 薄い 1 ブロック予測器 幅 256）を引き継ぎ、`VAENode` の出力 $y_t$ の上で 1 フレーム単位の空間連続矩形マスク（面積 25〜75%）の穴埋め予測を同時学習する。
   - 全可視トークンを通した出力 $E_t = H_t.\mathrm{detach}() \in \mathbb{R}^{64 \times 384}$ を単方向ポートで段 3 へ渡し、段 3 から PA への credit は一切返さない。

3. **段 3: `WorldModelNode ⇄ ActionPredictorNode`（視覚行動世界モデル、全体規模 約 16〜20M）**
   - `WorldModelNode` は入口で $E_t$ を空間構造を保ったまま圧縮（$8 \times 8 \to 4 \times 4 \to 1$ ベクトル）し、行動 $a_t$ と結合したうえで、次の 2 系統を比較軸として設ける（確定：再帰型を主軸・因果窓 ViT を対照）：
     - **A. 定数サイズ状態（$O(1)$ belief）の再帰型（主軸、4 層残差 minGRU、`d = 512`、`exp/lib/mingru.py` ベース）**:
       圧縮済み PA 特徴と行動 $a_t$ の結合ベクトル $u_t$ を 4 層残差 minGRU で処理し、定数次元の内部状態 $b_t \in \mathbb{R}^{512}$ を逐次更新する（全体約 19.1M パラメータ）。ストリームがどれだけ長く続いても内部状態のメモリ容量が $O(1)$ で増えず、1 本の連続ストリームをリアルタイムに学び続ける設計と最も整合する。
     - **B. 因果窓 `HybridNorm` ViT 型（対照、窓長 $W = 16$、`exp/vision/pa.py` 継承）**:
       直近 $W = 16$ ステップの圧縮済み $(a, E)$ 列を `HybridNorm` ViT エンコーダに通して文脈表現 $h_t \in \mathbb{R}^{512}$ を得る（全体約 19.9M パラメータ）。
   - `ActionPredictorNode` は内部状態 $b$（$b_t$ または $h_t$）とクエリ $(a_q, \Delta t)$ からターゲット観測の PA 空間特徴トークン $\hat{E}_q \in \mathbb{R}^{64 \times 384}$ を予測する薄い 1 ブロック Cross-Attention 予測器（幅 256）。誤差から `WorldModelNode` へのみ PC-ALM credit を返す。

### 3.2 PC-ALM の不変条件と局所性

- ノード境界は `VAENode -> [PAEncoderNode ⇄ PAPredictorNode] -> [WorldModelNode ⇄ ActionPredictorNode]` の 5 ノード構成（段間は単方向ポート、段内は双方向 PC-ALM）。
- ノードをまたぐ `.backward()`・グローバル同期バリアは一切持ち込まない。実行は `mujou.run_manually`（Jacobi 更新）。
- 単体テストで float64・小モデルにて BP と機械精度（$< 10^{-10}$）で勾配・更新が一致することをオラクル検証する。

---

## 4. 厳密因果オンラインストリームと時定数最適化

`exp/vision/pa_stream.py` の設計を厳密単眼・時間方向学習へ拡張する。

- **厳密単眼制約と因果 FIFO リングバッファ**: 1 ステップ（1 フレーム / 0.1 s）ごとに観測するグリンプス $o_t$ は 1 枚のみ（追加切り出しなし）。現在時刻 $t$ より先のフレームは一切参照せず、動画境界・エピソード境界で FIFO リングと内部状態 $b_t$ を即時 flush する。
- **実観測 FIFO 履歴からの未来／過去混合クエリ**: 実際に見た履歴 $(a, E)$ の FIFO リングのみから、次の予測ペアを混合して学習する。
  - 同一フレーム内の別注視点（$\Delta t = 0, a_q \neq a_t$、S1 の主課題・S2 の空間軸）
  - 因果未来予測（$(b_{t-d}, a_t, +d \to E_t)$、$\Delta t = +d$）
  - 因果過去記憶読み出し（$(b_t, a_{t-d}, -d \to E_{t-d})$、$\Delta t = -d$）
- **時間方向の学習（`MinGRU.scan` $L = 16$ と `MinGRUTrace` 比較）**:
  - 主軸は動画境界まで状態 $b_t$ を引き継ぐ連続チャンク $L = 16$ ステップの truncated BPTT（`MinGRU.scan`）で更新する。
  - BPTT を用いないオンライン比較腕として、eligibility trace（`MinGRUTrace`、`exp/lib/mingru.py`）を S2 後半／S3 で検証する。
- **時定数ベース Optimizer と μP**:
  - ステップ数カウント・cosine 減衰は使わず、既定は `mujou.pc.optim.RMSProp`（$\tau = 10^5$ s, $\tau_v = 300$ s）+ μP `ScaledLR` + `TimeScaled` のみを用いる（`AdamW` は S1 の校正対照）。
  - 連続チャンク `c`（例 `c = 10`）による高速化は `TimeScaled(opt, scale=c)` で時刻定数を等価スケーリングし、S2 で真の `B = 1` との等価性を検証する。

---

## 5. 評価プロトコル（事前登録・Held-out Zurich）

学習・モデル選択には使わない held-out `Zurich` で最終判定する。下流分類プローブ等は主評価にしない。

| 層 | 指標 | 対照 | 合格の目安 |
| --- | --- | --- | --- |
| **層 1: 行動条件付き潜在予測 + 固定ターゲット** | 保留クエリ $(a_q, \Delta t)$ に対する PA 空間 `val_rel`（$\hat{E}_q$ の MSE / 定数予測分散）および第 1 段 VAE 潜在 $y_q$ への固定ターゲット交差予測 `fixed_val_rel` | `init`（未学習）、`no-action`（$a_q$ をマスクした盲目予測）、`copy`（直前観測 $E_t$ のコピー） | 全 3 対照を有意に下回る（特に `no-action` を下回ることが行動条件付けの必須条件） |
| **層 2a: 文脈統合曲線** | グリンプス数 $t \in \{1, 2, 4, 8, 16, 32\}$ に対する未観測視点の予測誤差曲線 | $t = 1$（単一グリンプス） | $t$ の増加に伴って予測誤差が単調に低下する |
| **層 2b: 大域 belief 復元（posthoc）** | 凍結した $b_t$（または $h_t$）単体から元フレーム全体（128×128 に縮小した全画面）を復元する detached デコーダの MSE と**目視確認** | `init`、$t=1$ の復元 | 数値の改善に加え、元フレームの主要構造・配置が目視で再現されていること |
| **時間×行動の分離（S2）** | (i) 純空間（$\Delta t=0, a_q \neq a_t$）、(ii) 純時間（$\Delta t > 0$、$a_q = a_t$ および固定プローブ $a_{\text{probe}}$）、(iii) 同時（$\Delta t > 0, a_q \neq a_t$）の 3 軸分解（+ 近傍/遠方層別） | 同上の 3 対照 | 3 軸すべてで対照を上回り、一方の軸を犠牲にしていないこと |
| **健全性** | VAE `used`・`vae_mse`、PA `pa_val_rel`・`pa_rank`、WM `wm_rank`、全値有限 | — | `used > 0`、`pa_val_rel < 1.0`、`rank > 1`、グリンプス・全画面再構成の目視確認 |

---

## 6. 段階的ロードマップ（S0 〜 S3 + 今後の発展 S4）

| 段 | 内容 | 次へ進む基準（ゲート） |
| --- | --- | --- |
| **S0: 土台と理論オラクル** | `exp/saccade/` 骨格、480p（`854×480` 統一）I/O ベンチマークとフレームリーダー、厳密単眼 FIFO ストリーム、`focus-resize` センサー＋GPU パリティテスト、3 段モデル（`PatchVAE` `p8c8`・PA `HybridNorm` ViT・minGRU `scan`/`MinGRUTrace`・因果窓 ViT・`ActionPredictor`）、5 ノード局所 `PC-ALM` の float64 BP 一致テスト、`just run` 通過 | 全オラクルテスト通過（パリティ誤差 $< 10^{-5}$、5 ノード PC-ALM vs BP $< 10^{-10}$、`MinGRU.scan` vs 逐次 $< 10^{-12}$）、480p I/O ベンチマーク完了 |
| **S1: 準静的フレーム上のサッカード（$K=32$、短時間の空間統合・対照確認）** | Walking Tours 480p の各フレームを $K=32$ ステップ固定してサッカードするストリーム。計算予算は S2–S3 に重点配分するため S1 は短時間（数十分〜1 時間級、BP・seed 0）に絞り、4 ポリシー × minGRU（+ 対照 3 本：`窓 ViT`・`PA なし`・`AdamW` 校正対照）の空間統合（層 1・層 2a 文脈曲線 $t \in \{1,2,4,8,16,32\}$・層 2b 全体復元）を確認 | 健全性（`used > 0`、`pa_val_rel < 1.0`、`rank > 1`）・層 1・層 2a（単調減少）・層 2b（目視確認含む）を通過し、H1・H4 と optimizer の妥当性を確認 |
| **S2: 連続動画ストリーム上の視覚行動世界モデル（主戦場、BP）** | Walking Tours 10 fps（`854×480`）を止めずに流しながら、エージェントがサッカードし続ける厳密因果オンライン学習（1 周 48,000 秒 → 多周・複数 seed）。4 ポリシー比較、`c=10` vs 真の `B=1` 等価性、S2 後半での `MinGRUTrace` 比較、時間×行動の 3 軸分離評価を held-out `Zurich` で検証 | 3 軸すべてで対照を上回り、H2・H3 の支持／棄却を判定し、S3 へ送る代表 2 ポリシー（最良＋基準 `uniform`）を確定 |
| **S3: 5 ノード局所 `PC-ALM` 検証** | S2 で選んだ代表 2 ポリシー（最良＋`uniform`）を `mujou.run_manually` による 5 ノード局所 `PC-ALM` で 3 段同時学習し、BP と直接比較 | held-out `Zurich` の 3 軸分解・固定ターゲット・層 2b 復元で BP との差が $< 0.05$ 以内かつ全段で崩壊がない（`used > 0`、`pa_val_rel < 1.0`、`rank > 1`） |
| **S4: 能動視覚・探索ポリシー（今後の発展）** | 学習済み世界モデルの予測不確実性／予測誤差に基づく能動サッカード（どこを見るか・ズーム $r_t$ の制御・`spotlight` モード比較）。同一グリンプス予算 $t$ でランダムサッカードより belief 復元誤差を下げられるかを検証 | 同一グリンプス予算 $t$ で外生ランダムサッカードを有意に上回る |

---

## 7. 確定した設計判断（2026-12-04 起草 / 2026-12-06 改訂合意）

| 項目 | 決定 | 理由 |
| --- | --- | --- |
| データ解像度と供給 | **480p（`854×480` 統一）から直接供給** | 128×128 縮小版のプロトタイプを挟まず、中心窩センサーの本来の前提（高解像度ソース → 小解像度観測）で最初から組む。`Wildlife`（`640×360`）も `854×480` へリサイズし、I/O フォーマットは S0 で計測して決める |
| `focus-resize` の扱い | **リポジトリ内（`exp/saccade/`）へ実装を持ち込む** | 外部依存にすると、実験中に中心窩ワープ自体に問題が見つかったとき修正できないため。純 PyTorch で GPU バッチ対応し、数理オラクルテストで正確性を保証する |
| `WorldModelNode` 主軸と規模 | **4 層残差 minGRU（`d=512`）を主軸、因果窓 `HybridNorm` ViT（`W=16`）を対照（全体 ~16–20M）** | 定数サイズ状態（$O(1)$ belief）によりストリーム長に対してメモリが増えず、連続ストリーム学習と最も整合するため |
| 時間学習と単眼制約 | **単眼 FIFO 混合クエリ、主軸 `MinGRU.scan`（$L=16$）＋ `MinGRUTrace` 比較** | 追加切り出しなしの単眼履歴のみから未来・過去を混合学習し、BPTT あり（`L=16`）となし（eligibility trace）を定量比較するため |
| 最適化 | **時定数 `RMSProp`（$\tau=10^5$ s, $\tau_v=300$ s）+ μP `ScaledLR` + `TimeScaled`** | ステップ数や cosine 減衰に依存せず連続ストリームに整合するため（`AdamW` は S1 の校正対照） |
| 行動空間の開始点 | **注視点 $a_t = (x_t, y_t)$ の 2 次元から開始（ズームは S4 へ送る）** | 問題を単純にして空間統合と時間×行動分離を先に確かめるため |
| 特徴量抽出と予算配分 | **3 段・5 ノード同時学習（`VAE -> PA -> WorldModel`）、S1（$K=32$）短縮・S2–S3 重点** | 第 2 段 PA の全可視出力 $E_t$（$64 \times 384$）を `detach()` して第 3 段へ渡し（段間 credit ゼロ）、S1 を短時間の健全性確認に絞って本戦の S2・5 ノード PC-ALM 検証の S3 に計算資源を集中する |
| パッケージ名 | **`exp/saccade/`** | 視覚行動（サッカード）の主題と一致 |
