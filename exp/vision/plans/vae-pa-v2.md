# VAE → PA v2: 滑らかな潜在空間の上での汎化時空間予測と原則的正規化（2026-11-30）

## 0. 背景と v1 からの転換

v1（[vae-pa.md](vae-pa.md)・記録 [../results/vae_pa/README.md](../results/vae_pa/README.md)）では、128 px の tubelet VAE と第 2 段 PA の同時学習において、`LinearKoopmanPredictor` と直交連結状態 `state_fn`（14,336 次元）により BP・PC-ALM とも held-out Zurich の評価を通した。一方で v1 を振り返ると、次の 4 点において研究の主軸を基礎へ戻し、構成を組み直す必要がある。

1. **VAE の本来の目的（高周波画素雑音の回避）**:
   VAE を 1 段目に置く主目的は、画素再構成の見た目を上げること自体ではない。**生の画素空間で L2 予測損失を取ると高周波画素雑音や微細テクスチャへの適合に引きずられるのを避け、高周波雑音を抑圧した滑らかな潜在空間を作ること**が本質である。したがって KL 重み `--beta` を明示的な実験軸に据え、`--pullback` は高周波感度を戻す任意の比較対象（ablation、既定 `False`）として切り離す。
2. **汎化時空間マスク（中間補間の排除）**:
   v1 の `T0` / `S1` マスクには隣接フレームからのコピーや空間ショートカットが残り、`E1` / `F1` / `Ds` / `Ls` は時間外挿に特化して空間穴埋めを鍛えなかった。1 つのモデルに「未来予測」「過去復元」「空間穴埋め」の 3 能力を同時に要求するには、中間時刻だけの時間補間を排した汎化マスク（`G` / `Gs`）が要る。
3. **ヒューリスティックの排除（原則的正規化と素の読み出し）**:
   v1 では学習安定化のために `--layer-scale` と `--no-final-ln` を足し、読み出しには特殊な `LinearKoopmanPredictor` + `state_fn` を用いた。v2 では `LayerScale` に頼らない原則的な正規化（Peri-LN / HybridNorm / Pre-RMSNorm+QK-RMSNorm）と単純なモデル拡大（`--enc-width`, `--enc-blocks`）を採り、標準 ViT 予測器とエンコーダ素出力（`h_fn` / `h_halves`）で直接戦える表現を追求する。
4. **PCA 比較を合否ゲートにしない（ユーザー決定）**:
   64 px 画素の主成分 `pca` は高周波の線形空間特徴をそのまま保持するため、滑らかな潜在空間を作る目的とは向きが異なる。よって `pca` は参考値として併記するにとどめ、**合否は「同じ重みの入力空間 `VAE@t`、および未学習エンコーダ `init-h` / `init-h@vae` を上回ったか」**で判定する。

---

## 1. 問いと仮説（事前登録）

**問い**: 高周波雑音を抑える VAE 潜在空間の上で、汎化時空間マスク（`G` / `Gs`）と原則的正規化（`peri` / `hybrid` / `pre-qk`）により学んだ PA エンコーダは、特殊な Koopman ヘッドや `LayerScale` なしに、未来・過去（非線形 2〜3 層 minGRU）・128 px 空間穴埋め（`fnd_guard now`）の **3 本柱すべてで `VAE@t`・`init-h`・`init-h@vae` を上回るか**。

- **H1（汎化マスク `G` / `Gs`）**: 前向き時間外挿・後ろ向き時間外挿・全時刻空間チューブの 3 種を均等に混ぜ（中間時刻だけの補間を許さず）、1 本のエンコーダに時空間両面の予測表現を同時に獲得させることで、3 本柱を偏りなく伸ばせる。また間引き `Gs`（$s \in [1, s_{\max}]$）は長い時間スケールの予測（minGRU の長地平）を助ける。
- **H2（原則的正規化）**: `--layer-scale` を使わず、`peri`（Peri-LN）・`hybrid`（HybridNorm）・`pre-qk`（Pre-RMSNorm + QK-RMSNorm + 深さスケール初期化）のいずれかを採ることで、step 2000→6000 の表現ドリフトと勾配不安定を抑え、素の `h_fn` / `h_halves` で `init-h@vae` と `VAE@t` を上回る。
- **H3（単純スケーリング）**: 原則的正規化のもとで `--enc-width`（例 256 → 384 / 512）および `--enc-blocks`（例 4 → 8 / 12）を増やすと、3 本柱の予測性能が素直に改善する。
- **H4（滑らかな潜在空間の `--beta` トレードオフ）**: `--beta`（既定 `1.0`）を振ることで、KL による高周波抑圧の強さと予測課題の難易度（`val_rel`）・下流 3 本柱のバランスを制御できる。`t8c8` と `t16c32` の両方を比較対象に保つ。
- **H5（PC-ALM 等価性）**: 上記の学習則・正規化・汎化マスクはノード境界を一切越えず、BP（`pa.py`）で通る最良構成は厳密に局所・非同期な PC-ALM（`pa_pc.py`）でも BP と同等に学習し、3 本柱に合格する。

---

## 2. 構成

### 2.1 第 1 段：Tubelet VAE（`exp/vision/tok_vae.py`）

- **入力と形状**: 128×128×3、8 枚、0.1 s 間隔（$s=1$ のとき 0.8 s）。`t8c8`（2×8×8 → 8 ch、PA 入口で空間 2×2 統合 → 256×32）と `t16c32`（2×16×16 → 32 ch、そのまま 256×32）の**両方を支援**する。
- **エンコーダ／デコーダ閉包**: 各トークンは自分の tubelet の画素のみの関数であり、他の tubelet との漏れは構造上ゼロ。
- **目的関数（`--beta`）**:

$$-\mathcal{L}_\beta = -\mathbb{E}_q[\log p(y \mid z)] + \beta\,\mathrm{KL}(q(z \mid x) \Vert \mathcal{N}(0, I))$$

  既定は `beta = 1.0`（従来の ELBO と完全一致）。PA へは `mu.detach()` を渡し（PC-ALM では単方向ポート）、PA から VAE へは勾配・credit を一切流さない。
- **`--pullback`（既定 `False`）**: 画素空間ヤコビアン引き戻し計量によるチャネル再重み付け。滑らかな潜在空間という本来の動機との対比のため、任意の ablation として残す。

### 2.2 第 2 段：汎化時空間マスク `G` / `Gs`（`exp/vision/pa.py`, `pa_pc.py`）

腕 `"G"`（密 $s = 1$）と `"Gs"`（tubelet 間引き $s \in [1, s_{\max}]$、$\log s$ 一様、予測器に $\ell = \log_2 s$ を注入）を追加する。既定腕 `T0, S1, E1, Es, F1, Fs, D1, Ds, Ls` は後方互換のためすべて保持する。

`draw_general_masks(b, times, grid, gen)` は、各サンプルについて以下 **3 種類のハードマスク** を均等確率（各 $1/3$）で独立に引く（**中間時刻のみを隠す時間補間は一切入れない**）：

| 種別 | 定義（格子 $T \times g \times g$、既定 $4 \times 8 \times 8$） | 封じる抜け道と鍛える能力 |
| --- | --- | --- |
| **(a) 前向き時間外挿** | $k \sim \mathrm{Uniform}\{1, \dots, T-1\}$ を引き、時刻 $t \ge k$ の全空間位置を隠す | 未来のコピー不可。因果的な順方向ダイナミクス（柱 1） |
| **(b) 後ろ向き時間外挿** | $k \sim \mathrm{Uniform}\{1, \dots, T-1\}$ を引き、時刻 $t < k$ の全空間位置を隠す | 過去のコピー不可。逆方向の履歴復元ダイナミクス（柱 2） |
| **(c) 全時刻空間チューブ** | 空間 $g \times g$ 上で連続矩形 $(r_0:r_1, c_0:c_1)$（面積 $25\% \sim 75\%$、かつ $0 < hw < g^2$）を引き、$t = 0 \dots T-1$ の**全時刻**で同一空間領域を同時に隠す | 隣接フレームからの時間ショートカットを完全に遮断。純粋な空間穴埋め（柱 3） |

- 検証動画（`pa_val`）でも `"G"` / `"Gs"` に対し `draw_general_masks` を使用する。
- 注目構造は双方向（`causal=False` が既定）。後ろ向き外挿と全時刻空間チューブでは未来トークンや全時刻間の双方向参照が不可欠なためである。

### 2.3 原則的正規化 `--norm` とモデルスケーリング

`exp/vision/models.py` の既存クラス（V0〜V18 用）は変更せず、`exp/vision/pa.py` にエンコーダ用のブロック／正規化ヘルパーを追加し、`exp/vision/pa_pc.py` がそのまま再利用する。予測器には既存の標準 ViT `Predictor`（既定幅 256・4 ブロック）を使い、`LinearKoopmanPredictor` や `state_fn` は使わない。

| `--norm` | ブロック内の数式（`RMSNorm` は $\varepsilon = 10^{-6}$） | 入口・出口・初期化の規約 | 出典 |
| --- | --- | --- | --- |
| `"pre"`（既定） | $y = x + \mathrm{Attn}(\mathrm{LN}(x))$、$x' = y + \mathrm{MLP}(\mathrm{LN}(y))$ | 入口正規化なし、末尾 `LayerNorm`（`--no-final-ln` で省略可） | V0〜v1 ベースライン |
| `"peri"` | $y = x + \mathrm{RMSNorm}(\mathrm{Attn}(\mathrm{RMSNorm}(x)))$、$x' = y + \mathrm{RMSNorm}(\mathrm{MLP}(\mathrm{RMSNorm}(y)))$ | 埋め込み後に `RMSNorm`、末尾 `RMSNorm`（`--no-final-ln` で省略可） | Kim et al. (ICML 2025, arXiv:2502.02732) |
| `"hybrid"` | Attention 内で $\mathrm{softmax}(\mathrm{RMSNorm}(Q)\mathrm{RMSNorm}(K)^\top/\sqrt{d_k})\,\mathrm{RMSNorm}(V)$、$y = x + \mathrm{MHA}_{\mathrm{QKV}}(x)$、FFN 後に $x' = \mathrm{RMSNorm}(y + \mathrm{MLP}(y))$ | 入口正規化なし、各ブロック末尾が Post-RMSNorm のため末尾追加正規化なし（恒等写像） | Zhuo et al. (NeurIPS 2025, arXiv:2503.04598) |
| `"pre-qk"` | Attention 内で $\mathrm{RMSNorm}(Q), \mathrm{RMSNorm}(K)$（$V$ は非正規化）、$y = x + \mathrm{Attn}_{\mathrm{QK}}(\mathrm{RMSNorm}(x))$、$x' = y + \mathrm{MLP}(\mathrm{RMSNorm}(y))$ | 入口正規化なし、末尾 `RMSNorm`（`--no-final-ln` で省略可）、`proj` と `fc2` の重み初期標準偏差を $1/\sqrt{2L}$（$L$ = 総ブロック数）でスケール | 標準 Pre-RMSNorm + QK-Norm + GPT-2 深さ初期化 |

- **スケーリング軸**: `--enc-width`（`conf.model.width` を上書き、`heads=None` なら `width // 64`、muP の初期化・学習率倍率 $k^{-1}$ も自動追従）、`--enc-blocks`（総エンコーダブロック数 `4 * conf.model.blocks` を上書き）。
- **再現記録**: `norm`、`beta`、`enc_width`、`enc_blocks` を `pa.json` に必ず保存し、`pa.load` / `pa.h_fn` / `pa.h_halves` / `pa.vae_halves` が自動復元する。

---

## 3. 3 本柱の評価プロトコル（3-Pillar Evaluations）

学習・モデル選択には一切使わない held-out Zurich で最終判定し、ハイパーパラメータやチェックポイント・層数の選択は検証動画（`val`）のみで行う。

| 柱 | 評価対象 | コマンド／読み出し関数 | 測る指標と設計意図 |
| --- | --- | --- | --- |
| **柱 1：未来予測** | 非線形 2〜3 層 minGRU（0.8〜25.6 s） | `fnd_dyn encode --places ... pa:h_fn --pca --hires-data <dv>` → `fnd_dyn gru --dir future --layers 2` / `3` | `ResidualMinGRU` + GELU による多ステップ非線形予測の $\overline{\log R_{\text{copy}}}$, $\overline{\log R_{\text{clim}}}$ |
| **柱 2：過去復元** | 非線形 2〜3 層 minGRU（反転系列） | 同上 → `fnd_dyn gru --dir past --layers 2` / `3` | 時間反転系列での非線形予測 $\overline{\log R_{\text{copy}}}$, $\overline{\log R_{\text{clim}}}$ |
| **柱 3：空間穴埋め** | 128 px 半視野予測（および stack 内前後） | `fnd_guard now --hires-data <dv> --places ... pa:h_halves --pca`（対照は `pa:vae_halves`） | 空間半視野 4 ペア（`left<->right`, `top<->bottom`）の可視半分のみ入力（漏れゼロ）からの $R_{\text{copy}}$, $R_{\text{clim}}$。stack 内時間半視野 `early<->late` も併記 |
| **補助・ガード** | 線形内容忠実度・崩壊監視 | `fnd_guard content`、`val.jsonl`（`used`, `val_rel`, `rank`, `val_mse`）、`recon/` | $E^{\mathrm{lin}}, E^{d,\mathrm{lin}}$ の記録、VAE 潜在の非崩壊（`used > 0`, `rank > 1`）と再構成の目視確認 |

- **`h_halves` と `vae_halves` の漏れゼロ保証**:
  - `vae_halves`: 128 px stack を `vae` で符号化し、`half_keep(half)` に属する 128 トークンのみを取り出して `(B, 128 * 32)` を返す。`TubeletVAE` が tubelet 閉包であるため、隠した半分の画素からの情報漏れは構造上ゼロ。
  - `h_halves`: `half_keep(half)` の 128 トークンだけを PA エンコーダへ通して `(B, 128 * width)` を返す（`"pre"`, `"peri"`, `"hybrid"`, `"pre-qk"` すべてトークン単体ごとの埋め込み後に隠したトークンを落とすため漏れゼロ）。`"<PA ckpt>,<VAE ckpt>"` により `init-h@vae` 対照も同じ口で測れる。
  - 128×width = 32,768 以上の広次元半視野符号に対応するため、`fnd_guard now` は `--pca` を持ち、各軸 `(a, b)` の参照スタック両半視野上で `PCACode`（256 次元）を fit してから白色化・ridge 評価を行う。

---

## 4. 非 PCA 合格基準（値を見る前に固定）

- **比較対象**:
  1. 同時刻の **`VAE@t`**（PA への入力トークンそのもの：`vae_fn` / `vae_halves`）
  2. step 0 の **`init-h`**（未学習 PA + step 0 VAE）および **`init-h@vae`**（未学習 PA エンコーダに step $t$ の `VAE@t` を通した表現）
- **`pca` の扱い**: `pca`（64 px 画素主成分）は **参考値として表に併記するのみであり、合否判定には使わない**。
- **合格条件（PASS）**: 検証動画で選んだ構成・チェックポイント・minGRU 層数（2 または 3 層）について、held-out Zurich 上で以下を **すべて** 満たすこと：
  1. **柱 1（未来 minGRU）**: $\overline{\log R_{\text{copy}}}$ と $\overline{\log R_{\text{clim}}}$ の両方で、`VAE@t`・`init-h`・`init-h@vae` のすべてより良い（$z=2$ ブロック区間が $0$ 未満：`a_better`）。
  2. **柱 2（過去 minGRU）**: $\overline{\log R_{\text{copy}}}$ と $\overline{\log R_{\text{clim}}}$ の両方で、`VAE@t`・`init-h`・`init-h@vae` のすべてより良い（同 `a_better`）。
  3. **柱 3（128 px 空間穴埋め）**: `fnd_guard now` の空間半視野 4 ペア（`left<->right`, `top<->bottom`）の幾何平均（$\overline{\log R}$）または全 4 ペアにおいて、$R_{\text{copy}}$ と $R_{\text{clim}}$ の両方が `VAE@t`・`init-h`・`init-h@vae` を上回る。
  4. **健全性・安定性**: `used > 0`、`rank > 1`、全指標有限値、step 2000 から最終 step への劣化がない（参考として `fnd_guard content` の $E^{\mathrm{lin}}, E^{d,\mathrm{lin}}$ も記録し、極端な内容喪失がないことを確認する）。

---

## 5. 実験段取り（Stage 0 〜 Stage 3）

| 段 | 内容 | 次へ進む基準 |
| --- | --- | --- |
| **Stage 0（実装と理論オラクル）** | `tok_vae.py`, `pa.py`, `pa_pc.py`, `fnd_guard.py` 拡張と全単体・オラクルテストの構築 | `just run` 全通過。全 `--norm`・`G`/`Gs`・`--beta` で BP vs PC-ALM float64 機械精度一致、漏れゼロ、`fnd_guard now --hires-data --pca` の縮小オラクル一致 |
| **Stage 1（BP パイロット）** | `G` / `Gs` × `--norm`（`pre`, `peri`, `hybrid`, `pre-qk`）× `--shape`（`t8c8`, `t16c32`）の比較、および `--beta`・`--pullback` ablation（seed 0, 6000 step） | 検証動画の 3 本柱で `VAE@t` と `init-h@vae` を安定して上回る正規化・マスク・`beta` の組を特定 |
| **Stage 2（モデルスケーリング & 複 seed）** | Stage 1 最良構成で `--enc-width`（256 → 384 / 512）と `--enc-blocks`（4 → 8 / 12）を振り、複 seed で再現性・スケーリング則を確認 | held-out Zurich の 3 本柱で `VAE@t`・`init-h`・`init-h@vae` を有意に上回る（PASS） |
| **Stage 3（PC-ALM 検証）** | Stage 2 最良構成を `pa_pc.py`（`VAENode -> PAEncoderNode <-> PAPredictorNode`）で学習し、BP と直接比較 | BP と同等スコアで 3 本柱 PASS、局所性・非同期性の不変条件を保持 |

---

## 6. 局所性・非同期性とコード配置

- **PC-ALM ノード境界（`pa_pc.py`）**: `VAENode` は自分の局所 $\beta$-ELBO のみで学び、PA からは一切 credit を受け取らない（単方向ポート）。`PAEncoderNode` は `TokenEncoder | PAEncoder` を所有し、隣接 `PAPredictorNode` からの credit 受信と局所緩和・局所 VJP のみを実行する。`--norm`（`peri` / `hybrid` / `pre-qk`）の `RMSNorm` 演算および `--enc-width` / `--enc-blocks` はすべて `PAEncoderNode` 内部に閉じるため、ノード間の局所性・非同期性・状態所有の不変条件は完全に保たれる。
- **`mujou/` は変更しない**: 実験固有のエンコーダ正規化・マスク・評価拡張はすべて `exp/vision/` 配下に置く（`models.py` や `jepa.py` も変更しない）。
