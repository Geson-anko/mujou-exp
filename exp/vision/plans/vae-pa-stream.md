# ストリーム VAE → PA（Causal Online G2 + 時定数 Optimizer、2026-12-03）

## 0. 位置づけと狙い

[vae-pa-v2.md](vae-pa-v2.md)（`v2s4`〜`v2s6`）では、128 px の Walking Tours を **i.i.d. のランダムミニバッチ**（`batch = 128`, `Units` 一様抽出、`step = 6000..60000`）で抽出し、2 段構成の `VAE -> PA`（`t8c8` + `G2` + `HybridNorm` + 1 ブロック予測器 + `--enc-mask-token`）を BP と 3 ノード局所 `PC-ALM` の両方で学習し、held-out Zurich の 3 本柱（未来 minGRU・過去 minGRU・128 px 空間穴埋め）と固定ターゲット $k=256$ を通過した。

本実験では、i.i.d. 抽出とステップ数基準の cosine スケジュールを完全に外し、**時間相関をそのまま持つ単一の連続映像ストリーム** から `VAE -> PA`（`G2`）をオンライン学習させる。設計は先行するストリーム VAE 研究（V0〜V17：[PLAN.md](../PLAN.md)・[optim-study.md](optim-study.md)・[long-stream.md](long-stream.md)）の知見を直接引き継ぐ。

| 軸 | 先行ストリーム VAE（V0〜V17） | i.i.d. `VAE -> PA`（`v2s4`〜`v2s6`） | 本実験：ストリーム `VAE -> PA`（`pa_stream.py`） |
| --- | --- | --- | --- |
| データ供給 | `StackedTourFrames(layout="chunk")` による 1 本の連続ストリーム | `Units.draw` + `draw_stack_pairs`（全動画から一様ランダム抽出） | **厳密因果 6.4 秒 FIFO リングバッファ**（未来参照ゼロ・i.i.d. リプレイゼロ・動画境界で flush） |
| 学習則と時刻 | `mujou.pc.optim` の時定数型 `RMSProp` / `AdamW` + `TimeScaled` | `torch.optim.AdamW` + `iid.lr_at` cosine 減衰 | **ステップ数を参照しない時定数 `RMSProp` / `AdamW` + μP `ScaledLR` + `TimeScaled`**（定数の時定数、cosine なし） |
| モデル構造 | ViT VAE 単段 | `t8c8` VAE + `HybridNorm` ViT PA + 1 ブロック予測器（`G2`, `s_max=8`） | `v2s6` 最良構成と完全同一のモデル構造・チェックポイント形式 |
| 評価 | 動画窓誤差 | held-out Zurich 3 本柱 + 固定ターゲット $k=256$ | オンライン prequential 損失曲線 + **同一の held-out Zurich 3 本柱 & $k=256$** で i.i.d. と直接比較 |

---

## 1. 問いと仮説（事前登録）

1. **H1（因果ストリーム学習の成立）**: 未来参照なし・i.i.d. リプレイなし・ステップ数スケジュールなしの厳密因果ストリーム `G2` 学習（1 周 48,000 動画秒および 10 周 480,000 動画秒）において、時定数最適化（`RMSProp` / `AdamW`）は崩壊せず（`used > 0`, `rank > 1`, `val_rel < 1`）、held-out Zurich の 3 本柱（P1 未来 minGRU・P2 過去 minGRU・P3 128 px 空間穴埋め）および固定ターゲット $k=256$ のすべてで `init-h`・`init-h@vae`・`VAE@t` を上回る。
2. **H2（`B=1` 単一ストリームと連続チャンク `c=10` の等価性）**: V17 で示した連続チャンク `layout="chunk"`（$c=10$、$\tau$ を $1/c$ 倍にスケールする等価規則 = `TimeScaled(scale=c)`）は、2 段の結合学習 `VAE -> PA` においても成り立つ。1 周（48,000 動画秒）および 2 周（96,000 動画秒）時点で、`c=10` と真の `B=1`（連続バッチなし）の Zurich `val_rel` と 3 本柱スコア差は $0.05$ 以内に収まる。
3. **H3（3 ノード局所 `PC-ALM` との整合性）**: 時定数最適化・μP `ScaledLR`・`TimeScaled` のもとでも、3 ノード局所 `PC-ALM`（`VAENode -> PAEncoderNode <-> PAPredictorNode`、`mujou.run_manually`）は単体テスト（float64）でストリーム BP と機械精度（$< 10^{-10}$）で一致し、GPU 上の 10 周（480,000 動画秒）長期ストリームでも BP と同等の表現（3 本柱の差 $< 0.05$）を獲得する。
4. **H4（ストリーム対 i.i.d. のギャップ定量化）**: 10 周（600,000 スタック）後のストリーム `VAE -> PA` と、同規模の i.i.d. 学習（`v2s6-bp-s512-60k`）を比較し、単一ストリームの強い時間自己相関が P1 / P2 / P3 / 固定ターゲット $R^2$ と VAE `used` / `val_mse` に与える差を定量化する。また、decoupling `weight_decay = 0.01` が多周ストリームにおける表現の多様性や過適合・可塑性に効くかを検証する。

---

## 2. 因果オンライン `G2` と時定数最適化の仕様

### 2.1 厳密因果ストリーム `CausalG2Stream`

- `exp.lib.tours.stacks.StackedTourFrames(root, n=1, held_out="Zurich", frames=8, stride=1, advance=8, layout="chunk")` で、非重複の 8 フレーム（0.8 秒）スタックを時間順に 1 本ずつ受け取る（`dt_stack = advance * 0.1 = 0.8` 秒/スタック）。
- 長さ $S_{\max} + 1 = 9$（6.4 秒）の FIFO リングバッファ `ring` のみを保持し、**現在時刻 $t$ より先のフレームは一切読まない**。
- 動画の切り替わり・ループ境界（`reset == True`）では `ring.clear()` を即時実行し、異なる動画間でのペア生成を構造上ゼロにする。`ready == False`（各動画の先頭フレーム 0 だけ）はスキップして全サンプルを有効に保つ。
- 時刻 $t$ の最新スタック `ring[-1]` の到着時に、バッファ内に溜まった同一動画内の遅延候補数 $a = \min(s_{\max}, |\text{ring}| - 1)$ に応じて次のとおり `G2` ペアを引く。
  - $a = 0$（動画切り替わり直後の最初のスタック）: 空間チューブ（$\Delta = 0, \ell = 0$、`x_ctx = x_tgt = ring[-1]`）のみ。
  - $a \ge 1$: $d \sim \text{log-uniform}\{1, \dots, a\}$ を引き、確率 $1/3$ ずつで
    - **(0) 因果未来予測**: `x_ctx = ring[-1 - d]`（時刻 $t - 0.8d$）、`x_target = ring[-1]`（時刻 $t$）、$\ell = +(\log_2 d + 1.0)$（`pa.draw_g2_masks` の $\Delta = +d$ と符号・定義が厳密一致）
    - **(1) 因果過去復元**: `x_ctx = ring[-1]`（時刻 $t$）、`x_target = ring[-1 - d]`（時刻 $t - 0.8d$）、$\ell = -(\log_2 d + 1.0)$（同 $\Delta = -d$）
    - **(2) 全時刻空間チューブ**: `x_ctx = x_tgt = ring[-1]`、$\ell = 0.0$
- **連続チャンク `c`**: `next_chunk(c)` は `c = 1` の `next_stack()` をちょうど `c` 回呼んで束ねる。したがってチャンク数 `c = 10` のバッチ系列は、真の `B = 1` ストリームが処理するデータ・マスク・ノイズ列とビット単位で同一の順序をたどる（時間方向の勾配を `c` スタック平均して 1 回更新する点のみが異なる）。

### 2.2 時定数ベース Optimizer と `TimeScaled`

- `torch.optim` のステップ数カウントや warmup/cosine スケジュールは使わず、`mujou.pc.optim.RMSProp` または `mujou.pc.optim.AdamW` のみを使用する。
- 時間定数（$\tau, \tau_m, \tau_v$）は **動画時間（秒）** で与える（1 スタック = $\Delta t_{\text{stack}} = 0.8$ 秒）。
  - 例：`c = 1` では 1 回の更新が $\Delta t_{\text{stack}} = 0.8$ 秒を進め、要素ごとの歩幅は $\eta = 0.8 / \tau$。
  - 例：`c = 10` では 1 回の更新が $c \cdot \Delta t_{\text{stack}} = 8.0$ 秒のストリームを表すため、`TimeScaled(opt, scale=c)` で時定数を等価に $1/c$ 倍する（$\eta = 8.0 / \tau$、減衰 $\beta_m = e^{-8.0/\tau_m}, \beta_v = e^{-8.0/\tau_v}$）。
- PA の重みには `mup_mults` を `exp.lib.optim.ScaledLR` に渡して μP スケーリングをそのまま適用する（VAE は倍率 1）。
- 3 ノード局所 `PC-ALM`（`VAEPAPC`）では `LearnClock` が `learn_interval` 経過で発火するため、`TimeScaled(..., scale=c * dt_stack / learn_interval)` を渡すことで BP と完全に同じ実効 $\Delta t = c \cdot \Delta t_{\text{stack}}$ で重みを更新する。

---

## 3. 実験設計（Wave S1 〜 S2）

共通アーキテクチャ：`t8c8` VAE（幅 64）、PA エンコーダ（`norm="hybrid"`, `enc_width=512`, `enc_blocks=8`, `enc_mask_token=True` → 計 26.5M パラメータ、Wave S2 で `87M = 768x12` も比較）、1 ブロック予測器（幅 256）、`G2`（`s_max=8`, `beta=1.0`, `pullback=False`）、`advance=8`、`precision=bf16`、`compile=True`、`seed=0`。

### Wave S1：Optimizer・時定数掃引 + `B=1` / `PC-ALM` 校正（1 周 = 48,000 動画秒）

1. `RMSProp`（$\tau_v = 300$ s）× $\tau \in \{3 \cdot 10^4, 10^5, 3 \cdot 10^5\}$ s（`c = 10`, 6,000 step）
2. `AdamW`（$\tau_m = 80$ s [at $c=10$: $\beta_1 \approx 0.905$], $\tau_v = 300$ s [$\beta_2 \approx 0.974$], `wd = 0`）× $\tau \in \{3 \cdot 10^4, 10^5, 3 \cdot 10^5\}$ s（`c = 10`, 6,000 step）
3. `AdamW` 長分散窓（$\tau_m = 80$ s, $\tau_v = 2400$ s [$\beta_2 \approx 0.9967$], `wd = 0`）× $\tau \in \{3 \cdot 10^4, 10^5\}$ s（`c = 10`, 6,000 step）
4. 真の単一ストリーム対照 `B = 1`（60,000 step = 1 周）：`AdamW` ($\tau = 10^5, \tau_m=80, \tau_v=300$) および `RMSProp` ($\tau = 10^5, \tau_v=300$)
5. 3 ノード局所 `PC-ALM` 1 周校正：`AdamW` ($\tau = 10^5, \tau_m=80, \tau_v=300$, `c = 10`, 6,000 step)

**S1 → S2 選定規則**：崩壊（`rank < 5` または `val_rel >= 1.0`）していない設定のうち、held-out Zurich の 3 本柱（特に `P1 + P2` の和と固定ターゲット $R^2$）が最も優れた `(optim, tau, tau_m, tau_v)` を Wave S2 の基準構成として選ぶ。

### Wave S2：10 周長期連続ストリーム（480,000 動画秒 = 600,000 スタック）+ PC-ALM + 87M 規模

1. `s2-bp-s512-c10-10loop`（26.5M, BP, `c = 10`, 60,000 step = 10 周、中間 ckpt：`0, 0.25, 1, 2, 5, 10` 周）
2. `s2-pc-s512-c10-10loop`（26.5M, 3 ノード局所 PC-ALM, `c = 10`, 60,000 step = 10 周）
3. `s2-bp-b87-c10-10loop`（87M `768x12`, BP, `c = 10`, 60,000 step = 10 周）
4. `s2-bp-s512-b1-2loop`（26.5M, BP, **真の `B = 1`**, 120,000 step = 2 周 = 96,000 動画秒）
5. `s2-bp-s512-c10-10loop-wd`（26.5M, BP, `c = 10`, 60,000 step = 10 周, `weight_decay = 0.01`）
6. `s2-bp-s512-c10-10loop-alt`（26.5M, 準優勝 optimizer による 10 周対照。例：S1 勝者が AdamW なら RMSProp、逆なら AdamW）
