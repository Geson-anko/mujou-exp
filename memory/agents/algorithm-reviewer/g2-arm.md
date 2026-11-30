# Arm `G2` アルゴリズム監査（`algorithm-reviewer`）

対象: `git diff` の `exp/vision/pa.py`、`exp/vision/pa_pc.py`、`exp/vision/results/vae_pa/worker.py` および対応テスト（`tests/vision/test_pa.py`, `tests/vision/test_pa_pc.py`, `tests/vision/results/vae_pa/test_v2_ops.py`）。

参照正本:
- `mujou/.agents/skills/pc-alm/SKILL.md`
- `mujou/.agents/skills/locality-and-async/SKILL.md`
- `memory/agents/spec-test-author/g2-arm.md` / `memory/agents/plan-implementer/g2-arm.md`

## verdict: approve

**確信度: 高**

must-fix はなし。依頼された 4 観点（1. `VAENode` が `x_target` 経由で一切勾配・credit を受け取らない単方向ポート・`torch.no_grad()` 厳守、2. `PAEncoderNode` と `PAPredictorNode` の境界を跨ぐ `.backward()` / `autograd.grad` ゼロ、3. `G2` の符号付き `ell`・`enc_hidden`・`pred_mask`・`vis_weight` の数理と BP float64 機械精度一致・NaN 遮断・非同期収束・$\alpha = 0$ 退化、4. 中間時刻のみの補間が構造上 0 件かつ動画境界を跨がないサンプリング）および BP との比較公平性（`v2s2_specs` を含む）について、式の展開・独立した数値検証・全テスト通過により数理的正当性と mujou 不変条件の保持を確認した。保護ファイル（`mujou/`, `exp/vision/models.py`, `exp/vision/jepa.py`, `exp/vision/fnd_jepa.py`）への差分も 0 行である。

---

## must-fix

なし。

---

## should-fix

1. **`pa.joint_backward`（`exp/vision/pa.py:1156-1221`）における `G2` × `vis_weight > 0.0` × `micro_batch < batch` の非等価性**
   - **問題**: `pa_terms`（`exp/vision/pa.py:1082-1087`）は可視項を `vis_per[has_vis].mean()` と「可視トークンを持つ行（tube 行）だけの平均」で正規化しており、分母 `has_vis.sum()` がサンプル数 $B$ ではなくバッチ内（マイクロバッチ内）の tube 行数に依存する。そのため `joint_backward` がチャンクごとに `(terms["loss"] / chunks).backward()` を積算すると、チャンクごとの tube 行数の偏り（特に tube 行 0 件のチャンクでは可視項 0、1 件のチャンクでは重み 1.0 を `1 / chunks` 倍）により、フルバッチの `joint_terms` およびフルバッチ正規化の `pa_pc.PAPredictorNode` と数理的に一致しない。
   - **実測**: `b=4, micro_batch=2, vis_weight=0.5`（チャンク 0 に `[fwd, tube]`、チャンク 1 に `[fwd, bwd]`）で独立検証したところ、`pa_diff = 1.605e-01`, `max_grad_diff = 1.106e-01` の乖離を確認した。
   - **現状の影響**: `v2s2_specs()` の全 5 本はいずれも既定の `vis_weight = 0.0` であり、`vis_weight = 0.0` では `pa_terms` が完全なサンプル加算平均のため `micro_batch` 等価性は厳密に保たれる（既存テスト確認済み）。ただし将来 `G2` で `--vis-weight > 0` と `--micro-batch` を併用すると BP 基準がサイレントに歪む。
   - **推奨**: `joint_backward` で `chunks > 1` かつ `vis_weight > 0.0` かつ `pred_mask is not None`（`(~pred_mask).any(1)` が全行 True でない）場合に、全バッチの `total_has_vis = (~pred_mask).any(1).sum()` を用いてチャンクごとの可視項係数を `vis_weight * (chunk_has_vis / total_has_vis) * chunks` で正確に重み付けするか、明示的に `ValueError` で拒否する。
   - **確信度**: 高

2. **`pa.draw_stack_pairs`（`exp/vision/pa.py:446-478`, `__all__` 公開 API）の直接ユニットテスト欠如**
   - **問題**: `draw_stack_pairs` は `pa.py` と `pa_pc.py` の双方から呼ばれる公開関数であり、観点 4「動画境界を跨がないサンプリング」の要だが、`tests/` に直接のユニットテストが存在しない（2-step slow smoke test で間接実行されるのみ）。
   - **現状の影響**: 独立検証（動画長 20 / 40 / 25 の 3 訓練動画＋held-out Zurich、600 ペア、`s_max=2`）により、動画境界跨ぎ 0 件、$|d|=2$ での短尺動画 `V0` 除外、厳密な `deltas[i] * frames * stride` シフト、$\Delta \ne 0$ でのフレーム非重複、$\Delta = 0$ での `x == x_target`、収まらないオフセットでの `ValueError` を確認済みであり、実装自体は正しい。
   - **推奨**: `tests/vision/test_pa.py::TestG2Arm` に、複数動画（動画 ID とフレーム番号を画素に埋め込んだ短尺データ）で `draw_stack_pairs` の動画境界非跨ぎ・シフト一致・短尺除外・`ValueError` を直接検証する高速ユニットテストを追加する。
   - **確信度**: 高

3. **`TestG2PCALM`（`tests/vision/test_pa_pc.py:1476-1969`）における `G2` の $\alpha = 0$ 退化テスト欠如**
   - **問題**: `mujou/.agents/skills/pc-alm/SKILL.md` チェックリスト #8（$\alpha = 0$ での PC 退化回帰テスト）が `TestLocalityAndAsync` にはあるが、`two_stack=True`（`G2`）経路の `TestG2PCALM` には無い。
   - **現状の影響**: 独立検証（`tau = TimeConstants(h=4e-3, lam=math.inf, r=math.inf)`, 140 steps, float64, `norm="hybrid"`, 3 種混合バッチ）で `lam == 0` 厳密一致かつ `max |r + g_in| = 1.084e-19` を確認済み。実装に不具合はない。
   - **推奨**: `TestG2PCALM` に `G2` の $\alpha = 0$ 退化テストを追加し、将来の回帰を防ぐ。
   - **確信度**: 高

---

## nit

1. **`exp/vision/pa.py:1587`・`exp/vision/pa_pc.py:1150`（`pa_val` の既定 `s_max=1`）**: 両者とも `pa_val(..., arm="G2")` を `s_max` 未指定（既定 `1`）で呼び出すため、`--s-max 8` 訓練時でも検証セットは固定 $s_{\max} = 1$（$\Delta \in \{-1, 0, +1\}$ = $\pm 0.8\,\text{s}$ と空間チューブ）で評価される。既存の `Es` / `Gs`（常に $s = 1$）や `Ls`（固定 $0.8\,\text{s}$）と同じ設計であり BP と PC-ALM で完全一致しているため公平性に問題はないが、`pa_val` の docstring に `G2` も既定 `s_max=1` で固定比較する意図を明記すると誤読を防げる。（確信度: 高）
2. **`exp/vision/pa.py:446`（`draw_stack_pairs` の空 `deltas`）**: `len(deltas) == 0` のとき `torch.stack(xs)` が `RuntimeError` を送出する（兄弟関数 `draw_tubelet_spaced` / `draw_lookahead` と同じ挙動で、`draw_g2_masks` が `b >= 1` を強制するため `G2` 訓練経路では到達しない）。（確信度: 高）
3. **`exp/vision/pa_pc.py:1008`（`VAEPAPC` の `two_stack` × `LinearKoopmanPredictor`）**: `lookahead and two_stack` は `ValueError` で弾いているが、`two_stack=True` に `LinearKoopmanPredictor` を直接渡した場合は `PAPredictorNode` で `pred_mask` が参照されない（`train()` 経路では `G2` は常に標準 `Predictor` のため到達しない）。（確信度: 高）

---

## 検証結果

- **保護ファイル差分確認**: `git diff -- mujou exp/vision/models.py exp/vision/jepa.py exp/vision/fnd_jepa.py` → 差分 0 行。
- **ノード間 autograd 監査**: `grep -rn "\.backward\|autograd\.grad" exp/vision/pa.py exp/vision/pa_pc.py`
  - `exp/vision/pa.py:1202, 1218`: BP 基準実装（`joint_backward`）のみ。
  - `exp/vision/pa_pc.py:635`: `VAENode._elbo_grad`（`self._params` のみ。`x_target` は `_elbo_grad` に渡さず、`@torch.no_grad()` の `_encode_target` のみで処理）。
  - `exp/vision/pa_pc.py:787`: `PAEncoderNode.on_update`（`act["tokens"].detach()` に対する局所 VJP、`self._params` のみ、`h_ctx.detach()` を送信）。
  - `exp/vision/pa_pc.py:949`: `PAPredictorNode.on_update`（`leaf = act["h"].detach().requires_grad_()` と `act["y"].detach()` からの局所微分、`[leaf, *params]` のみ、detached `g_in` を返送）。
  - ノード境界を跨ぐ `.backward()` / `autograd.grad` は 0 件。全 `no_grad` / `enable_grad` 切替は `with` / デコレータ内に閉包。
- **静的検査・フォーマット・型検査**:
  - `uv run --no-sync ruff check exp/ tests/`: `All checks passed!`
  - `uv run --no-sync ruff format --check exp/ tests/`: `495 files already formatted`
  - `uv run --no-sync pyright`: `0 errors, 0 warnings, 0 info`
- **テスト実行**:
  - `uv run --no-sync pytest tests/vision/test_pa.py tests/vision/test_pa_pc.py tests/vision/results/vae_pa/test_v2_ops.py -k "G2 or g2 or V2S2 or pred_blocks" -v`: **15 passed in 32.76s**（slow 2 件含む全件通過）。
  - `uv run --no-sync pytest tests/vision/test_pa.py tests/vision/test_pa_pc.py tests/vision/results/vae_pa/test_v2_ops.py -m "not slow" -q`: **161 passed in 160.83s**（0 failed, 0 warnings）。
- **独立数値検証（`uv run --no-sync python -c`）**:
  - `draw_stack_pairs` 複数動画境界・シフト検証（3 訓練動画 長さ 20/40/25、600 ペア、`s_max=2`）: 境界跨ぎ 0 件、$|d|=2$ で `V0` 除外・`{V1, V2}` のみ採用、全ペア厳密シフト一致、`ValueError` 確認。
  - `pa_val(..., arm="G2", s_max=2)` 30 ペア検証: 全ペアが単一検証動画内で `ell` と厳密一致するフレームシフト。
  - `draw_g2_masks(30000, 4, 8, 8)`: 3 種件数 `[9926, 10013, 10061]`、tube 全時刻同一空間マスク `True`（中間時刻補間 0 件）、cross-stack 契約 `True`、`delta <-> ell` 全単射 17 値確認。
  - `G2` $\alpha = 0$ 退化（float64、`tau.lam = tau.r = inf`、140 steps）: `lam == 0` (`True`), `max |r + g_in| = 1.084e-19`。
  - `G2` `pullback=True, vis_weight=0.25` BP vs PC-ALM 2-step float64 一致: `max_vae_diff = 8.327e-16`, `max_pa_diff = 5.058e-15`。
  - 全行 cross-stack バッチでの BP `mask_token.grad`: `None` ではなくゼロテンソル（`max_abs = 0.0`）であり、PC-ALM の `materialize_grads=True` と AdamW モーメント更新が厳密一致することを確認。
  - `joint_backward` の `G2` × `vis_weight=0.5` × `micro_batch=2` 非等価再現: `pa_diff = 1.605e-01`, `max_grad_diff = 1.106e-01`（should-fix #1 根拠）。

---

## 照合メモ

### 1. `VAENode` の非逆流性と `x_target` の扱い
- ポート契約: `VAENode.next = Port(send=self.tok_spec)`（`recv_spec is None`）、`PAEncoderNode.prev = Port(recv=tok_spec)`（`send_spec is None`）。物理的（型契約上）に PA から VAE への credit 経路は存在しない。
- `VAENode.on_update`:
  - `not learn` 時: `with torch.no_grad():` 内で `tokens` と `tokens_target = self._encode_target(act["x_target"], w)` を生成。
  - `learn` 時: まず更新前重みで `w = pa.pullback_scale(self.vae)`（`@torch.no_grad()`）を計算し、`_elbo_grad(x_in, x_fut, u, eps, valid, w)` で $E_{\text{VAE}} = \frac{B}{\max(N, 1)} \sum_{b:\,\text{valid}_b} \frac{1}{D}(\mathrm{NLL}_b + \beta\,\mathrm{KL}_b)$ の局所勾配 $g_\theta$ のみを算出（`x_target` は渡さない）。続いて更新前重みのまま `@torch.no_grad()` の `_encode_target(act["x_target"], w)` で `tokens_target` を計算して送出し、最後に `self.optimizer.step_([g / B ...])` を適用。
  - `TubeletVAE` は `Conv2d` / `GELU` / `Flatten` / `Linear` / `ConvTranspose2d` のみで構成され、BatchNorm・Dropout・mutable buffer を持たないため、`x_target` に対する no-grad 推論が VAE 状態へ与える副作用は厳密に 0。

### 2. `G2` の符号付き `ell`・`enc_hidden`・`pred_mask`・`vis_weight` の数理と PC-ALM 更新則
- `draw_g2_masks(b, times, grid, s_max, gen)`:
  - `kind == 0`: $\Delta = +d \in [1, s_{\max}]$、$\ell = +(\log_2 d + 1.0) \ge +1.0$、`enc_hidden = False`、`pred_mask = True`。
  - `kind == 1`: $\Delta = -d \in [-s_{\max}, -1]$、$\ell = -(\log_2 d + 1.0) \le -1.0$、`enc_hidden = False`、`pred_mask = True`。
  - `kind == 2`: $\Delta = 0$、$\ell = 0.0$、`enc_hidden = pred_mask = tube`（面積 $hw \in [\lceil 0.25 g^2 \rceil, \lfloor 0.75 g^2 \rfloor] \cap [1, g^2 - 1]$ の空間矩形を全 $t \in \{0, \dots, T-1\}$ へ同一展開）。
  - $+1.0$ オフセットにより $d = 1$ で $+1.0 / -1.0$ と `0.0` が衝突せず、`sincos_1d` の奇関数成分 $\sin(\ell \omega_j)$ により前方・後方・空間チューブが厳密分離される。また cross-stack（全フレーム非重複の未来/過去スタック）と全時刻空間チューブの 3 種のみで構成されるため、中間時刻のみを隠す補間マスクは構造上 0 件。
- `PAPredictorNode`（`score_mask = act["pred_mask"]`）:
  - エネルギー:
    $$E_{\text{pred}} = \frac{B}{\max(N, 1)} \sum_{b:\,\text{valid}_b} \frac{1}{\max(|S_b|, 1)} \sum_{\omega \in S_b} \frac{1}{d}\|\hat y_{b,\omega} - y_{b,\omega}\|^2 + w_{\text{vis}} \cdot \mathbb{I}[N_{\text{vis}} \ge 1] \frac{B}{\max(N_{\text{vis}}, 1)} \sum_{b:\,\text{vis\_row}_b} \frac{1}{\max(|V_b|, 1)} \sum_{\omega \in V_b} \frac{1}{d}\|\hat y_{b,\omega} - y_{b,\omega}\|^2$$
    （$S_b = \{\omega : \text{score\_mask}_{b,\omega}\}$、$V_b = S_b^c$、$\text{vis\_row}_b = \text{valid}_b \land (|V_b| > 0)$、$N_{\text{vis}} = \sum_b \mathbb{I}[\text{vis\_row}_b]$）。
  - 無効行の `ell` は `torch.where(valid, act["ell"], 0.0)` で事前置換、目標 `target` は `scored = rows(valid, y)`（`vis_weight <= 0` ではさらに `& score_mask[..., None]`）で事前ゼロマスクして `0 * NaN` を遮断。
  - `leaf = act["h"].detach().requires_grad_()` に対し $g_{\text{in}} = +\partial E_{\text{pred}} / \partial h_{\text{ctx}}$、$g_{\theta,\text{pred}} = +\partial E_{\text{pred}} / \partial \theta_{\text{pred}}$ を局所 VJP で算出し、`g_in` を `PAEncoderNode` へ返送、`g_theta_pred / B` で更新。
- `PAEncoderNode`:
  - `pc.functional.relax_` で $\tau_h \dot{r} = -(r + \lambda + g_{\text{in}}) - (\tau_h/\tau_r) r$, $\tau_\lambda \dot{\lambda} = r$ を緩和。不動点は $r^* = 0, \lambda^* = -g_{\text{in}}$（$\delta^* = -g_{\text{in}}$）、$\alpha = 0$（$\tau_\lambda = \tau_r = \infty$）で $\lambda \equiv 0, r^* = -g_{\text{in}}$ に退化、既定デッドビート（$\tau_h = \tau_r = 4\,\text{ms}, \tau_\lambda = \Delta t = 2\,\text{ms}$）で 1 歩で $\delta' = -g_{\text{in}}$。
  - `learn` 時に $E_{\text{enc}} = \langle h_{\text{ctx}}, -\delta' \rangle$ の局所 VJP で $g_{\theta,\text{enc}} = J_\theta^\top (-\delta') = +\partial E_{\text{pred}} / \partial \theta_{\text{enc}}$ を得て `g_theta_enc / B` で更新。
  - `STEPS_PER_BATCH = 5` の 3 ホップ同期周期で全 3 ノードが更新前重みから同時学習し、BP（`pa.joint_terms`）と float64 機械精度（`1e-10` 以内）で一致する。

### 3. 動画境界非跨ぎサンプリング（`draw_stack_pairs`・`pa_val`）
- `span = (frames - 1) * stride`, `step_frames = frames * stride`, `shift = d * step_frames`。
- 採用条件 `local >= span + max(0, -shift)` かつ `local + max(0, shift) < lengths[v]` により、
  - `x` のフレーム添字: `[local - span, local]` $\subseteq [\max(0, -\text{shift}), L_v - 1 - \max(0, \text{shift})] \subseteq [0, L_v - 1]$。
  - `x_target` のフレーム添字: `[local + shift - span, local + shift]` $\subseteq [\max(0, \text{shift}), L_v - 1 - \max(0, -\text{shift})] \subseteq [0, L_v - 1]$。
- 単一動画 `readers[v]` のみから参照するため動画境界跨ぎは数理的に不可能。`span + max_abs * step_frames >= max(lengths)` の事前検査により棄却サンプリングの停止も保証される。`d = +k` と `d = -k` で各動画の有効開始点数がともに $\max(0, L_v - \text{span} - k\,\text{step\_frames})$ で一致し時間反転対称性も保たれる。
