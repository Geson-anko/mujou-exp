# Arm `G2` 実装報告（plan-implementer）

## 変更ファイル

- [exp/vision/pa.py](../../../exp/vision/pa.py)
- [exp/vision/pa_pc.py](../../../exp/vision/pa_pc.py)
- [exp/vision/results/vae_pa/worker.py](../../../exp/vision/results/vae_pa/worker.py)

保護ファイル（`mujou/`, `exp/vision/models.py`, `exp/vision/jepa.py`, `exp/vision/fnd_jepa.py`）および `tests/` は一切変更していない。

## 実装内容と判断ログ

### 1. `exp/vision/pa.py`
- `ARMS` に `"G2"` を追加、`__all__` に `"draw_g2_masks"` と `"draw_stack_pairs"` を追加。
- `draw_g2_masks(b, times, grid, s_max, gen)`:
  - `b >= 1, times >= 2, grid >= 2, s_max >= 1` を検証し違反時は `ValueError`。
  - `kinds` を `{0, 1, 2}` 均等 $1/3$、`d` を $[1, s_{\max}]$ の対数一様整数（`s_max == 1` では 1）、`deltas` を `+d / -d / 0`、`ell` を `+(log2(d)+1.0) / -(log2(d)+1.0) / 0.0`、`enc_hidden` を cross-stack では全 `False`・tube では `draw_general_masks` と同じ全時刻空間矩形、`pred_mask` を cross-stack では全 `True`・tube では `enc_hidden` と同一で生成。
- `draw_stack_pairs(units, deltas)`:
  - 単一動画内で境界を跨がずに `x` と `deltas[i] * frames * stride` フレームずれた密 stack `x_target` を描画（`deltas[i] == 0` では `x_target[i] == x[i]`）。`pa.py` と `pa_pc.py` の双方から共用するため公開関数とした。
- `pa_terms` / `joint_terms` / `joint_backward`:
  - `pred_mask: Tensor | None = None` と `x_target: Tensor | None = None` を省略可能キーワード引数として追加（未指定時は既存挙動とビット一致）。
  - `vis_weight > 0.0` は `has_vis = (~score_mask).any(1)` が True の行のみ平均し、全行 `score_mask=True` でも NaN を出さない。
  - `x_target is not None` のとき `torch.no_grad()` で `tokens_target` を計算して `out["tokens_target"]` に格納し、VAE への勾配流入をゼロに保った。
- `PAVal` / `pa_val` / `val_rows` / `train`:
  - `arm == "G2"` で密 2-stack ペアを動画境界内でサンプルし、`val_rows` は `tokens_target` と `pred_mask` に対して `val_pred` / `val_rel` を計算。`pa.json` に `"arm": "G2"` と `"s_max": s_max` を保存。

### 2. `exp/vision/pa_pc.py`
- `VAEPAPC` および `PAInput` に `two_stack: bool = False` を追加し、2-stack 用 `TypedDict`（`PAInputSampleG2`, `PAInputActivityG2`, `VAETokensG2`, `PAActivityG2`）を定義（`two_stack=False` の既存テストと完全互換）。
- `VAENode`: `in_spec` に `"x_target"` があるとき、更新前パラメータと `torch.no_grad()` で `tokens_target`（必要に応じ pullback スケール適用）を計算して `self.next` に乗せて送出。局所 $\beta$-ELBO 勾配は `x` のみで計算し、単方向ポートのまま PA・`x_target` からの credit ゼロを厳密維持。
- `PAEncoderNode`: `enc_hidden` に対する可視トークン符号化・局所緩和 `pc.functional.relax_`・局所 VJP は従来通り維持し、`tokens_target`（`y`）と `pred_mask` を下流へ中継。
- `PAPredictorNode`: `score_mask = act["pred_mask"]` を用い、無効行および `vis_weight <= 0` の未採点スロットを `torch.where` で事前ゼロマスクして `0 * NaN` を遮断。`vis_weight > 0` は `vis_row = valid & (~score_mask).any(1)` の有効行数で正規化し、BP（`pa.pa_terms`）と float64 で機械精度一致（`1e-10`）かつ全行 `pred_mask=True` でも NaN ゼロを保証。
- `train`: `arm == "G2"` で `two_stack=True, scaled=True` を構成し、`pa.draw_g2_masks` + `pa.draw_stack_pairs` でバッチ生成。

### 3. `exp/vision/results/vae_pa/worker.py`
- `v2s2_specs()`（全 5 本、LPT 順）および `--preset v2s2` を追加。
- `_step0_key` の `pref == "pa"` に `pred_blocks = _opt_arg(ea, "--pred-blocks", "4")` を追加。

## 検証結果

- `uv run --no-sync ruff format --check exp/vision/pa.py exp/vision/pa_pc.py exp/vision/results/vae_pa/worker.py`: pass
- `uv run --no-sync ruff check exp/vision/pa.py exp/vision/pa_pc.py exp/vision/results/vae_pa/worker.py`: pass
- `uv run --no-sync pyright exp/vision/pa.py exp/vision/pa_pc.py exp/vision/results/vae_pa/worker.py`: 0 errors, 0 warnings
- `uv run --no-sync pytest tests/vision/test_pa.py tests/vision/test_pa_pc.py tests/vision/results/vae_pa/test_v2_ops.py -k "G2 or g2 or V2S2 or pred_blocks" -v`: 15/15 passed（slow 2 件含む）
- `uv run --no-sync pytest tests/vision/test_pa.py tests/vision/test_pa_pc.py tests/vision/results/vae_pa/test_v2_ops.py -m "not slow" -q`: 161/161 passed

## レビュー指摘修正（must-fix 2 件 + should-fix 3 件）

### 追加変更ファイル
- [exp/vision/pa.py](../../../exp/vision/pa.py)
- [exp/vision/pa_pc.py](../../../exp/vision/pa_pc.py)
- [tests/vision/test_pa.py](../../../tests/vision/test_pa.py)
- [tests/vision/test_pa_pc.py](../../../tests/vision/test_pa_pc.py)

保護ファイル（`mujou/`, `exp/vision/models.py`, `exp/vision/jepa.py`, `exp/vision/fnd_jepa.py`）は引き続き変更なし。

### 修正内容
1. **`exp/vision/pa.py`（`joint_backward` の `G2 × micro_batch × vis_weight > 0` 厳密一致）**:
   - `vis_weight > 0.0` かつ `not isinstance(mods.predictor, LinearKoopmanPredictor)` のとき、全バッチの `total_vis = int((~score_mask).any(1).sum())` に対し各チャンクの `eff_vis_weight = vis_weight * (chunks * chunk_vis / total_vis) if total_vis > 0 else 0.0` を `joint_terms` へ渡すように修正（`LinearKoopmanPredictor` 経路では従来通り全行平均のため再重み付けしない）。
   - 返却辞書 `_STEP_KEYS` のキャスト先を固定 `torch.float32` から `vae.log_sigma.dtype` へ揃え、`float64` 実行時にも `pa` / `loss` ログ値・全パラメータ勾配が full-batch と機械精度（`1e-12`）で一致するようにした。
2. **`exp/vision/pa.py` & `exp/vision/pa_pc.py`（`pa_val` への `s_max=s_max` 配線）**:
   - `pa.train` および `pa_pc.train` の `pa_val(...)` 呼び出しに `s_max=s_max` を明示指定。
   - `pa_val` の `arm == "G2"` 分岐で `s_max < 1` および `span + s_max * (t.frames * t.stride) >= len(reader)` をサンプリング前に決定的に検証するように整理。
3. **`exp/vision/pa_pc.py`（`LinearKoopmanPredictor` と `two_stack` の排他検証）**:
   - `VAEPAPC.__init__` および `PAPredictorNode.__init__` で `LinearKoopmanPredictor` と `two_stack` の同時指定を `ValueError` で拒否。
4. **テスト追加**:
   - `tests/vision/test_pa.py::TestG2Arm`:
     - `test_draw_stack_pairs_boundaries_short_video_exclusion_and_shifts`（複数動画での境界非跨ぎ・held-out 除外・短尺動画 `V0` 除外・`deltas[i] * frames * stride` の厳密シフト（`stride=1, 2`）・`delta == 0` 同一性・`ValueError`）。
     - `test_joint_backward_g2_micro_batch_vis_weight_matches_full_batch_float64`（`[0, 1]`, `[1, 2]`, `[0, 0]` の 3 偏りパターンで `micro_batch=2, vis_weight=0.5` が full-batch と `float64` `1e-12` で全ログ値・全勾配一致）。
     - `test_pa_val_g2_shifts_s_max_and_train_wiring`（`pa_val(..., arm="G2", s_max=...)` の厳密シフト・`s_max` 反映・`ValueError`・`pa.train` の `s_max` 配線検証）。
   - `tests/vision/test_pa_pc.py::TestG2PCALM`:
     - `test_alpha_zero_degenerates_to_pc_for_g2`（`tau.lam=inf, tau.r=inf` の $\alpha = 0$ 退化検証、`lam == 0` 厳密一致・`r -> -want_g_in` `1e-10`）。
     - `test_two_stack_rejects_linear_pred_and_lookahead_and_train_wires_s_max`（`VAEPAPC` の `linear_pred + two_stack` / `lookahead + two_stack` `ValueError` と `pa_pc.train` の `s_max` 配線検証）。

### 検証結果（修正後）
- `uv run --no-sync ruff format exp/vision/pa.py exp/vision/pa_pc.py tests/vision/test_pa.py tests/vision/test_pa_pc.py`: pass
- `uv run --no-sync ruff check exp/ tests/`: `All checks passed!`
- `uv run --no-sync pyright`: `0 errors, 0 warnings, 0 info`
- `SKIP=uv-lock uv run --no-sync pre-commit run --files exp/vision/pa.py exp/vision/pa_pc.py tests/vision/test_pa.py tests/vision/test_pa_pc.py`: all hooks passed (ruff, ruff format, pyupgrade, codespell, pygrep-hooks)
- `uv run --no-sync pytest tests/vision/test_pa.py tests/vision/test_pa_pc.py tests/vision/results/vae_pa/test_v2_ops.py -q`: **178 passed in 194.29s**
