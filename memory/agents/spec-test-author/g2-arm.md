# Arm `G2` 仕様テスト報告（spec-test-author）

## 概要

Arm `G2`（Generalized 2-Stack Dense Spatiotemporal Prediction）および `v2s2` プリセットの仕様に基づき、`tests/` 配下の 3 ファイルのみに理論オラクルに基づく決定的なテストを追加した（`exp/` および `mujou/` は一切変更していない）。

## 追加したテスト一覧と仕様根拠

### 1. [tests/vision/test_pa.py](../../../tests/vision/test_pa.py)（`TestG2Arm`）
- `test_draw_g2_masks_three_kinds_distribution_and_contracts`:
  - `"G2" in ARMS` および `"draw_g2_masks" in pa.__all__`、同一 seed でのビット単位決定性を検証。
  - `b=900, times=4, grid=8, s_max=8` で `kinds` (`long`), `deltas` (`long`), `ell` (`float64`), `enc_hidden` (`bool`), `pred_mask` (`bool`) の shape・dtype および 3 種均等 $1/3$ 分布（各 `[230, 370]`）を検証。
  - 全サンプルに対し `kind=0`（`+d`, `ell = +(log2(d) + 1.0) > 0`, `enc_hidden` 全 `False`, `pred_mask` 全 `True`）、`kind=1`（`-d`, `ell = -(log2(d) + 1.0) < 0`, `enc_hidden` 全 `False`, `pred_mask` 全 `True`）、`kind=2`（`delta = 0`, `ell = 0.0`, 全時刻空間チューブ矩形・面積 `[16, 48]`・中間時刻補間 0 件、`pred_mask == enc_hidden`）を厳密検証。
- `test_draw_g2_masks_edge_cases_and_invalid_args`:
  - `b=1, times=2, grid=2, s_max=1`（および `b=90, s_max=1` で `delta in {+1, -1, 0}`, `ell in {+1.0, -1.0, 0.0}`）の正常系、および `b < 1`, `times < 2`, `grid < 2`, `s_max < 1` での `ValueError` を検証。
- `test_pa_terms_g2_oracle_zero_leakage_and_all_masked_vis_weight`:
  - float64・`norm="hybrid"`・`pred_blocks=1`・全 3 種混合バッチ（`b=3`）で、手計算した `pred_mask` 損失オラクル（`per`・`loss`）と `rtol=1e-12, atol=1e-12` で一致、全エンコーダ・予測器勾配が有限かつ非ゼロであることを検証。
  - `pred_mask=None` と `pred_mask=hidden` のビット単位後方互換性、空間チューブ行での隠し入力ゼロ漏れ・可視ターゲット不関与（`vis_weight=0`）、バッチ内サンプル間ゼロ漏れ（`b=1` 単独呼び出し一致）、符号付き `ell` 反転の応答を検証。
  - `vis_weight=0.5` について、混合バッチでは `has_vis = (~pred_mask).any(1)` が True の行のみで平均すること（`rtol=1e-12`）、全行 `pred_mask=True` でも NaN にならず `vis_weight=0.0` と一致し全勾配が有限であることを検証。
- `test_joint_terms_and_micro_batch_g2_zero_x_target_vae_grad`:
  - float64・`norm="hybrid"`・`pred_blocks=1`・`beta=2.0` で `out["tokens_target"]` が detached `tok_vae.tokens(vae, x_target)` と一致、`out["pa"].backward()` で VAE 全勾配が `None`、`x_target` の全面書き換えで VAE 勾配がビット不変（かつ単独 $\beta$-ELBO / $D$ 勾配と一致）である一方 PA 勾配は変化することを検証。
  - `x_target=None, pred_mask=None` の後方互換性（`"tokens_target" not in out`）および `joint_backward`（`micro_batch=2` vs `None`, `again in (False, True)`）の一致を検証。
- `test_train_g2_hybrid_pb1_smoke_and_codes`（`@pytest.mark.slow`）:
  - 合成 128 px データ（`n=64`）で `pa.main`（`--arm G2 --norm hybrid --pred-blocks 1 --s-max 2 --beta 2.0 --steps 2`）を実行し、`pa.json`・`val.jsonl`・`train.jsonl`・`load`・`h_fn`・`vae_fn`・`h_halves`・`vae_halves`（半視野ゼロ漏れ含む）の動作を検証。

### 2. [tests/vision/test_pa_pc.py](../../../tests/vision/test_pa_pc.py)（`TestG2PCALM`）
- `test_g2_hybrid_pb1_beta2_matches_bp_to_machine_precision`（`vis_weight in [0.0, 0.25]`）:
  - float64・`norm="hybrid"`・`pred_blocks=1`・`beta=2.0`・`enc_width=128 != conf_width=256`・4 step（最終 step は全行 cross-stack で `has_vis` 全 `False`）にて `VAEPAPC(..., two_stack=True, scaled=True, vis_weight=vis_weight, beta=2.0)` が BP（`pa.joint_terms`）と全 VAE・PA パラメータで `rtol=1e-10, atol=1e-10` 一致することを検証。
- `test_x_target_modification_leaves_vae_node_update_unchanged`:
  - `x_target` を別スタックに差し替えて 2 step 更新しても `VAENode` の全パラメータがビット単位不変であり、PA 側パラメータのみ変化することを検証。
- `test_masked_out_nans_and_corrupted_x_target_match_single_sample_bp`（`surviving_kind in [0, 2]`）:
  - 無効行（`mask[1] = False`）に `u=NaN, eps=NaN, ell=NaN` および極端な `x_target[1]=255` を与えても全パラメータが有限かつ生き残り行 0 単独の BP 更新と `rtol=1e-10, atol=1e-10` で一致し、全行 `mask=False`・全 NaN では全パラメータがビット不変であることを検証。
- `test_async_non_deadbeat_shuffled_schedule_converges_for_g2`:
  - float64・`norm="hybrid"`・`pred_blocks=1`・全 3 種混合バッチで、非デッドビート `dt=0.5 ms`・ランダム順 160 sweep（最終同期なし）にて $r \to 0$（`atol=1e-9`）, $\lambda \to -g_{\text{in}}$（`rtol=1e-8, atol=1e-9`）へ収束することを検証。
- `test_end_to_end_g2_pc_alm_and_pa_codes`（`@pytest.mark.slow`）:
  - `pa_pc.main` の `--arm G2 --norm hybrid --pred-blocks 1 --beta 2.0 --s-max 2` 2-step 実行と `pa.h_fn` / `pa.vae_fn` / `pa.h_halves` / `pa.vae_halves` 読込互換を検証。

### 3. [tests/vision/results/vae_pa/test_v2_ops.py](../../../tests/vision/results/vae_pa/test_v2_ops.py)
- `TestStep0Key::test_separates_pred_blocks_for_pa_and_defaults_to_four`:
  - `_step0_key(spec, "pa")` が `--pred-blocks`（未指定時は既定 `"4"`）で分離し、`"vae"` キーは不変であることを検証。
- `TestV2S2Specs`:
  - `v2s2_specs()` の 5 本（PC-ALM 1 本 + BP 4 本、LPT 順、`G2`, `hybrid`, `s-max=8`, `pa-lr=3e-4`, `pred-blocks 1/2`, `512x8`, `beta=2.0`, `LayerScale` なし）と 5 件すべて異なる PA step-0 キー、および `worker.main(["init", ..., "--preset", "v2s2"])` の往復を検証。

## 実装側（plan-implementer）への引き継ぎメモ

- `exp/vision/pa_pc.py` の `VAEPAPC` 公開契約として、既存の `lookahead: bool = False` に倣い **`two_stack: bool = False`** を想定している（既存テストは `two_stack=False` で従来キーのまま完全互換）。`two_stack=True` 時は `net.prev` に `"x_target"` と `"pred_mask"` を追加で受け取る。
- `PAPredictorNode` では無効行（`~valid`）や `vis_weight <= 0` の可視スロットの `tokens_target` を `torch.where` で事前にゼロマスクし、`0 * NaN` 汚染を防ぐこと。また `vis_weight > 0` の際は `has_vis_valid = valid & (~pred_mask).any(1)` の有効行数で正規化し、`has_vis_valid.any()` が False のときは 0.0 として NaN を防ぎつつ、`energy / self._b == loss`（`pa.pa_terms` と機械精度一致）を保つこと。
