# VAE → PA v2 仕様テスト報告（spec-test-author）

## 概要

計画書 [memory/agents/implementation-planner/vae-pa-v2.md](../implementation-planner/vae-pa-v2.md) および研究計画 [exp/vision/plans/vae-pa-v2.md](../../../exp/vision/plans/vae-pa-v2.md) に基づき、`tests/vision/` 配下の 5 ファイルのみへ決定論的・数値的オラクルテストを追加した（`exp/` および `mujou/` は一切変更していない）。

## 追加したテスト一覧と仕様根拠

### 1. [tests/vision/test_tok_vae.py](../../../tests/vision/test_tok_vae.py)
- `TestElbo::test_beta_elbo_by_hand_and_beta_one_exact_match` (`beta in [0.0, 0.5, 1.0, 2.5]`):
  - `constant_vae`（float64）で `nll`・`kl`・`kl_channels` が `beta` に依らず一定、`loss` が手計算の `nll + beta * kl` と `rel=1e-12` で一致、`beta=1.0` が無指定時とビット一致（`torch.equal`）することを検証。
- `TestElbo::test_beta_gradient_matches_weighted_sum` (`beta in [0.0, 2.5]`):
  - `beta=0.0` で `loss == nll` かつ全パラメータ勾配が NLL のみと `rtol=1e-12, atol=1e-12` で一致、`beta=2.5` で `nll + 2.5 * kl` の勾配と一致することを検証。
- `TestElbo::test_invalid_beta_rejected`:
  - `-1e-6`, `-1.0`, `nan`, `inf`, `-inf` で `ValueError(match="beta")` を検証。

### 2. [tests/vision/test_pa.py](../../../tests/vision/test_pa.py)
- `TestGeneralMasks`:
  - `test_all_three_modes_and_strictly_zero_middle_interpolation`: `b=600, times=4, grid=8` で全サンプルが (a) 前向き外挿 ($k \in \{1,2,3\}$)、(b) 後ろ向き外挿 ($k \in \{1,2,3\}$)、(c) 全時刻空間チューブ（全時刻同形、単一連続軸平行矩形、空間面積 $[16, 48]$）に厳密分類され、中間時刻のみの補間マスクが 0 件、3 種すべてが $p=1/3$ 相当の頻度 $[140, 260]$ で出現、同一 seed での決定性を検証。
  - `test_edge_cases_and_invalid_args`: `b=0`、`times=2, grid=2`、および `b=-1`, `times=1`, `grid=1` での `ValueError` を検証。
  - `test_pa_val_g_and_gs_use_general_masks`: `pa_val` が `"G"`, `"Gs"` で `draw_general_masks` の性質を満たすマスクを返すことを検証。
  - `test_g_and_gs_zero_hidden_leakage_and_zero_vae_grad`: `"G"`, `"Gs"` で隠した入力トークンの書き換えに対し `pa_terms` 予測・損失・エンコーダ勾配がビット一致、かつ `joint_terms` の `pa` 損失から VAE への勾配が `None` であることを検証。
- `TestPrincipledNorms`:
  - `test_block_matches_hand_formula_float64` (`norm in ["peri", "hybrid", "pre-qk"] × causal in [False, True]`): `PANormBlock`（float64）を手書き数式オラクル（`F.rms_norm(..., eps=RMS_EPS)`・`F.scaled_dot_product_attention`・明示残差）と `rtol=1e-12, atol=1e-12` で突合。
  - `test_hybrid_post_rmsnorm_and_qkv_vs_qk_norm_invariants`:
    - 残差枝ゼロ時：`"peri"`・`"pre-qk"` は恒等写像、`"hybrid"` は `F.rms_norm(x, (dim,), eps=RMS_EPS)` に `1e-12` 一致。
    - `"hybrid"` エンコーダ出力は `final_ln=True/False` でビット一致かつ全トークン RMS $\approx 1$。
    - `qkv.weight` の V 行 10 倍で `"pre-qk"` は注意残差が厳密 10 倍に線形スケールするのに対し `"hybrid"` は V-RMSNorm によりほぼ不変（差 $< 10^{-4}$）、Q 行 10 倍では両者とも Q-RMSNorm によりほぼ不変であることを検証。
  - `test_peri_entry_norm_invariant`: `"peri"` の `MuEmbed.norm`（入口 `RMSNorm`）が `F.rms_norm(proj(x) + pos)` に一致し、`"pre-qk"` には入口正規化がないことを `1e-12` で検証。
  - `test_pre_qk_depth_init_ratio_oracle`: 同一 seed で `enc_blocks=1` vs `4` を建て、第 0 ブロックの `proj.weight` と `fc2.weight` が厳密に $1/\sqrt{4} = 0.5$ 倍（`rtol=1e-12`）、`qkv.weight` は不変、かつ `INIT_STD / sqrt(2L)` のスケールであることを検証。
  - `test_forward_backward_finite_and_zero_cross_sample_mixing`: 全 4 `--norm` で順伝播・逆伝播が有限・非ゼロ、バッチ内サンプル 1 の改変がサンプル 0・2 の出力およびサンプル 0 損失に対するパラメータ勾配に `1e-12` で影響しないことを検証。
  - `test_zero_hidden_leakage_across_all_norms_and_general_masks`: 全 4 `--norm` × `("G", "Gs")` で隠した入力トークンからの漏れゼロ（予測・損失・エンコーダ勾配がビット一致）を検証。
  - `test_checkpoint_blocks_again_matches_across_all_norms`: 全 4 `--norm` で `again=True/False` の損失ビット一致と全勾配一致を検証。
  - `test_mup_optimizer_mults_for_scaled_enc_width`: `param="mup"`, `enc_width=512`（`2 * BASE_WIDTH`）で `PANormBlock` の `Linear.weight` と `pred.embed.weight` が `0.5`、`MuEmbed.proj.weight`・全 `RMSNorm.weight`・全 `bias`・VAE パラメータが `1.0` であることを検証。
  - `test_invalid_norm_and_enc_dims_rejected`: `norm="post"`, `enc_width <= 0`, `enc_blocks <= 0` の `ValueError` を検証。
- `TestBetaAndScaling`:
  - `test_joint_terms_beta_oracle_and_zero_pa_grad_to_vae`: float64 で `beta in [0.0, 2.5]` に対し `elbo == (nll + beta * kl) / D`、VAE 勾配が `neg_elbo(..., beta=beta) / D` のみと一致、`pa` 損失から VAE 勾配ゼロ、`beta=1.0` が無指定とビット一致を検証。
  - `test_joint_backward_micro_batch_matches_with_beta`: `beta=2.5` で `micro_batch=2` と `None` の一致を検証。
  - `test_val_rows_beta_scales_val_loss_only`: `val_nll`, `val_kl`, `kl_channels` は `beta` 不変、`val_loss == val_nll + beta * val_kl` を検証。
  - `test_enc_width_enc_blocks_scaling_and_checkpoint_round_trip`: 全 4 `--norm` で `enc_width=192, enc_blocks=3` の `ckpt.save_eval` → `pa.load` → `h_fn` / `vae_fn` / `h_halves` / `vae_halves` 往復を検証。
- `TestRun::test_train_v2_gs_peri_beta_enc_scaling_and_halves_end_to_end` (`@pytest.mark.slow`):
  - `pa.main` で `--arm Gs --norm peri --beta 2.0 --enc-width 128 --enc-blocks 3` を通し、`pa.json`・`val.jsonl`・`load`・`h_fn`・`vae_fn`・`h_halves`・`vae_halves`・`"<ck0>,<ckt>"` 対照の全 6 半視野ゼロ漏れおよび 64 px / 未知 `half` 異常系を検証。

### 3. [tests/vision/test_pa_pc.py](../../../tests/vision/test_pa_pc.py)
- `TestExactBPEquivalence`:
  - `test_v2_general_masks_principled_norms_beta_and_scaling_matches_bp`: `shape in ("t8c8", "t16c32") × arm in ("G", "Gs") × norm in ("pre", "peri", "hybrid", "pre-qk")` の全 16 通り（`conf_width=256 != enc_width=128`, `enc_blocks=3`, `beta=2.5`）について、float64・4 step（warmup + cosine decay）後の全 VAE・PA パラメータが BP 基準と `rtol=1e-10, atol=1e-10` で機械精度一致することを検証。
  - `test_beta_zero_and_beta_one_exact_oracle_and_invalid_rejected`: `beta=1.0` の無指定ビット一致、`beta=0.0` の BP 機械精度一致と生 `kl` 保持、および不正 `beta` での `ValueError` を検証。
- `TestLocalityAndAsync`:
  - `test_hidden_tokens_never_leak_for_principled_norms_and_general_masks`: `norm in ("peri", "hybrid", "pre-qk")` × `draw_general_masks` で `PAEncoderNode._encode_visible` 出力・勾配のビット不変性と隠し位置ゼロを検証。
  - `test_vae_zero_credit_for_v2_gs_peri_beta`: `Gs` + `peri` + `beta=2.0` で PA 重みを変えても `VAENode` 更新がビット一致することを検証。
  - `test_async_non_deadbeat_shuffled_schedule_converges_for_principled_norms`: `norm in ("peri", "hybrid", "pre-qk")` × `Gs` で非デッドビート・シャッフル非同期スケジュール（160 sweep、最終同期なし）にて $r \to 0$（`atol=1e-9`）, $\lambda \to -g_{\text{in}}$（`rtol=1e-8, atol=1e-9`）への収束を検証。
  - `test_alpha_zero_degenerates_to_pc_for_principled_norms`: `norm in ("peri", "hybrid", "pre-qk")` で `lam=inf, r=inf`（$\alpha=0$）にて $\lambda \equiv 0$, $r \to -g_{\text{in}}$（`rtol=1e-10, atol=1e-10`）への退化を検証。
- `TestPCRun::test_end_to_end_v2_gs_hybrid_beta_enc_scaling_and_pa_halves` (`@pytest.mark.slow`):
  - `pa_pc.main` で `--arm Gs --norm hybrid --beta 2.0 --enc-width 128 --enc-blocks 3` を通し、`pa.h_fn`・`pa.vae_fn`・`pa.h_halves`・`pa.vae_halves`・`"<ck0>,<ckt>"` への直接ロードを検証。

### 4. [tests/vision/test_fnd_guard.py](../../../tests/vision/test_fnd_guard.py)
- `TestHiresHalfSets::test_hires_shrinkage_oracle_matches_lo_bit_for_bit_and_rejects_shift`:
  - 64 px データを 2×2 拡大した `hires` に縮小関数を渡した `half_sets(..., hires=hi)` が 64 px の `half_sets(pixel_halves)` と全 4 split（`ref`, `train`, `val`, `eval`）×全 6 半視野でビット単位一致し、1 フレームずれで `ValueError("differ from the places")` になることを検証。
- `TestPACodesHalves::test_vae_and_h_halves_zero_leakage_and_comma_ckpt_init_h_at_vae`:
  - `("t8c8", "pre")`, `("t8c8", "peri")`, `("t16c32", "hybrid")`, `("t16c32", "pre-qk")` の全 4 組 × 全 6 半視野で、`vae_halves`・`h_halves`・`"<ck0>,<ckt>"` の反対側半視野画素書き換えに対するビット不変（ゼロ漏れ）、内側書き換えでの変化、step-0 エンコーダと step-$t$ VAE の合成一致、64 px / 未知 `half` での `ValueError` を検証。
- `TestNowCliHiresPca`:
  - `test_pca_half_fn_passthrough_and_projection`: `raw_dim <= d` の素通しと `raw_dim > d` の決定論的射影を検証。
  - `test_cli_now_hires_and_pca_for_wide_and_narrow_codes_and_errors`: `fnd_guard.main(["now", ... --places ... --pca --hires-root ...])` が広次元・狭次元コードの双方で全 6 ペアの有効 JSON を出力し、`--code pca --hires-root` で `ValueError`、`--code` と `--places` の同時指定／両方省略で `SystemExit` になることを検証。

### 5. [tests/vision/test_fnd_dyn.py](../../../tests/vision/test_fnd_dyn.py)
- `TestRows::test_three_layer_gru_row_and_cli`: `future` / `past` 両方向での `gru_rows(..., layers=3)` および CLI `gru --layers 3` の正常出力と有限値を検証。
- `TestRows::test_same_frames_public_export`: `fnd_dyn.same_frames` の公開エクスポートと low/hires 読込を検証。

## 検証結果

- `uv run --no-sync ruff check` / `ruff format --check`（対象 5 ファイル）: **0 エラー、全ファイル整形済み**（注：サンドボックス内のオフライン制限により `just format` 内の `uv run` が PyPI 解決で失敗するため `--no-sync` で検証）。
- `uv run --no-sync pyright`（対象 5 ファイル）: **0 errors, 0 warnings, 0 info**。
- `uv run --no-sync pytest`（並行動作していた `plan-implementer` の実装に対して実行）:
  - 非 slow 全 185 件 + 新規 slow 2 件（`test_pa.py` / `test_pa_pc.py` の v2 E2E）すべて **PASS（0 warnings）**。
- `exp/` および `mujou/` への変更: **0 行**（`spec-test-author` の責務を厳守）。
