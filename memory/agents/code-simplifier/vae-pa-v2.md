# vae-pa-v2 仕上げ・簡素化記録（`code-simplifier`）

`memory/agents/code-reviewer/vae-pa-v2.md` と `memory/agents/algorithm-reviewer/vae-pa-v2.md` の `should-fix`・有用な `nit` を反映した。保護対象ファイル（`exp/vision/results/vae_pa/worker.py`・`mujou/`・`exp/vision/models.py`・`exp/vision/jepa.py`）は一切編集していない。

## 変更ファイルと要約

1. `exp/vision/pa.py`
   - `_resolve_conf` → 公開ヘルパー `resolve_conf`、`_mup_mults` → 公開ヘルパー `mup_mults`、および `encoder_width(mods, enc_width=None)` を追加してすべて `__all__` へ登録（モジュール境界をまたぐ private 呼び出しを解消）。
   - `encoder_width` は `mods.encoder` 内の `PatchEmbed.proj.out_features` から実際の出力幅を取得し、`enc_width` が明示され食い違う場合は `ValueError` を送出。`_optimizer` でこれを使用。
   - `PANormBlock.__init__` の境界チェックを `if dim < 1 or heads < 1 or dim % heads != 0:` に修正。
   - `PAEncoder.forward` および `encode_encoder` で `norm is None` を `PAViTPart.forward` と対称に扱うよう修正。
   - `_check_size` の `ValueError` 文言を `"pass --hires-data <the 128 px data_version>"` に中立化（`fnd_dyn encode` / `fnd_guard now` 双方に整合）。
   - モジュール冒頭 docstring を v2（`--beta`, `G`/`Gs`, `--norm`, `--enc-width`, `--enc-blocks`, `TokenEncoder`/`PAEncoder`, `h_halves`/`vae_halves`）に合わせて同期。

2. `exp/vision/pa_pc.py`
   - `train` の `pa._resolve_conf` 呼び出しを `pa.resolve_conf` へ変更し、`pa` の private 呼び出しを 0 件に解消。
   - `make_optimizers` で `pa.encoder_width(mods, enc_width)` と `pa.mup_mults(mods, width)` を使うよう変更（`enc_width=None` で実幅自動推論、明示値との不一致は `ValueError`）。
   - モジュール冒頭 docstring を v2（`--beta`, `G`/`Gs`, `--norm`, `--enc-width`, `--enc-blocks`, `TokenEncoder | PAEncoder`, `Predictor | LinearKoopmanPredictor`, `h_halves`/`vae_halves`）に合わせて同期。

3. `exp/vision/fnd_guard.py`
   - `half_sets` に任意の事前読み込み `sets_ref` 引数を追加し、`main()` の `now` サブコマンド（`--code pca` および `--places ... --pca`）で `sets_and_ref` を 1 回だけ呼び出して `half_sets` へ渡したのち `del sets_ref` で解放（128 px `ref` ~2.35 GB の重複ロード・二重常駐を解消）。
   - `_pca_half_fn` の軸ループで中間連結リスト `parts` と連結後テンソル `x` を `torch.cat` / `pca.fit_pca` 直後に `del` し、ピーク CPU RAM を削減。

4. `tests/vision/test_pa.py`
   - `TestPrincipledNorms::test_block_matches_hand_formula_float64`（および `_hand_block_forward`）を非単位 `RMSNorm.weight` での明示的手計算式オラクル一致検証に強化。
   - `_optimizer` の `enc_width=None` 自動推論および不一致 `ValueError`、`PANormBlock(dim=0, ...)` / 負値等の `ValueError`、`PAEncoder(..., norm=None)` 対称性のテストを追加。

5. `tests/vision/test_pa_pc.py`
   - `TestLocalityAndAsync::test_masked_out_nans_surviving_row_matches_single_sample_bp_v2` を追加（`norm="peri"`, `Gs`, `beta=2.5`, float64 でマスク外 NaN 遮断＋生き残り行更新の単一サンプル BP 機械精度一致、および全 False マスク＋全 NaN 入力でのパラメータ完全不変を検証）。
   - `TestLocalityAndAsync::test_make_optimizers_infers_enc_width_and_rejects_mismatch` を追加（`TokenEncoder` / `PAEncoder` 双方で `enc_width=None` 自動推論と不一致 `ValueError` を検証）。

## 検証結果

- `uv run --no-sync ruff format exp/vision/pa.py exp/vision/pa_pc.py exp/vision/fnd_guard.py tests/vision/test_pa.py tests/vision/test_pa_pc.py`: pass（`5 files left unchanged`）
- `uv run --no-sync ruff check exp/ tests/`: pass（`All checks passed!`）
- `uv run --no-sync pyright`: pass（`0 errors, 0 warnings, 0 info`）
- `uv run --no-sync pytest tests/vision/test_tok_vae.py tests/vision/test_pa.py tests/vision/test_pa_pc.py tests/vision/test_fnd_guard.py tests/vision/test_fnd_dyn.py -q`: pass（**202 passed** in 165.39s）
- `git diff -- mujou exp/vision/models.py exp/vision/jepa.py`: 差分ゼロ
