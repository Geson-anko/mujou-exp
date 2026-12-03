# Arm `G2` レビュー

## verdict: request-changes

## must-fix

1. **`exp/vision/pa.py:1082-1087` および `exp/vision/pa.py:1207-1221`（`joint_backward` における `micro_batch < batch` × `vis_weight > 0.0` の勾配不一致バグ）**
   - **問題**: `pa_terms` は `vis_weight > 0.0` のとき `vis_per[has_vis].mean()` を**そのチャンク内の `has_vis` 行数**で平均する。一方 `joint_backward` は各 micro-batch で `joint_terms` を独立に呼び `(terms["loss"] / chunks).backward()` で合算している。`G2` では cross-stack 行（約 2/3）が `has_vis == False` となるため、`micro_batch < batch` のときチャンク間で `has_vis.sum()` が不均等（0 を含む）になり、full-batch の `joint_terms` および `pa_pc` と損失・勾配が一致しない。
   - **根拠・再現手順**: `joint_backward` の docstring（`exp/vision/pa.py:1181-1184`）は full-batch と同一の損失・勾配になることを契約している。再現例: `b=4, micro_batch=2, vis_weight=0.5` でチャンク 0 が cross-stack 2 件（`has_vis=[False, False]`）、チャンク 1 が `[tube, cross-stack]`（`has_vis=[True, False]`）の場合、full-batch では可視項が `0.5 * vis_per[2]` だが、micro-batch では `(0.0 + 0.5 * vis_per[2]) / 2 = 0.25 * vis_per[2]` と勾配が 1/2 に歪む（チャンク間で tube 件数が 1 件と 2 件ならサンプル重みも不均一になる）。`v2s2_specs()` の 5 本は `vis_weight=0.0` のため直接は踏まないが、`G2` + `--vis-weight > 0` + `--micro-batch`（8 GB / 12 GB GPU で `worker.py` が自動付与）の組み合わせで静かに誤った勾配を生む。
   - **確信度**: 高

2. **`exp/vision/pa.py:1587-1589` および `exp/vision/pa_pc.py:1150-1158`（`pa_val` に `s_max` が渡されていない）**
   - **問題**: `pa_val`（`exp/vision/pa.py:1245-1276`）に `G2` 用の引数 `s_max: int = 1` と動画長チェック `f"G2 s_max={s_max} fits in no validation video"` が追加されているにもかかわらず、`pa.train`（`exp/vision/pa.py:1587`）と `pa_pc.train`（`exp/vision/pa_pc.py:1150`）のいずれも `s_max=s_max` を渡していない。そのため `--arm G2 --s-max 8` で実行しても `val.jsonl`（`val_pred`, `val_rel`）は常に `s_max=1`（`deltas in {-1, 0, +1}`）のみで評価され、`s_max` 引数もコードベース内で未参照となっている。
   - **根拠**: 仕様「データサンプリング（`train` および `pa_val` で `arm == "G2"` のとき）: 訓練・検証とも、密な 0.8 s stack `x`（`frames=8, stride=1`）と、オフセット `deltas[i] * frames * stride` フレームずれた密な stack `x_target` を動画境界を跨がずに引く」および `pa_val` 自体の `s_max` 追加実装。なお、`Es`/`Fs`/`Gs`（`s=1` 固定）や `Ls`（0.8 s 固定）に揃えて検証を `s_max=1` 固定にする意図であれば、`pa_val` の docstring に明記しつつ未使用の `s_max` 引数（または呼び出し側の渡し忘れ）を整理する必要がある。
   - **確信度**: 高（未配線の事実自体は高、`s_max=s_max` を渡すべきか `s_max=1` 固定が意図かの判断は orchestrator 裁定）

## should-fix

1. **`tests/vision/test_pa.py`（`draw_stack_pairs` と `pa_val(..., arm="G2")` の直接ユニットテスト欠如）**
   - **問題**: 新規公開関数 `draw_stack_pairs`（`exp/vision/pa.py:446-478`, `__all__` 追加）および `pa_val` の `arm == "G2"` 分岐（`exp/vision/pa.py:1265-1296`）が、`TestG2Arm` で直接テストされていない（`test_train_g2_hybrid_pb1_smoke_and_codes` による間接通過のみ）。既存の `draw_tubelet_spaced` / `draw_lookahead` / `pa_val(..., "G"/"Gs")` にはすべて専用の単体テストがある。
   - **根拠**: skill `testing-strategy`（公開インターフェースの正常系・境界条件・理論オラクル検証）。`deltas[i] * frames * stride` の厳密フレーム一致・動画境界非跨ぎ・`delta == 0` 同一性・動画長超過時の `ValueError`・`pa_val` の `s_max` 反映が未検証であり、must-fix #2 の見落としにも直結している。
   - **確信度**: 高

2. **`exp/vision/pa_pc.py:1014-1020`（`VAEPAPC.__init__` で `linear_pred` と `two_stack` の排他検証が抜けている）**
   - **問題**: `lookahead and two_stack` は `ValueError` で拒否しているが、`LinearKoopmanPredictor`（`linear_pred=True`）と `two_stack=True` の組み合わせは検証されず、実行時に `PAPredictorNode` が `pred_mask` を黙殺して `LinearKoopmanPredictor` 分岐へ入る。
   - **根拠**: skill `refactor-conventions`（境界での早い失敗）。`train(..., arm="G2")` 経由では発生しないが、`VAEPAPC` 公開コンストラクタの境界検証として不整合。
   - **確信度**: 高

## nit

1. **`exp/vision/pa_pc.py:557-590`**: `VAENode.on_update` で `not learn` / `learn` の 2 箇所に同一の `out_msg` 組み立てと `if self._two_stack:` ブロックが重複している（確信度: 高）。
2. **`exp/vision/pa_pc.py:29` / `exp/vision/pa.py:2017`**: `pa_pc.py` モジュール docstring の対応腕記述（`G/Gs` のみ言及）および `pa.py` の `--s-max` CLI ヘルプ（`"Es/Gs max tubelet spacing"`）に `G2` が未反映（確信度: 高）。
3. **`exp/vision/pa_pc.py:459, 660, 817`**: `DictSpec[Any]` 仮引数自体にはコメントがなく、コンストラクタ本体側の属性宣言にコメントが置かれている（確信度: 中）。

## 検証結果
- `just run`: サンドボックス内のネットワーク制限により `uv run pre-commit` が `mujou` の再ビルド（PyPI からの `maturin` 取得）を試みて失敗（環境制約）。代わりに `--no-sync` で全チェックを実行した。
- `SKIP=uv-lock uv run --no-sync pre-commit run --files exp/vision/pa.py exp/vision/pa_pc.py exp/vision/results/vae_pa/worker.py tests/vision/test_pa.py tests/vision/test_pa_pc.py tests/vision/results/vae_pa/test_v2_ops.py`: **pass**（ruff / ruff-format / pyupgrade / codespell / pygrep-hooks 全通過）
- `uv run --no-sync ruff format --check exp/ tests/ && uv run --no-sync ruff check exp/ tests/ && uv run --no-sync pyright`: **pass**（0 errors, 0 warnings）
- `uv run --no-sync pytest tests/vision/test_pa.py tests/vision/test_pa_pc.py tests/vision/results/vae_pa/test_v2_ops.py -v`: **pass**（171/171 passed、slow テスト含む）
- 保護ファイル（`mujou/`, `exp/vision/models.py`, `exp/vision/jepa.py`, `exp/vision/fnd_jepa.py`）: 未変更を確認（`git status`, `git submodule status mujou`）
