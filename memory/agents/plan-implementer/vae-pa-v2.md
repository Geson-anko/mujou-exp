# VAE → PA v2 実装ログ（`plan-implementer`）

## 変更ファイル（`exp/` 配下のみ）

- [exp/vision/tok_vae.py](../../../exp/vision/tok_vae.py):
  - `neg_elbo(..., *, beta: float = 1.0)` を追加。`0.0 <= beta < math.inf` を検証（負値・`nan`・`inf` で `ValueError`）。
  - `loss` は `beta == 0.0` で `nll`、`beta == 1.0` で `nll + kl`（既存ビット一致）、その他で `nll + beta * kl`。`"kl"` と `"kl_channels"` は $\beta$ なしの素の KL を維持。
- [exp/vision/pa.py](../../../exp/vision/pa.py):
  - `ARMS` に `"G"`, `"Gs"` を追加、`NORMS = ("pre", "peri", "hybrid", "pre-qk")`、`RMS_EPS = 1e-6` を定義し、`__all__` を計画書通りに更新。
  - `draw_general_masks(b, times, grid, gen)` を実装（前向き外挿・後ろ向き外挿・全時刻空間チューブの 3 種を均等 $1/3$ 抽選、中間時刻のみ補間は 0 件、面積制約 $[\lceil 0.25 g^2 \rceil, \lfloor 0.75 g^2 \rfloor] \cap [1, g^2 - 1]$、境界検証 `b < 0 or times < 2 or grid < 2`、`b == 0` 対応）。
  - `MuEmbed` に任意 `norm: nn.Module | None = None` を追加（既定 `None` で `state_dict` 完全後方互換）。
  - `PANormBlock`, `PAViTPart`, `PAEncoder`, `encode_encoder` を実装し、`encode_pa` と `_attend_pa` を対応させた。
  - `_resolve_conf`, `_init_pa_parts`, `_init_pa_predictor` を実装し、`build` に `norm`, `enc_width`, `enc_blocks` を追加。
  - `joint_terms`, `joint_backward`, `val_rows`, `_optimizer`, `train`, `load`, `main` へ `beta`, `norm`, `enc_width`, `enc_blocks` および `"G"`/`"Gs"`（`pa_val`・`scaled` 含む）を組み込み、`pa.json` に `beta`, `norm`, `enc_width`, `enc_blocks` を保存・`load` で自動復元。
  - `vae_halves`, `h_halves`（`"<PA ckpt>,<VAE ckpt>"` 対応）を実装。
- [exp/vision/pa_pc.py](../../../exp/vision/pa_pc.py):
  - `_encode_tokens` を `pa.encode_encoder` への薄い委譲に統合し、`PAEncoder` に対応。
  - `VAENode`, `VAEPAPC` に `beta: float = 1.0`（有限非負検証付き）を追加し、`_elbo_grad` で $\beta$-ELBO を局所微分。
  - `PAEncoderNode`・`VAEPAPC` で `TokenEncoder | PAEncoder` を受け入れ、`make_optimizers` に `enc_width: int | None = None` を追加。
  - `train`, `main` に `beta`, `norm`, `enc_width`, `enc_blocks`, `"G"`/`"Gs"` を組み込み、`pa.json` 記録を `pa.py` と統一。
- [exp/vision/fnd_dyn.py](../../../exp/vision/fnd_dyn.py):
  - 既存の `_same_frames` を `same_frames` として公開（`__all__` 追加、`_same_frames = same_frames` で後方互換維持）。計画書のインターフェース案 4 節に従い `fnd_guard.py` から公開関数として参照。
- [exp/vision/fnd_guard.py](../../../exp/vision/fnd_guard.py):
  - `_role_stacks` と `half_sets(..., *, hires: Path | None = None)` に 128 px `hires` 対応を追加（`sets_and_ref(..., hires=hires)` + `same_frames`）。
  - `_pca_half_fn` を追加し、`raw_dim <= d` は素通し、`raw_dim > d` は各軸 `("left", "right")`, `("top", "bottom")`, `("early", "late")` で `ref` 両半視野を CPU 上に集約して `pca.fit_pca` を当てはめる（`_pixel_half_fn` もこれへ委譲）。
  - `now` サブコマンドに `--pca`, `--hires-data`, `--hires-root` を追加し、`bool(code) == bool(places)` で `SystemExit`、`hires` と `--code pca` の併用で `ValueError` を送出。

## 主な設計判断

1. **v1 チェックポイント・既存テストとの `state_dict` 互換 (`pa.build` / `pa.load`)**:
   - `norm == "pre"` かつ `total_blocks == 4 * conf.model.blocks`（`enc_blocks is None` または `enc_blocks == 4 * conf.model.blocks`）のとき、従来の `build_jepa` → `TokenEncoder`（4 `ViTPart`）経路を維持した。これにより、`pa.json` に `"enc_blocks": 4` を保存した v2 の `norm="pre"` ランも v1 チェックポイントも `pa.load` で同一の `state_dict` キー構造（`parts.0..3`）へ復元される。
   - `norm != "pre"` または `total_blocks != 4 * conf.model.blocks` のとき `PAEncoder([PAViTPart(blocks, embed=embed, norm=out_norm)])` を構築する。
2. **`"pre-qk"` 深さスケール初期化のブロック 0 再現性 (`_init_pa_parts`)**:
   - `PANormBlock` のインスタンス生成後に `torch.manual_seed(seed)` を再セットしてから `_init_pa_parts` でブロック順に重みを初期化する。さらに `proj.weight`・`fc2.weight` は `INIT_STD` で引いた直後に `1 / sqrt(2 * total_blocks)`（および muP 時は `k**-0.5`）を掛けるため、同一 `seed` で `enc_blocks=1` と `enc_blocks=4` を建てたときの第 0 ブロック比率は厳密に `0.5`（0 ulp 誤差）となる。
3. **局所性・非同期性の確認 (`pa_pc.py`)**:
   - `VAENode` の $\beta$-ELBO 勾配はノード内 autograd に閉じ、`mu` を detach して単方向ポート送信する。
   - `PAEncoderNode` の `PANormBlock` / `MuEmbed.norm` はすべてノード内に閉じ、隠したトークンは `take(x, keep)` で Attention 前に破棄されるため漏れゼロ。ノードをまたぐ `.backward()` やグローバルバリアは存在しない。
4. **`val_rows` の `val_loss` float64 集約 (`pa.py`)**:
   - `nll`（$\sim 8 \times 10^5$）に対して `kl` が小さいとき float32 で `out["nll"] + beta * out["kl"]` を足すと桁落ちして `val_nll + beta * val_kl`（float64 集約値）と一致しなくなるため、`val_rows` 内では `out["nll"].double()` と `out["kl"].double()` から `val_loss` を計算して集約する形にした。

## 検証結果

- `uv run --no-sync ruff check`（対象 5 ファイル）: パス
- `uv run --no-sync ruff format --check`（対象 5 ファイル）: パス
- `uv run --no-sync pyright`（対象 5 ファイル）: 0 errors, 0 warnings, 0 info
- `pytest`（`test_tok_vae.py`, `test_pa.py`, `test_pa_pc.py`, `test_fnd_guard.py`, `test_fnd_dyn.py`）: fast 185/185 パス、v2 エンドツーエンド slow 2/2 パス

## 計画逸脱・IF 変更通知

- 計画書からの逸脱なし。公開 IF はすべて [memory/agents/implementation-planner/vae-pa-v2.md](../implementation-planner/vae-pa-v2.md) の指定通り。
- `tests/` および `mujou/` は一切編集していない。

## 統合検証ログ（Integration & Verification）

並列実行された `exp/`（`plan-implementer`）と `tests/`（`spec-test-author`）の統合検証を実施した。

- **フォーマット・Lint**:
  - `uv run --no-sync ruff format`（対象 10 ファイル）: 差分 0（`10 files left unchanged`）
  - `uv run --no-sync ruff check exp/ tests/` / `ruff format --check exp/ tests/`: 全 491 ファイル整形済み・0 エラー
- **型検査**:
  - `uv run --no-sync pyright`: `0 errors, 0 warnings, 0 info`
- **テスト**:
  - `uv run --no-sync pytest tests/vision/test_tok_vae.py tests/vision/test_pa.py tests/vision/test_pa_pc.py tests/vision/test_fnd_guard.py tests/vision/test_fnd_dyn.py -v`: **198 passed**（slow テスト含む、0 failed、0 skipped、0 warnings、167.11s）
  - リポジトリ全体の非 slow 回帰確認 `uv run --no-sync pytest -m "not slow" -q`: **2036 passed**（`tests/vision/` 配下は全件パス。`tests/lib/fleet/test_worker.py` の 7 件のみサンドボックスによる `ps` 実行制限 `PermissionError`、12 skipped は CUDA 非搭載環境のため）
- **保護対象・理論整合**:
  - `git diff -- mujou exp/vision/models.py exp/vision/jepa.py`: 差分ゼロ
  - `pa_pc.py` における `VAENode`・`PAEncoderNode`・`PAPredictorNode` のノード間局所性（ノードまたぎ `.backward()` なし、隠したトークンは Attention 前に破棄）と PC-ALM 平衡点・非同期収束・$\alpha=0$ 退化のテスト全通過を確認
- **統合バグ修正**: なし（並列実装と仕様テストがそのまま 100% 整合）
