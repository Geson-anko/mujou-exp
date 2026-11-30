# vae-pa-v2 レビュー

対象: `git diff`（`exp/vision/tok_vae.py`, `exp/vision/pa.py`, `exp/vision/pa_pc.py`, `exp/vision/fnd_dyn.py`, `exp/vision/fnd_guard.py`, `exp/vision/results/vae_pa/worker.py`, および `tests/vision/` 配下の対応 5 テストファイル）を [memory/agents/implementation-planner/vae-pa-v2.md](../implementation-planner/vae-pa-v2.md) および [exp/vision/plans/vae-pa-v2.md](../../../exp/vision/plans/vae-pa-v2.md) と突合。

## verdict: approve

must-fix はなし。計画書の公開インターフェース・数式仕様（$\beta$-ELBO、汎化時空間マスク `G`/`Gs`、原則的正規化 `pre`/`peri`/`hybrid`/`pre-qk`、エンコーダ規模スケーリングと muP、`pa.json` の保存・v1 後方互換復元、`fnd_guard.py` の 128 px アライメントと `--pca`、`pa.h_halves`/`pa.vae_halves` の漏れゼロ保証、PC-ALM の BP 機械精度一致と局所性・非同期性）をすべて満たし、`mujou/`・`exp/vision/models.py`・`exp/vision/jepa.py` への差分ゼロを確認した。should-fix 4 件（うち 1 件は作業ツリーに残存する別タスク由来ファイルの切り分け注意）と nit 4 件を報告する。

## must-fix

なし。

## should-fix

1. `exp/vision/results/vae_pa/worker.py:517-626, 1097-1128`
   - 問題: 本タスクの対象外である `worker.py`（v1 P3 `t16c32` 用の `p3_t16_specs` / `--preset p3t16`）が未コミット差分として作業ツリーに混在している。そのままコミットすると vae-pa-v2 のコミットに無関係な変更が混ざる。
   - 根拠: [memory/agents/implementation-planner/vae-pa-v2.md](../implementation-planner/vae-pa-v2.md) L117「`exp/vision/results/vae_pa/worker.py` 等、実験運用スクリプトの更新は本仕様確定後の別タスクとし、今回は触れない」、および `AGENTS.md` 開発原則 3（diff を要求範囲に絞る）。実装担当の記録上も本タスクで編集していない既存の作業ツリー差分とみられるため、コミット時に分離・退避すること。
   - 確信度: 高

2. `exp/vision/pa_pc.py:970`（および既存の `:817`）
   - 問題: `pa_pc.train` が他モジュールの private 関数 `pa._resolve_conf(conf, enc_width)` を直接呼び出している（既存の `pa._mup_mults` 呼び出しも同様）。
   - 根拠: skill `refactor-conventions`「カプセル化: 1 つのモジュールの中だけで使う関数には `_` を付ける」。`pa.py` と `pa_pc.py` で共有する設定解決ヘルパーは公開関数にするか、`pa_pc.py` から `_` プレフィックスを跨がない設計に揃えるのが望ましい。
   - 確信度: 高

3. `exp/vision/fnd_guard.py:605-614` および `:372-376`
   - 問題: `fnd_guard now --places ... --pca --hires-data ...` 実行時、`main` L606 で `sets_and_ref(..., hires=hires)` を呼んで 128 px 参照スタック `ref`（5,998 スタックで約 2.35 GB uint8）を読み込み、そのままローカル変数 `ref` を保持した状態で L614 の `half_sets(..., hires=hires)` を呼ぶため、`half_sets` L449 でもう一度同じ `sets_and_ref` と `check_places` が走り、一時的に `ref` が 2 重にメモリ常駐する。また `_pca_half_fn` L372-376 のループでは前軸の巨大な `x`（`enc_width=512..1024` で 3〜6 GB）を解放しないまま次軸の `torch.cat` を組み立てるため、CPU RAM ピークが膨らむ。
   - 根拠: 動作と数値結果は正しいが、[memory/agents/implementation-planner/vae-pa-v2.md](../implementation-planner/vae-pa-v2.md) L189 で広次元半視野 PCA の CPU RAM 消費を想定リスクとして挙げている。`half_sets` 呼び出し前に `ref` を解放（または共有）し、`_pca_half_fn` 各軸末で中間テンソルを解放するだけで不要な I/O と数 GB のピーク RAM を削れる。
   - 確信度: 高

4. `exp/vision/pa.py:419-420`（`PANormBlock.__init__`）
   - 問題: `if heads < 1 or dim % heads != 0:` は `dim == 0` や負の倍数（例: `dim = -64, heads = 4`）を通過させてしまう。例外メッセージは `"dim {dim} is not a positive multiple of heads {heads}"` と書かれており条件と食い違う。
   - 根拠: `PANormBlock` は `__all__` に公開された公開クラスであり、`dim < 1` の境界チェックが抜けている（`pa.build` 経由では `_resolve_conf` / `ModelConf` が先に弾くため実害は小さい）。
   - 確信度: 高

## nit

1. `tests/vision/test_fnd_guard.py:340-355`（`TestNowCliHiresPca::test_pca_half_fn_passthrough_and_projection`）
   - 問題: private 関数 `_pca_half_fn` を直接 import して単体テストしている。直後の `test_cli_now_hires_and_pca_for_wide_and_narrow_codes_and_errors` が公開 CLI 経由で広次元・狭次元双方を網羅しているため、直接テストは最小限または公開 IF 経由へ寄せる余地がある。
   - 根拠: skill `testing-strategy`「公開インターフェースと観測可能な振る舞いをテストする。内部実装の詳細はできるだけ見ない」（ただし計画書 L86 で `_pca_half_fn` を明記していたため軽微）。
   - 確信度: 中

2. `exp/vision/pa.py:1592-1597`（`_check_size`）
   - 問題: `vae_halves` / `h_halves` から 64 px 入力で呼ばれた際の `ValueError` メッセージが `"fnd_dyn encode --hires-data <the 128 px data_version>"` となっており、`fnd_guard now` 経由でも `fnd_dyn encode` を案内してしまう。
   - 根拠: 計画書 L62 の要件（`--hires-data` を含む `ValueError`）自体は満たすが、文言を中立にすると利用者に親切。
   - 確信度: 高

3. `exp/vision/pa.py:539-540`（`PAEncoder.forward`）
   - 問題: `PAViTPart.__init__` は `norm: nn.Module | None = None` を許容し `PAViTPart.forward` も `None` を扱うが、`PAEncoder.forward` は `assert embed is not None and norm is not None` を課している。`pa.build` 経由では常に非 `None`（`LayerNorm` / `RMSNorm` / `Identity`）が渡るため現状問題は起きないが、直接構築時に非対称。
   - 根拠: `exp/vision/pa.py:499, 513, 540`。
   - 確信度: 高

4. `exp/vision/pa_pc.py:13` および `exp/vision/pa.py:1-70`
   - 問題: `pa_pc.py` モジュール冒頭 docstring の `PAEncoderNode` 説明が `owns encoder: TokenEncoder only` のままになっており（クラス docstring は `TokenEncoder or PAEncoder` へ更新済み）、`pa.py` モジュール冒頭 docstring も v1 構成のみの説明のまま残っている。
   - 根拠: `exp/vision/pa_pc.py:13` vs `:516`、`exp/vision/pa.py:1-70`。
   - 確信度: 高

## 検証結果

- `just run`: サンドボックス内のオフライン制限により `uv run pre-commit run -a` が `maturin` の PyPI 解決で失敗（環境制約）。代替として同等の全ゲートを `--no-sync` で実行しすべて通過:
  - `uv run --no-sync ruff check exp/ tests/`: pass（`All checks passed!`）
  - `uv run --no-sync ruff format --check exp/ tests/`: pass（`491 files already formatted`）
  - `uv run --no-sync pyright`: pass（`0 errors, 0 warnings, 0 info`）
  - `uv run --no-sync pytest tests/vision/test_tok_vae.py tests/vision/test_pa.py tests/vision/test_pa_pc.py tests/vision/test_fnd_guard.py tests/vision/test_fnd_dyn.py -v`: pass（**198 passed**, 0 failed, 0 skipped, 0 warnings, 164.38s — slow テスト含む）
  - `git diff -- mujou exp/vision/models.py exp/vision/jepa.py`: 差分ゼロ、`git submodule status` クリーン、`git diff --check` クリーン
