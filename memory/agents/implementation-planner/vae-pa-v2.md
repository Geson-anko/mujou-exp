# VAE → PA v2 実装計画書

## 概要

128 px の tubelet VAE（[exp/vision/tok_vae.py](exp/vision/tok_vae.py)）と第 2 段 PA（[exp/vision/pa.py](exp/vision/pa.py)・[exp/vision/pa_pc.py](exp/vision/pa_pc.py)）の同時学習を v2 仕様へ拡張する。具体的には、VAE 滑らかさ軸 `--beta`、中間時間補間を廃した汎化時空間マスク `G` / `Gs`（`draw_general_masks`）、`LayerScale` を置き換える原則的正規化 `--norm`（`pre` / `peri` / `hybrid` / `pre-qk`）、エンコーダ規模軸 `--enc-width` / `--enc-blocks`、および 128 px 空間穴埋め評価のための [exp/vision/fnd_guard.py](exp/vision/fnd_guard.py)（`now --hires-data --pca`）と `pa.h_halves` / `pa.vae_halves` を、既存コードと全既存テストの後方互換性を 100% 保ったまま実装する。

## 仮説と判定基準

研究計画の正本は [exp/vision/plans/vae-pa-v2.md](../../exp/vision/plans/vae-pa-v2.md) を参照。実装フェーズ自体の完了条件（Stage 0）および実験評価の判定基準（Stage 1〜3）は次のとおり。

- **実装フェーズの完了条件**:
  - `just run`（`format` → `test` → `type`）が既存テスト 79+ 件および新規理論オラクルテスト含めすべて通過する。
  - `mujou/` サブモジュール、および V0〜V18 用 `exp/vision/models.py`・`exp/vision/jepa.py` への差分がゼロである。
  - `pa_pc.py` が全 `--norm` モード・`G`/`Gs`・`--beta != 1.0`・`--enc-width`/`--enc-blocks` において `pa.py`（BP）と float64 で機械精度一致する。
- **実験の判定基準（結果を見る前に固定、`plans/vae-pa-v2.md` 4 節）**:
  - **必須で勝つ相手**: 同時刻 `VAE@t`（`vae_fn` / `vae_halves`）、および step 0 `init-h` / `init-h@vae`（`<ckpt0>,<ckptt>`）。`pca` は参考値として併記するのみであり、合否ゲートに使わない。
  - **3 本柱の合格（held-out Zurich、モデル選択は `val` のみ）**:
    1. **未来（`fnd_dyn gru --dir future --layers 2` / `3`）**: $\overline{\log R_{\text{copy}}}$・$\overline{\log R_{\text{clim}}}$ の両方で `VAE@t`・`init-h`・`init-h@vae` を上回る（$z=2$ ブロック区間で `a_better`）。
    2. **過去（`fnd_dyn gru --dir past --layers 2` / `3`）**: 同上。
    3. **空間穴埋め（`fnd_guard now --hires-data ... --pca`、`pa:h_halves`）**: 空間半視野 4 ペア（`left<->right`, `top<->bottom`）の $R_{\text{copy}}$・$R_{\text{clim}}$ で `VAE@t`・`init-h`・`init-h@vae` を上回る。
  - **健全性ガード**: `used > 0`、`rank > 1`、全指標有限値、step 2000 → 最終 step で非劣化。

## 公開インターフェース案

### 1. `exp/vision/tok_vae.py`

- `def neg_elbo(vae: TubeletVAE, x: Tensor, u: Tensor, eps: Tensor, *, beta: float = 1.0) -> dict[str, Tensor]:`
  - `x`: uint8 `(B, n, 3, S, S)`、`u`: float `(B, n, 3, S, S)`、`eps`: float `(B, T, G, G, C)`。
  - 検証: `not (0.0 <= beta < math.inf)` で `ValueError`。
  - 戻り値: `"loss"` が `nll + (kl if beta == 1.0 else beta * kl)` になる（`"kl"` と `"kl_channels"` は $\beta$ を掛けない素の KL 値を保持）。

### 2. `exp/vision/pa.py`

- 定数追加・更新:
  - `ARMS = ("T0", "S1", "E1", "Es", "F1", "Fs", "D1", "Ds", "Ls", "G", "Gs")`
  - `NORMS = ("pre", "peri", "hybrid", "pre-qk")`
  - `RMS_EPS = 1e-6`
  - `__all__` に `"NORMS"`, `"PAEncoder"`, `"PANormBlock"`, `"PAViTPart"`, `"RMS_EPS"`, `"draw_general_masks"`, `"encode_encoder"`, `"h_halves"`, `"vae_halves"` を追加。
- 汎化マスク:
  - `def draw_general_masks(b: int, times: int, grid: int, gen: torch.Generator) -> Tensor:`
    - 戻り値: `(b, times * grid * grid)` `torch.bool`（`True` = 隠す、time-major）。`b < 0 or times < 2 or grid < 2` で `ValueError`。`b == 0` は `(0, times * grid * grid)`。
    - 各サンプルが均等確率 $1/3$ で (a) 前向き外挿（$k \sim \{1,\dots,\text{times}-1\}$ で $t \ge k$ 全隠し）、(b) 後ろ向き外挿（$k \sim \{1,\dots,\text{times}-1\}$ で $t < k$ 全隠し）、(c) 全時刻空間チューブ（$h \times w \in [\lceil 0.25 g^2 \rceil, \lfloor 0.75 g^2 \rfloor] \cap [1, g^2 - 1]$ を満たす全有効 $(h, w)$ から一様に引き、$(r_0:r_0+h, c_0:c_0+w)$ を全 $t$ で同時に隠す）の 1 つを選ぶ。
- 正規化ブロック・エンコーダ補助（`pa_pc.py` から再利用）:
  - `class MuEmbed(PatchEmbed):` — `__init__(self, *, dim_in: int, times: int, grid: int, dim: int, norm: nn.Module | None = None) -> None`（`norm` を追加、既定 `None` で後方互換）。
  - `class PANormBlock(nn.Module):` — `__init__(self, dim: int, heads: int, *, norm: str) -> None`、`forward_masked(self, x: Tensor, attn_mask: Tensor | None = None) -> Tensor`、`forward(self, x: Tensor) -> Tensor`。`x`: `(B, L, dim)`、`attn_mask`: `(B or 1, 1, L or 1, L)` bool or None → `(B, L, dim)`。任意の `ls1` / `ls2` 属性にも対応。
  - `class PAViTPart(nn.Module):` — `__init__(self, blocks: Sequence[nn.Module], *, embed: PatchEmbed | None = None, norm: nn.Module | None = None) -> None`、`forward(self, x: Tensor) -> Tensor`（`head: nn.Linear | None = None` を保持）。
  - `class PAEncoder(nn.Module):` — `__init__(self, parts: Sequence[PAViTPart], *, checkpoint_blocks: bool = False) -> None`、`@property def vit(self) -> list[PAViTPart]`、`forward(self, tokens: Tensor, keep: Tensor | None = None) -> Tensor`。
  - `def encode_encoder(encoder: TokenEncoder | PAEncoder, tokens: Tensor, heads: int, keep: Tensor | None = None, valid: Tensor | None = None, *, times: int = 4, causal: bool = False, final_ln: bool = True, again: bool = False) -> Tensor:`
    - `tokens`: `(B, |Ω|, 32)`、`keep`: `(B, V)` long or None、`valid`: `(B, V)` bool or None → `(B, |Ω| or V, enc_width)`。`encode_pa` および `pa_pc._encode_tokens` はこれへ委譲する。
- モデル構築・損失・評価・学習・ロード:
  - `def build(conf: RunConf, *, seed: int, pred_width: int = PRED_WIDTH, pred_blocks: int = PRED_BLOCKS, layer_scale: float | None = None, linear_pred: bool = False, norm: str = "pre", enc_width: int | None = None, enc_blocks: int | None = None) -> JEPAModules:`
  - `def joint_terms(..., *, ..., beta: float = 1.0) -> dict[str, Tensor]:`（既存引数の末尾にキーワード引数 `beta: float = 1.0` を追加）
  - `def joint_backward(..., *, ..., beta: float = 1.0) -> dict[str, Tensor]:`
  - `def val_rows(..., *, ..., beta: float = 1.0) -> dict[str, Any]:`
  - `def _optimizer(vae: TubeletVAE, mods: JEPAModules, conf: RunConf, lr: float, *, pa_lr: float | None = None, enc_width: int | None = None) -> torch.optim.AdamW:`
  - `def train(..., *, ..., beta: float = 1.0, norm: str = "pre", enc_width: int | None = None, enc_blocks: int | None = None) -> None:`
  - `def load(path: Path, device: str) -> tuple[RunConf, dict[str, Any], TubeletVAE, JEPAModules]:`（`pa.json` の `norm`, `enc_width`, `enc_blocks` を読み込み `build` と `conf` に自動反映。未記録の v1 チェックポイントは `norm="pre"`, `conf.model.width`, `4 * conf.model.blocks` へフォールバック）
  - CLI `main`: `--beta`（float, 既定 `1.0`）、`--norm`（choices=`NORMS`, 既定 `"pre"`）、`--enc-width`（int, 任意）、`--enc-blocks`（int, 任意）を追加。
- 半視野コード工場（`fnd_guard.HalfFn` 互換）:
  - `def vae_halves(arg: str, device: str) -> HalfFn:`
    - `arg`: `"<ckpt>"`（`pa.load` で `pullback`, `times`, `grid` を自動読込）。
    - 戻り値 `fn(x: Tensor, half: str) -> Tensor`: `x` uint8 `(B, 8, 3, 128, 128)` → `float32 (B, 128 * 32)`（`fnd_guard.half_keep(half)` 位置の VAE $\mu$ トークンのみ。128 px 以外は `ValueError("...--hires-data...")`、未知 `half` は `ValueError("no half ...")`）。
  - `def h_halves(arg: str, device: str) -> HalfFn:`
    - `arg`: `"<ckpt>"` または `"<PA ckpt>,<VAE ckpt>"`。`pa.load` で `norm`, `enc_width`, `enc_blocks`, `pullback`, `causal`, `final_ln`, `times`, `grid` を自動読込。
    - 戻り値 `fn(x: Tensor, half: str) -> Tensor`: `x` uint8 `(B, 8, 3, 128, 128)` → `float32 (B, 128 * enc_width)`（`keep=half_keep(half)` により可視半分トークンのみを PA エンコーダへ通す）。

### 3. `exp/vision/pa_pc.py`

- `def _encode_tokens(encoder: TokenEncoder | PAEncoder, tokens: Tensor, heads: int, keep: Tensor | None = None, valid: Tensor | None = None, *, times: int = 4, causal: bool = False, final_ln: bool = True, again: bool = False) -> Tensor:`（`pa.encode_encoder` を呼ぶ薄い委譲）
- `class VAENode(Node):` — `__init__(..., *, ..., beta: float = 1.0, device: Device = "cpu") -> None`（`0.0 <= beta < math.inf` を検証し、`_elbo_grad` で `(nll_b + beta * kl_b) / d_vals` を計算）
- `class PAEncoderNode(Node):` — `__init__(self, encoder: TokenEncoder | PAEncoder, ...)`
- `def make_optimizers(vae: TubeletVAE, mods: JEPAModules, conf: RunConf, *, lr: float, warmup: int, steps: int, pa_lr: float | None = None, enc_width: int | None = None) -> dict[str, Optimizer]:`
- `class VAEPAPC(mujou.Network):` — `__init__(..., *, ..., beta: float = 1.0, device: Device = "cpu") -> None`
- `def train(..., *, ..., beta: float = 1.0, norm: str = "pre", enc_width: int | None = None, enc_blocks: int | None = None) -> None:`
- CLI `main`: `--beta`, `--norm`, `--enc-width`, `--enc-blocks` を追加（`pa.py` と同一仕様）。

### 4. `exp/vision/fnd_dyn.py`

- `def same_frames(root: Path, hires: Path | None, video: str) -> U8Reader:`（既存の `_same_frames` を公開関数化し、`_same_frames = same_frames` で後方互換維持。`__all__` に `"same_frames"` 追加）。
- `fnd_dyn gru --layers 3` 自体は `MinGRUStack` が任意 `layers >= 1` を受け取るため既存実装のまま動作する（変更不要、テストで検証のみ）。

### 5. `exp/vision/fnd_guard.py`

- `def half_sets(fn: HalfFn, conf: Any, sets_dir: Path, root: Path | None, fconf: FndConf = FndConf(), gconf: GeomConf = GeomConf(), *, hires: Path | None = None) -> HalfSets:`
  - `hires` 指定時は `sets_and_ref(..., hires=hires)`・`_role_stacks(..., hires=hires)`・Zurich に `same_frames(root, hires, t.held_out)` を使用。
- 内部ヘルパー `_pca_half_fn(raw_fn: HalfFn, ref: Tensor, d: int, seed: int, dev: torch.device) -> HalfFn`:
  - `raw_fn(ref[:1].to(dev), HALVES[0]).shape[1] <= d` ならそのまま `raw_fn` を返す。超える場合は各軸 `("left", "right")`, `("top", "bottom")`, `("early", "late")` ごとに `ref` の両半視野コード `[raw_fn(ref, a); raw_fn(ref, b)]` を CPU に集約し、`pca.fit_pca(x, d, gen=torch.Generator().manual_seed(seed))` で軸共通の主成分 `(mean, comps)` を当てはめ、`pca.encode(raw_fn(x, half), *maps[half])` を返す。`_pixel_half_fn` もこれを呼ぶ。
- CLI `main` の `now` サブコマンド拡張:
  - `--pca`（`action="store_true"`）
  - `--hires-data`（str, 128 px `data_version`）
  - `--hires-root`（Path, `--hires-data` の代替 root）
  - `bool(a.code) == bool(a.places)` なら早期終了、`hires is not None and a.code == "pca"` で `ValueError`。

## 理論上の対応

- **PC-ALM（`mujou/.agents/skills/pc-alm/SKILL.md`）**:
  - `VAENode`: 拡張された $\beta$-ELBO エネルギー $E_{\text{VAE}} = \frac{1}{D}(\mathrm{NLL} + \beta\,\mathrm{KL})$ の勾配をローカル autograd で取り、切り離した $\mu$ トークンを単方向送信する。PA からの credit はゼロ。
  - `PAEncoderNode`: 自身の所有モジュール `TokenEncoder | PAEncoder` についてのみ局所エネルギー $E = -\langle h_{\text{ctx}}, \delta \rangle$（$\delta = r + \lambda$）の VJP を計算する。`PANormBlock` の `RMSNorm`（`norm1`, `post1`, `q_norm`, `k_norm`, `v_norm`, `norm2`, `post2`, `ffn_norm`）と `MuEmbed.norm` はすべてノード内に閉じた微分可能演算であるため、連続時間系 $\tau_h \dot{r} = -(r+\lambda+g) - (\tau_h/\tau_r)r$, $\tau_\lambda \dot{\lambda} = r$ の不動点は厳密に BP の重み勾配と一致する。
  - `PAPredictorNode`: 腕 `"G"` では `ell=None`、`"Gs"` では `ell = log2(s)` を `Predictor.st_positions` へ渡し、マスク位置 `hidden` 上の L2 損失のみを局所微分して credit $g_{\text{in}}$ を返す。
- **局所性・非同期性・非漏洩性（`mujou/.agents/skills/locality-and-async/SKILL.md`）**:
  - 全 `--norm` モードで `MuEmbed`（および `peri` の `embed.norm`）はトークン軸方向に独立（要素ごと・チャネル軸のみの正規化）であり、直後に `take(x, keep)` で不可視トークンを完全に破棄してから Attention ブロックへ入る。したがって隠した位置（および空間半視野評価 `h_halves` における反対側半視野）からの情報・勾配の漏れは厳密に 0 である。
  - ノード間の `.backward()`、グローバルバリア、他ノード状態の直接参照は一切持たない。

## mujou に足すもの

なし（`mujou/` サブモジュールおよび `exp/vision/models.py`・`exp/vision/jepa.py` は一切変更しない）。

## 置き場所と担当分割（`plan-implementer` × `spec-test-author`）

並列実行時に編集ファイルが完全に非重複（disjoint）になるよう次のとおり分割する。

| 担当 | 所有ディレクトリ／ファイル | 役割 |
| --- | --- | --- |
| **`plan-implementer`** | `exp/vision/tok_vae.py`, `exp/vision/pa.py`, `exp/vision/pa_pc.py`, `exp/vision/fnd_dyn.py`, `exp/vision/fnd_guard.py` | 本計画の「公開インターフェース案」に沿った本体実装 |
| **`spec-test-author`** | `tests/vision/test_tok_vae.py`, `tests/vision/test_pa.py`, `tests/vision/test_pa_pc.py`, `tests/vision/test_fnd_guard.py`, `tests/vision/test_fnd_dyn.py` | 本計画の「テスト観点」に沿った決定論的・数値オラクルテスト実装 |

（注：`exp/vision/results/vae_pa/worker.py` 等、実験運用スクリプトの更新は本仕様確定後の別タスクとし、今回は触れない。）

## 実装ステップ

1. `exp/vision/tok_vae.py`: `neg_elbo` にキーワード引数 `beta: float = 1.0` と非負・有限検証を追加。
2. `exp/vision/pa.py`:
   - `NORMS`, `RMS_EPS`, `"G"`, `"Gs"` を `ARMS` へ追加。
   - `draw_general_masks` を実装。
   - `MuEmbed`（任意 `norm`）、`PANormBlock`、`PAViTPart`、`PAEncoder`、`_attend_pa` 拡張、`encode_encoder`（`encode_pa` から呼ぶ）と `_init_pa_parts`（`"pre-qk"` の $1/\sqrt{2L}$ 初期化・muP $k^{-1/2}$ 含む）を実装。
   - `build`, `joint_terms`, `joint_backward`, `pa_val`, `val_rows`, `_optimizer`, `train`, `load`, `main` へ `beta`, `norm`, `enc_width`, `enc_blocks` および `"G"`/`"Gs"` を組み込み、`pa.json` に記録・自動復元。
   - `vae_halves`, `h_halves` を実装（`exp.vision.fnd_guard` から `HALVES`, `half_keep` を参照）。
3. `exp/vision/pa_pc.py`:
   - `_encode_tokens` を `pa.encode_encoder` 呼び出しに統合。
   - `VAENode`・`VAEPAPC` に `beta`、`PAEncoderNode`・`VAEPAPC` に `PAEncoder` 対応、`make_optimizers` に `enc_width` 対応を追加。
   - `train`・`main` へ `beta`, `norm`, `enc_width`, `enc_blocks`, `"G"`, `"Gs"` を組み込み、`pa.json` 記録を `pa.py` と完全統一。
4. `exp/vision/fnd_dyn.py` と `exp/vision/fnd_guard.py`:
   - `fnd_dyn.py` の `_same_frames` を `same_frames` として公開（`_same_frames = same_frames` 維持）。
   - `fnd_guard.py` の `_role_stacks`・`half_sets` に `hires` 対応を追加、`_pca_half_fn` を導入し、`now` サブコマンドに `--pca`・`--hires-data`・`--hires-root` を追加。
5. `tests/vision/`（`spec-test-author` が並行実装）：下記「テスト観点」を 5 ファイルへ実装し、`just run` 全通過を確認。

## テスト観点

### `tests/vision/test_tok_vae.py`
- **正常系・数値的オラクル**: `constant_vae`（float64）で `beta in (0.0, 0.5, 2.5)` に対し、`kl` と `nll` は `beta` に依らず一定、`loss` は `nll + beta * kl` と `rel=1e-6`（手計算一致）。`beta = 0.0` で `loss == nll` かつ KL 寄与の勾配が 0 に一致。`beta = 1.0` は無指定時とビット一致。
- **異常系**: `beta < 0`、`nan`、`inf` で `ValueError`。

### `tests/vision/test_pa.py`
- **正常系（マスク `draw_general_masks`）**:
  - `b=600, times=4, grid=8` で全サンプルが (a) 前向き外挿 ($k \in \{1,2,3\}$)、(b) 後ろ向き外挿 ($k \in \{1,2,3\}$)、(c) 全時刻空間チューブ（全時刻同形、単一連続軸平行矩形、空間被覆率 $[0.25, 0.75]$、$0 < \text{area} < g^2$）のいずれか 1 つに厳密分類され、中間時刻のみ隠すマスクが 0 件、3 種すべてが出現、全サンプル $0 < \text{hidden.sum()} < 256$。
  - `pa_val(..., arm="G")` および `"Gs"` が `draw_general_masks` の性質を満たすマスクを返す。
- **数値的オラクル（`norm` 4 モードと深さ初期化）**:
  - `float64` 小規模モデルで `"peri"`, `"hybrid"`, `"pre-qk"` の各ブロック計算を手書き数式オラクル（`F.rms_norm`・`F.scaled_dot_product_attention`・明示残差）と `rtol=1e-12, atol=1e-12` で突合（非因果および因果 `attn_mask` 両方）。
  - `"pre-qk"` 初期化比率オラクル：同一 `seed` で `enc_blocks=1` と `enc_blocks=4` を建てると、第 0 ブロックの `proj.weight` と `fc2.weight` が厳密に $1/\sqrt{4} = 0.5$ 倍に一致する（`rtol=1e-12`）。
  - `param="mup"` かつ `--enc-width 512`（`BASE_WIDTH` の 2 倍）における `_optimizer` の学習率倍率オラクル：`PANormBlock` の `Linear.weight` と `pred.embed.weight` が `0.5`、`MuEmbed.proj.weight`・全 `RMSNorm.weight`・全 `bias` が `1.0`。
  - 漏れゼロオラクル：全 4 `--norm` モードで隠した入力トークンを書き換えても `pa_terms`（`"G"`/`"Gs"` 含む）の `predictions` と `loss` がビット一致（`torch.equal`）。
  - `again=True`（`checkpoint_blocks`）と `again=False` で全 4 `--norm` モードの損失・勾配が一致。
  - `beta != 1.0` の `joint_terms` で VAE への勾配が純粋に `(nll + beta * kl) / D` のみに一致し、`pa` 損失からの勾配は `None`。
- **正常系（`load` / `h_halves` / `vae_halves`）・エッジケース・異常系**:
  - `draw_general_masks`: `b=0` で空テンソル、`times=2, grid=2` で動作、`times=1` または `grid=1` または `b=-1` で `ValueError`。
  - 無効な `norm="post"` や `beta=-0.1`、`enc_width=0`、`enc_blocks=0` で `ValueError`。
  - `@pytest.mark.slow`: `pa.main` で `--arm Gs --norm peri --beta 2.0 --enc-width 128 --enc-blocks 3` を回し、`pa.json` に `norm`, `beta`, `enc_width`, `enc_blocks` が保存され、`pa.load`・`h_fn`・`vae_fn`・`h_halves`・`vae_halves`（`"<ck0>,<ckt>"` 対照含む）がすべて所定 shape を返し、全 6 半視野（`left/right/top/bottom/early/late`）で反対側半視野の画素変更に対してビット単位不変（`torch.equal`）であることを検証。`64 px` 入力や未知の `half` は `ValueError`。

### `tests/vision/test_pa_pc.py`
- **数値的オラクル（float64 機械精度 BP 等価性）**:
  - パラメトライズ：`arm in ("G", "Gs")` × `norm in ("pre", "peri", "hybrid", "pre-qk")` × `shape in ("t8c8", "t16c32")`（および `beta=2.5`, `enc_width=128, enc_blocks=3` の組み合わせ）。4 step（warmup + cosine decay）のパラメータ更新後、`vae` と `mods` の全パラメータが BP 基準（`pa.joint_terms` + `pa._optimizer` + `iid.lr_at`）と `rtol=1e-10, atol=1e-10` で一致。
- **局所性・非同期収束・退化オラクル**:
  - `norm in ("peri", "hybrid", "pre-qk")` かつ `G`/`Gs` で、`PAEncoderNode._encode_visible` 出力および勾配が隠したトークンの変更でビット単位不変（漏れゼロ）。
  - 非デッドビート・シャッフル非同期スケジュールで `norm="peri"` / `"hybrid"` のとき $r \to 0$, $\lambda \to -g_{\text{in}}$ に収束し、`lam=inf, r=inf`（$\alpha=0$）で $\lambda \equiv 0$, $r \to -g_{\text{in}}$ に退化する。
  - `@pytest.mark.slow`: `pa_pc.main` で `--arm Gs --norm hybrid --beta 2.0 --enc-width 128 --enc-blocks 3` を通し、チェックポイントが `pa.h_fn`・`pa.h_halves`・`pa.vae_halves` に直接ロードできることを検証。

### `tests/vision/test_fnd_guard.py`
- **数値的オラクル・非漏洩性**:
  - `half_sets(..., hires=hi)` 縮小オラクル：`test_fnd_dyn.py::TestHires` と同構造で、64 px データを 2×2 拡大した `hi` データに対し縮小関数を渡した `half_sets(..., hires=hi)` が、64 px データでの `half_sets(pixel_halves, hires=None)` と全 split（`ref`, `train`, `val`, `eval`）・全 6 `half` でビット単位一致（`torch.equal`）。
  - `pa:vae_halves`・`pa:h_halves`（`norm="pre"` / `"peri"` × `t8c8` / `t16c32`）を全 6 `half` で呼び出し、反対側半視野画素の書き換えでビット一致、内側書き換えで変化、`"<ck0>,<ckt>"` で step-0 エンコーダと step-$t$ VAE が合成されることを検証。
  - `fnd_guard.main(["now", ... --places ... --pca --hires-root ...])` が `raw_dim > gconf.pca_dim` の広次元半視野符号から欠測なく有効な `now/<name>.json` を生成し、かつ `raw_dim <= d` のときエラーなくそのまま通ることを検証。
- **異常系**:
  - 1 フレームずれた `hires` で `ValueError("differ from the places")`。
  - `--code pca --hires-data ...` の併用で `ValueError`。
  - `--code` と `--places` を同時指定または両方省略で `SystemExit`。

### `tests/vision/test_fnd_dyn.py`
- **正常系**: `gru_rows(sets, direction, layers=3, ...)`（`future` / `past` 両方向）および CLI `main(["gru", ... "--layers", "3", ...])` が正常終了し、`"layers": 3` と有限の `num_b`, `copy_b`, `clim_b` を出力することを検証。

## 再現性と記録

- 乱数管理: 既存の定数・シード分離（`seed`, `DRAW_SEED`, `NOISE_SEED`, `MASK_SEED`, `SPACING_SEED`, `VAE_VAL_SEED`, `EMBED_SEED`, `PREDICTOR_SEED`, `PCA_SEED`）をすべて維持。`draw_general_masks` は渡された `gen` のみから引く。
- `pa.json` 記録項目追加: `"norm"`, `"beta"`, `"enc_width"`, `"enc_blocks"`（`pa.py` と `pa_pc.py` で同一キー・同一型）。
- 結果記録先: 実装後の Stage 1〜3 の結果は `exp/vision/results/vae_pa/`（または v2 用結果ページ）に `mujou` submodule SHA・128 px `data_version`・seed・設定表と 3 本柱指標表（`VAE@t`, `init-h`, `init-h@vae`, `pca` 参考）として残す。チェックポイント・ログは git 管理外。

## 想定リスク・トレードオフ

- **`Predictor` への `--norm` 非適用（トレードオフ）**: `Predictor`（4 ブロック固定）は既存の `models.Block` / `fnd_jepa.complete` のまま残すことで `jepa.py`・`fnd_jepa.py`・`models.py` への波及をゼロに抑えている。もし将来 `pred_blocks` を大幅に深くしたくなった場合は、`PANormBlock` を `Predictor` 側にも共有する拡張が単純な差分で可能。
- **広次元半視野 PCA のメモリ使用量（`--enc-width >= 512`）**: `fnd_guard now --pca` で軸ごとに `2 * len(ref) * (128 * width)` の float32 テンソル（`width=1024, len(ref)=5998` で約 6.3 GB、SVD 作業含め一時約 12.6 GB）を CPU RAM 上に展開する。GPU VRAM に置かず `.cpu()` へ逃がしているため 4060/4090 でも VRAM OOM は起きない。もし低 RAM マシンでさらに幅を広げる場合は、`float32` 逐次共分散やバッチ化 randomized SVD への差し替えを検討する。
- **`judge_fnd.py` の `pairs` 既定層数**: `exp/vision/results/foundation/judge_fnd.py` L223 に `for layers in (1, 2):` のハードコードがある（ただし `gru_summary` と `judge_eval.py` は `main` 層を動的に扱う）。今回の実装スコープ（Stage 0）では変更しないが、v2 の評価集計スクリプトを書く際は 2 層・3 層を含むよう注意する。
- **採らなかった案**: `exp/vision/models.py` の `Block` / `ViTPart` を直接書き換えて `RMSNorm` オプションを足す案は、V0〜V18 の全テストとチェックポイント互換リスクを避けるため採らなかった。

## 確認事項

1. **`--norm` の適用範囲（暫定案：PA エンコーダのみに適用）**:
   `--norm`（`peri` / `hybrid` / `pre-qk`）は PA エンコーダのみに適用し、`Predictor`（4 ブロック固定）は従来の標準 Pre-LN ViT（`models.Block`）のまま据え置く案としている（`fnd_jepa.complete` との互換性維持、および v1 の `--layer-scale`・`--no-final-ln` と同一の適用範囲）。予測器側にも `--norm` を揃えるべきなら `pa.py` に予測器用ループを追加できる。
2. **`"pre-qk"` の深さスケール式と `"hybrid"` の末尾正規化（暫定案：`INIT_STD / sqrt(2 * L)`、`"hybrid"` 末尾は恒等）**:
   `"pre-qk"` の `proj`・`fc2` 初期化の標準偏差は GPT-2 式に倣い `INIT_STD / sqrt(2 * total_blocks)`（`0.02 / sqrt(2L)`、muP 時はさらに $k^{-1/2}$）とする（係数なしの絶対標準偏差 $1/\sqrt{2L}$ では初期出力分散が爆発するため）。また `"hybrid"` は各ブロック末尾に Post-RMSNorm を持つため、最終ブロック後の重複正規化を避けて `parts[-1].norm = nn.Identity()` とする。
3. **`val_loss`（`val.jsonl`）の $\beta$ 重み（暫定案：`val_nll + beta * val_kl`）**:
   `val_loss` は訓練時の VAE 損失 `elbo * D` と整合する `val_nll + beta * val_kl` とし、`val_nll`・`val_kl`・`kl_channels` は $\beta$ なしの生値を記録する案としている（素の ELBO `val_nll + val_kl` を `val_loss` に残し別キーを足す案もある）。

## 参照

- 研究計画書: [exp/vision/plans/vae-pa-v2.md](../../exp/vision/plans/vae-pa-v2.md)（および前版 [exp/vision/plans/vae-pa.md](../../exp/vision/plans/vae-pa.md)・結果 [exp/vision/results/vae_pa/README.md](../../exp/vision/results/vae_pa/README.md)）
- 既存実装: [exp/vision/tok_vae.py](../../exp/vision/tok_vae.py)、[exp/vision/pa.py](../../exp/vision/pa.py)、[exp/vision/pa_pc.py](../../exp/vision/pa_pc.py)、[exp/vision/fnd_guard.py](../../exp/vision/fnd_guard.py)、[exp/vision/fnd_dyn.py](../../exp/vision/fnd_dyn.py)、[exp/vision/models.py](../../exp/vision/models.py)、[exp/vision/jepa.py](../../exp/vision/jepa.py)、[exp/vision/schema/model.py](../../exp/vision/schema/model.py)
- 既存テスト: [tests/vision/test_tok_vae.py](../../tests/vision/test_tok_vae.py)、[tests/vision/test_pa.py](../../tests/vision/test_pa.py)、[tests/vision/test_pa_pc.py](../../tests/vision/test_pa_pc.py)、[tests/vision/test_fnd_guard.py](../../tests/vision/test_fnd_guard.py)、[tests/vision/test_fnd_dyn.py](../../tests/vision/test_fnd_dyn.py)
- 理論・規約: `mujou/.agents/skills/pc-alm/SKILL.md`、`mujou/.agents/skills/locality-and-async/SKILL.md`、skill `refactor-conventions`、skill `testing-strategy`
- 原典論文: Peri-LN（Kim et al., ICML 2025, arXiv:2502.02732）、HybridNorm（Zhuo et al., NeurIPS 2025, arXiv:2503.04598）
