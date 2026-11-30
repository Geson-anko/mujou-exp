# VAE → PA v2 アルゴリズム監査（`algorithm-reviewer`）

対象: `git diff` の `exp/vision/tok_vae.py`、`exp/vision/pa.py`、`exp/vision/pa_pc.py`、`exp/vision/fnd_guard.py` および対応テスト（`tests/vision/test_tok_vae.py`, `test_pa.py`, `test_pa_pc.py`, `test_fnd_guard.py`）。

参照正本:
- `mujou/.agents/skills/pc-alm/SKILL.md`
- `mujou/.agents/skills/locality-and-async/SKILL.md`
- `exp/vision/plans/vae-pa-v2.md` / `memory/agents/implementation-planner/vae-pa-v2.md`

## verdict: approve

**確信度: 高**

must-fix はなし。4 観点すべて（1. 汎化マスク `draw_general_masks` と `--beta`、2. 原則的正規化 `peri` / `hybrid` / `pre-qk` と muP・深さスケール初期化、3. `pa_pc.py` の PC-ALM 不変条件・局所性・非同期収束・BP float64 機械精度一致・NaN 遮断、4. `fnd_guard now` / `h_halves` / `vae_halves` の非漏洩性と公平性）について、数式展開・独立した数値検証・198 件の全テスト通過により数理的正当性と mujou 不変条件の保持を確認した。`mujou/`・`exp/vision/models.py`・`exp/vision/jepa.py` への差分もゼロである。

---

## must-fix

なし。

---

## should-fix

1. **`pa._optimizer`（`exp/vision/pa.py:1275-1288`）および公開 API `pa_pc.make_optimizers`（`exp/vision/pa_pc.py:803-817`）の `enc_width=None` フォールバック**
   - **問題**: `enc_width` を省略すると `width = conf.model.width` を使う。`pa.build(conf, seed=..., enc_width=512)` は `conf` を書き換えないため、呼び出し側が `pa_pc.make_optimizers(vae, mods, conf, ...)`（`__all__` 公開 API）に `enc_width=512` を渡し忘れると、`conf.model.width`（例: 256）で muP 学習率倍率 $k_w^{-1}$ が計算され、サイレントに誤った学習率（1.0 倍）になる。
   - **現状の影響**: `pa.train`（`pa.py:1370, 1444`）と `pa_pc.train`（`pa_pc.py:970, 1050`）はいずれも `_resolve_conf` 後の `enc_width=m.width` を明示的に渡しているため実運用パスにバグはない。
   - **推奨**: `mods.encoder` の `PatchEmbed.proj.out_features`（または `mods.predictor.embed.in_features`）から実際の幅を取得して `enc_width` 省略時の既定値にするか、明示値との不一致を `ValueError` で検証する。
   - **確信度**: 高

2. **`fnd_guard._pca_half_fn`（`exp/vision/fnd_guard.py:364-377`）の軸内両半視野のプール中心化**
   - **問題**: `half_rows`（`fnd_guard.py:259-262`）は「符号器が位置・時刻を知っているため各半視野の原点は異なる」という理由で `ref[a] - m_ref[a]` と `ref[b] - m_ref[b]` を**半視野ごとに**中心化してから共通 `Whitener` を当てはめている。一方 `_pca_half_fn` は既存の `_pixel_half_fn` と同じく `[raw_fn(ref, a); raw_fn(ref, b)]` をそのまま連結して 1 つの平均 $\frac12(m_a + m_b)$ で中心化し PCA している。PA エンコーダ（`h_halves`）は固定 `sincos_3d` 位置埋め込みを含むため $m_a \ne m_b$ となり、ランク 1 の平均差ベクトル $m_a - m_b$ が PCA の最大 1 成分を消費する。
   - **現状の影響**: 実運用の `d = gconf.pca_dim = 256` は `Whitener` の `k = 64` に対して十分大きく、残り 255 成分で余裕があり、後段の `half_rows` が `m_ref[a]`, `m_ref[b]` を引き直すため比較の公平性・指標の意味は保たれる。ただし `d` が小さい設定（例: テスト用縮小設定）では 1 成分の損失割合が大きくなる。
   - **推奨**: 現状は `_pixel_half_fn` との一貫性があるが、将来小 `d` を使うなら半視野ごとの平均を引いた連結行列で共通主成分 $W$ を求め、`maps[a] = (m_a, W)`, `maps[b] = (m_b, W)` とすると `half_rows` の定義と数理的に完全一致する（注意: その場合 `m_a` と `m_b` が異なる原点になるため `half_rows` が再度 `m_ref` を引く前提は崩れない）。
   - **確信度**: 中

3. **NaN 遮断テストのカバレッジ（`tests/vision/test_pa_pc.py:635-690`）と `context_index` での隠し位置 NaN の挙動**
   - **問題**: `test_masked_out_nans_do_not_corrupt_gradients` は `norm="pre"` かつ `fnd_jepa.draw_masks` のみで、`norm in ("peri", "hybrid", "pre-qk")`・`draw_general_masks`・および生き残った有効行の更新が単一サンプル BP と一致することまでは検証していない（今回の独立検証では `norm="peri"`, `Gs`, `beta=2.5` で生き残り行 0 のパラメータ更新が BP と最大誤差 `7.8e-18`（VAE）/ `8.5e-16`（PA）で一致することを確認済み）。
   - また、`fnd_jepa.context_index`（既存仕様）は可変長可視トークンの末尾パディング位置に隠し位置インデックスを詰めるため、もし `tokens` の**隠し位置**自体に有限値ではなくリテラル `NaN` が混入すると、SDPA 内の `0 * NaN` により可視位置へ `NaN` が伝播する（独立検証で確認）。通常の `uint8` 入力から `TubeletVAE` が出す有限値トークンでは一切起きず、有限値の改変に対しては厳密にビット単位ゼロ漏れだが、将来浮動小数トークンに `NaN` を許容するなら `encode_encoder` 内でパディング位置を `0` でマスクするガードが有効。
   - **確信度**: 高

---

## nit

1. **`tests/vision/test_pa.py:958-976`（`TestPrincipledNorms::test_block_matches_hand_formula_float64`）**: 初期化直後の `RMSNorm.weight == 1.0` のみで手計算オラクルと突合している。PyTorch 標準の `nn.RMSNorm` を使用しており、別途 `test_forward_backward_finite_and_zero_cross_sample_mixing` で全 `RMSNorm.weight` の非ゼロ勾配を確認済みだが、非単位 `weight`（例: `0.5 + rand`）でも突合するとオラクルがさらに強固になる（今回、独立 Python スクリプトで非単位 `weight` に対し `peri`/`hybrid`/`pre-qk` 全 3 モードで最大誤差 $\le 2.22 \times 10^{-15}$ を確認済み）。（確信度: 高）
2. **`exp/vision/pa.py:1381`・`pa_pc.py:978`**: `ARMS` 拡張後の `pa.json` 記録は `pa.py` と `pa_pc.py` で完全一致しているが、`pa.py` にある `"seeds"` と `"optimizer"` キーは `pa_pc.py` には無い（v1 からの既存差分）。再現性に影響する `norm`, `beta`, `enc_width`, `enc_blocks` は両者で型・キーとも一致している。（確信度: 高）

---

## 検証結果

- **保護対象ファイル差分確認**: `git diff -- mujou exp/vision/models.py exp/vision/jepa.py` → 差分 0 行。
- **ノード間 autograd 監査**: `grep -rn "\.backward\|autograd\.grad" exp/vision/tok_vae.py exp/vision/pa.py exp/vision/pa_pc.py exp/vision/fnd_guard.py`
  - `exp/vision/pa.py:1073, 1086`: BP 基準実装（`joint_backward`）のみ。
  - `exp/vision/pa_pc.py:502`: `VAENode._elbo_grad`（`self._params` のみ、`mu` は detach 送信）。
  - `exp/vision/pa_pc.py:636`: `PAEncoderNode.on_update`（`act["tokens"].detach()` に対する局所 VJP、`self._params` のみ）。
  - `exp/vision/pa_pc.py:786`: `PAPredictorNode.on_update`（`leaf = act["h"].detach().requires_grad_()` からの局所微分、`[leaf, *self._params]` のみ）。
  - ノード境界をまたぐ `.backward()` / `autograd.grad` は 0 件。
- **静的検査・フォーマット・型検査**:
  - 注: `just run` 冒頭の `uv run pre-commit run -a` はオフライン環境下で `maturin` の PyPI 解決を試み失敗するため、同等の `--no-sync` コマンドで実行した。
  - `uv run --no-sync ruff check exp/ tests/`: `All checks passed!`
  - `uv run --no-sync ruff format --check exp/ tests/`: `491 files already formatted`
  - `uv run --no-sync pyright`: `0 errors, 0 warnings, 0 info`
- **テスト実行**:
  - `uv run --no-sync pytest tests/vision/test_tok_vae.py tests/vision/test_pa.py tests/vision/test_pa_pc.py tests/vision/test_fnd_guard.py tests/vision/test_fnd_dyn.py -v`
  - **198 passed in 164.09s**（0 failed, 0 skipped, 0 warnings; slow テスト含む全件通過）。
- **独立数値検証（`uv run --no-sync python -c`）**:
  - 非単位 `RMSNorm.weight` 手計算突合（float64）: `peri` `2.220e-15`、`hybrid` `1.332e-15`、`pre-qk` `4.441e-16`。
  - `draw_general_masks(30000, 4, 8)` 3 種バランス確認: `fwd=10061, bwd=9977, tube=9962, total=30000`（中間時刻のみ補間 0 件）。
  - `pa_pc.py` マスク外 NaN（`u[1], eps[1], ell[1] = NaN`、`mask=[True, False]`）での全 4 `--norm` 有限性、および `norm="peri", Gs, beta=2.5` での生き残り行 0 更新の単一サンプル BP 一致: `max_vae_err=7.806e-18`, `max_pa_err=8.470e-16`。
  - 全 False `mask` + 全 NaN 入力で全パラメータ完全不変（`vae_unchanged=True, mods_unchanged=True`）。

---

## 照合メモ

### 1. `tok_vae.neg_elbo`（`--beta`）と `draw_general_masks`
- $-\mathcal{L}_\beta = -\log p(y \mid z) + \beta\,\mathrm{KL}(q(z \mid x) \Vert \mathcal{N}(0, I))$。`0.0 <= beta < math.inf` により負値・`NaN`・`±inf` を拒否。`beta == 0.0` で `loss = nll`（KL 勾配厳密 0）、`beta == 1.0` で `nll + kl`（既存ビット一致）。`kl`・`kl_channels` は常に $\beta$ 非乗算の生値を保持。`val_rows` は `nll.double()` と `kl.double()` から `val_loss` を float64 集約。
- `draw_general_masks(b, times, grid, gen)`:
  - `kinds = randint(3)` により均等 $1/3$ で (a) 前向き $t \ge k$ ($k \in \{1,\dots,T-1\}$)、(b) 後ろ向き $t < k$ ($k \in \{1,\dots,T-1\}$)、(c) 全時刻同一矩形 $(r_0:r_0+h, c_0:c_0+w)$（面積 $hw \in [\lceil 0.25 g^2 \rceil, \lfloor 0.75 g^2 \rfloor] \cap [1, g^2-1]$）を選択。
  - $g \ge 2$ で $h = g, w = \lfloor g/2 \rfloor$ が常に条件を満たすため `valid_hw` は非空。全サンプル $0 < \text{hidden.sum()} < T g^2$、中間時刻のみ隠す補間マスクは構造上 0 件。

### 2. 正規化数式（`PANormBlock` / `MuEmbed` / `_init_pa_parts` / muP）
- **`peri`**（Kim et al., ICML 2025）: 入口 `MuEmbed.norm = RMSNorm(d)`、各ブロック $y = x + \mathrm{RMS}(\mathrm{Attn}(\mathrm{RMS}(x)))$、$x' = y + \mathrm{RMS}(\mathrm{MLP}(\mathrm{RMS}(y)))$、出口 `RMSNorm(d)`（`final_ln=False` で省略可）。
- **`hybrid`**（Zhuo et al., NeurIPS 2025）: 入口正規化なし、Attention 内でヘッドごとに $\tilde{Q}=\mathrm{RMS}(Q), \tilde{K}=\mathrm{RMS}(K), \tilde{V}=\mathrm{RMS}(V)$（`RMSNorm(head_dim)`）、$y = x + \mathrm{MHA}_{\mathrm{QKV}}(x)$、FFN 後に $x' = \mathrm{RMS}(y + \mathrm{MLP}(y))$、出口 `nn.Identity()`。
- **`pre-qk`**: 入口正規化なし、$y = x + \mathrm{Attn}_{\mathrm{QK}}(\mathrm{RMS}(x))$（$Q, K$ のみ `RMSNorm(head_dim)`、$V$ 非正規化）、$x' = y + \mathrm{MLP}(\mathrm{RMS}(y))$、出口 `RMSNorm(d)`。`proj.weight`・`fc2.weight` は `INIT_STD * (k^-0.5 if mup) / sqrt(2L)` で初期化。
- 全正規化が最終軸のみに閉じ、サンプル間および不可視トークン間の混合は 0。`jepa_mup_roles` / `jepa_mup_lr` において `MuEmbed` は `PatchEmbed` 継承により `proj.weight` が `"input"`（倍率 1）、`PANormBlock` の 4 `Linear.weight` が `"hidden"`（倍率 $k_w^{-1}$）、全 `RMSNorm.weight`・バイアス・LayerScale が `"vector"`（倍率 1）、`Predictor.embed.weight` が `"output"`（倍率 $k_w^{-1}$・初期化 $k_w^{-1/2}$ 追加スケール）となり、muP 規約に完全合致。

### 3. PC-ALM 符号・係数・局所性（`pa_pc.py`）
- `VAENode`: 局所エネルギー $E_{\text{VAE}} = \frac{B}{\max(N_{\text{valid}}, 1)} \sum_{b:\,\text{valid}_b} \frac{1}{D}(\mathrm{NLL}_b + \beta\,\mathrm{KL}_b)$。`g_theta / B` で更新。`self.next` は単方向 `Port(send=...)`、`mu` は detach 済みで PA からの credit は 0。
- `PAPredictorNode`: $E_{\text{pred}} = \frac{B}{\max(N_{\text{valid}}, 1)} \sum_{b:\,\text{valid}_b} \ell_b$。`leaf = act["h"].detach().requires_grad_()` から $g_{\text{in}} = +\partial E_{\text{pred}} / \partial h_{\text{ctx}}$ と $g_{\theta,\text{pred}} = +\partial E_{\text{pred}} / \partial \theta_{\text{pred}}$ を局所 VJP で算出し、`g_in` を返送、`g_theta_pred / B` で更新。
- `PAEncoderNode`: `pc.functional.relax_` により $\tau_h \dot{r} = -(r + \lambda + g_{\text{in}}) - (\tau_h/\tau_r)r$, $\tau_\lambda \dot{\lambda} = r$ を更新。既定時定数（$\tau_h = \tau_r = 4\,\text{ms}, \tau_\lambda = \Delta t = 2\,\text{ms}$）では 1 歩で $\delta' = r' + \lambda' = -g_{\text{in}}$（厳密デッドビート）、非デッドビート非同期でも不動点は $r^* = 0, \lambda^* = -g_{\text{in}}$、$\alpha = 0$（$\tau_\lambda = \tau_r = \infty$）で $\lambda \equiv 0, r^* = -g_{\text{in}}$ に退化。局所エネルギー $E_{\text{enc}} = \langle h_{\text{ctx}}, -\delta' \rangle$ の VJP で $g_{\theta,\text{enc}} = J_\theta^\top (-\delta') = +\partial E_{\text{pred}} / \partial \theta_{\text{enc}}$ を得て `g_theta_enc / B` で更新。5 ステップ同期周期（`STEPS_PER_BATCH = 5`）で 3 ノードすべてが更新前重みから BP と機械精度一致（float64 `1e-10`）。

### 4. `fnd_guard now` / `h_halves` / `vae_halves`
- `TubeletVAE` は tubelet 閉包（`t16c32` は 2×16×16、`t8c8` は 2×8×8 の 2×2 統合 = 2×16×16）であり、全 6 半視野境界（64 px / 4 フレーム）と厳密一致。`h_halves` は `MuEmbed`（トークン独立）直後に `keep = half_keep(half)` の 128 トークンのみを切り出してから全ブロックへ通すため、反対側半視野からの漏れは全 4 `--norm` で構造上 0。
- `VAE@t`（`vae_halves`）、PA（`h_halves`）、`init-h@vae`（`h_halves("<ck0>,<ckt>")`）は同一 128 px フレーム（`same_frames` 検証済み）、同一 `half_keep`、同一 `ref` 上の `_pca_half_fn(d=256, seed=conf.seed+PCA_SEED)`、同一 `half_rows`（`Whitener(k=64)` + `ALPHA_SCALES` ridge）で評価され、比較は公平。
