# `VAE + PA` 専用事前学習と GPU フル性能化・下流転移計画（LSDIR 720p）

2026-12-08 作成。先行する LSDIR 720p スケーリング実験（[static-scaling.md](static-scaling.md)、[../results/static_scaling/README.md](../results/static_scaling/README.md)）では、空間スロット等のヒューリスティックを完全に排除した標準 `StatefulMinGRUStack`（`PA 512×8 + d=2048, l=8 + ActionPredictor 512×4`）のみで held-out `DIV2K_valid_HR` 上の `scene_val_rel = 0.3698 ± 0.0030`（最良 `0.3674`）を達成した。一方で、同時学習における第 2 段 `PA-Full` オラクルは `0.3182–0.3379`（`VAE-Full` オラクル `0.1358` 比で `+0.18–0.20` 悪化）にとどまり、表現天井が上流に存在することが示唆された。本計画では、能動視覚（S4）および今後の世界モデル・方策学習の共通基盤として、中心窩スケール `(r, R)` のランダム化を備えた **`VAE + PA` 専用事前学習基盤（Stage P0〜P3）** と **GPU / Triton / Fovea / Data フル性能化基盤** を構築し、凍結 `VAE + PA` 上で下流世界モデルへの転移性能と計算効率を検証する。

---

## 1. 目的と背景

### 1.1 Stage 3 の到達点と上流 `PA` 天井の未分離問題

LSDIR 720p（`lsdir-720p-af037b6a813b`、`K = L = 64, B_img = 16`）の Stage 3（`30,000` 更新、`30.72M` フレーム）では、次の結果が得られた（相対誤差 `scene_val_rel` / `scene_lin_val_rel` は低いほど良い）。

- **Stage 3 同時学習の到達点（`DIV2K_valid_HR` 100 枚）**: `tau=3e5` の 3-seed 平均で `scene_val_rel = 0.3698 ± 0.0030`（最良 `c6a2890d-s1`: `0.3674`）、`scene_lin_val_rel = 0.3764 ± 0.0016`（最良 `0.3747`）、`wm_rank = 60.61 ± 1.66`。旧 `SpatialSlotMinGRU`（`0.5066`）を `-0.137` 上回ったが、目標 `<= 0.30` には届かなかった。
- **オラクル診断のギャップ**: 縮小済み全画面 `128×128` 入力に対して、第 1 段 `VAE-Full` オラクルが `0.1358`（線形 `0.1154`）と鮮明な復元上限を示したのに対し、第 2 段 `PA-Full` オラクルは `PA 384×6`（`0.3185`）、`PA 512×8`（`0.3328`、15τ 後 `0.3379`）、`PA 768×12`（`0.3182`）といずれも **`0.318–0.338`** にとどまった。Stage 3 の `0.3674` はこの `PA-Full` 天井まで `+0.029` 差に迫っている。
- **現行 `oracle_mode="pa"` の切り分け不足**: 現行 `exp/saccade/eval.py` の `oracle_mode="pa"` は、`PAEncoder` の生出力 `E_t`（`64 × width` 次元）ではなく、`WorldModel` 入口の空間圧縮層 `world_model.entry_conv`（`Conv2d(width, 128, k=2, s=2)`）を通した後の `2048` 次元（`128×4×4`）から復元している。そのため、`0.318–0.338` の天井が **`PAEncoder` 自体の情報損失** によるものか、**`entry_conv` による空間圧縮** によるものかが未分離である。

### 1.2 `VAE + PA` 専用事前学習を行う理由

下流の世界モデルと同時学習するのではなく、`VAE + PA` を切り出して専用事前学習する理由は次の 4 点にある。

1. **上流表現の十分な収束と高ランク化**: 同時学習では世界モデルの時間展開（`L=64` の BPTT と `ActionPredictor`）がステップ時間と VRAM の大部分を占め、さらに `PA` の更新速度や `tau` も世界モデルと共有・制約されていた（`PA 768×12` では不安定化や発散停止が生じた）。`VAE + PA` を単体で事前学習すれば、`1` ステップあたり `256〜512` グリンプスを高スループットで処理でき、`vae_tau` / `pa_tau` とウォームアップを独立設計したうえで `512×8`・`768×12` の長期学習と空間補完表現（`pa_rank`）の強化を進められる。
2. **能動視覚（S4）に向けたマルチスケール `(r, R)` 頑健性**: S4 の能動サッカード・ズーム制御や今後の多尺度方策学習では、中心窩の保持半径 $r$ とカットオフ半径 $R$ が動的に変化する。固定 `(r=32, R=720)` のみで学習した `VAE + PA` はズームイン・広角の入力分布外れに弱い。事前学習の段階で物理制約を満たす可変 `(r, R)` をランダム化することで、単一の凍結エンコーダを標準・ズームイン・広角のあらゆる尺度で使い回せるようにする。
3. **下流世界モデル・方策学習の計算効率化と実験分離**: 事前学習済み `VAE + PA` を凍結（`freeze_vae_pa=True`）すれば、下流学習では `PatchVAE.decode`、ELBO 損失、`PA` マスク予測、`PAPredictor`、およびそれらへの逆伝播とオプティマイザ更新を完全にスキップできる。同じ学習済み視覚表現を共通の基盤として固定することで、世界モデル構造や方策学習アルゴリズムを純粋に比較でき、壁時計時間（wall-clock）も大幅に短縮できる。
4. **5 ノード `PC-ALM` との互換維持**: 事前学習の主軸は高スループットな独立最適化に置きつつも、バンドルされた `VAE + PA` はそのまま 5 ノード `SaccadePC`（`PC-ALM`）の `VAENode` / `PAEncoderNode` / `PAPredictorNode` に読み込んで凍結運用・協調動作できる設計とし、将来の局所・非同期学習へそのままつなげる。

---

## 2. 禁止事項・不変条件（ZERO HEURISTICS & 隔離規約）

本プロジェクト全体を通じ、以下の 6 項目を絶対不変条件として厳守する。

1. **学習コードでの `torch.optim` 使用禁止**:
   - `exp/saccade/*.py` および `exp/lib/{optim,mingru}.py` では `torch.optim` を一切 import しない（既存 AST ゲート `tests/saccade/test_static_scaling_acceptance.py`・`tests/saccade/test_optim.py` で強制）。
   - オプティマイザは `mujou.pc.optim`（`AdamW`, `RMSProp`）と `exp/lib/optim.py`（`Warmup`, `ScaledLR`, `TimeScaled`, `StepAdamW`）のみを使う。
2. **Python 3.14t `GIL=off` 破壊処理の禁止**:
   - `torchvision.io` など GIL を再有効化するライブラリや処理を持ち込まない。
   - 新規プロセスでのモジュール import 時（`exp.saccade.*`, `exp.lib.mingru`）に `sys._is_gil_enabled() == False` および `'torch._dynamo' not in sys.modules` を維持する（Triton の import と JIT コンパイルは初回 CUDA 実行時まで遅延する）。
3. **ヒューリスティックの完全排除（ZERO HEURISTICS）**:
   - 新基盤および S4 前提では、`SpatialSlotMinGRU` のような手組みの空間スロット、ピクセル再構成補助損失（`PA`・`WorldModel` への追加）、`--pullback`、`LayerScale`、EMA ターゲットエンコーダ、SIGReg 等の未検証ヒューリスティックを一切追加しない（既存テスト後方互換のための既存コード自体は壊さない）。
4. **`mujou/` submodule の不変性**:
   - `mujou/` submodule（`2590bc13b5e6be91edb2d99b4abff037562a4ad3`）は一切変更しない。作業全体を通じて `just mujou-status` が clean であること。
5. **データ分割と `DIV2K_valid_HR`（100 枚）の完全隔離規約**:
   - データセット `lsdir-720p-af037b6a813b` の 3 スプリットを次のとおり厳格に割り当てる。
     - **`train/`（LSDIR train 84,991 枚）**: **100% 事前学習・下流学習専用**。この中から検証用を切り出さない。
     - **`div2k_train/`（DIV2K train 800 枚）**: **`internal_val` 専用**（Stage P0 診断、Stage P1 較正、Stage P2 中間評価・チェックポイント選択・継続打ち切り判断、Stage P3 ハイパラ確認）。
     - **`valid/`（`DIV2K_valid_HR` 100 枚）**: **Stage P3 の最終判定まで完全隔離**。ハイパラ調整・モデル選択・チェックポイント選定・`SceneDecoder` 早期終了・`SceneRidge` の $\alpha$ 選択に一切参照しない。
   - **技術的強制ガード**: 既存 S3 互換のため `LsdirDataConf.valid_split` / `held_out` の既存デフォルト `"valid"` 自体は維持しつつ、(a) 事前学習および P3 中間用プリセット（`pretrain_vae_pa.yaml`, `s3_frozen.yaml`）では `valid_split: div2k_train`, `held_out: div2k_train` を明示し、(b) `eval.py --oracle` に `--valid-split` 引数を新設して Stage P0 で `--valid-split div2k_train` を強制し、(c) `PretrainBuilt`（`exp/saccade/pretrain.py`）は `source == "lsdir"` かつ `valid_split == "valid"` の場合に `ValueError` を送出して隔離漏れを構造的に遮断する。
6. **言語と再現性**:
   - 計画書・結果文書・レポート・README は日本語で書き、日本語本文は `flash` サブエージェントに `skill yomiyasu` で推敲させる。docstring とコードコメントは英語で書く。
   - 学習済みバンドル・全チェックポイントに `seed`, `mujou_sha`, `git_sha`, `(r, R)` 条件を記録する。ワーカーによる `git commit` / `git push` / PR 操作は行わない。

---

## 3. 用語集

| 用語 | 定義 |
| --- | --- |
| `pretrain_vae_pa` | `exp/saccade/pretrain.py` が提供する `VAE + PA` 専用事前学習プログラム（`PROGRAMS["pretrain_vae_pa"]`）。画像単位で $K_{\mathrm{gaze}}$ 視線を並列サンプルし、第 1 段 `PatchVAE` と第 2 段 `PAEncoder` + `PAPredictor` のみを学習する。 |
| `PA-Full (pa / pa_raw)` | 縮小済み全画面 `128×128` に対する Stage 2 オラクル評価。`oracle_mode="pa"` は `world_model.entry_conv` 圧縮後（`2048` 次元）、`oracle_mode="pa_raw"` は `entry_conv` を通さない生 `E_t`（`64 × width` 次元）を入力として `SceneDecoder` / `SceneRidge` の復元上限を測る。 |
| `Dual Ridge` (`fit_scene_ridge`) | `feat_dim > n_samples`（例 `pa_raw` で $D = 32{,}768 > N \approx 1{,}024$）時に $D \times D$ 行列を作らず、$N \times N$ グラム行列と中心化射影 $P^{1/2}$ により無罰則切片を含む Primal Ridge と `float64` `atol < 1e-10` で厳密等価に解く計算法。 |
| 空間半視野補完（`hemi_*_rel`） | `8×8` グリッド上で `left↔right` および `top↔bottom` の 4 方向において、可視側 32 トークンのみ（漏れゼロ）から反対側 32 トークンの `VAE@t` 潜在を線形 Ridge 回帰で予測する内部検証課題。比較基準は `VAE@t`（`hemi_vae_rel`）と未学習エンコーダ `init-h@vae`（`hemi_inith_vae_rel`）。 |
| `solve_decay_rate_batch` / `focus_resize_variable` | GPU 上でバッチ内の可変 $(r, R)$ ペアごとに `filling` 減衰率 $\beta$ を同期なしの固定反復二分法（解析上界付き）で解き、1 回の `F.grid_sample` でワープする関数群。 |
| `PretrainBatchPrefetcher` | 2 面構成の Pinned HWC `uint8` バッファを用い、Python 3.14t `GIL=off` の背景スレッドで `JpegPackReader.read_hwc_into` を 1-step 先読みし、GPU 上で CHW `float32` へ変換するデータ供給器。 |
| `pretrained_vae_pa.pt` + `.meta.json` | 学習済み `PatchVAE` / `PAEncoder` / `PAPredictor` の重み（`_orig_mod.` 剥離済み）と構成メタデータ（`fixed` / `random_r_R` 情報を含む）を原子的に保存する標準バンドル。 |
| `init_vae_pa_from` / `freeze_vae_pa` | 下流 `SaccadeConf.model` の新規設定。前者は `resume is None` 時にバンドルから初期化し、後者は `VAE + PA` を完全凍結して逆伝播・`PAPredictor`・更新をスキップする（`bp` と 5 ノード `SaccadePC` 両対応）。 |
| Strided Triton `linear_scan` | `exp/lib/mingru.py` の `torch.library.custom_op` 実装。`.contiguous()` コピーなしの非連続ストライド走査、`tl.float32` 蓄積、遅延登録による `torch._dynamo` 非汚染、CPU/`float64` フォールバックを備える。 |

---

## 4. 技術設計

### 4.1 中心窩 `(r, R)` ランダム化と GPU ベクトル化ソルバ

`exp/saccade/fovea.py` の `ExponentialFoveation.filling` が要求する数学的制約は、出力半対角線長

$$\rho_{\mathrm{out}} = \mathrm{hypot}\!\left(\frac{W_{\mathrm{out}} - 1}{2},\, \frac{H_{\mathrm{out}} - 1}{2}\right)$$

（標準 `128×128` 出力では $\rho_{\mathrm{out}} = \mathrm{hypot}(63.5, 63.5) \approx 89.802561$）に対して次式を満たすことである。

$$0 \le r < \rho_{\mathrm{out}} < R$$

事前学習では中心窩スケール不変性を獲得するため、視線 $a \sim \mathrm{Uniform}([-1, 1]^2)$ に加えて各グリンプスごとに $(r, R)$ を次の分布から独立サンプリングする。

- **保持半径 $r$**: $r \sim \mathrm{Uniform}(8.0,\, 64.0)$（`128×128` 中の 1:1 保持円面積比 $1.2\% \sim 78.5\%$ を網羅し、標準 `32.0` を中央域に含む）
- **カットオフ半径 $R$**: $R \sim \mathrm{LogUniform}(160.0,\, 1440.0)$（すなわち $\log R \sim \mathrm{Uniform}(\log 160.0,\, \log 1440.0)$、ズームイン局所視野 `~160 px` から広角視野 `~1440 px` まで対数一様に網羅し、標準 `720.0` を含む）
- 制約検証: $0 \le r_{\min} \le r_{\max} < \rho_{\mathrm{out}} < R_{\min} \le R_{\max} < \infty$（既定値 $64.0 < 89.8026 < 160.0$ は構造的にこの不等式を厳密に満たす）。

**GPU ベクトル化二分法ソルバ `solve_decay_rate_batch`**:
`span = R - r`、`target = rho_out - r` に対し、方程式

$$\phi(\beta) = \frac{-\operatorname{expm1}(-\beta \cdot \text{span})}{\beta} = \text{target}$$

は $\beta > 0$ で $\phi(\beta) < 1 / \beta$ を満たすため、解析的上界 `high = torch.clamp(2.0 / target, min=1.0)` において常に $\phi(\text{high}) < 0.5 \cdot \text{target} < \text{target}$ が成立する。これを利用して `low = 1e-8` から固定 `100` 回の要素ごとの二分探索を行えば、`while` ループや `.any()` / `.item()` による GPU→CPU 同期は一切発生せず、`torch.compile` とも完全に両立できる。

- **数値精度オラクル**: `float64` で既存スカラー `ExponentialFoveation.filling` と `< 1e-12`、`float32` / GPU で `< 1e-5` の一致を保証する。
- **バッチワープ `focus_resize_variable`**: `(B_img, 3, H, W)`、`focus: (B_img, K_gaze, 2)`、`(r, R)`（スカラー・`(B,)`・`(B, K)` をブロードキャスト）を受け取り、1 回の `solve_decay_rate_batch` と単位極座標グリッド、1 回のバッチ `F.grid_sample` で `(B_img, K_gaze, 3, out_h, out_w)` を出力する。固定 `(r, R)` 用の既存 `focus_resize_multi` に対しても有界 LRU キャッシュを導入し、毎ステップの格子再計算を排除する（`is_compiling()` 中はキャッシュミューテーション回避）。

### 4.2 Optimizer 設計（時定数分離・Warmup・比較較正軸）

1. **主軸 Optimizer（時定数 `AdamW` + `Warmup`）**:
   - `exp/lib/optim.py` の `ScaledLR` は内包 dataclass に `tau` フィールドを必須とするため、ラッパーの入れ子順序を **`TimeScaled(Warmup(inner=ScaledLR(inner=AdamW(...), scale=...), seconds=warmup_s), scale=...)`** に固定する（`TimeScaled` が先に実効ストリーム秒へ換算するため、`warmup_s` と `tau` の時間単位が一致する。`warmup_s == 0.0` 時は従来の `TimeScaled(ScaledLR(...))` とビット単位で同一）。
   - `vae_tau` と `pa_tau`、および新設する `vae_warmup_s` と `pa_warmup_s` を完全に分離し、第 1 段 `PatchVAE` と第 2 段 `PA`（`PAEncoder` + `PAPredictor`）が互いに独立した実効時間スケールとウォームアップ長を持てるようにする。特に大型 `PA 768×12` の初期勾配スパイクを `pa_warmup_s` によって抑制する。
2. **Stage P1 での比較較正軸**:
   - `pretrain_optim` として主軸の `"adamw"`（`Warmup + TimeScaled + ScaledLR + mujou.pc.optim.AdamW`）に加え、`"step_adamw_cosine"`（`exp.lib.optim.StepAdamW(decay="cosine", warmup_steps=...)` + `mup_mults` グルーピング対称ラッパ）と `"rmsprop"`（`mujou.pc.optim.RMSProp` + `ScaledLR` + `TimeScaled` + `Warmup`）を実装し、Stage P1 で安定性・`pa_val_rel`・空間半視野補完性能を直接較正する。
3. **時間単位契約**:
   - `program == "pretrain_vae_pa"` では画像バッチ `batch_size`（$B_{\mathrm{img}}$）と 1 画像あたりの視線数 `pretrain_k_gaze`（$K_{\mathrm{gaze}}$）に対し、1 ステップの仮想経過時間を $\Delta t_{\mathrm{adv}} = B_{\mathrm{img}} \cdot K_{\mathrm{gaze}} \cdot \Delta t_{\mathrm{frame}}$（例: $B_{\mathrm{img}} = 64, K_{\mathrm{gaze}} = 8, \Delta t_{\mathrm{frame}} = 0.1\text{ s}$ で `51.2 s`、$512\text{ glimpses/step}$）と定義し、`SaccadeConf.__post_init__`、`schedule_of`、`pretrain.py` で一貫させる。

### 4.3 バンドル契約・凍結互換・5 ノード `PC-ALM` 互換

1. **バンドル保存・ロード契約（`save_pretrained_vae_pa` / `load_pretrained_vae_pa`）**:
   - 保存物: `pretrained_vae_pa.pt` と人間・機械可読な `pretrained_vae_pa.meta.json`（一時ファイルと `os.replace` による原子的な書き込み）。各 `ckpt` 節目（`50k`, `100k`, `200k`）、`internal_val` 最良更新時（`*_best.pt`）、完了時に保存する。
   - 重み正規化: `torch.compile` が付与する `_orig_mod.` プレフィックスを必ず剥がして保存し、ロード側も compiled / uncompiled の両方を透過的に受け入れる。
   - メタデータと構造化検証: `format_version=1`, `patch_size`, `in_channels`, `vae_latent_dim`, `pa_dim`, `pa_depth`, `pa_heads`, `pa_pred_dim`, `pa_pred_depth`, `pa_pred_heads`, `out_size`, `foveation_mode`（`"random_r_R" | "fixed"`）, `r_bounds`, `R_bounds`, `retention_radius`, `cutoff_radius`, `frame`, `t`, `group`, `seed`, `mujou_sha`, `git_sha` を記録する。ロード時に主要アーキテクチャ次元や `out_size` が一致しない場合は、`ValueError` で不一致項目を明示して即失敗させる。
   - NAS 標準保存先: `/nas/geson/mujou-exp/pretrained/saccade_vae_pa/`。
2. **下流凍結と `PC-ALM`（5 ノード `SaccadePC`）互換**:
   - `SaccadeBuilt.__init__` では、`resume is None and init_vae_pa_from is not None` のときのみバンドルをロードする（`resume` 再開時の重み上書きを防止）。
   - `freeze_vae_pa=True` 時は、`make_optimizers` および `torch.compile` / `SaccadePC` 構築の**前**に `vae`, `pa_encoder`, `pa_predictor` の全パラメータを `requires_grad_(False)` とする。
   - `bp` パス（`bp_chunk_step`, `_bp_chunk_step_batched`）: `vae` 凍結時は `posterior` のみ `torch.no_grad()` で計算して `decode`・ELBO・`autograd.grad`・`step_` を完全にスキップし、統計キー `"elbo"`, `"nll"`, `"kl"`, `"sq"` にゼロテンソルを返す。`pa` 凍結時は `encode_full` のみ `torch.no_grad()` で実行し、マスク生成・`PAPredictor`・`autograd.grad`・`step_` を完全にスキップする。空パラメータリストに対するオプティマイザバインド（`_BoundGroups(0, [])` / `Warmup` / `TimeScaled`）の `state_dict` 往復も維持する。
   - 5 ノード `SaccadePC` パス（`exp/saccade/pc_net.py`）:
     - `_warmup_compile` で `self.vae._params`・`self.pa_enc._params`・`self.pa_pred._params` が空のときは `autograd.grad` ウォームアップをスキップし、推論パスのみウォームアップする。
     - `VAENode`, `PAEncoderNode`, `PAPredictorNode` の `on_update` では、`_params` が空でも `prev`/`next` ポートの送受信・ドレインと `stats.send`（`advance()` が読むため省略不可）は必ず維持しつつ、重たい `decode` / `relax_` / `PAPredictor` 計算・`autograd.grad`・`optimizer.step_` を完全にスキップする。

### 4.4 GPU フル性能化と Triton `linear_scan`

Stage P0 から RTX 4090 で GPU 使用率 85〜100% を達成し、Stage P3 の下流世界モデルも高速化するため、以下のパイプライン最適化を一貫実装する。

1. **ゼロコピー HWC 読み込み＋1-step プリフェッチ＋Pinned H2D**:
   - `JpegPackReader.read_hwc_into(index, out_hwc)` により CPU 側での CHW 転置・`contiguous()` コピーをなくす。
   - `PretrainBatchPrefetcher` が Python 3.14t（`GIL=off`）の背景スレッドで `(2, B_img, H, W, 3)` の Pinned `uint8` バッファへ 1 バッチ先読みし、メインスレッドで `non_blocking=True` H2D 転送後に GPU 上で `.permute(0, 3, 1, 2).float().div_(255.0)` を行う。再開時は論理カーソル（消費済み位置）のみを保存して先読みズレを防ぐ。
2. **多視線一括ワープと GPU 内乱数生成**:
   - 1 画像あたり `K_gaze = 4..8` 視線をまとめてワープする（`B_img × K_gaze = 256..512 glimpses/step`）。`B_img = 64, K_gaze = 8` で 1 回の H2D 転送あたりの GPU 演算密度を 8 倍に高める。
   - 視線 `a`、`(r, R)`、一様雑音 `u`、ガウス雑音 `eps`、および `pa_hidden`（GPU ベクトル化マスク `draw_spatial_rect_masks_gpu`、`single` / `multi_block` 対応）をすべて GPU `torch.Generator` で直接生成する。
3. **ステップ内同期ゼロ・`channels_last`・`torch.compile`・`fill_uninitialized_memory=False`**:
   - `advance()` 内で `.item()`・`.cpu()`・`float(tensor)` による暗黙同期を一切行わない（メトリクス累積は GPU テンソル上で行い、`log()` / `evaluate()` 時のみ転送する）。
   - `PatchVAE` は既存の `state_dict` キー構造（`decoder.0..5`）を 100% 維持したまま、学習ラン時に Conv 重みとパッチ入力へ `torch.channels_last` を適用して `torch.compile` する。`PAEncoder` / `PAPredictor` も `torch.compile` を適用する。
   - CUDA 実行時は `torch.utils.deterministic.fill_uninitialized_memory = False` を設定し、`provenance.py` の決定性設定に起因するステップあたり約 `47 ms` の不要なメモリゼロ埋めオーバーヘッドを除去する。
4. **下流世界モデル用 Strided Triton `linear_scan`**:
   - `exp/lib/mingru.py` に `torch.library.custom_op` ベースのゼロコピー Strided Triton `linear_scan` を実装する（forward/backward とも `tl.float32` 蓄積、転置ビュー等への `.contiguous()` コピー不要、`T == 0` 境界・CPU/`float64` フォールバック維持、`torch.compile(fullgraph=True)` でグラフブレーク 0）。
   - `exp/saccade/world_model.py` のトップレベル import 時に `torch._dynamo` が `sys.modules` へ混入しないよう、`triton` と `custom_op` 登録は初回 CUDA 非 `float64` 実行時の遅延初期化とする。下流の `WorldModel` / `ActionPredictor` にも `torch.compile` を適用する。

---

## 5. 事前登録仮説（`H_P0`〜`H_P3`）と反証・合格基準

実験実行前に以下の 4 仮説と定量的な判定基準を登録する。Stage P0〜P2 および Stage P3 のモデル確認は `div2k_train`（`internal_val`）と単体オラクルのみで判定し、`DIV2K_valid_HR`（`valid/` 100 枚）は Stage P3 最終判定時まで一切参照しない。

### `H_P0`（`PA-Full` 天井の原因切り分けと GPU フル性能化）

- **仮説**: Stage 3 の `PA-Full` 天井（`0.318–0.338`）の主因が `world_model.entry_conv` 圧縮にあるか `PAEncoder` 自体（`E_t`）にあるかは、`oracle_mode="pa"` と新設 `oracle_mode="pa_raw"`（生 `E_t`）の比較により `div2k_train` 上で明確に切り分けられる。また、Pinned HWC プリフェッチ・`K_gaze` 一括ワープ・同期除去・`channels_last` + `torch.compile`・`fill_uninitialized_memory=False` により、RTX 4090 上で GPU 使用率 `85〜100%` の高スループット事前学習パイプラインが成立する。
- **合格基準**:
  1. NAS の Stage 3 最良チェックポイント（`c6a2890d-s1` 等）に対して、`div2k_train` を `valid_split` に指定した 2 系統オラクル（`pa` vs `pa_raw`、Dual Ridge 含む）が正常に完了し、差分が定量的に確定する。
  2. RTX 4090 実測ベンチで **GPU 使用率 85〜100%** を達成し、`glimpses/s` が記録される。
  3. `pretrain_vae_pa` Canary ランが全指標有限・エラーなしで完走し、バンドル保存と再開が検証される。
- **反証条件**: `pa_raw` の Dual Ridge が OOM になる、または Primal と一致しない（`atol >= 1e-10`）、GPU 使用率が最適化後も `< 85%` に頭打ちになる、あるいは Canary で数値不安定・GIL 再有効化が生じる場合は、Stage P1 へ進まず原因を修正する。

### `H_P1`（大型 `PA` の安定化・空間半視野補完・マルチスケール `(r, R)` 汎化）

- **仮説**: `vae_tau` / `pa_tau` と `warmup_s` の分離および最適化設定（`AdamW + ScaledLR + Warmup` vs `StepAdamW (cosine)` vs `RMSProp`）、適切な `beta`・マスク（`single` vs `multi_block`）の較正により、従来発散しやすかった `PA 768×12` を含む大型構成が発散ゼロで安定学習し、可視半視野から対向半視野の `VAE@t` 潜在を予測する課題で `VAE@t` と `init-h@vae` の双方を上回る。さらに `(r, R)` ランダム化は標準固定 `(32, 720)` 性能を損なわずに多尺度表現を獲得できる。
- **合格基準（`internal_val = div2k_train` 上）**:
  1. `PA 512×8` および `PA 768×12` の両方で **発散ゼロ**、かつ **`used == 8`**（VAE 潜次元が全次元稼働）。
  2. 空間半視野補完（`left↔right` および `top↔bottom`）において、学習済み `PA` が **`VAE@t` と `init-h@vae` の双方を上回る**（より低い相対 MSE）。
  3. `random (r, R)` 学習が、標準固定 `(32.0, 720.0)` の `pa_val_rel` / 半視野補完性能を `fixed (32, 720)` 学習と比べて著しく損なわず（許容劣化例 `< +0.02`、理想は同等以上）、かつマルチスケール `(64, 200)`・`(32, 720)`・`(12, 1200)` で汎化する（`fixed` 単独より多尺度平均が良好）。
- **反証条件**: 較正した全オプティマイザ・`beta`・マスク構成でも `PA 768×12` が発散を免れない、`used < 8` に崩壊する、空間半視野補完で `VAE@t` または `init-h@vae` を上回れない、あるいは `random (r, R)` が標準 `(32, 720)` 性能を大きく損なう場合は仮説 `H_P1` を棄却または構成を見直す。

### `H_P2`（`LSDIR 85k` 長期事前学習における段階的表現向上）

- **仮説**: Stage P1 で確定した最良設定のもとで `LSDIR train` 84,991 枚 100% を使って `512×8`（`25.2M`）と `768×12`（`85.1M`）を `50k → 100k → 200k steps` へ長期事前学習すると、`pa_val_rel`・空間半視野補完・`pa_rank`・マルチスケール `(r, R)` 性能がステップ数に応じて着実に向上し、`768×12` がより高い表現容量を引き出せる。
- **合格基準（`internal_val = div2k_train` 上）**:
  1. `50k → 100k → 200k steps` の進行に伴い、`pa_val_rel` と空間半視野補完誤差が低下（または最良更新）し、`pa_rank` が健全に維持・上昇する（崩壊なし、`used == 8`）。
  2. `(64, 200)`・`(32, 720)`・`(12, 1200)` の 3 スケールすべてで `vae_val_rel`・`pa_val_rel` が非事前学習や初期 ckpt を明確に上回る。
  3. 最良候補バンドル（`512×8` および `768×12`）が `/nas/geson/mujou-exp/pretrained/saccade_vae_pa/` にメタデータ整合状態で保存される。
- **反証条件**: `50k → 100k` 時点で `pa_val_rel` と半視野補完が共に頭打ちまたは悪化するか、表現崩壊が生じた場合は、計画どおり `200k` への継続を打ち切り原因を分析する。

### `H_P3`（凍結 `VAE + PA` の下流世界モデル転移と精度・速度優位）

- **仮説**: 事前学習済み凍結 `VAE + PA`（`freeze_vae_pa=True`）の上で標準 `StatefulMinGRUStack (d=2048, l=8) + ActionPredictor (512×4)`（`K=L=64, B_img=16, r2`, 標準 `(r=32, R=720)`）を学習すると、上流の表現安定性と `PA` 品質の向上により、LSDIR Stage 3 同時学習ベースライン（`scene_val_rel = 0.3698`）を精度（`< 0.3698`、目標 `<= 0.30` 方向）で上回り、wall-clock 時間も短縮する。さらに Triton `linear_scan` と凍結スキップの相乗効果で高スループットを保ちつつ、3-seed 再現性・マルチスケール頑健性・5 ノード `PC-ALM` 互換性を実証できる。
- **合格基準（最終判定時のみ `DIV2K_valid_HR` 100 枚を解禁）**:
  1. 凍結 `VAE + PA`（`512×8` または `768×12` の勝者）の 3-seed 平均が、LSDIR Stage 3 同時学習 `0.3698 ± 0.0030` より低い `scene_val_rel`（目標 `<= 0.30` 方向）を達成し、かつ同条件・同一 GPU あたりの wall-clock 時間を明確に短縮する。
  2. 微調整対照（`freeze_vae_pa=False`）との比較により、完全凍結の妥当性（崩壊防止またはコスト対精度優位）が確認される。
  3. 標準固定 `(32.0, 720.0)` に加えてマルチスケール `(r, R)` グリッド（`(64, 200)`, `(32, 720)`, `(12, 1200)`）でも下流指標が健全に機能し、5 ノード `SaccadePC`（`PC-ALM`）互換スモークが正常終了する。
  4. 生成された全再構成 PNG の目視確認で輪郭・高周波テクスチャ・色再現の改善が確認される。
- **反証条件**: 凍結 `512×8`・`768×12` のいずれでも `scene_val_rel >= 0.3698` にとどまり同時学習を上回れない（かつ微調整対照も改善しない）場合は、事前学習単独による上流改善仮説 `H_P3` を棄却し、後続のアーキテクチャおよび目的関数の見直しへつなげる。

---

## 6. Stage P0〜P3 実験計画・判定基準・失敗時の切り分け

### 6.1 ステージ別実行計画

| Stage | 目的 | 実行内容（すべて `DIV2K_valid_HR` 隔離規約を遵守） | 次段へ進む合格ゲート |
| --- | --- | --- | --- |
| **Stage P0**<br>診断・ベンチ・Canary | `0.32–0.34` 天井の切り分け、GPU フル性能確認、疎通確認 | 1. NAS の Stage 3 最良 ckpt（`c6a2890d-s1` 等）に対し、`eval.py --oracle --valid-split div2k_train` で 2 系統 `PA-Full Oracle`（`pa` vs `pa_raw`）を実行（**`DIV2K_valid_HR` 未使用**）<br>2. RTX 4090 上で `pretrain_vae_pa` ベンチを実行し、GPU 使用率と `glimpses/s` を実測<br>3. 新基盤の Canary ラン（`pretrain_vae_pa` + バンドル保存・ロード）を完走 | `pa` vs `pa_raw` の切り分け結果取得、RTX 4090 **GPU 使用率 85–100%** 達成、Canary `completed`（全指標有限・`GIL=off`） |
| **Stage P1**<br>事前学習較正 | Optimizer・`beta`・マスク・`(r, R)` ランダム化の選定 | `PA 512×8` と `PA 768×12` 上で `div2k_train`（`internal_val`）のみを用いて比較較正:<br>- Optimizer: `AdamW + ScaledLR + Warmup` vs `StepAdamW (cosine)` vs `RMSProp`<br>- `beta in {0.5, 1.0, 2.0}`<br>- マスク: `single` vs `multi_block`<br>- 中心窩: `random (r, R)` (`Uniform(8,64) × LogUniform(160,1440)`) vs `fixed (32, 720)` | `PA 768×12` **発散ゼロ**、**`used == 8`**、空間半視野補完（`left↔right`, `top↔bottom`）で **`VAE@t` と `init-h@vae` の双方超え**、`random (r, R)` が `(32, 720)` を損なわず `(64,200)/(32,720)/(12,1200)` で汎化 |
| **Stage P2**<br>Fleet 長期事前学習 | `LSDIR train` 100% 上での本格事前学習とバンドル生成 | Fleet 全 5 台（`std-00..03` `--res 4090`, `mini-00` `--res 5070ti`）で P1 最良設定の `512×8` (`25.2M`) と `768×12` (`85.1M`) を **`50k → 100k → 200k steps`** で段階実行。<br>節目ごとに `internal_val = div2k_train` 上で `pa_val_rel`, 半視野補完, `pa_rank`, マルチスケール `(r, R)` (`(64,200)`, `(32,720)`, `(12,1200)`) を追跡して継続/打ち切りを判定。<br>最良候補バンドルを `/nas/geson/mujou-exp/pretrained/saccade_vae_pa/` へ保存 | 段階的改善が確認され、最良 `512×8`・`768×12` バンドルが NAS へ保存され、ロード検証も完了していること |
| **Stage P3**<br>下流転移・3-seed・最終評価 | 凍結 `VAE+PA` の世界モデル転移検証と `DIV2K_valid_HR` 最終判定 | 1. 標準 `StatefulMinGRUStack (d=2048, l=8) + ActionPredictor (512×4)`（`K=L=64, B_img=16, r2`, `(r=32, R=720)`）を **凍結 `512×8`**・**凍結 `768×12`**・**微調整対照（`freeze_vae_pa=False`）1 本** で学習（モデル選定までは `div2k_train`）<br>2. 勝者 `VAE+PA` 上で **3-seed 検証** と **5 ノード `SaccadePC` (`PC-ALM`) 互換スモーク** を実施<br>3. **最終判定時のみ `DIV2K_valid_HR`（`valid/` 100 枚）を解禁**し、`val_rel`, `ref_fixed_val_rel`, `scene_val_rel`, `scene_lin_val_rel`, `wm_rank` を (a) 標準固定 `(32.0, 720.0)` と (b) マルチスケール `(r, R)` グリッドで評価し、S3 ベースライン `0.3698` との精度・wall-clock 比較と全再構成 PNG 目視確認を完了 | 3-seed 完走、5 ノード `PC-ALM` スモーク通過、`DIV2K_valid_HR` 上の定量比較・マルチスケール評価・全 PNG 目視確認が完了すること |

### 6.2 Fleet 資源配分規約（`just fleet submit`）

- `std-00..03`（RTX 4090, 22 GB VRAM, 52 GB RAM）: `--res 4090 --gpu-mem 14.0 --ram 28.0`（事前学習 `PA 768×12` を含む大型ジョブや Stage P3 下流学習は 1 GPU あたり 1 ジョブの占有を原則とし、他の重いジョブと相乗りさせない。`512×8` の軽量比較時のみ必要に応じ調整可）。
- `mini-00`（RTX 5070 Ti, 13.9 GB VRAM, 50 GB RAM）: `--res 5070ti --gpu-mem 10.0 --ram 24.0`（`512×8` や Stage P1 較正・P2 分担に活用）。
- いずれの投入でも RTX 4060（7 GB）へ誤配分されないよう `--res` を必ず明示する。

### 6.3 失敗時の切り分けと対処方針

全ステージを通じて、`DIV2K_valid_HR` は最終判定以外のデバッグ・探索には絶対に使わない。問題発生時は単体テスト・学習ログ・`div2k_train` 指標のみで次の順に切り分ける。

1. **Stage P0 で GPU 使用率が `85%` 未満にとどまる場合**:
   - `PretrainBatchPrefetcher` の `JpegPackReader.read_hwc_into` 供給速度と `B_img × K_gaze`（`256..512`）のバランスを確認する。I/O 待ちなら `K_gaze` を `4 -> 8` へ増やすかローカル NVMe 配置を確認し、カーネル起動待ちなら `fill_uninitialized_memory=False`・ステップ内 `.item()` 同期の有無・`torch.compile` グラフブレークをプロファイリングする。
2. **Stage P0 で `pa_raw` と `pa` の関係が想定と異なる場合**:
   - `pa_raw`（`entry_conv` なし）が `VAE-Full`（`0.1358`）に近く `pa`（`entry_conv` あり）だけ `0.32–0.34` なら、`world_model.entry_conv` の空間圧縮が主ボトルネックであるため、下流接続側を見直す知見として記録する。逆に `pa_raw` 自体が `0.30` 台なら、`PAEncoder` のマスク予測学習自体が高周波を落としているため、Stage P1 の `beta`・マスク・長期事前学習で突破できるかを検証する。
3. **Stage P1 で `PA 768×12` が発散する、または `used < 8` となる場合**:
   - まず `pa_warmup_s` / `vae_warmup_s` の延長と `pa_tau` の引き上げ（`2×`刻み）、および `StepAdamW (cosine)` との挙動差を確認する。`used < 8` の場合は `vae_tau` と `beta`（`0.5` vs `1.0`）のバランスおよび `log_sigma` の推移を点検し、事後崩壊を回避する。
4. **Stage P1 で空間半視野補完が `VAE@t` または `init-h@vae` を上回れない場合**:
   - `pa_mask_mode`（`single` vs `multi_block`）の遮蔽形状と、半視野評価マスク（面積 `50%`）との整合を確認する。`PAPredictor` の予測損失 `pa_val_rel` が下がっているのに `PAEncoder` 出力 `H_vis` の半視野補完が伸びない場合は、`PAEncoder` の深さ・マスク率・学習長の不足を切り分ける。
5. **Stage P3 で凍結 `VAE + PA` が同時学習 `0.3698` を上回れない場合**:
   - 微調整対照（`freeze_vae_pa=False`）および `val_rel` / `ref_fixed_val_rel` / `wm_rank` を照合する。凍結時のみ悪化して微調整で改善するなら中心窩統計と下流タスク間のドメイン適応の寄与を切り分け、両方とも改善しない場合は上流 `PA` の目的関数そのものの限界として結果を記録する。
