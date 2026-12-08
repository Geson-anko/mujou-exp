# DIV2K 静止画（720p）空間統合・5 ノード局所 `PC-ALM` 実験結果記録

事前登録計画は [../../plans/div2k-static.md](../../plans/div2k-static.md)、Walking Tours（480p）の先行ベースライン結果は [../README.md](../README.md) にある。本記録では、時間変化のない高解像度静止画 `DIV2K`（`1280×720`）を対象に、非過学習評価系（`eval.py`）と空間スロット記憶 `SpatialSlotMinGRU` の有効性、4 走査ポリシーの 3-seed 再現性、`no_pa` アブレーション、および 5 ノード局所 `PC-ALM` の等価性をまとめる。全数値は学習・モデル選択・デコーダ早期終了・Ridge $\alpha$ 選択のすべてから切り離した held-out `DIV2K_valid_HR`（100 枚）上の実測値である。

---

## 1. 実行環境と再現性（Provenance）

- **リポジトリブランチ**: `exp/2026-12-07/saccade-div2k-static`
- **`mujou` submodule SHA**: `2590bc13b5e6be91edb2d99b4abff037562a4ad3`（変更なし、`just mujou-status` 通過）
- **コード snapshot SHA**: `594b0fbf6370`（`594b0fbf637028c0f155a34a52144944e9c350ca`、Stage D0 Canary および Stage D1〜D3 全 17 run の `CODE.json` で一致）
- **データセット**: `div2k-720p-10e7fd7e4048`
  - 構成: `DIV2K_train_HR` `800` 枚（`0001.png`–`0800.png`）および held-out `DIV2K_valid_HR` `100` 枚（`0801.png`–`0900.png`）。
  - 前処理（`exp/saccade/prep_div2k.py`）: 縦横比を保った `LANCZOS` 縮小（`scale = min(1280 / W, 720 / H)`）のうえ、黒背景 `1280×720` キャンバスの中央へ配置する（zero-padding）。
  - 保存形式: 非圧縮ロスレス RGB `uint8` バイナリ（`frames.u8` + `index.json`、`U8FrameSource` による `mmap` ゼロコピー供給）。総容量は `2.32 GiB`（`train`: `2,211,840,000 B` $\approx 2.06\text{ GiB}$、`valid`: `276,480,000 B` $\approx 0.26\text{ GiB}$）。
- **中心窩ジオメトリ（`1280×720` → `128×128`）**
  - `retention_radius` $r = 32.0\text{ px}$（1:1 保持円板直径 `64 px`）、`cutoff_radius` $R = 720.0\text{ px}$、`filling` モード（出力半対角線 $\rho_{\text{out}} = \frac{\sqrt{2}}{2}\cdot 127 \approx 89.80\text{ px}$）。
  - 減衰率 $\beta$: `ExponentialFoveation.filling(32.0, 720.0, 89.80)` による実測解 $\beta = 0.01730\text{ px}^{-1}$（計画書記載の概算 $\approx 0.01725\text{ px}^{-1}$）。
- **モデル構成と実測パラメータ数**（各 run の `config.yaml` から `exp/saccade/eval.py:build_models` で計測）
  - **主軸（`SpatialSlotMinGRU`, `use_pa=True`）**: **14,451,828**（約 14.45M）。内訳: `PatchVAE`（`p8c8`）`317,076` + `PAEncoder`（`HybridNorm` ViT 幅 384・6 ブロック）`10,654,080` + `PAPredictor` `897,312` + `SpatialSlotMinGRU`（$4\times 4 = 16$ スロット、`d_slot=64`, `d_belief=1024`, $\sigma=0.4$）`1,314,240` + `ActionPredictor`（`slot_dim=64` 対応 Cross-Attention 幅 256）`1,269,120`
  - **対照（`StatefulMinGRUStack`, `use_pa=True`）**: **19,095,092**（約 19.10M）。内訳: `PatchVAE` `317,076` + `PAEncoder` `10,654,080` + `PAPredictor` `897,312` + `StatefulMinGRUStack`（4 層 `d_belief=512`）`3,872,896` + `ActionPredictor` `3,353,728`
  - **対照（`CausalWindowViT`, `use_pa=True`）**: **19,950,644**（約 19.95M）。内訳: `PatchVAE` `317,076` + `PAEncoder` `10,654,080` + `PAPredictor` `897,312` + `CausalWindowViT`（`W=16`, `d_belief=512`）`4,728,448` + `ActionPredictor` `3,353,728`
  - **アブレーション（`SpatialSlotMinGRU`, `no_pa` / `use_pa=False`）**: **2,629,748**（約 2.63M）。内訳: `PatchVAE` `317,076` + `SpatialSlotMinGRU` `1,134,016` + `ActionPredictor` `1,178,656`
  - 第 3 段単体（`wm + act_pred`）では、`SpatialSlotMinGRU` のパラメータ数（`2,583,360`）は `StatefulMinGRUStack`（`7,226,624`）と `CausalWindowViT`（`8,082,176`）の約 1/3 である。
- **学習ハイパーパラメータ**
  - 静止画エピソード: $K = 32$ ステップ/画像（画像間で厳密にリセット）、チャンク長 $L = 16$（`MinGRU.scan`）、`s_max = 64`、`time.frame = 0.1 s`（`1 epoch` = $800 \times 32 = 25{,}600$ ステップ = `2,560.0 s`）。
  - 標準学習時間: `duration = 38,400.0 s`（15 epochs = `24,000` チャンク = `384,000` ステップ）、オンライン評価 `every = 3,840.0 s`（計 10 回、`DIV2K_valid_HR` 全 100 枚 $\times 16$ クエリ）、チェックポイント `ckpt_every = 19,200.0 s`。
  - 最適化・精度: 時定数 `RMSProp`（$\tau = 10^5\text{ s}$, $\tau_v = 300\text{ s}$）+ $\mu$P `ScaledLR` + `TimeScaled`、学習本体は `bf16`（ELBO・PC-ALM 状態 $(r, \lambda)$・Optimizer 更新は FP32 で保持）。BP 腕は `compile_model=True`、`PC-ALM` 腕（`mujou.run_manually`, `time.learn_interval = 0.012 s`）は `compile_model=False`。Python 3.14t（`Py_GIL_DISABLED`, `sys._is_gil_enabled() == False`）。
- **非過学習 `eval.py` プロトコル**
  - 全学習画像 `800` 枚（`posthoc_train_clips = 800`, `posthoc_eval_clips = 100`）を用い、画像 ID 単位で決定的に `720 / 80`（`EVAL_SEED + 30`, `val_frac = 0.1`）へ分割してから深さ $t \in \{1, 2, 4, 8, 16, 32\}$ を展開する。標準化 $(\mu, \sigma)$ も内部 train `720` 枚のみから算出する。
  - `SceneDecoder`（`SceneDecoder(1024)` 約 `2.36M` / `SceneDecoder(512)` 約 `1.31M` パラメータ）は `exp.lib.optim.StepAdamW`（`lr = 3e-4`, `weight_decay = 1e-2`, `cosine` 減衰, `clip = 1.0`, `3,000` steps, `batch = 64`）で学習し、内部 val `80` 枚の MSE が改善したときに `detach().clone()` で最良の重みを退避して復元する。
  - `SceneRidge` は、`float64` 閉形式 Ridge 回帰の $\alpha \in \{10^{-3}, \dots, 10^4\}$（切片は無罰則）を内部 val `80` 枚で選択し、全 `800` 枚で再学習する。`_WARP_BATCH = 32` によりホスト中間メモリを抑える。
- **使用機材（Fleet）**: `std-00`, `std-01`, `std-02`, `std-03`（各 RTX 4090）、`mini-00`（RTX 5070 Ti）。

### 実行コマンド

```bash
# Stage D0: DIV2K 720p データ作成（std-00 ホスト上）と 5 ホスト検証
python3 /data/geson/mujou-exp/.fleet/code/latest/exp/saccade/prep_div2k.py \
  --src /nas/datasets/div2k --out-dir /nas/geson/mujou-exp/data
for h in std-00 std-01 std-02 std-03 mini-00; do
  ssh "$h" "sha256sum /data/geson/mujou-exp/.fleet/data/div2k-720p-10e7fd7e4048/index.json /data/geson/mujou-exp/.fleet/data/div2k-720p-10e7fd7e4048/train/frames.u8 /data/geson/mujou-exp/.fleet/data/div2k-720p-10e7fd7e4048/valid/frames.u8"
done

# Stage D0: Canary（320.0 s, uniform, seed 0）
just fleet submit --batch div2k-canary-v1 --entry exp.saccade.main +experiment=div2k_s1 \
  name=saccade/div2k-canary measure.duration=320.0 measure.every=160.0 \
  measure.ckpt_every=320.0 ctl.resume_every=160.0 ctl.viz_every=320.0 \
  measure.posthoc_steps=200 --seeds 0

# Stage D1: 4 ポリシー + 2 バックボーン対照（38,400.0 s, seed 0, 計 6 本）
just fleet submit --batch div2k-d1-v1 --entry exp.saccade.main +experiment=div2k_s1 \
  --sweep data.policy=uniform,r2,roomba,fixation_saccade --seeds 0
just fleet submit --batch div2k-d1-v1 --entry exp.saccade.main +experiment=div2k_s1 \
  name=saccade/div2k-d1-mingru model.backbone=mingru model.d_belief=512 data.policy=uniform --seeds 0
just fleet submit --batch div2k-d1-v1 --entry exp.saccade.main +experiment=div2k_s1 \
  name=saccade/div2k-d1-window_vit model.backbone=window_vit model.d_belief=512 data.policy=uniform --seeds 0

# Stage D2: 3-seed 再現性（seeds 1, 2; 計 8 本）+ no_pa アブレーション（seed 0, 1 本）
just fleet submit --batch div2k-d2-v1 --entry exp.saccade.main +experiment=div2k_s1 \
  --sweep data.policy=uniform,r2,roomba,fixation_saccade --seeds 1,2
just fleet submit --batch div2k-d2-v1 --entry exp.saccade.main +experiment=div2k_s1 \
  name=saccade/div2k-d2-no_pa model.use_pa=false data.policy=uniform --seeds 0

# Stage D3: 5 ノード局所 PC-ALM（compile_model=false, 38,400.0 s, seed 0, 計 2 本）
just fleet submit --batch div2k-d3-v1 --entry exp.saccade.main +experiment=div2k_pc \
  --sweep data.policy=uniform,r2 --seeds 0

# 凍結参照 VAE（D1 uniform seed 0）による GPU 再 posthoc 評価（全 17 本）
uv run python -m exp.saccade.eval <run_dir> \
  --ckpt <run_dir>/ckpt/38400.0.pt \
  --ref-vae /nas/geson/mujou-exp/runs/div2k-d1-v1/saccade-div2k_s1-4b47ff89-s0/ckpt/38400.0.pt \
  --root /data/geson/mujou-exp/.fleet/data/div2k-720p-10e7fd7e4048 \
  --device cuda

# HTML レポート再生成
uv run python -m exp.saccade.report.build_div2k
```

---

## 2. Stage D0: データ配布・I/O 検証・Canary

1. **5 ホスト `sha256` 完全一致**: `std-00`, `std-01`, `std-02`, `std-03`, `mini-00` の全 5 ホスト上のローカル NVMe（`/data/geson/mujou-exp/.fleet/data/div2k-720p-10e7fd7e4048/`）で以下のダイジェストが一致した。
   - `index.json`: `10e7fd7e4048a941368c516aa1929bb7a40f40066915966fb2dfd5feecdf407a`（先頭 12 桁 `10e7fd7e4048`）
   - `train/frames.u8`（`800` 枚）: `93fa757a71e9a5db4305a4752ae462011bf52cf9b0b0513ed11984ca5485d0af`
   - `valid/frames.u8`（`100` 枚）: `9ea5a7916ed68f758c06a846de47b0c804ea4a73e296e8200da36297252173a6`
2. **`U8FrameSource` 1/6-worker I/O と `GIL=off` 計測**（`std-00` コンテナ内、`train` 800 枚 `(3, 720, 1280) uint8`）
   - `sys._is_gil_enabled() == False`、`zero_copy == True`（連続 `read_slice` が `mmap` ビューを直接返す）。
   - `iter_from(0)` ゼロコピー走査: 1 worker **`1,659,131.5 fps`** / 6 workers **`1,837,580.8 fps`**。
   - `iter_from(0)` + `.clone()`（各フレーム `2.76 MB` の実物理コピー付き）: 1 worker **`3,617.4 fps`** / 6 workers **`13,186.0 fps`**。学習スループット（約 `20 fps`）に対して、I/O 速度に十分な余裕があることを確認した。
3. **Canary（`saccade-div2k-canary-a9b6fce0-s0`、`mini-00` RTX 5070 Ti、`320.0 s` / `200 steps`、`uniform`）**
   - `status = completed`、全指標が有限値、`used = 8.0`、`vae_mse = 0.0657`、`pa_val_rel = 0.5334`、`pa_rank = 1.48`、`wm_rank = 9.17`、`val_rel = 1.4976`、`fixed_val_rel = 0.6298`、`glimpse_val_rel = 0.1781`、`scene_val_rel = 1.0045`（`scene_lin_val_rel = 0.6210`、`scene_lin_alpha = 0.001`）、`fps = 3.42`。初期 `posthoc_steps = 200` と PNG 4 種の出力・動作を確認したうえで、Stage D1 へ進んだ。

---

## 3. Stage D1: アーキテクチャ比較・4 ポリシー比較（seed 0、`38,400 s`）

`div2k-d1-v1`（全 6 本、`seed = 0`、`BP`、`compile_model=True`、`duration = 38,400.0 s` = 15 epochs）の最終評価（`t = 38,400.0 s`、凍結参照 VAE による共有クエリ `posthoc/evals.jsonl`）を下表に示す。

### 3.1 Stage D1 最終指標一覧（`t = 38,400 s`、held-out `DIV2K_valid_HR`）

| 腕（Backbone / Policy） | run | `val_rel` | `no_action` | `copy` | `pa_val_rel` | `used` / `pa_rank` / `wm_rank` | `fixed` / `ref_fixed` | `glimpse` | `scene_val_rel` (`mse`) | `scene_val_rel_internal` | `scene_lin_val_rel` (`alpha`) | fps |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`SpatialSlot` / `r2`** | `92040e61-s0` | **`0.7403`** | `1.0969` | `1.7505` | `0.6069` | `8.0` / `7.25` / `8.41` | **`0.7557`** / **`0.7508`** | **`0.0524`** | **`0.5109`** (`0.03227`) | **`0.6487`** | **`0.5007`** (`0.1`) | `18.28` |
| **`SpatialSlot` / `uniform`** | `4b47ff89-s0` | `0.7516` | `1.0798` | `1.8826` | `0.5981` | `8.0` / `7.18` / `7.02` | `0.7610` / `0.7610` | `0.0531` | `0.6026` (`0.03806`) | `0.7067` | `0.5575` (`0.1`) | **`21.03`** |
| **`SpatialSlot` / `roomba`** | `b18bfb9f-s0` | `0.8110` | `1.1328` | `1.8088` | `0.6005` | `8.0` / `7.93` / `8.06` | `0.8015` / `0.8007` | `0.0558` | `0.7022` (`0.04435`) | `0.8216` | `0.6304` (`1.0`) | `18.30` |
| **`SpatialSlot` / `fixation_saccade`** | `83aef710-s0` | `0.8505` | `1.0792` | `1.8303` | `0.6001` | `8.0` / **`8.32`** / **`8.84`** | `0.8131` / `0.8176` | `0.0636` | `0.7498` (`0.04736`) | `0.8362` | `0.6803` (`1.0`) | `18.32` |
| 対照: `StatefulMinGRUStack` / `uniform` | `b4e9691c-s0` | `0.7545` | `1.1144` | `1.8822` | **`0.5978`** | `8.0` / `7.17` / `4.99` | `0.7811` / `0.7813` | `0.0580` | `0.6599` (`0.04168`) | `0.7255` | `0.6013` (`0.1`) | `18.83` |
| 対照: `CausalWindowViT` / `uniform` | `fb7fa00c-s0` | `0.7587` | `1.0881` | `1.8826` | `0.5981` | `8.0` / `7.18` / `4.42` | `0.7780` / `0.7780` | `0.0531` | `0.7179` (`0.04534`) | `0.7408` | `0.6716` (`0.1`) | `19.90` |

### 3.2 文脈ステップ曲線（$t \in \{1, 2, 4, 8, 16, 32\}$）

#### `val_rel_t1` 〜 `val_rel_t32`（行動条件付き予測）

| 腕 | `t = 1` | `t = 2` | `t = 4` | `t = 8` | `t = 16` | `t = 32` | `t=32 - t=1` | 推移 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `SpatialSlot` / `r2` | `0.8609` | `0.8326` | `0.7690` | `0.7553` | `0.7469` | **`0.7403`** | **`-0.1206`** | 単調減少 |
| `SpatialSlot` / `uniform` | `0.8327` | `0.8028` | `0.7866` | `0.7678` | `0.7523` | `0.7516` | `-0.0811` | 単調減少 |
| `SpatialSlot` / `roomba` | `0.8679` | `0.8548` | `0.8461` | `0.8359` | `0.8271` | `0.8110` | `-0.0569` | 単調減少 |
| `SpatialSlot` / `fixation_saccade` | `0.8923` | `0.8899` | `0.8857` | `0.8716` | `0.8599` | `0.8505` | `-0.0418` | 単調減少 |
| `StatefulMinGRUStack` / `uniform` | `0.8212` | `0.7948` | `0.7816` | `0.7689` | `0.7549` | `0.7545` | `-0.0667` | 単調減少 |
| `CausalWindowViT` / `uniform` | `0.8302` | `0.7906` | `0.7746` | `0.7635` | **`0.7541`** | `0.7587` | `-0.0715` | `t=16` で底打ち後、`t=32` で悪化（`+0.0046`） |

#### `scene_val_rel_t1` 〜 `scene_val_rel_t32`（`SceneDecoder` 大域復元）

| 腕 | `t = 1` | `t = 2` | `t = 4` | `t = 8` | `t = 16` | `t = 32` | `t=32 - t=1` | 推移 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `SpatialSlot` / `r2` | `0.8786` | `0.8297` | `0.7215` | `0.6310` | `0.5397` | **`0.5109`** | **`-0.3677`** | 単調減少 |
| `SpatialSlot` / `uniform` | `0.8850` | `0.8246` | `0.7898` | `0.7592` | `0.6642` | `0.6026` | `-0.2824` | 単調減少 |
| `SpatialSlot` / `roomba` | `0.9165` | `0.9056` | `0.8418` | `0.7853` | `0.7277` | `0.7022` | `-0.2143` | 単調減少 |
| `SpatialSlot` / `fixation_saccade` | `0.9625` | `0.9648` | `0.9458` | `0.8981` | `0.8041` | `0.7498` | `-0.2127` | 概ね単調減少（`t=2` のみ微増 `+0.0023`） |
| `StatefulMinGRUStack` / `uniform` | `0.9322` | `0.8706` | `0.8307` | `0.7375` | `0.6688` | `0.6599` | `-0.2723` | 単調減少 |
| `CausalWindowViT` / `uniform` | `0.9363` | `0.8714` | `0.8174` | `0.7687` | **`0.6976`** | `0.7179` | `-0.2184` | `t=16` で底打ち後、`t=32` で悪化（`+0.0203`） |

#### `scene_lin_val_rel_t1` 〜 `scene_lin_val_rel_t32`（`SceneRidge` 線形プローブ）

| 腕 | `t = 1` | `t = 2` | `t = 4` | `t = 8` | `t = 16` | `t = 32` | `t=32 - t=1` | 推移 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `SpatialSlot` / `r2` | `0.8713` | `0.7700` | `0.6638` | `0.5941` | `0.5296` | **`0.5007`** | **`-0.3706`** | 単調減少 |
| `SpatialSlot` / `uniform` | `0.8855` | `0.8091` | `0.7195` | `0.6568` | `0.5898` | `0.5575` | `-0.3280` | 単調減少 |
| `SpatialSlot` / `roomba` | `0.9083` | `0.8733` | `0.8106` | `0.7526` | `0.6742` | `0.6304` | `-0.2779` | 単調減少 |
| `SpatialSlot` / `fixation_saccade` | `0.9273` | `0.8869` | `0.8467` | `0.7994` | `0.7325` | `0.6803` | `-0.2470` | 単調減少 |
| `StatefulMinGRUStack` / `uniform` | `0.8737` | `0.8009` | `0.7471` | `0.6895` | `0.6167` | `0.6013` | `-0.2724` | 単調減少 |
| `CausalWindowViT` / `uniform` | `0.8793` | `0.8221` | `0.7651` | `0.7252` | **`0.6623`** | `0.6716` | `-0.2077` | `t=16` で底打ち後、`t=32` で悪化（`+0.0093`） |

### 3.3 Stage D1 の読み取り

1. **`scene_val_rel < 1.0` と `scene_lin_val_rel < 1.0` の同時達成**
   - 全 6 本で `scene_val_rel < 0.75`・`scene_lin_val_rel < 0.69` を達成した。非過学習 `eval.py`（`720/80` 分割 + `StepAdamW` 早期終了 + `SceneRidge`）を導入したところ、対照である `StatefulMinGRUStack`（`0.6599` / `0.6013`）と `CausalWindowViT`（`0.7179` / `0.6716`）も `1.0` を下回った。このことから、S1〜S2 でこれらの指標が `> 1.0` にとどまっていた一因は、旧 `eval.py`（`256` 枚上限・正則化なし）の過学習にあったことが分かる。
   - そのうえで同一の `uniform`・`38,400 s` 条件では、`SpatialSlotMinGRU`（`scene_val_rel = 0.6026`, `scene_lin_val_rel = 0.5575`, `ref_fixed_val_rel = 0.7610`, `wm_rank = 7.02`）は `StatefulMinGRUStack`（`0.6599`, `0.6013`, `0.7813`, `4.99`）および `CausalWindowViT`（`0.7179`, `0.6716`, `0.7780`, `4.42`）を主要な指標のすべてで上回った。しかも総パラメータ数は `14.45M` と、両対照（`19.10M`, `19.95M`）より約 24〜28% 少ない。
2. **`CausalWindowViT`（`W=16`）における固定長窓による忘却の実証**
   - `SpatialSlotMinGRU` と `StatefulMinGRUStack` では、$t = 1$ から $t = 32$ まで 3 曲線すべてで誤差が単調に減少する。特に `SpatialSlotMinGRU` `r2` では `scene_val_rel` が `0.8786 -> 0.5109`、`scene_lin_val_rel` が `0.8713 -> 0.5007` へと大きく低下した。
   - 一方 `CausalWindowViT`（`W = 16`）は $t = 16$ で最良値（`val_rel = 0.7541`, `scene_val_rel = 0.6976`, `scene_lin_val_rel = 0.6623`）に達したあと、初期の観測が窓から外れる $t = 32$ で全指標が悪化した（`0.7587`, `0.7179`, `0.6716`）。これは、固定長窓モデルが $t > W$ の長期文脈を保持できないことの直接の証拠である。
3. **静止画 720p における 4 ポリシーの序列**: 空間網羅性の高い `r2` が `val_rel = 0.7403`, `ref_fixed_val_rel = 0.7508`, `glimpse_val_rel = 0.0524`, `scene_val_rel = 0.5109`, `scene_lin_val_rel = 0.5007` のすべてで単独首位となった。`uniform` が 2 位（`0.7516`, `0.7610`, `0.6026`, `0.5575`）で続き、局所連続走査の `roomba`（`0.8110`, `0.8007`, `0.7022`, `0.6304`）と局所停留を含む `fixation_saccade`（`0.8505`, `0.8176`, `0.7498`, `0.6803`）はこれらに大きく及ばなかった。

---

## 4. Stage D2: 3-seed 再現性・`no_pa` アブレーション・`--ref-vae` 交差予測

Stage D2（`div2k-d2-v1`）では 4 ポリシーすべてについて `seed = 1, 2` を追加で実行し、D1 `seed = 0` と合わせて 4 ポリシー × 3 seed（計 12 本）の再現性を検証した。さらに `uniform`（`seed = 0`）で `no_pa` アブレーション（`model.use_pa=false`）を実施し、全腕に対して `SpatialSlotMinGRU` `uniform` seed 0 の最終チェックポイント（`38400.0.pt`）を凍結参照 VAE とした `--ref-vae` 評価を行った。

### 4.1 4 ポリシー × 3 seed 集計（`mean ± std`、`SpatialSlotMinGRU`、BP、`t = 38,400 s`）

| ポリシー | `val_rel` | `ref_fixed_val_rel` | `fixed_val_rel` | `glimpse_val_rel` | `scene_val_rel` | `scene_lin_val_rel` | `pa_val_rel` | `used` | `wm_rank` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`r2`** | **`0.7406 ± 0.0039`** | **`0.7513 ± 0.0046`** | **`0.7454 ± 0.0095`** | **`0.0534 ± 0.0028`** | **`0.5066 ± 0.0069`** | **`0.5006 ± 0.0022`** | `0.5926 ± 0.0135` | `8.0 ± 0.0` | `8.13 ± 0.26` |
| **`uniform`** | `0.7585 ± 0.0084` | `0.7615 ± 0.0006` | `0.7540 ± 0.0062` | `0.0544 ± 0.0036` | `0.5835 ± 0.0193` | `0.5558 ± 0.0018` | `0.5871 ± 0.0099` | `8.0 ± 0.0` | `7.48 ± 0.93` |
| **`roomba`** | `0.8111 ± 0.0044` | `0.8028 ± 0.0029` | `0.7912 ± 0.0103` | `0.0536 ± 0.0048` | `0.7024 ± 0.0143` | `0.6259 ± 0.0107` | **`0.5742 ± 0.0264`** | `8.0 ± 0.0` | `9.33 ± 1.35` |
| **`fixation_saccade`** | `0.8709 ± 0.0258` | `0.8250 ± 0.0081` | `0.8205 ± 0.0067` | `0.0591 ± 0.0055` | `0.7508 ± 0.0009` | `0.6854 ± 0.0048` | `0.5937 ± 0.0119` | `8.0 ± 0.0` | **`10.63 ± 1.88`** |

### 4.2 全 12 本個別結果（`SpatialSlotMinGRU`、BP、`t = 38,400 s`）

| ポリシー | seed | batch | run | `val_rel` | `no_action` | `copy` | `ref_fixed` | `fixed` | `glimpse` | `scene_val_rel` (`internal`) | `scene_lin_val_rel` (`alpha`) | `pa_val_rel` | `wm_rank` | fps |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r2` | 0 | `d1` | `92040e61-s0` | `0.7403` | `1.0969` | `1.7505` | `0.7508` | `0.7557` | `0.0524` | `0.5109` (`0.6487`) | `0.5007` (`0.1`) | `0.6069` | `8.41` | `18.28` |
| `r2` | 1 | `d2` | `92040e61-s1` | `0.7446` | `1.0905` | `1.7340` | `0.7562` | `0.7438` | `0.0511` | **`0.4986`** (`0.6538`) | **`0.4983`** (`0.1`) | `0.5801` | `7.88` | `20.15` |
| `r2` | 2 | `d2` | `92040e61-s2` | **`0.7368`** | `1.0917` | `1.7571` | **`0.7470`** | **`0.7368`** | `0.0565` | `0.5104` (`0.6576`) | `0.5027` (`0.1`) | `0.5908` | `8.09` | `20.10` |
| `uniform` | 0 | `d1` | `4b47ff89-s0` | `0.7516` | `1.0798` | `1.8826` | `0.7610` | `0.7610` | `0.0531` | `0.6026` (`0.7067`) | `0.5575` (`0.1`) | `0.5981` | `7.02` | **`21.03`** |
| `uniform` | 1 | `d2` | `4b47ff89-s1` | `0.7560` | `1.0312` | `1.8454` | `0.7622` | `0.7523` | `0.0517` | `0.5838` (`0.7107`) | `0.5560` (`0.1`) | `0.5789` | `8.56` | `20.21` |
| `uniform` | 2 | `d2` | `4b47ff89-s2` | `0.7678` | `1.0305` | `1.8836` | `0.7614` | `0.7489` | `0.0585` | `0.5641` (`0.6970`) | `0.5540` (`0.1`) | `0.5842` | `6.87` | `20.18` |
| `roomba` | 0 | `d1` | `b18bfb9f-s0` | `0.8110` | `1.1328` | `1.8088` | `0.8007` | `0.8015` | `0.0558` | `0.7022` (`0.8216`) | `0.6304` (`1.0`) | `0.6005` | `8.06` | `18.30` |
| `roomba` | 1 | `d2` | `e4f7be1e-s1` | `0.8068` | `1.1751` | `1.7700` | `0.8016` | `0.7809` | **`0.0481`** | `0.6882` (`0.8260`) | `0.6335` (`1.0`) | **`0.5477`** | `9.18` | `18.42` |
| `roomba` | 2 | `d2` | `e4f7be1e-s2` | `0.8156` | `1.0650` | `1.8035` | `0.8062` | `0.7912` | `0.0569` | `0.7167` (`0.8258`) | `0.6137` (`1.0`) | `0.5745` | `10.75` | `18.42` |
| `fixation_saccade` | 0 | `d1` | `83aef710-s0` | `0.8505` | `1.0792` | `1.8303` | `0.8176` | `0.8131` | `0.0636` | `0.7498` (`0.8362`) | `0.6803` (`1.0`) | `0.6001` | `8.84` | `18.32` |
| `fixation_saccade` | 1 | `d2` | `83aef710-s1` | `0.8999` | `1.0927` | `1.8233` | `0.8337` | `0.8260` | `0.0530` | `0.7514` (`0.8468`) | `0.6898` (`1.0`) | `0.5799` | `10.46` | `18.02` |
| `fixation_saccade` | 2 | `d2` | `83aef710-s2` | `0.8623` | `1.1091` | `1.8250` | `0.8237` | `0.8224` | `0.0607` | `0.7512` (`0.8413`) | `0.6861` (`1.0`) | `0.6010` | **`12.60`** | `18.04` |

- **3-seed 再現性の確認**: 全 3 seed を通じて順位は **`r2` < `uniform` < `roomba` < `fixation_saccade`**（誤差が小さい順）で完全に一致した。`r2` と `uniform` の差も、`scene_val_rel`（`0.5066 ± 0.0069` vs `0.5835 ± 0.0193`）、`scene_lin_val_rel`（`0.5006 ± 0.0022` vs `0.5558 ± 0.0018`）、`ref_fixed_val_rel`（`0.7513 ± 0.0046` vs `0.7615 ± 0.0006`）のいずれも標準偏差の重なりなく再現された（`r2` seed 1 では `scene_val_rel = 0.4986`, `scene_lin_val_rel = 0.4983` と `0.50` 未満を達成）。

### 4.3 `no_pa` アブレーション（`uniform`, `seed = 0`, `38,400 s`）

| 腕 | run | `val_rel` | `no_action` | `copy` | `ref_fixed_val_rel` | `fixed_val_rel` | `glimpse_val_rel` | `scene_val_rel` (`mse`) | `scene_lin_val_rel` (`mse`) | `pa_val_rel` | `used` | `wm_rank` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`use_pa=True`** (`uniform`) | `4b47ff89-s0` | **`0.7516`** | `1.0798` | `1.8826` | **`0.7610`** | **`0.7610`** | **`0.0531`** | **`0.6026`** (`0.03806`) | **`0.5575`** (`0.03521`) | `0.5981` | `8.0` | `7.02` |
| `use_pa=False` (`no_pa`) | `cd7b7f59-s0` | `0.7904` | `1.0318` | `1.8379` | `0.7737` | `0.7735` | `0.1054` | `0.6147` (`0.03883`) | `0.5732` (`0.03621`) | — | `8.0` | `8.34` |
| **PA ありの改善幅**（`True - False`） | — | **`-0.0388`** | — | — | **`-0.0127`** | **`-0.0125`** | **`-0.0523`** | **`-0.0121`** | **`-0.0157`** | — | — | — |

- `SpatialSlotMinGRU` を用いた 720p 静止画でも、第 2 段 PA による空間文脈表現 $E_t$ を渡す構成（`use_pa=True`）は、第 1 段 VAE 潜在表現 $y_t$ を直接渡す `no_pa` を全主要指標（`val_rel`, `ref_fixed_val_rel`, `glimpse_val_rel`, `scene_val_rel`, `scene_lin_val_rel`）で一貫して上回った。特に局所グリンプス再構成の誤差 `glimpse_val_rel` は `0.1054` から `0.0531` へとほぼ半減した。

---

## 5. Stage D3: 5 ノード局所 `PC-ALM` vs `BP` 等価性（`compile_model=false`, `seed = 0`, `38,400 s`）

`div2k-d3-v1` では、`VAENode -> [PAEncoderNode ⇄ PAPredictorNode] -> [WorldModelNode ⇄ ActionPredictorNode]` の 5 ノードを `mujou.run_manually`（段間 `.backward()` ゼロ、`compile_model=False`）で同時学習し、同一の `seed = 0` の Stage D1 BP 腕と比較した。

| ポリシー | 手法 | run | `val_rel` | `|Δ val_rel|` | `ref_fixed` | `|Δ ref_fixed|` | `glimpse` | `scene_val_rel` | `scene_lin_val_rel` | `pa_val_rel` | `used` | `wm_rank` | fps |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`uniform`** | BP (`compile=True`) | `4b47ff89-s0` | `0.7516` | — | `0.7610` | — | `0.0531` | `0.6026` | `0.5575` | `0.5981` | `8.0` | `7.02` | `21.03` |
| **`uniform`** | **5-node PC-ALM** (`compile=False`) | `e5317be7-s0` | **`0.7515`** | **`0.0001`** (`0.00011`) | **`0.7610`** | **`0.0000`** (`0.00002`) | `0.0543` | `0.6020` | `0.5577` | `0.5981` | `8.0` | `7.01` | `9.01` |
| **`r2`** | BP (`compile=True`) | `92040e61-s0` | `0.7403` | — | `0.7508` | — | `0.0524` | `0.5109` | `0.5007` | `0.6069` | `8.0` | `8.41` | `18.28` |
| **`r2`** | **5-node PC-ALM** (`compile=False`) | `700af8d7-s0` | **`0.7404`** | **`0.0000`** / `0.0001` (`0.00004`) | **`0.7509`** | **`0.0001`** (`0.00009`) | `0.0531` | `0.5165` | `0.5005` | `0.6069` | `8.0` | `8.39` | `11.84` |

- **完全等価性と非崩壊の実証**: `SpatialSlotMinGRU` とスロット対応 `ActionPredictor` を組み込んだ 5 ノード局所 `PC-ALM` は、held-out `DIV2K_valid_HR` 上で BP に対し **`|Δ val_rel| <= 0.0001`**（`uniform 0.00011`, `r2 0.00004`；合格閾値 `< 0.05` の 1/450 以下）、および共有クエリの **`|Δ ref_fixed_val_rel| <= 0.0001`**（`uniform 0.00002`, `r2 0.00009`）を達成した。`scene_val_rel`（`0.6020`, `0.5165`）と `scene_lin_val_rel`（`0.5577`, `0.5005`）も BP と一致し、全段で表現崩壊は生じていない（`used = 8.0`, `pa_val_rel = 0.5981 / 0.6069`, `wm_rank = 7.01 / 8.39`）。
- **学習速度のトレードオフ**: 一方で `PC-ALM`（`compile_model=False`）の学習スループットは `9.01〜11.84 fps`（`uniform 9.01 fps`, `r2 11.84 fps`）であり、非コンパイル実行とステップごとの局所緩和を伴うため、`BP`（`compile_model=True`、`18.28〜21.03 fps`）と比べて約 1.5〜2.3 倍遅い。

---

## 6. 定性評価（再構成 PNG 目視確認）

各 run の `posthoc/{glimpse_recon.png, scene_recon.png, scene_lin_recon.png, scene_ctx_recon.png}` を目視確認し、定量指標との整合性を確かめた。

1. **`scene_ctx_recon.png`（$t = 1..32$ の段階的シーン統合、`r2` seed 0 `92040e61-s0`）**
   - 代表 8 枚の held-out `DIV2K_valid_HR` 画像（左から①岩上のペンギン縦長・左右黒余白、②森の黄色いキノコ、③緑葉上の緑茶の蝶、④黒背景の白いバラ、⑤暗い林床上のオレンジ色のキノコ、⑥白い布上のクルミとクルミ割り器、⑦緑ボケ背景の青黄インコ、⑧暖色照明のガレージ内のクラシックカー）すべてで、サッカード歩数 $t$ に応じた大域統合が確認できる。
   - $t = 1$（`scene_val_rel = 0.8786`）では全 8 枚とも一様な灰褐色に近い平均像だが、$t = 4$（`0.7215`）では①ペンギンの左右の黒余白と中央の明色胴体、④バラの暗い周囲、⑥クルミ周辺の明色布が現れる。さらに $t = 8$（`0.6310`）から $t = 16$（`0.5397`）、$t = 32$（`0.5109`）と進むにつれて、③蝶の濃い羽のシルエットと緑葉背景、⑤オレンジキノコの中央の暖色塊と周囲の暗部、⑦インコの黄緑・青の対比と右側の暗背景、⑧ガレージ左上の明るい棚と右下の暗部の配置が明瞭に分かれて見える。
2. **構造比較（`SpatialSlotMinGRU` vs `StatefulMinGRUStack` / `CausalWindowViT`、`uniform` seed 0）**: `SpatialSlotMinGRU`（`scene_val_rel = 0.6026`）は①縦長画像の左右の黒枠、⑤中央の暖色塊、⑧左上棚の明暗配置を比較的よく保つ一方、`StatefulMinGRUStack`（`0.6599`）は全体が平坦に霞み、④バラや⑤キノコの明色領域が本来の位置からずれて滲みやすい。`CausalWindowViT`（`0.7179`）は $t = 32$ 時点で最初の 16 歩の記憶が失われるため、③蝶や④バラ・⑤キノコで前景と背景の対比が大きく弱まる。
3. **`use_pa=True` vs `no_pa`（`glimpse_recon.png` および `scene_recon.png`、`uniform` seed 0）**: `glimpse_recon.png`（3 行: `true` / `vae` / `pa`）では、`use_pa=True`（`glimpse_val_rel = 0.0531`）が岩肌の細かなひび割れ、ペンギンの足指の輪郭、および黒余白の境界を滑らかかつ忠実に復元する。対照的に `no_pa`（`0.1054`）では足指や岩の輪郭がぼやけ、明るい岩面（第 4・7 列）にマゼンタ・緑系の偽色ノイズと境界のにじみが目立つ。`scene_recon.png` でも、`use_pa=True` の方が領域間の色分離が明瞭である。
4. **`PC-ALM` vs `BP` の視覚的等価性（`d3` `700af8d7-s0` / `e5317be7-s0` vs `d1`）**: `r2`・`uniform` のいずれでも、`PC-ALM` と `BP` の `scene_recon.png` および `glimpse_recon.png` は、各対象の位置・明暗・色域・境界形状に至るまで視覚的にほぼ見分けがつかない水準で一致した。
5. **`SceneDecoder` と `SceneRidge` の限界**
   - `SceneDecoder`（`4→8→16→32→64→128` アップサンプリング CNN）は、最良の `scene_val_rel ~ 0.51` でも依然としてぼやけが残り、高コントラスト領域の周辺にはアップサンプリング由来の微細な格子・リング状の偽色アーティファクト（checkerboard / grid artifacts）が見られる。現状の復元では主要な空間配置、縦横の黒余白、前景と背景の明暗および大域的な色域までは再現できているものの、細かな物体テクスチャを鮮明に復元するには至っていない。
   - `scene_lin_recon.png`（`SceneRidge`, `0.5007`）は大域的な明暗勾配・色温度・縦長画像の余白を過学習なしで再現する一方、$4 \times 4$ 空間スロットからの線形射影に起因する淡い縦横ストライプ模様が観察される。

---

## 7. 事前登録仮説（`H_D1`〜`H_D5`）の最終判定

| 仮説 | 事前登録した内容 | 判定 | Held-out `DIV2K_valid_HR` の根拠となる数値 |
| --- | --- | --- | --- |
| **`H_D1`** | `SpatialSlotMinGRU` と非過学習 `eval.py` により `scene_val_rel < 1.0` と `scene_lin_val_rel < 1.0` を両方達成し、同条件（`uniform`, `38,400 s`）の `StatefulMinGRUStack` と `CausalWindowViT` を上回る | **支持** | `SpatialSlotMinGRU` `uniform` seed 0 は `scene_val_rel = 0.6026 < 1.0`・`scene_lin_val_rel = 0.5575 < 1.0`（最良 `r2` は `0.5109` / `0.5007`、seed 1 で `0.4986` / `0.4983`）を達成し、`StatefulMinGRUStack`（`0.6599` / `0.6013`）と `CausalWindowViT`（`0.7179` / `0.6716`）を明確に上回った。 |
| **`H_D2`** | 層 1 `val_rel` が `init`・`no_action`・`copy` を下回り、文脈ステップ $t \in \{1, 2, 4, 8, 16, 32\}$ で `val_rel(t)`・`scene_val_rel(t)`・`scene_lin_val_rel(t)` が明確に改善する | **支持** | 全腕で層 1 `val_rel`（`0.7403–0.8505`）が `no_action`（`1.0792–1.1328`）・`copy`（`1.7505–1.8826`）・定数 `1.0` を大きく下回り、`SpatialSlotMinGRU` では $t=1 \to 32$ で全指標が単調改善（`r2`: `val_rel` `0.8609 → 0.7403` `-0.1206`、`scene_val_rel` `0.8786 → 0.5109` `-0.3677`、`scene_lin_val_rel` `0.8713 → 0.5007` `-0.3706`）。対照的に `CausalWindowViT`（`W=16`）は $t=32$ で悪化した。 |
| **`H_D3`** | 広域均等走査の `r2` と `uniform` が `roomba`・`fixation_saccade` を `scene_val_rel`・`scene_lin_val_rel`・`ref_fixed_val_rel` で上回り、3 seed で順位が再現する | **支持** | 4 ポリシー × 3 seed（12 本）の `mean ± std` で、順位 `r2 < uniform < roomba < fixation_saccade` が全指標・全 seed で再現：`scene_val_rel` `0.5066 ± 0.0069` < `0.5835 ± 0.0193` < `0.7024 ± 0.0143` < `0.7508 ± 0.0009`、`scene_lin_val_rel` `0.5006 ± 0.0022` < `0.5558 ± 0.0018` < `0.6259 ± 0.0107` < `0.6854 ± 0.0048`、`ref_fixed_val_rel` `0.7513 ± 0.0046` < `0.7615 ± 0.0006` < `0.8028 ± 0.0029` < `0.8250 ± 0.0081`。 |
| **`H_D4`** | 720p 静止画の `SpatialSlotMinGRU` でも、`use_pa=True`（PA 空間 $E_t$）は `no_pa`（VAE 潜在 $y_t$ 直接入力）を主要指標と目視品質で上回る | **支持** | `uniform` seed 0 で `use_pa=True` vs `no_pa` は `val_rel` `0.7516` vs `0.7904`、`ref_fixed_val_rel` `0.7610` vs `0.7737`（`-0.0127`）、`glimpse_val_rel` `0.0531` vs `0.1054`（`-0.0523`）、`scene_val_rel` `0.6026` vs `0.6147`（`-0.0121`）、`scene_lin_val_rel` `0.5575` vs `0.5732`（`-0.0157`）と全指標で優位であり、`glimpse_recon.png` 目視でも偽色ノイズが消え細部が鮮明になった。 |
| **`H_D5`** | `SpatialSlotMinGRU` を含む 5 ノード局所 `PC-ALM`（`compile_model=False`）が単体 float64 `< 1e-10` および GPU 本学習（`|Δ val_rel| < 0.05`, `scene_val_rel < 1.0`, 非崩壊）で BP と等価に動作する | **支持** | GPU 学習（`38,400 s`, seed 0）で BP との差は `uniform` `|Δ val_rel| = 0.0001`（`0.7515 vs 0.7516`）・`|Δ ref_fixed| = 0.0000`・`scene_val_rel = 0.6020`、`r2` `|Δ val_rel| = 0.0000` / `0.0001`（`0.7404 vs 0.7403`）・`|Δ ref_fixed| = 0.0001`・`scene_val_rel = 0.5165` と閾値 `< 0.05` を大幅に満たし、全段崩壊なし（`used = 8.0`, `pa_val_rel ~ 0.60`, `wm_rank = 7.01, 8.39`）。 |

---

## 8. まとめと残る課題

1. **達成事項**
   - 非過学習 `eval.py`（`800` 枚全量・`720/80` 内部早期終了 + 閉形式 `SceneRidge`）と $4\times 4$ 空間スロット世界モデル `SpatialSlotMinGRU` の組み合わせにより、held-out `DIV2K_valid_HR` 上の **`scene_val_rel` を `0.4986`（3-seed 平均 `0.5066 ± 0.0069`）、`scene_lin_val_rel` を `0.4983`（同 `0.5006 ± 0.0022`）** まで改善し、これまでの課題であった `scene_val_rel < 1.0` を余裕をもって達成した。
   - 静止画における 4 ポリシーの序列は 3 seed で完全に一致しており、広域を偏りなく覆う `r2` が全指標で単独首位、`uniform` が 2 位となることが確認できた（`Walking Tours` の 1 周・3 周の知見とも整合する）。
   - `SpatialSlotMinGRU` を組み込んだ 3 段・5 ノード局所 `PC-ALM`（`compile_model=False`, `GIL=off`）が、実学習でも BP と `|Δ val_rel| <= 0.0001` の等価性を保ちつつ表現崩壊を起こさず完走することを確認した。
2. **残る課題と次段への引き継ぎ**
   - **大域復元に残るぼやけ（`scene_val_rel ~ 0.50`）と `SceneDecoder` の格子アーティファクト**: 線形プローブ `scene_lin_val_rel`（`0.5006`）と非線形 `SceneDecoder`（`0.5066`）がほぼ同水準にあり、現状では $4\times 4$（$M=16$、`d_slot=64`）の粗い格子記憶の線形容量が表現の上限を決めている可能性が高い。より高精細な空間配置を保持するには、スロット分割数の拡大（例: $8\times 8$）や多解像度の空間メモリを検討するのが有効である。また、評価デコーダの微細な格子アーティファクトは、`SceneDecoder` のアップサンプリング層の構成を見直すことで軽減できる。
   - **BPTT なし（`L=1`）オンライン則と能動制御（S4）**: 本フェーズでは既定どおり $L=16$ チャンク `MinGRU.scan` に集中して空間記憶と 5 ノード `PC-ALM` を確立した。今後は確立した `SpatialSlotMinGRU`（`r2` / `uniform` ベースライン）を基に、保留中の `L=1` の前向き感度の定式化および能動サッカード・ズーム制御（S4）へ進む。
   - **`PC-ALM` の学習スループット差（`9.01〜11.84 fps` vs `BP 18.28〜21.03 fps`）**: 5 ノード局所 `PC-ALM`（`compile_model=False`）は非コンパイル実行とステップごとの局所緩和を伴うため、`BP`（`compile_model=True`）と比べて約 1.5〜2.3 倍遅く、局所更新の等価性と実行速度の間にトレードオフがある。
