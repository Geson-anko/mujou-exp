# saccade（4 走査ポリシー × 3 段・5 ノード世界モデル）実験結果記録

全体計画は [../PLAN.md](../PLAN.md)、4 走査ポリシーの詳細計画は [../plans/policy-comparison.md](../plans/policy-comparison.md) にある。全実験（Stage 0〜3）の構成図・学習曲線・3 seed 分布・posthoc 再構成画像・仮説判定を 1 枚にまとめたブラウザ閲覧用レポートは [../report.html](../report.html)（生成スクリプト: [../report/build.py](../report/build.py)）にある。

---

## 1. 実行環境と再現性（Provenance）

- **リポジトリブランチ**: `exp/2026-12-06/saccade-policies`
- **`mujou` submodule SHA**: `2590bc13b5e6be91edb2d99b4abff037562a4ad3`（変更なし）
- **コード snapshot SHA**:
  - Canary / Stage 1: `ca67d7495bd4aa44dc7df56a66ba27f3f08d50aa`
  - Stage 2（1 周 3 seed・3 周・等価/Trace）/ Stage 3: `ab8c35378cd58694f845cc02ab3a26bd6d1c73e4`（共有クエリ GPU 再 posthoc 評価: snapshot `89d5d1ca0814`）
- **データセット**: `saccade-8e9f6cec8b42`（Walking Tours 10 本を 16:9 ワイド `854×480`・10 fps に統一。`Wildlife` は `640×360` から `854×480` へ bicubic リサイズ。学習 9 本・1 周 `48,000 s`、held-out 評価 `Zurich`）
- **共通モデル構成と実測パラメータ数**（`exp/saccade/eval.py:build_models`）:
  - **主軸（`PA + minGRU`）**: **19,095,092**（約 19.10M）— `PatchVAE` `p8c8` `317,076` + `PAEncoder`（`HybridNorm` ViT 幅 384・6 ブロック）`10,654,080` + `PAPredictor` `897,312` + `StatefulMinGRUStack`（入口圧縮＋4 層残差 minGRU `d=512`）`3,872,896` + `ActionPredictor`（1 ブロック Cross-Attention 幅 256）`3,353,728`
  - **対照（`PA + WindowViT`, `W=16`）**: **19,950,644**（約 19.95M）— `CausalWindowViT` `4,728,448`
  - **対照（`no_pa + minGRU`）**: **7,273,012**（約 7.27M）— 第 2 段 PA なし、第 3 段容量を揃えた構成（`WorldModel` `3,692,672` + `ActionPredictor` `3,263,264`）
- **共通学習設定**: `RMSProp`（$\tau = 10^5$ s, $\tau_v = 300$ s）+ μP `ScaledLR` + `TimeScaled`、既定チャンク長 $L = 16$、`bf16`（ELBO・PC-ALM 状態 $(r, \lambda)$・Optimizer は FP32）、Python 3.14t（`Py_GIL_DISABLED`, `gil_enabled: false`）
- **使用機材（Fleet）**: `std-00`（RTX 4090 / RTX 4060）、`std-01`（RTX 4090 / RTX 4060）、`std-02`（RTX 4090 / RTX 4060）、`std-03`（RTX 4090 / RTX 4060）、`mini-00`（RTX 5070 Ti）

### 実行コマンド

```bash
# Stage 0: 480p I/O ベンチマーク（std-00）
just fleet x std-00 -- python -m exp.saccade.bench_io --src /datasets/walking_tours --video Zurich --frames 600 --workers 6 --out /nas/geson/mujou-exp/scratch/saccade_bench_io.json

# Stage 0: Canary（320 s）
just fleet submit --batch saccade-canary-v1 --entry exp.saccade.main +experiment=s1 name=saccade/canary data.tours.data_version=saccade-8e9f6cec8b42 measure.duration=320.0 measure.every=160.0 measure.ckpt_every=320.0 ctl.resume_every=160.0 ctl.viz_every=320.0

# Stage 1: 4 ポリシー + 3 対照（K=32, 32,000 s, seed 0）
just fleet submit --batch saccade-s1-v1 --entry exp.saccade.main +experiment=s1 data.tours.data_version=saccade-8e9f6cec8b42 --sweep data.policy=uniform,r2,roomba,fixation_saccade --seeds 0
just fleet submit --batch saccade-s1-v1 --entry exp.saccade.main +experiment=s1 name=saccade/s1-window_vit data.tours.data_version=saccade-8e9f6cec8b42 model.backbone=window_vit data.policy=uniform --seeds 0
just fleet submit --batch saccade-s1-v1 --entry exp.saccade.main +experiment=s1 name=saccade/s1-no_pa data.tours.data_version=saccade-8e9f6cec8b42 model.use_pa=false data.policy=uniform --seeds 0
just fleet submit --batch saccade-s1-v1 --entry exp.saccade.main +experiment=s1 name=saccade/s1-adamw data.tours.data_version=saccade-8e9f6cec8b42 optim.kind=adamw data.policy=uniform --seeds 0

# Stage 2: 1 周 3 seed（48,000 s, seeds 0,1,2）+ 3 周（144,000 s）+ 等価性・MinGRUTrace
just fleet submit --batch saccade-s2-v1 --entry exp.saccade.main +experiment=s2 data.tours.data_version=saccade-8e9f6cec8b42 --sweep data.policy=uniform,r2,roomba,fixation_saccade --seeds 0
just fleet submit --batch saccade-s2-seeds-v1 --entry exp.saccade.main +experiment=s2 data.tours.data_version=saccade-8e9f6cec8b42 --sweep data.policy=uniform,r2,roomba,fixation_saccade --seeds 1
just fleet submit --batch saccade-s2-seeds2-v1 --entry exp.saccade.main +experiment=s2 data.tours.data_version=saccade-8e9f6cec8b42 --sweep data.policy=uniform,r2,roomba,fixation_saccade --seeds 2
just fleet submit --batch saccade-s2-3loop-v1 --entry exp.saccade.main +experiment=s2 data.tours.data_version=saccade-8e9f6cec8b42 measure.duration=144000.0 measure.every=14400.0 measure.ckpt_every=48000.0 ctl.resume_every=14400.0 ctl.viz_every=48000.0 --sweep data.policy=uniform,r2,roomba,fixation_saccade --seeds 0
just fleet submit --batch saccade-s2-equiv-v1 --entry exp.saccade.main +experiment=s2 name=saccade/s2-c10 data.tours.data_version=saccade-8e9f6cec8b42 data.chunk_size=10 data.policy=uniform measure.duration=48000.0 --seeds 0
just fleet submit --batch saccade-s2-equiv-v1 --entry exp.saccade.main +experiment=s2 name=saccade/s2-b1 data.tours.data_version=saccade-8e9f6cec8b42 data.chunk_size=1 data.policy=uniform measure.duration=24000.0 measure.every=4800.0 measure.ckpt_every=12000.0 ctl.resume_every=4800.0 --seeds 0
just fleet submit --batch saccade-s2-equiv-v1 --entry exp.saccade.main +experiment=s2 name=saccade/s2-trace data.tours.data_version=saccade-8e9f6cec8b42 model.use_trace=true model.compile_model=false data.chunk_size=1 data.policy=uniform measure.duration=24000.0 measure.every=4800.0 measure.ckpt_every=12000.0 ctl.resume_every=4800.0 --seeds 0
just fleet submit --batch saccade-s2-equiv-v1 --entry exp.saccade.main +experiment=s2 name=saccade/s2-trace-fixsac data.tours.data_version=saccade-8e9f6cec8b42 model.use_trace=true model.compile_model=false data.chunk_size=1 data.policy=fixation_saccade measure.duration=24000.0 --seeds 0

# Stage 3: 5 ノード局所 PC-ALM（mujou.run_manually, compile_model=false, 48,000 s, seed 0）
just fleet submit --batch saccade-s3-v1 --entry exp.saccade.main +experiment=s3 data.tours.data_version=saccade-8e9f6cec8b42 --sweep data.policy=uniform,r2,fixation_saccade --seeds 0

# Posthoc 評価 & レポート再生成
uv run python -m exp.saccade.eval <run_dir>
uv run python -m exp.saccade.report.build
```

---

## 2. Stage 0: 480p I/O ベンチマーク・GPU マイクロベンチ・Canary

### 2.1 480p I/O ベンチマーク（`runs/saccade_bench_io.json`、`Zurich` 600 フレーム・6 ワーカー）

| モード | 方式 | 1 worker (fps) | 6 workers (fps) | 予測容量 (518,346 枚) | シーク (ms) | 厳密シーク | GIL 無効 | ゲート |
| --- | --- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **Mode A** | オンザフライ `.mp4` `ffmpeg` パイプ | `817.54` | `2010.76` | `0.00 GB` | `31.61` | ○ | ○ | ○ |
| **Mode B（採用）** | **事前トランスコード 10fps `854×480` H.264 (`crf=14, g=10`)** | **`875.11`** | **`2859.44`** | **`28.41 GB` (`26.46 GiB`)** | **`23.21`** | **○** | **○** | **○** |
| Mode C | JpegPack (`q=95`) + `torchvision.io.decode_jpeg` | `990.69` | `5567.69` | `75.41 GB` (`70.23 GiB`) | `2.74` | ○ | ×（GIL 再有効化） | × |

- **判定**: Mode C は最速だが `torchvision.io.decode_jpeg` が Python 3.14t 環境で GIL を再有効化するため不採用。**Mode B** は全ゲート（`<= 100 GB`、単一 `>= 400 fps`、並列 `>= 1500 fps`、フレーム厳密シーク、`_gil_enabled() == False`）を満たし、`28.41 GB` で全ホストの空き容量に余裕で収まるため採用した。

### 2.2 GPU マイクロベンチマークと Canary（`saccade-canary-2b1d2c8a-s0`）

- **GPU マイクロベンチマーク（学習ループ単体スループット）**: `BP (compile_model=True)` が **`502.2 fps`**、`5-node PC-ALM (compile_model=False)` が **`295.9 fps`**。PC-ALM で `compile_model=False` としたのは、Inductor / Triton が `mujou.run_manually` の並列ワーカースレッド上で GIL 競合を起こすのを回避するため。
- **Canary（`mini-00` RTX 5070 Ti、320 s / 200 steps、`uniform`）**: `status = completed`、`used = 8.0`、`vae_mse = 0.0893`、`pa_val_rel = 0.9304`、`pa_rank = 1.91`、`wm_rank = 2.12`、`val_rel = 1.9903`（`6.14 fps` 評価込み実効速度）。

---

## 3. Stage 1: 静止フレーム空間統合（$K = 32$、32,000 s、seed 0）

データ供給は `saccade-s1-v1`（7 本、各フレームを $K = 32$ ステップ静止保持し、$20{,}000$ ステップ = $32{,}000\text{ s}$ 学習、held-out `Zurich` の `N_frames = 64` 場面・各 $Q = 16$ クエリで評価）。

### 3.1 最終評価指標（`t = 32,000 s`、posthoc + `evals.jsonl`）

| 腕 | run | `val_rel` | `no_action` | `copy` | `pa_val_rel` | `used` / `pa_rank` / `wm_rank` | `fixed` / `ref_fixed` | `glimpse_val_rel` | `scene_val_rel` (`mse`) | fps |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| **`fixation_saccade`** | `9924c2ca-s0` | **`0.8524`** | `1.0381` | `1.9168` | `0.6625` | `8.0` / `13.40` / `7.35` | `0.8883` / `0.8910` | `0.0652` | `1.3207` (`0.0821`) | `27.02` |
| `roomba` | `6900d837-s0` | `0.8677` | `1.0522` | `1.9873` | **`0.6507`** | `8.0` / `14.49` / `5.45` | **`0.8595` / `0.8625`** | **`0.0626`** | `1.2532` (`0.0779`) | `20.84` |
| `uniform`（基準） | `66a90adb-s0` | `0.8861` | `1.1144` | `1.9779` | `0.6605` | `8.0` / `13.40` / `8.08` | `0.8641` / `0.8641` | `0.0694` | **`1.1331` (`0.0704`)** | `21.69` |
| `r2` | `1a9ecc69-s0` | `0.8924` | `1.0948` | `1.9342` | `0.6558` | `8.0` / **`14.63`** / **`9.02`** | `0.9228` / `0.9197` | `0.0675` | `1.1568` (`0.0719`) | `20.81` |
| 対照: `window_vit` (`uniform`) | `04d6d6e0-s0` | `0.8982` | `1.1221` | `1.9781` | `0.6611` | `8.0` / `13.48` / `6.63` | `0.8575` / `0.8572` | `0.0693` | `1.2746` (`0.0792`) | `23.77` |
| 対照: `no_pa` (`uniform`) | `20db1cb4-s0` | `0.9442` | `1.0429` | `1.9434` | — | `8.0` / — / `3.82` | `0.8731` / `0.8732` | `0.1263` | `1.1872` (`0.0738`) | `24.67` |
| 対照: `adamw` (`uniform`) | `f6f10e7d-s0` | `0.8527` | `1.0514` | `1.9738` | `0.6733` | `8.0` / `13.70` / `6.36` | `0.8945` / `0.8796` | `0.0659` | `1.1970` (`0.0744`) | `18.50` |

### 3.2 文脈ステップ曲線（`val_rel_t1` 〜 `val_rel_t32`、`t = 32,000 s`）

| 腕 | `t = 1` | `t = 2` | `t = 4` | `t = 8` | `t = 16` | `t = 32` | 単調減少? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `r2` | `0.8905` | `0.8870` | `0.8884` | `0.8888` | `0.8914` | `0.8924` | ×（ほぼ平坦、`+0.0019`） |
| `uniform` | `0.8887` | `0.8868` | `0.8860` | `0.8860` | `0.8868` | `0.8861` | ×（ほぼ平坦、`-0.0026`） |
| `roomba` | `0.8748` | `0.8708` | `0.8693` | `0.8704` | `0.8629` | `0.8677` | ×（`-0.0071`、非単調） |
| `fixation_saccade` | `0.8708` | `0.8671` | `0.8631` | `0.8600` | `0.8530` | `0.8524` | ○（ただし幅は `-0.0184` と小さい） |
| 対照: `window_vit` | `0.8986` | `0.8994` | `0.8991` | `0.8994` | `0.9006` | `0.8982` | ×（平坦） |
| 対照: `no_pa` | `0.9466` | `0.9439` | `0.9428` | `0.9415` | `0.9437` | `0.9442` | ×（平坦） |
| 対照: `adamw` | `0.8555` | `0.8549` | `0.8546` | `0.8529` | `0.8542` | `0.8527` | ×（平坦） |

### 3.3 Stage 1 読み取り

- **健全性・層 1 通過**: 全 7 本が `used = 8.0 > 0`、`pa_val_rel = 0.651〜0.673 < 1.0`、`pa_rank = 13.4〜14.6 > 1`、`wm_rank = 3.82〜9.02 > 1` を満たし、3 対照（`init`・`no_action`・`copy`）を大きく下回った。
- **H1 棄却（網羅効率の予想と逆転）**: 網羅効率最大の `r2` が `val_rel = 0.8924`・`ref_fixed = 0.9197` で 4 ポリシー中最下位となった。一方、`fixation_saccade`（`val_rel = 0.8524`）と `roomba`（`ref_fixed = 0.8625`、`glimpse_val_rel = 0.0626`）および `uniform`（`ref_fixed = 0.8641`、`scene_val_rel = 1.1331`）が上回った。`r2` の空間大跳躍は $t = 32$ までの近傍整合・自己再現性を学びにくくしたと考えられる。一方、`scene_val_rel`（大域復元）では `uniform`（`1.1331`）と `r2`（`1.1568`）が `roomba`（`1.2532`）・`fixation_saccade`（`1.3207`）より低い。
- **H4 支持（PA の有効性）**: `no_pa`（`uniform`, PA なし）は `val_rel = 0.9442`（vs `uniform 0.8861`）、`ref_fixed = 0.8732`（vs `0.8641`）、`wm_rank = 3.82`（vs `8.08`）、`glimpse_val_rel = 0.1263`（vs `0.0694`）、`scene_val_rel = 1.1872`（vs `1.1331`）と全指標で悪化し、目視（`glimpse_recon.png`）でも PA ありでは `www.poptravel` の文字が判読できるのに対し、`no_pa` では文字が崩れて判読不能になる。
- **対照比較**: 主軸 `minGRU`（`val_rel = 0.8861`、`scene_val_rel = 1.1331`）は `window_vit`（`0.8982`、`1.2746`）を上回った（S1 の `ref_fixed` のみ `window_vit` `0.8572` vs `0.8641`）。`AdamW`（`0.8527`）は PA 空間 `val_rel` では `RMSProp`（`0.8861`）より低いが、`ref_fixed_val_rel`（`0.8796` vs `0.8641`）と `scene_val_rel`（`1.1970` vs `1.1331`）では `RMSProp` が優位であった。
- **層 2a・2b の限界**: `t1..t32` の減少幅は小さく（最大 `fixation_saccade` で `-0.0184`、他は平坦）、`scene_val_rel` も全腕 `> 1.13` であり、`SceneDecoder` による全画面復元は依然としてぼやけた明暗の塊にとどまった。

---

## 4. Stage 2: 連続 10 fps 動画ストリーム

### 4.1 1 周（`48,000 s`）3 seed 再現性（`saccade-s2-v1`, `saccade-s2-seeds-v1`, `saccade-s2-seeds2-v1`）

#### ポリシー別 3 seed 平均 ± 標準偏差（`mean ± std`）

| ポリシー | `val_rel` | `pure_spatial` | `pure_temp_own` | `pure_temp_fix` | `simultaneous` | `val_rel_near` | `val_rel_far` | `ref_fixed` | `scene_val_rel` | `wm_rank` | `pa_val_rel` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`r2`** | **`0.7894 ± 0.0058`** | **`0.7838 ± 0.0051`** | `0.7875 ± 0.0055` | **`0.7969 ± 0.0014`** | **`0.7961 ± 0.0093`** | `0.8708 ± 0.0098` | **`0.7832 ± 0.0075`** | **`0.8571 ± 0.0021`** | **`1.1007 ± 0.0148`** | `11.71 ± 0.30` | `0.6572 ± 0.0059` |
| **`uniform`** | `0.7943 ± 0.0049` | `0.7977 ± 0.0048` | **`0.7694 ± 0.0032`** | `0.8016 ± 0.0102` | `0.8090 ± 0.0042` | **`0.7939 ± 0.0046`** | `0.8015 ± 0.0043` | `0.8619 ± 0.0090` | `1.1180 ± 0.0095` | `9.12 ± 0.35` | `0.6625 ± 0.0022` |
| **`roomba`** | `0.8032 ± 0.0081` | `0.8091 ± 0.0064` | `0.7790 ± 0.0096` | `0.7973 ± 0.0084` | `0.8213 ± 0.0085` | `0.7999 ± 0.0049` | `0.8132 ± 0.0079` | `0.8701 ± 0.0043` | `1.2295 ± 0.0078` | `8.13 ± 1.69` | `0.6794 ± 0.0080` |
| **`fixation_saccade`** | `0.8177 ± 0.0119` | `0.8439 ± 0.0199` | `0.7859 ± 0.0063` | `0.7971 ± 0.0094` | `0.8365 ± 0.0149` | `0.8239 ± 0.0068` | `0.8394 ± 0.0180` | `0.8977 ± 0.0072` | `1.3341 ± 0.0099` | **`15.90 ± 1.17`** | **`0.6498 ± 0.0119`** |

> 共有クエリ posthoc の `fixed_val_rel`（および `glimpse_val_rel`）の 3 seed 平均は `r2` `0.8752 ± 0.0022`（`0.0733 ± 0.0014`）、`uniform` `0.8789 ± 0.0059`（`0.0742 ± 0.0023`）、`roomba` `0.8852 ± 0.0037`（`0.0759 ± 0.0012`）、`fixation_saccade` `0.9054 ± 0.0056`（`0.0781 ± 0.0008`）。

#### 全 12 本（各 seed 個別値、`t = 48,000 s`）

| ポリシー | seed | run | `val_rel` | `pure_spatial` | `pure_temp_own` | `pure_temp_fix` | `simultaneous` | `val_rel_near` | `val_rel_far` | `ref_fixed` | `glimpse` | `scene_rel` | `wm_rank` |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r2` | 0 | `db7cbf59-s0` | `0.7959` | `0.7892` | `0.7935` | `0.7983` | `0.8061` | `0.8821` | `0.7912` | `0.8592` | `0.0716` | `1.0939` | `12.02` |
| `r2` | 1 | `db7cbf59-s1` | `0.7847` | `0.7791` | `0.7862` | `0.7968` | `0.7876` | `0.8640` | `0.7762` | `0.8570` | `0.0744` | `1.0905` | `11.41` |
| `r2` | 2 | `db7cbf59-s2` | `0.7875` | `0.7830` | `0.7827` | `0.7955` | `0.7946` | `0.8664` | `0.7822` | `0.8550` | `0.0738` | `1.1177` | `11.69` |
| `uniform` | 0 | `ac5c94fa-s0` | `0.7942` | `0.7958` | `0.7714` | `0.8042` | `0.8075` | `0.7958` | `0.8003` | `0.8552` | `0.0728` | `1.1288` | `9.10` |
| `uniform` | 1 | `ac5c94fa-s1` | `0.7992` | `0.8032` | `0.7712` | `0.8102` | `0.8138` | `0.7972` | `0.8064` | `0.8722` | `0.0731` | `1.1114` | `9.47` |
| `uniform` | 2 | `ac5c94fa-s2` | `0.7894` | `0.7942` | `0.7657` | `0.7903` | `0.8058` | `0.7886` | `0.7980` | `0.8584` | `0.0769` | `1.1138` | `8.77` |
| `roomba` | 0 | `304782da-s0` | `0.8113` | `0.8158` | `0.7872` | `0.8048` | `0.8306` | `0.8050` | `0.8217` | `0.8734` | `0.0768` | `1.2315` | `7.28` |
| `roomba` | 1 | `304782da-s1` | `0.8031` | `0.8083` | `0.7815` | `0.7990` | `0.8194` | `0.7952` | `0.8118` | `0.8652` | `0.0763` | `1.2362` | `10.07` |
| `roomba` | 2 | `304782da-s2` | `0.7952` | `0.8032` | `0.7684` | `0.7882` | `0.8138` | `0.7995` | `0.8061` | `0.8716` | `0.0745` | `1.2209` | `7.03` |
| `fixation_saccade` | 0 | `2f6445cf-s0` | `0.8298` | `0.8599` | `0.7899` | `0.8078` | `0.8512` | `0.8317` | `0.8554` | `0.9052` | `0.0779` | `1.3455` | `14.91` |
| `fixation_saccade` | 1 | `2f6445cf-s1` | `0.8062` | `0.8216` | `0.7893` | `0.7902` | `0.8213` | `0.8188` | `0.8199` | `0.8910` | `0.0790` | `1.3283` | `15.59` |
| `fixation_saccade` | 2 | `2f6445cf-s2` | `0.8172` | `0.8504` | `0.7786` | `0.7934` | `0.8370` | `0.8213` | `0.8428` | `0.8969` | `0.0774` | `1.3285` | `17.19` |

### 4.2 3 周長期連続学習（`144,000 s = 1.44 τ`、`saccade-s2-3loop-v1`、seed 0）

#### `val_rel` 推移（`14,400 s` 〜 `144,000 s`）

| ポリシー | `14.4k` | `28.8k` | `43.2k` | `57.6k` | `72.0k` | `86.4k` | `100.8k` | `115.2k` | `129.6k` | **`144.0k`** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`uniform`** (`1f2faf98-s0`) | `1.1097` | `0.8198` | `0.8038` | `0.7902` | `0.7479` | `0.7462` | `0.7290` | `0.7705` | `0.7281` | **`0.6937`** |
| `roomba` (`28d0bc81-s0`) | `1.1316` | `0.8372` | `0.8120` | `0.8067` | `0.7713` | `0.7563` | `0.7508` | `0.8126` | `0.7528` | `0.7194` |
| `r2` (`edebb9fc-s0`) | `1.0548` | `0.8095` | `0.7899` | `0.7907` | `0.7679` | `0.7642` | `0.7566` | `0.7993` | `0.7543` | `0.7259` |
| `fixation_saccade` (`09e82fa9-s0`) | `1.1535` | `0.8501` | `0.8441` | `0.8169` | `0.8006` | `0.7895` | `0.7901` | `0.8371` | `0.7669` | `0.7557` |

#### `144,000 s` 最終 3 軸分解・層別・posthoc 評価

| ポリシー | `val_rel` (`no_act` / `copy`) | `pure_spatial` | `pure_temp_own` | `pure_temp_fix` | `simultaneous` | `near` / `far` | `fixed` / `ref_fixed` | `glimpse` | `scene_val_rel` (`mse`) | `pa_val_rel` | `wm_rank` |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **`uniform`** | **`0.6937`** (`1.0587` / `1.4815`) | **`0.6915`** | **`0.6538`** | **`0.7007`** | **`0.7183`** | **`0.7038`** / **`0.7042`** | **`0.8302`** / `0.8094` | **`0.0702`** | `1.1147` (`0.0665`) | `0.6101` | `16.29` |
| **`roomba`** | `0.7194` (`1.0364` / `1.4909`) | `0.7293` | `0.6872` | `0.7053` | `0.7428` | `0.7165` / `0.7323` | `0.8430` / `0.8292` | `0.0707` | `1.2668` (`0.0756`) | `0.6205` | `20.14` |
| **`r2`** | `0.7259` (`1.0622` / `1.5220`) | `0.7173` | `0.7260` | `0.7228` | `0.7378` | `0.8076` / `0.7211` | `0.8328` / **`0.8088`** | `0.0735` | **`1.0674` (`0.0637`)** | `0.6070` | `18.76` |
| **`fixation_saccade`** | `0.7557` (`1.0479` / `1.4717`) | `0.7638` | `0.7337` | `0.7349` | `0.7784` | `0.7766` / `0.7695` | `0.8710` / `0.8610` | `0.0774` | `1.2839` (`0.0766`) | **`0.6023`** | **`32.71`** |

- **3 周での逆転と役割分担**:
  - **1 周時点（`48,000 s`）**では `r2`（`0.7894 ± 0.0058`）と `uniform`（`0.7943 ± 0.0049`）が僅差だったが、**3 周時点（`144,000 s`）**では **`uniform`（`0.6937`）が純空間（`0.6915`）・純時間 own/fixed（`0.6538` / `0.7007`）・同時（`0.7183`）の 3 軸すべてで単独首位**となった。
  - **ポリシー非依存の共有クエリによる固定ターゲット交差予測（`ref_fixed_val_rel`）**でも、`r2`（48k `0.8571 ± 0.0021`、144k `0.8088`）と `uniform`（48k `0.8619 ± 0.0090`、144k `0.8094`、`fixed_val_rel = 0.8302`・`glimpse_val_rel = 0.0702` で首位）が、`roomba`（48k `0.8701 ± 0.0043`、144k `0.8292`）および `fixation_saccade`（48k `0.8977 ± 0.0072`、144k `0.8610`）を明確に上回った。own-policy の近傍誤差 `val_rel_near` でも `uniform`（48k `0.7939` / 144k `0.7038`）が `roomba`（48k `0.7999` / 144k `0.7165`）を下回っている。
  - **大域復元（`scene_val_rel`）**では `r2` が 1 周（`1.1007 ± 0.0148`）・3 周（`1.0674`）とも最小だが、全ポリシーでなお `> 1.0` であり、目視（`scene_recon.png`）でも細部構造の復元には至っていない。
  - **`fixation_saccade`** は `wm_rank = 32.71`（3 周）と最も高い表現次元と最小の `pa_val_rel = 0.6023` を獲得した一方、予測誤差（`val_rel = 0.7557`）および純時間予測（`0.7337`）では `uniform`（`0.6538`）・`roomba`（`0.6872`）に及ばなかった（静止停留区間が単調になり自己更新の多様性を削いだ可能性）。

### 4.3 チャンク長等価性（`c=10` vs `B=1`）と `MinGRUTrace`（`saccade-s2-equiv-v1`）

| 腕 | run | ポリシー | `L` / `trace` | 到達時刻 | `val_rel` | `pure_spatial` | `pure_temp_own` | `ref_fixed` | `scene_rel` | `pa_val_rel` | `wm_rank` |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 基準 `L=16` | `ac5c94fa-s0` | `uniform` | `16` / `False` | `24,000 s` | `0.8453` | `0.8406` | `0.8259` | — | — | `0.6505` | `6.79` |
| `c=10` | `13c18674-s0` | `uniform` | `10` / `False` | `24,000 s` | `0.8735` | `0.8676` | `0.8626` | — | — | `0.6505` | `5.90` |
| 真の `B=1` | `bc57166b-s0` | `uniform` | `1` / `False` | `24,000 s` | `0.9994` | `0.9922` | `1.0160` | `0.9418` | `1.0923` | `0.7078` | `2.03` |
| `MinGRUTrace` | `a4700f3b-s0` | `uniform` | `1` / `True` | `24,000 s` | `1.0107` | `1.0076` | `1.0313` | `0.9407` | `1.3270` | `0.7078` | `3.06` |
| `MinGRUTrace` | `94935480-s0` | `fixation_saccade` | `1` / `True` | `24,000 s` | `0.9558` | `0.9765` | `0.9228` | `0.9649` | `1.1889` | `0.6980` | `2.26` |
| 基準 `L=16` | `ac5c94fa-s0` | `uniform` | `16` / `False` | `48,000 s` | **`0.7942`** | `0.7958` | `0.7714` | `0.8552` | `1.1288` | `0.6600` | `9.10` |
| `c=10` | `13c18674-s0` | `uniform` | `10` / `False` | `48,000 s` | **`0.8045`** | `0.8045` | `0.7864` | `0.8649` | `1.1010` | `0.6545` | `7.97` |

- **`c=10` vs `L=16`（48,000 s）**: `0.8045` vs `0.7942`（差 `0.0103`）であり、`TimeScaled` による連続チャンク長スケーリングは安定に機能した。
- **`B=1`・`MinGRUTrace` が `~1.0` に留まる構造的理由（`L=1` 非対称性）**: `L=1` ではチャンク内に前ステップの計算グラフが存在しないため、未来クエリ（$\Delta t = +d > 0$）はすべて `b_ring` から `detach()` された belief $b_{t-d}$ を読み出し、`WorldModel` へ勾配を返せない（過去読み出し $\Delta t = -d$ しか `WorldModel` を更新できない）。実際、`B=1`（`0.9994`, `wm_rank=2.03`）と `MinGRUTrace uniform`（`1.0107`, `wm_rank=3.06`）の差は `0.011` と小さく、いずれも `L=16`（`0.8453` @24k）から大きく後退した。`MinGRUTrace fixation_saccade`（`0.9558`, `pure_temp_own = 0.9228`）は停留により過去参照が当てやすくなる分だけ `uniform` より低く出た。

---

## 5. Stage 3: 5 ノード局所 `PC-ALM` vs BP（`48,000 s`, seed 0）

`saccade-s3-v1` では `VAENode -> [PAEncoderNode ⇄ PAPredictorNode] -> [WorldModelNode ⇄ ActionPredictorNode]` の 5 ノードを `mujou.run_manually`（ノード間 `.backward()` ゼロ、`compile_model=False`）で同時学習し、同一設定の Stage 2 seed 0 BP と直接比較した。

| ポリシー | 手法 | `val_rel` | BP 差 `|Δ|` | `pure_spatial` | `pure_temp_own` | `simultaneous` | `ref_fixed` | `scene_rel` | `pa_val_rel` | `used` | `wm_rank` | fps |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`uniform`** | BP (`ac5c94fa-s0`) | `0.7942` | — | `0.7958` | `0.7714` | `0.8075` | `0.8552` | `1.1288` | `0.6600` | `8.0` | `9.10` | `11.48` |
| **`uniform`** | **5-node PC-ALM (`fbf1f71c-s0`)** | **`0.7946`** | **`0.00043`** | `0.7963` | `0.7720` | `0.8079` | `0.8552` | `1.1281` | `0.6600` | `8.0` | `9.09` | `6.60` |
| **`r2`** | BP (`db7cbf59-s0`) | `0.7959` | — | `0.7892` | `0.7935` | `0.8061` | `0.8592` | `1.0939` | `0.6625` | `8.0` | `12.02` | `11.33` |
| **`r2`** | **5-node PC-ALM (`a5f4b511-s0`)** | **`0.7950`** | **`0.00088`** | `0.7882` | `0.7928` | `0.8052` | `0.8594` | `1.0838` | `0.6622` | `8.0` | `11.99` | `7.23` |
| **`fixation_saccade`** | BP (`2f6445cf-s0`) | `0.8298` | — | `0.8599` | `0.7899` | `0.8512` | `0.9052` | `1.3455` | `0.6573` | `8.0` | `14.91` | `12.87` |
| **`fixation_saccade`** | **5-node PC-ALM (`307cba19-s0`)** | **`0.8298`** | **`0.00004`** | `0.8598` | `0.7900` | `0.8511` | `0.9052` | `1.3426` | `0.6572` | `8.0` | `14.95` | `6.68` |

- **完全等価性の実証**: 3 ポリシーすべてで **`|Δ val_rel| < 0.001`**（合格閾値 `< 0.05` の 1/50 以下：`uniform` `0.00043`、`r2` `0.00088`、`fixation_saccade` `0.00004`）を達成し、共有クエリ `ref_fixed_val_rel` でも `uniform` `0.8552 vs 0.8552`、`r2` `0.8594 vs 0.8592`、`fixation_saccade` `0.9052 vs 0.9052` と極めて高い一致を示した。全中間評価点の軌跡も一致し、全段で表現崩壊はなく（`used = 8.0 > 0`, `pa_val_rel = 0.657〜0.662 < 1.0`, `wm_rank = 9.09〜14.95 > 1`）、3 段・5 ノードの同時局所オンライン学習が完全に動作することを確認した。

---

## 6. 事前登録仮説（H1 〜 H5）の最終判定

| 仮説 | 事前登録した内容 | 判定 | Held-out `Zurich` の根拠となる数値 |
| --- | --- | --- | --- |
| **H1** | S1（静止 $K=32$）では空間網羅効率最大の `r2` が誤差最小になり、`uniform`/`roomba` が続き、`fixation_saccade` が最大になる | **棄却** | 実際の S1 `val_rel` 順位は `fixation_saccade`（`0.8524`）< `roomba`（`0.8677`）< `uniform`（`0.8861`）< `r2`（`0.8924`）。`ref_fixed_val_rel` でも `roomba`（`0.8625`）・`uniform`（`0.8641`）< `fixation_saccade`（`0.8910`）< `r2`（`0.9197`）と予想に反した（大域 `scene_val_rel` も `uniform 1.1331` < `r2 1.1568`）。 |
| **H2** | S2（10 fps 動画）では停留＋跳躍の `fixation_saccade` が純時間軸で `uniform`・`r2` を上回り、純空間軸でも 3 対照を上回る | **棄却** | 3 対照（`init`・`no_action`・`copy`）は上回ったが、純時間 `pure_temporal_own` では `fixation_saccade`（48k 3-seed `0.7859 ± 0.0063`, 144k `0.7337`）が `uniform`（48k `0.7694 ± 0.0032`, 144k `0.6538`）を下回った。総合 `val_rel`（144k `0.7557` vs `0.6937`）でも `uniform` が首位。 |
| **H3** | `roomba` は連続移動と重複（23%）により近傍移動（$\|\Delta a\| \le 0.3$）の予測で `uniform` を上回る | **棄却** | own-policy の近傍予測 `val_rel_near` では `uniform`（48k `0.7939 ± 0.0046` / 144k `0.7038`）が `roomba`（48k `0.7999 ± 0.0049` / 144k `0.7165`）を上回り、ポリシー非依存の共有クエリ `ref_fixed_val_rel` でも `r2`（48k `0.8571 ± 0.0021` / 144k `0.8088`）と `uniform`（48k `0.8619 ± 0.0090` / 144k `0.8094`）が `roomba`（48k `0.8701 ± 0.0043` / 144k `0.8292`）を上回った（S1 静止画での `glimpse_val_rel = 0.0626` に留まり、S2 連続動画では全指標で後退）。 |
| **H4** | 第 2 段 PA を同時学習して $E_t$ を渡す構成は、VAE 潜在 $y_t$ を直接使う `no_pa` を固定ターゲット・全体復元・予測で上回る | **支持** | S1 で `uniform`（PA あり）vs `no_pa` は `val_rel` `0.8861` vs `0.9442`、`ref_fixed` `0.8641` vs `0.8732`、`glimpse_val_rel` `0.0694` vs `0.1263`、`scene_val_rel` `1.1331` vs `1.1872`、`wm_rank` `8.08` vs `3.82` と全指標で優位。`glimpse_recon.png` 目視でも PA ありのみ文字構造が鮮明に復元された。 |
| **H5** | 3 段・5 ノード局所 `PC-ALM`（`mujou.run_manually`）は float64 単体で BP と $< 10^{-10}$ 一致し、S2/S3 連続動画でも BP との差 $< 0.05$ で崩壊なく動作する | **支持** | S3（48,000 s）で 3 ポリシーすべて BP との `|Δ val_rel|` が `< 0.001`（`uniform 0.00043`, `r2 0.00088`, `fixation_saccade 0.00004`）、共有クエリ `ref_fixed_val_rel` も `0.8552 vs 0.8552`・`0.8594 vs 0.8592`・`0.9052 vs 0.9052`、`used = 8.0 > 0`, `pa_val_rel < 1.0`, `wm_rank > 1`。 |

---

## 7. 残る課題と次の段への引き継ぎ

1. **大域 belief 復元（`scene_val_rel > 1.0`）の壁**: 3 周（`144,000 s`）学習しても `scene_val_rel` は最良の `r2` で `1.0674`、`uniform` で `1.1147` と定数予測（`1.0`）を下回れていない。PA 空間での予測誤差（`0.69`）や `glimpse_val_rel`（`0.07`）は大きく改善している一方、4 層 minGRU（`d=512`）単一の時間要約 $b_t$ に 854×480 全画面の空間配置を保持し切る部分、または `SceneDecoder` の接続がボトルネックになっている。
2. **S1 文脈曲線（`t1..t32`）の平坦さ**: `fixation_saccade` を除き、`t=1` から `t=32` までの低下幅がごく小さい（`< 0.003`）。1 枚の 128×128 `filling` 観測自体が既に $R=480$ px の広域文脈を含むため、単一視点だけでも周辺情報がある程度見えてしまう点も影響している。
3. **`L=1` / `MinGRUTrace` の未来クエリ勾配遮断**: `L=1` オンライン更新では未来クエリ（$\Delta t > 0$）が `detach()` 済みの $b_{t-d}$ しか参照できず、`WorldModel` に未来誤差の credit が届かない。BPTT なしで長ホライズンを学ぶには、前向き感度（eligibility trace）を `ActionPredictor` 出力から現在状態に結び直す定式化が必要となる。
4. **S4（能動視覚・ズーム）への引き継ぎ**: ベースラインの走査方策としては、3 周で全 3 軸首位・`fixed_val_rel = 0.8302`・`glimpse_val_rel = 0.0702` の **`uniform`**（または `ref_fixed = 0.8088`・`scene_val_rel = 1.0674` 最良の **`r2`**）、最適化には `RMSProp`（$\tau = 10^5$ s, $\tau_v = 300$ s）+ μP `ScaledLR` + `TimeScaled`、学習則には 5 ノード局所 `PC-ALM` を引き継ぐ。
