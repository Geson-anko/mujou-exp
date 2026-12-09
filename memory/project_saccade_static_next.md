---
name: project-saccade-static-next
description: 2026-12-07〜09 の静止画 720p 実験（DIV2K、LSDIR スケーリング、および可変 (r, R) VAE+PA 専用事前学習と凍結転移）の決定と到達点
metadata:
  type: project
---

2026-12-07〜09、`exp/saccade/` の S0〜S3（Walking Tours 静止フレーム＋連続動画ストリーム、5 ノード局所 `PC-ALM` 等価性 `< 0.001`）の完了を受け、静止画 720p 基盤と能動視覚（S4）準備に向けた 3 段階の実験をすべて完了した。

1. **DIV2K 720p（`div2k-720p-10e7fd7e4048`, Stage D0〜D3）**
   - 過学習を防ぐ `eval.py` と $4\times 4$ 空間スロット `SpatialSlotMinGRU` により、held-out `DIV2K_valid_HR` 上で `scene_val_rel = 0.5066 ± 0.0069`（`r2` 3-seed、最良 `0.4986`）を達成し、4 ポリシーの序列と 5 ノード局所 `PC-ALM`（`compile_model=False`）の BP 等価性（`|Δ val_rel| <= 0.0001`）を実証した（`H_D1`〜`H_D5` すべて支持）。
2. **LSDIR 720p ヒューリスティックなしスケーリング（`lsdir-720p-af037b6a813b`, Stage 0〜3, BP）**
   - 黒帯なし `LSDIR 84,991` 枚、`K = L = 64`、全長 BPTT、`B_img = 16`、$\mu$P 下でのモデル拡大（`PA 512×8 + StatefulMinGRUStack d=2048 l=8 + ActionPredictor 512×4`, `123.11M` パラメータ）、時定数較正と `10τ〜15τ` の長期学習のみで、空間スロットなしに held-out `scene_val_rel = 0.3698 ± 0.0030`（最良 `c6a2890d-s1` `0.3674`、`scene_lin_val_rel = 0.3764 ± 0.0016`、`wm_rank = 60.61 ± 1.66`）を達成し、`SpatialSlotMinGRU`（`0.5066`）から誤差を `-0.137` 改善した（`H_S0`〜`H_S2` 支持、`H_S3` 棄却、`H_S4` 不成立/棄却）。
3. **`VAE + PA` 専用事前学習・可変 `(r, R)`・GPU フル性能化・凍結下流転移（Stage P0〜P3）**
   - 2 系統 `PA-Full` オラクルにより、`0.32–0.34` 天井のうち約 `0.11` 分が `PAEncoder` ではなく `world_model.entry_conv` の空間圧縮によるものであることを確定した（`c6a2890d-s1`: `pa_raw = 0.2283` vs `pa = 0.3371`；事前学習 `768×12`: `pa_raw = 0.2316` vs `pa = 0.3101`）。
   - Pinned HWC `uint8` 先読み、GPU 乱数生成、可変中心窩 `(r, R)`（`Uniform(8,64) × LogUniform(160,1440)`）、`channels_last` + `torch.compile`、`fill_uninitialized_memory=False`、Strided Triton `linear_scan` により RTX 4090 GPU 使用率 `98.0–98.3%`（`3,712 / 1,991 gl/s`）を達成し、`LSDIR train` 84,991 枚で `512×8`・`768×12` の 200k 事前学習を完走した（`H_P0`〜`H_P3` すべて支持）。
   - NAS 標準バンドル（`/nas/geson/mujou-exp/pretrained/saccade_vae_pa/{768x12_beta10_best,512x8_beta05_best,512x8_beta10_best}.{pt,meta.json}`）を `freeze_vae_pa=True` で下流転移した結果、held-out `DIV2K_valid_HR` 上で **凍結 `768×12 β=1.0` が 3-seed 平均 `scene_val_rel = 0.3555 ± 0.0047`（最良 `0.3501`, `scene_lin = 0.3641`, S3 比 `-0.0143`, wall-clock `2.60×` 高速）**、**凍結 `512×8 β=0.5` が `0.3614 ± 0.0004`（S3 比 `3.10×` 高速）**を達成した。完全凍結は微調整対照（`0.3627`, `6.77 h`）を精度・速度・多尺度 `(r, R)` 保持のすべてで上回り、5 ノード `SaccadePC`（`PC-ALM`）凍結スモークも通過した。

**Why:** 今後の能動視覚（S4）や世界モデル・方策学習で毎回 `VAE + PA` を同時学習するコストと不安定性を排除し、ズーム・広角を含む任意の `(r, R)` で再利用可能な共通視覚基盤を確立するため。

**How to apply:** 次段の能動視覚（S4）および世界モデル改良では、NAS 上の事前学習済み `768x12_beta10_best.pt`（精度最良）または `512x8_beta05_best.pt`（軽量・高速・極小分散）を `freeze_vae_pa=True` で固定して使い、GPU 資源を (1) 能動サッカード・ズーム方策（S4）、(2) `world_model.entry_conv` の情報圧縮ボトルネック緩和、(3) 5 ノード局所 `PC-ALM` での本格検証へ集中する。BPTT なし（`MinGRUTrace`）は引き続き保留。関連: [[project-pc-alm-central]]
