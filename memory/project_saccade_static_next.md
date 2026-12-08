---
name: project-saccade-static-next
description: 2026-12-07〜08 の静止画 720p 実験（DIV2K SpatialSlotMinGRU + PC-ALM、および LSDIR ヒューリスティックなしスケーリング）の決定と到達点
metadata:
  type: project
---

2026-12-07、`exp/saccade/` の S0〜S3（Walking Tours 静止フレーム＋連続動画ストリーム、5 ノード局所 `PC-ALM` 等価性 `< 0.001`）の完了を受け、静止画 720p へ主軸を戻す 2 段階の実験を行い、いずれも完了した。

1. **DIV2K 720p（`div2k-720p-10e7fd7e4048`, Stage D0〜D3）**
   - 過学習を防ぐ `eval.py` と $4\times 4$ 空間スロット `SpatialSlotMinGRU` により、held-out `DIV2K_valid_HR` 上で `scene_val_rel = 0.5066 ± 0.0069`（`r2` 3-seed、最良 `0.4986`）を達成し、4 ポリシーの序列と 5 ノード局所 `PC-ALM`（`compile_model=False`）の BP 等価性（`|Δ val_rel| <= 0.0001`）を実証した（`H_D1`〜`H_D5` すべて支持）。
2. **LSDIR 720p ヒューリスティックなしスケーリング（`lsdir-720p-af037b6a813b`, Stage 0〜3, BP）**
   - 黒帯なし `LSDIR 84,991` 枚、`K = L = 64`、全長 BPTT、`B_img = 16`、$\mu$P 下でのモデル拡大（`PA 512×8 + StatefulMinGRUStack d=2048 l=8 + ActionPredictor 512×4`, `123.11M` パラメータ）、時定数較正と `10τ〜15τ` の長期学習のみで、空間スロットなしに held-out `scene_val_rel = 0.3698 ± 0.0030`（最良 `c6a2890d-s1` `0.3674`、`scene_lin_val_rel = 0.3764 ± 0.0016`、`wm_rank = 60.61 ± 1.66`）を達成し、`SpatialSlotMinGRU`（`0.5066`）から誤差を `-0.137` 改善した（`H_S0`〜`H_S2` 支持、`H_S3` 棄却、`H_S4` 不成立/棄却）。
   - `VAE-Full` オラクルは `0.1358` である一方、第 2 段 `PA-Full` オラクルが `0.3182–0.3379`（`15τ` 後 `0.3379`）にとどまっており、最良値 `0.3674` は上流 `PA` 天井 `0.338` まで `+0.029` 差に迫っていることが分かった。

**Why:** 空間スロットなどのヒューリスティックを使わずとも、基礎的なスケーリングだけで単一ベクトル再帰モデルが空間統合を担えることを確認し、次の律速要因が第 2 段 `PA` の情報保持にあることを切り分けるため。

**How to apply:** 次段の `exp/saccade/` では確立した `lsdir-720p-af037b6a813b`・`K = L = 64`・標準スケーリング構成をベースに、(1) `PA` 段の高周波情報損失（`0.32–0.34` 天井）の解消、および (2) 5 ノード局所 `PC-ALM`（`compile_model=False`）によるスケーリング検証・能動視覚制御（S4）へ進む。BPTT なし（`MinGRUTrace`）は引き続き保留。関連: [[project-pc-alm-central]]
