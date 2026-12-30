# saccade: 中心窩センサーと厳密因果ストリームによる視覚行動世界モデル

高解像度映像（Walking Tours `854×480` 統一、10 fps）を、中心窩リサイズ（[focus-resize](https://github.com/Geson-anko/focus-resize)）による固定小解像度（`128×128`）の観測系列だけで扱い、厳密因果の単一ストリーム上で 3 段・5 ノード（`VAENode -> [PAEncoderNode ⇄ PAPredictorNode] -> [WorldModelNode ⇄ ActionPredictorNode]`）の局所・非同期 `PC-ALM`（`mujou.pc`）により視覚行動世界モデルを学ぶ実験。

- 全体計画（問い・仮説・センサー仕様・3 段 5 ノード PC-ALM 構成・評価プロトコル・S0〜S3 + S4 ロードマップ・確定した設計判断）: [PLAN.md](PLAN.md)
- 直交する 4 走査ポリシーの比較実験計画（S0〜S3 詳細、S4 は今後の発展）: [plans/policy-comparison.md](plans/policy-comparison.md)
- Stage 0〜3 の定量的実験結果と仮説 H1〜H5 判定の正本: [results/README.md](results/README.md)
- [S3 のコンパイルと GIL の速度比較](results/compile.md)（RTX 5070 Ti、合成入力）。PC-ALM では既定の `model.compile_model=false` が最速だった。
- Stage 0〜3 の結果を、構成図・学習曲線・3 seed 分布・posthoc 再構成画像つきで読める 1 枚の HTML レポート: [report.html](report.html)（ブラウザで開く。再生成: `uv run python -m exp.saccade.report.build`）
- DIV2K 静止画（720p）の空間統合と 5 ノード局所 `PC-ALM` の実験計画（Stage D0〜D3・`SpatialSlotMinGRU`・仮説 `H_D1`〜`H_D5`）: [plans/div2k-static.md](plans/div2k-static.md)
- DIV2K 静止画（720p）の定量的実験結果と仮説 `H_D1`〜`H_D5` 判定の正本: [results/div2k_static/README.md](results/div2k_static/README.md)
- DIV2K 静止画（720p）の結果を、構成図・文脈曲線・3 seed 分布・等倍ロスレス復元画像つきで読める 1 枚の HTML レポート: [report-div2k.html](report-div2k.html)（ブラウザで開く。再生成: `uv run python -m exp.saccade.report.build_div2k`）
- LSDIR 720p ヒューリスティックなし静止画スケーリング実験計画（Stage 0〜3・標準 `StatefulMinGRUStack`・仮説 `H_S0`〜`H_S4`）: [plans/static-scaling.md](plans/static-scaling.md)
- LSDIR 720p ヒューリスティックなし静止画スケーリング実験結果と仮説 `H_S0`〜`H_S4` 判定の正本: [results/static_scaling/README.md](results/static_scaling/README.md)
- LSDIR 720p ヒューリスティックなし静止画スケーリングの結果を、スケーリング曲線・Oracle 上限・3 seed 分布・等倍ロスレス復元画像つきで読める 1 枚の HTML レポート: [report-static-scaling.html](report-static-scaling.html)（ブラウザで開く。再生成: `uv run python -m exp.saccade.report.build_static_scaling`）
- `VAE + PA` 専用事前学習・可変中心窩 `(r, R)`・GPU フル性能化・凍結下流転移の実験計画（Stage P0〜P3・仮説 `H_P0`〜`H_P3`）: [plans/vae-pa-pretrain.md](plans/vae-pa-pretrain.md)
- `VAE + PA` 専用事前学習と凍結下流転移の定量的実験結果と仮説 `H_P0`〜`H_P3` 判定の正本: [results/vae_pa_pretrain/README.md](results/vae_pa_pretrain/README.md)
- `VAE + PA` 専用事前学習・凍結転移の結果を、2 系統 Oracle・較正・200k 推移・3 seed 転移・多尺度 `(r, R)`・等倍ロスレス PNG ギャラリーつきで読める 1 枚の HTML レポート: [report-vae-pa-pretrain.html](report-vae-pa-pretrain.html)（ブラウザで開く。再生成: `uv run python -m exp.saccade.report.build_vae_pa_pretrain`）
- 2D 行動空間走査ポリシーの可視化とカバレッジ比較: [policy-viz.html](policy-viz.html)（ブラウザで開く。再生成: `uv run python -m exp.saccade.policy_viz --out exp/saccade/policy-viz.html`）
- 状態
  - Stage 0〜3（Walking Tours `854×480`）完了（S4 能動視覚・ズーム制御は今後の発展）。480p 供給（Mode B）の選定から、静止画 S1・連続動画 1 周 3 seed / 3 周 S2・5 ノード局所 `PC-ALM`（S3, BP との差 `< 0.001`）までを完走し、[results/README.md](results/README.md) と [report.html](report.html) に記録済み。
  - DIV2K 静止画（`1280×720`, Stage D0〜D3）完了。過学習を防ぐ `eval.py` と `SpatialSlotMinGRU` により `scene_val_rel = 0.5066`（`scene_lin_val_rel = 0.5006`、`r2` seed 1 は `0.4986` / `0.4983`）を達成し、4 ポリシーの 3-seed 再現性と、5 ノード局所 `PC-ALM` と `BP` の一致（`|Δ val_rel| <= 0.0001`）を確認した。仮説 `H_D1`〜`H_D5` はすべて支持として [results/div2k_static/README.md](results/div2k_static/README.md) と [report-div2k.html](report-div2k.html) に記録済み。
  - LSDIR 720p ヒューリスティックなし静止画スケーリング（Stage 0〜3, BP）完了。黒帯なし `lsdir-720p-af037b6a813b`（`84,991` 枚）・`K = L = 64`・`B_img = 16`・`PA 512×8 + StatefulMinGRUStack (d=2048, l=8) + ActionPredictor (512, 4)`・`10τ〜15τ` の長期学習のみで、held-out `DIV2K_valid_HR` 上で `scene_val_rel = 0.3698 ± 0.0030`（最良 `0.3674`、`scene_lin_val_rel = 0.3764 ± 0.0016`、`wm_rank = 60.61 ± 1.66`）を達成し、空間スロット `SpatialSlotMinGRU`（`0.5066`）から誤差を `-0.137` 改善して `PA-Full` オラクル天井（`0.318–0.338`、`15τ` 後 `0.3379`）まで `+0.029` 差に迫った。目標 `<= 0.30` に届かなかったため `H_S3` は棄却（`H_S0`〜`H_S2` は支持、`H_S4` は不成立/棄却）とし、[results/static_scaling/README.md](results/static_scaling/README.md) と [report-static-scaling.html](report-static-scaling.html) に記録済み。
  - `VAE + PA` 専用事前学習・GPU フル性能化・凍結下流転移（Stage P0〜P3）完了。まず 2 系統オラクルにより、`0.32–0.34` 天井の主因が `world_model.entry_conv` の空間圧縮（`pa_raw = 0.2283` vs `pa = 0.3371`）にあることを切り分けた。続いて、可変中心窩 `(r, R)`（`Uniform(8,64) × LogUniform(160,1440)`）と RTX 4090 GPU 使用率 `98.0–98.3%` の学習パイプラインにより、`LSDIR 85k` で 200k ステップの長期事前学習を完走した。NAS バンドル（`768x12_beta10_best.pt`, `512x8_beta05_best.pt`）を `freeze_vae_pa=True` で下流転移したところ、held-out `DIV2K_valid_HR` の 3-seed 平均で凍結 `768×12 β=1.0` が `scene_val_rel = 0.3555 ± 0.0047`（最良 `0.3501`, `scene_lin = 0.3641`, S3 比 `-0.0143`, wall-clock **`2.60×`** 高速）、凍結 `512×8 β=0.5` が `0.3614 ± 0.0004`（S3 比 **`3.10×`** 高速）を達成した。また、微調整対照（`0.3627`）を精度・多尺度保持・速度のすべてで上回り、5 ノード `PC-ALM` 凍結スモークも通過した。仮説 `H_P0`〜`H_P3` はすべて支持として [results/vae_pa_pretrain/README.md](results/vae_pa_pretrain/README.md) と [report-vae-pa-pretrain.html](report-vae-pa-pretrain.html) に記録済み。
