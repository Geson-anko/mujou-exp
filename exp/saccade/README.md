# saccade: 中心窩センサーと厳密因果ストリームによる視覚行動世界モデル

高解像度映像（Walking Tours `854×480` 統一、10 fps）を、中心窩リサイズ（[focus-resize](https://github.com/Geson-anko/focus-resize)）による固定小解像度（`128×128`）の観測系列だけで扱い、厳密因果の単一ストリーム上から 3 段・5 ノード（`VAENode -> [PAEncoderNode ⇄ PAPredictorNode] -> [WorldModelNode ⇄ ActionPredictorNode]`）の局所・非同期 `PC-ALM`（`mujou.pc`）で視覚行動世界モデルを学ぶ実験。

- 全体計画（問い・仮説・センサー仕様・3 段 5 ノード PC-ALM 構成・評価プロトコル・S0〜S3 + S4 ロードマップ・確定した設計判断）: [PLAN.md](PLAN.md)
- 直交する 4 走査ポリシーの比較実験計画（S0〜S3 詳細、S4 は今後の発展）: [plans/policy-comparison.md](plans/policy-comparison.md)
- Stage 0〜3 の定量的実験結果と仮説 H1〜H5 判定の正本: [results/README.md](results/README.md)
- Stage 0〜3 の結果を、構成図・学習曲線・3 seed 分布・posthoc 再構成画像つきで読める 1 枚の HTML レポート: [report.html](report.html)（ブラウザで開く。再生成: `uv run python -m exp.saccade.report.build`）
- 2D 行動空間走査ポリシーの可視化とカバレッジ比較: [policy-viz.html](policy-viz.html)（ブラウザで開く。再生成: `uv run python -m exp.saccade.policy_viz --out exp/saccade/policy-viz.html`）
- 状態: Stage 0〜3 完了（S4 能動視覚・ズーム制御は今後の発展）。480p 供給（Mode B）の選定から、静止画 S1・連続動画 1 周 3 seed / 3 周 S2・5 ノード局所 `PC-ALM`（S3, BP との差 `< 0.001`）までを完走し、[results/README.md](results/README.md) と [report.html](report.html) に記録済み。
