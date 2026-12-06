---
name: project-saccade-static-next
description: 2026-12-07、ユーザーの決定。exp/saccade の S0〜S3 はベースライン資産として PR で区切り、次フェーズは静止画（NAS の /nas/datasets/div2k、max 720p）へ主軸を戻す。BPTT なしは保留、PC-ALM は compile なし
metadata:
  type: project
---

2026-12-07、`exp/saccade/` の S0〜S3（Walking Tours 静止フレーム＋連続動画ストリーム、5 ノード局所 `PC-ALM` 等価性 `< 0.001`）の完了を受け、ユーザーは次を決めた。

- 今回の S0〜S3 実装・結果・`report.html` はベースライン資産としてそのままコミット・PR で区切る
- 次フェーズは、本来の狙いである **静止画** へ主軸を戻して深掘りする（全体復元 `scene_val_rel < 1.0` の突破、静止画での長期学習・5 ノード `PC-ALM` 等）
- 静止画データセットには NAS 上の DIV2K（`/nas/datasets/div2k`）を使い、計算・メモリ負荷を抑えるため画像サイズは **max 720p** 程度に制限する
- BPTT なし（`MinGRUTrace` の定式化見直し）は一旦保留する
- `PC-ALM` では `compile_model=False`（`torch.compile` なし）を維持する（Linux Python 3.14t で `triton` 経由の GIL 再有効化による速度低下を避けるため）

**Why:** 視覚行動モデルの第一段階として、まずは時間変化のない高解像度静止画で「サッカードの統合と全体復元」を確実に詰めたいため。

**How to apply:** 次回の `exp/saccade/` の計画・実装では動画ストリーム拡張ではなく `/nas/datasets/div2k`（長辺/短辺を max 720p に収めた静止画）を既定データにし、学習則はチャンク `MinGRU.scan`（BPTT あり）＋ `PC-ALM` (`compile_model=False`) を前提とする。関連: [[project-pc-alm-central]]
