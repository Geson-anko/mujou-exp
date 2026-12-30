---
name: feedback-routine-to-flash
description: 2026-11-18、run の投入・監視・posthoc・集計などのルーティンワークは flash サブエージェントか run_workflow に任せてよい（2026-11-29 移行に伴い更新）
metadata:
  type: feedback
---

ルーティンワークは、`run_workflow` でもよいので軽量モデル（`flash`）に任せる（ユーザー、2026-11-18、exp/vision の計画のとき。旧 Claude 運用では sonnet を指定）。現行 fleet は `exp-3070-full`（8× RTX 3070、head）と `exp-5070ti`（1× RTX 5070 Ti、16 GB VRAM・単発/高 VRAM 実験や試し）を使う（2026-12-30 更新）。

**Why:** 4 台への並列の投入や posthoc・集計は手順が決まっていて、メインの context と時間を使うほどではないため。

**How to apply:** `AGENTS.md` の「サブエージェントはユーザーが明示したときだけ」に対する明示の許可として扱う。対象は run の投入・監視、posthoc、表の集計など、手順が決まった作業。計画・判定の基準・結果の読み・設計の判断はメインで行う。サブエージェントや `run_workflow` の agent には `Model="flash"` を指定する。関連: [[project-vision-restart]]
