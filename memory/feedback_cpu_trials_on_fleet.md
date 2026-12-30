---
name: feedback_cpu_trials_on_fleet
description: CPU を使う試し（合成の確かめ・掃引・ブートストラップ・並列のスクリプト）は Mac で回さず fleet ホスト（現行 exp-3070-full・exp-5070ti）で回す（2026-11-26、2026-12-30 ホスト更新）
metadata:
  type: feedback
---

ユーザーの言葉（2026-11-26、dyn/copy の確かめを Mac で 7 プロセス並列に回していたとき）: 「できれば mac ではなく、std-00〜03、mini-00 とかで CPU 使うような試しは回してほしい」。

**Why:** Mac はユーザーの手元の作業機で、重い計算で埋まると作業の邪魔になる。fleet の方が速く、コア数も多い（現行 `exp-3070-full` は 60 vCPU、`exp-5070ti` は 16 vCPU）。

**How to apply:**
- 数分を超える CPU の計算、複数プロセスの並列は、スクリプトをリポジトリか NAS（`/nas/geson/mujou-exp/runs/...`）に置き、fleet ホスト（`exp-3070-full`・`exp-5070ti`）のコンテナ `mujou-exp-dev-1` の中で走らせる。結果は NAS に書く
- swap が 0 の VM なので、並列プロセス数とメモリ上限（`exp-3070-full`: 56 vCPU / 42 GB、`exp-5070ti`: 14 vCPU / 38 GB）を超えないようにする
- Mac で回してよいのは、`just run`（format・テスト・型）、git、資料の生成、数秒〜1 分程度の確認だけ
- scratchpad に置いたスクリプトを Mac で回さない（[feedback_no_sources_in_tmp.md](feedback_no_sources_in_tmp.md) とも重なる）
