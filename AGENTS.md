# AGENTS.md

Codex（Astra）と Google Antigravity（Gemini）がこのリポジトリを扱う際の常駐ルール。詳細な手順は `.agents/skills/`、設計判断と経緯の正本は [memory/MEMORY.md](memory/MEMORY.md) に置き、ここには常に守るべき判断基準と不変条件だけを書く。

## 応答と言語

- **ユーザー応答・README（ルートと `exp/` 配下）・計画書・skill・`memory/`**：日本語で書く
- **コード・コマンド・パス・識別子・ログ引用**：原語のまま残す
- **コミットメッセージ・PR タイトル**：英語の規約形式 `<種別>(<スコープ>): <内容>`
- **docstring・コードコメント**：英語

## プロジェクト概要

`mujou-exp` は、深層学習ライブラリ [mujou](https://github.com/Geson-anko/mujou)（推論と学習が同時に走り続ける、非同期・分散の継続学習ライブラリ）を**使って実験する**プロジェクト。

- mujou は git submodule（`mujou/`）で、そこから editable でインストールする（`pyproject.toml` の `[tool.uv.sources]`）。PyPI 版は使わない
- 実験で mujou に足りない機能が見つかったら、**その場で `mujou/` に追加し、mujou へ PR を送りながら**実験を進める。実験側にライブラリの代用品を溜めない
- 実験は 1 実験 1 パッケージ（`exp/<name>/`）。コードは 3 層に分ける。迷ったときの判定は「mujou の利用者に説明できる機能か（→ mujou）、実験の運用の道具か（→ lib）」（詳細は [exp/README.md](exp/README.md)）
  1. **mujou に足す**: ノード・ポート・実行・学習則・optimizer の基盤など、mujou の利用者一般が使う機能と、mujou の抽象に足りないもの
  2. **`exp/lib/` に置く**: 2 つ以上の実験が使う、または特定の実験に閉じない補助コード（記録・掃引・ホスト・設定・指標）と、研究中の部品。mujou・torch・標準ライブラリだけに依存し、`exp/<name>/` を import しない
  3. **`exp/<name>/` に置く**: その実験の設定・データ・モデル・スクリプトと、実験の都合だけの暫定物。他の実験を import しない（lib は import してよい）

## 開発原則

慎重さを速度に優先する。確認事項は推奨案で進め、質問は作業の区切りにまとめて提示する（[memory/feedback_questions_at_end.md](memory/feedback_questions_at_end.md)）。ただし破壊的操作・`main` への変更・外部公開は事前に確認する。

1. **実装前に根拠を確かめる**：推測でコードや仕様を補完しない。対象コード・計画書・`memory/MEMORY.md` を読んでから着手し、解釈が分かれる点とトレードオフを明示する
2. **最小限・シンプルに保つ**：要求されていない機能・柔軟性・将来のための抽象化を足さない。起こり得ない内部状態の防御コードを書かない
3. **diff を要求範囲に絞る**：周辺コードをついでに整形・リファクタしない。片付けるのは自分の変更で生じた未使用コードだけ。diff の全行をユーザー要求にトレースできる状態を保つ
4. **ゴール駆動で検証する**：検証可能な成功条件を先に置き、`just run` が通るまで修正と検証を繰り返す。実験では「何が分かれば仮説が支持/棄却されるか」を実行前に書く
5. **再現性**：乱数 seed・設定・mujou のコミット（submodule の SHA）を実験の記録に残す。結果の数字は実験の `README.md`（長くなったら、そこからリンクした `results/`）に書き、checkpoint やログは git に入れない

## mujou を変更するとき

`mujou/` の中の変更は mujou 本体の変更であり、**mujou 側の規約が適用される**。着手前に [mujou/AGENTS.md](mujou/AGENTS.md) と [mujou/memory/MEMORY.md](mujou/memory/MEMORY.md) を読む。特に次は mujou の不変の原則で、実験の都合で崩さない。

- ノード間の局所性・非同期性（ノードをまたぐ `.backward()`、グローバルなバリア等を持ち込まない）
- テストは理論から導いたオラクルで検証する。公開 API を変えたら `docs/`（en / ja）、`CHANGELOG.md`、`just stub` まで揃える

mujou の hook と skill は、このリポジトリのルートで起動したエージェントには**自動では効かない**（`.agents/` はカレントから親方向へ探索されるため）。局所性の hook による警告がないので、変更を自分で `mujou/.agents/skills/locality-and-async/SKILL.md` と突き合わせる。

手順の詳細は skill `mujou-upstream`。要点:

- submodule は detached HEAD になりがち。**必ずブランチを切ってから**編集する（`mujou/` で `main` から `<種別>/<日付>/<内容>`）
- mujou の PR は `Geson-anko/mujou` の `main` 宛。mujou の検証は `cd mujou && just run`
- **push していない mujou のコミットを指す submodule の更新を、このリポジトリでコミットしない**（`just mujou-status` で確認）。他の環境で clone / checkout できなくなる
- PR が merge されたら `just mujou-update` で `origin/main` に戻し、ポインタの更新を `chore(mujou): ...` でコミットする

## ツーリング

- **パッケージ・環境管理**：`uv`（`uv.lock` をコミット）。**`pip install` は禁止**（hook がブロック）。依存追加は `uv add` / `uv add --dev`。mujou の依存を変えるときは mujou 側の `pyproject.toml` を直す
- **Python**：3.14 以上。mujou に合わせて**開発は free-threaded 版の `3.14t`**（`.python-version`）
- **品質ツール**：`just`（1.58+）、`pyright`（`exp/` と `tests/`、standard。`mujou/` は対象外）、`ruff`（line-length 88）、`pre-commit`（`mujou/` は対象外）
- `uv sync` は mujou の Rust 拡張を maturin でビルドするので Rust（rustup）が要る。ホストに無ければ dev container で作業する

## コマンド

| レシピ                 | 内容                                                                |
| ---------------------- | ------------------------------------------------------------------- |
| `just setup`           | submodule の取得 + `uv venv` + `uv sync` + pre-commit install       |
| `just format`          | pre-commit フックを全ファイルに実行                                 |
| `just test`            | このプロジェクトの pytest（mujou のテストは含まない）               |
| `just test-fast`       | `slow` を除いた pytest。反復中に使う                                |
| `just type`            | pyright                                                             |
| `just run`             | format → test → type。**コミット前の必須ゲート**                    |
| `just mujou-status`    | submodule の状態。checkout 中のコミットが origin に無ければ失敗する |
| `just mujou-update`    | submodule を `origin/main` の最新へ進める                           |
| `just container <cmd>` | dev container の中で、今いる checkout の `<cmd>` を実行する         |

単一テスト: `uv run pytest tests/test_x.py -v` / 絞り込み: `uv run pytest -k "<expr>"`

## Git 運用

- **ブランチ**：`main` から `<種別>/<日付>/<内容>` で分岐（種別: `feature`, `fix`, `refactor`, `docs`, `chore`、実験は `exp`）。`main` へ直接 commit せず、merge はユーザー判断
- **コミット**：`<種別>(<スコープ>): <内容>`、1 commit 1 関心事。`just run` 通過前に commit しない
- **禁止**：force push、`git reset --hard`、`--no-verify`、未確認の破壊的操作

## エージェント運用

### Codex での読み替え

以下の運用規則と `.agents/skills/` で Gemini 固有の指示が出たら、Codex では次のように扱う。

- 既定は `solo-dev-cycle`。投入・監視・集計も自分で進める。`run_command` はシェルで実行し、`run_workflow` の一括処理には既存のスクリプトを使う。
- チーム作業や並列作業を明示された場合だけ、`invoke_subagent` に相当する `spawn_agent` で委譲する。`.agents/agents/<役割>.md` を担当者に読ませ、編集対象を分ける。Gemini のモデル指定は適用せず、既定のモデルを使う。
- `update_steps` が使えない場合はチャットで進捗を伝える。中間メモは `memory/agents/` に残し、確認事項はメインエージェントから質問する。

### 共通の進め方と Gemini でのツール指定

- **既定はシングルエージェント**：明示指定がない限り skill `solo-dev-cycle` で 計画 → テスト → 実装 → リファクタ → 記録 を自分で回す。ただし手順が決まったルーティンワーク（run の投入・監視・posthoc・集計）は `flash` サブエージェントまたは `run_workflow` に任せてよい（[memory/feedback_routine_to_flash.md](memory/feedback_routine_to_flash.md)）
- **複数エージェントの使い分け**：
  - ユーザーが「エージェントチームで」「並列で」と明示したときだけ skill `agent-team-startup` に従い `orchestrator` 役を担う
  - 独立ファイル群への同時編集には `invoke_subagent(..., Workspace="share")` を使い、複数モジュールのファンアウト監査・一括集計・推敲には `run_workflow` を活用する
- **カスタムサブエージェント（`.agents/agents/`）**：`implementation-planner` →（任意 `spec-test-author`）→ `plan-implementer` → `code-reviewer`（＋学習則・局所性に触れるなら `algorithm-reviewer`）⇄ `code-simplifier`、文書改善用に `doc-teacher` / `doc-student`
- **モデル階層の指定（`invoke_subagent` の `Model`）**：
  - 計画・判定基準・結果の読み・レビュー・事実検査：既定の `inherit`（重い設計判断は `pro`）
  - 仕様確定後の実装・ルーティン（投入・監視・posthoc・集計）・日本語本文の推敲：`flash`（または `inherit`）
  - 理解度テストの生徒役（`doc-student`）：`flash_lite`（または `flash`）
- **進捗・計画・コンテキスト**：複数ステップの作業は `update_steps` で進捗を可視化し、設計計画・中間メモは Artifact または `memory/agents/<agent-name>/<task-slug>.md` に残す。長い会話の整理は標準の `/compact` を使う
- **ユーザーへの質問**：メインエージェントだけが `ask_question` 等で直接質問する。サブエージェントの確認事項は報告に含めてメインが中継する
- **セカンドオピニオン**：実験が詰まったとき・結果の読みに自信がないときは、1 人で抱えず Claude に読み取り専用で相談し、反論を受けて考え直す（skill `ask-claude`）

## Hooks

| hook                          | 発火タイミング                                           | 役割                                                   |
| ----------------------------- | -------------------------------------------------------- | ------------------------------------------------------ |
| `pretooluse-guard-command.py` | `PreToolUse`（Codex は `Bash`、Gemini は `run_command`） | `pip install` 系と `git commit --no-verify` をブロック |

Codex は [.codex/hooks.json](.codex/hooks.json)、Gemini は [.agents/hooks.json](.agents/hooks.json) から同じスクリプトを呼ぶ。純 Python（標準ライブラリのみ）・fail-open。テストは `tests/test_agent_hooks.py`。

## メモリ参照

プロジェクト固有の規約・知見・好み・未決定事項は [memory/](memory/)（git 管理）に保存する。セッション開始時、または規約に関係する作業の前に [memory/MEMORY.md](memory/MEMORY.md) を確認し、新しい決定やフィードバックは 1 メモリ 1 ファイルで追加して `MEMORY.md` から 1 行リンクを張る。

## 索引（skill）

- 開発フロー: `solo-dev-cycle`（既定）/ `agent-team-startup`（明示時）/ `maximize-parallels`
- 規約: `testing-strategy` / `refactor-conventions`
- mujou への機能追加と PR: `mujou-upstream`
- Git: `github-pr` / `merge-main` / `do-on-worktree`
- 文書改善: `doc-teacher-student` / 日本語の推敲: `yomiyasu` / 実験レポート: `experiment-report` / 言語切替: `japanese`
- セカンドオピニオン: `ask-claude`
