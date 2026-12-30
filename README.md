# mujou-exp

継続学習のための非同期・分散深層学習ライブラリ [mujou](https://github.com/Geson-anko/mujou) を使って実験するプロジェクト。

mujou は git submodule（`mujou/`）で、editable でインストールする。実験で mujou に足りない機能が見つかったら、submodule 側に追加し、mujou へ PR を送りながら実験を進める。

## セットアップ

```sh
git clone --recurse-submodules https://github.com/Geson-anko/mujou-exp.git
cd mujou-exp
just setup   # git submodule update --init, uv venv --clear, uv sync, pre-commit install
```

`uv sync` は mujou のネイティブモジュール（Rust、maturin 経由）をビルドする。そのため [uv](https://docs.astral.sh/uv/)、[just](https://just.systems/) 1.58 以上、[rustup](https://rustup.rs/) が要る。dev container には全部入っている。

## Codex（Astra）で開発する

リポジトリのルートを Codex で開く。Gemini と同じ [開発規約](AGENTS.md)、[スキル](.agents/skills/)、[実験の記録と判断の索引](memory/MEMORY.md) を使う。セットアップ済みの環境はそのまま使える。

初回は Codex の設定画面の Hooks（CLI では `/hooks`）で [PreToolUse の設定](.codex/hooks.json) と [実行するスクリプト](.agents/hooks/pretooluse-guard-command.py) を確認し、信頼する場合に有効にする。フックは `python3` と Git を使い、`pip install` や `git commit --no-verify` を止める。設定と判定のテストは `uv run pytest tests/test_agent_hooks.py` で実行できる。

## Dev container

`.devcontainer/` は mujou と同じ環境で、Ubuntu に uv、just、gh、Rust ツールチェーン、Claude Code が入っている。チェックアウトを VS Code で開いて "Reopen in Container" を選ぶか、[Dev Container CLI](https://github.com/devcontainers/cli) 経由で任意のコマンドを実行する。

```sh
just container just run
```

コンテナはホストの `.venv/` と衝突しないよう、専用の仮想環境 `.venv-devcontainer/` を使う。

### データセットのマウント

dev container は Docker Compose（ルートの `compose.yaml`）で立ち上げる。Compose がルートの `.env` を読むので、ホスト側のパスは `.env` に書く。

EgoDex（[exp/video/](exp/video/) の段 3）は、ホストのディレクトリをコンテナの `/datasets/egodex` に読み取り専用でマウントする。`.env.example` を `.env` にコピーし、`EGODEX_DIR` にホストのパスを書く。コンテナの中では `EGODEX_DIR=/datasets/egodex` が設定される。

```sh
cp .env.example .env  # EGODEX_DIR=/path/to/egodex を書き換える
```

Walking Tours（[exp/video/](exp/video/) の M15 の実動画）は、ホストのディレクトリを `WALKING_TOURS_DIR` に書き、コンテナの `/datasets/walking_tours` にマウントする。動画はコンテナの中で YouTube から取るので、読み書きできる形でマウントする。コンテナの中では `WALKING_TOURS_DIR=/datasets/walking_tours` が設定される。

`EGODEX_DIR`・`WALKING_TOURS_DIR` が無いときは、checkout の `datasets/egodex`・`datasets/walking_tours`（git の管理外）がマウントされる。パスを変えたらコンテナを作り直す（"Rebuild Container"）。

## コマンド

| レシピ              | 内容                                                              |
| ------------------- | ----------------------------------------------------------------- |
| `just setup`        | submodule の取得、仮想環境の作成、pre-commit フックのインストール |
| `just format`       | pre-commit フックを全ファイルに実行                               |
| `just test`         | このプロジェクトの pytest                                         |
| `just test-fast`    | `slow` を除いた pytest                                            |
| `just type`         | `exp/` と `tests/` への pyright                                   |
| `just run`          | format → test → type。**コミット前に実行する**                    |
| `just mujou-status` | submodule の状態。コミットが origin に無ければ失敗する            |
| `just mujou-update` | submodule を `origin/main` の最新へ進める                         |
| `just container …`  | dev container の中でコマンドを実行する                            |

## mujou を変更するとき

[AGENTS.md](AGENTS.md) と skill `mujou-upstream`（`.agents/skills/mujou-upstream/SKILL.md`）を参照。
