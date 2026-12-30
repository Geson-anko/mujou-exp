---
name: project_fleet_hosts
description: 2026-12-30 以降の実験用計算機フリート構成（exp-3070-full と exp-5070ti）の仕様・Docker コンテナ・~/nas / ~/fast / ~/hdd 使い分け
metadata:
  type: project
---

2026-12-30、従来の `std-00..03` + `mini-00` から新しい 2 台の ML VM（Debian 13、Docker + NVIDIA runtime、passwordless sudo）へ実験基盤を移行した。ホスト OS の都合を排除するため、引き続き両ホストとも Docker コンテナ `mujou-exp-dev-1`（`vscode`, UID/GID `20001`, `ipc: host`, `restart: unless-stopped`）の中で実行する。

| ホスト | 役割 | CPU / RAM（swap） | GPU | ローカル領域（`~/README.txt`） | コンテナ内パス |
| --- | --- | --- | --- | --- | --- |
| `exp-3070-full` (`192.168.201.12`) | head・多並列掃引 | EPYC 7452 60 vCPU / 50 GiB（0） | 8× RTX 3070（8 GiB, 180 W 制限） | `/` 118 GiB（`~/mujou-exp`、`/clone` 対象）、`~/fast` 1.8 TiB SSD、`~/hdd` 8.3 TiB HDD | `/data/geson/mujou-exp`, `/fast`, `/hdd` |
| `exp-5070ti` (`192.168.201.13`) | 高 VRAM（16 GiB）・試し | Ryzen 7 8700G 16 vCPU / 46 GiB（0） | 1× RTX 5070 Ti（15.9 GiB） | `/` のみ 118 GiB（`~/mujou-exp`、`~/fast`・`~/hdd` なし） | `/data/geson/mujou-exp` |

- **共通永続マウント（CIFS `uid=20001`、`/destroy` でも残る）**: ホスト `~/nas/mujou-exp` → `/nas/geson/mujou-exp`（`MUJOU_EXP_NAS`）、ホスト `~/datasets` → `/nas/datasets:ro`（加えて `egodex` → `/datasets/egodex:ro`、`walking_tours` → `/datasets/walking_tours`）。
- **ストレージ使い分け（`fleet.toml`）**:
  - **コード・venv・Docker イメージ（`/`、`/clone` で複製）**: 両ホストとも `~/mujou-exp` → `/data/geson/mujou-exp`（`.fleet/{git,code,venv,state}`）。
  - **`exp-3070-full` の `~/fast`（`/fast/fleet`）**: `MUJOU_EXP_FAST`、展開済み学習データ（`MUJOU_EXP_DATA=/fast/fleet/data`）、実行中 run / `resume`（`/fast/fleet/runs`）、`cargo-target`・Triton/TorchInductor キャッシュ。
  - **`exp-3070-full` の `~/hdd`（`/hdd/fleet`）**: `MUJOU_EXP_HDD`（大容量の中間ログ・一時保存・アーカイブ退避）。
  - **`exp-5070ti`（`fast`/`hdd` なし）**: `MUJOU_EXP_DATA=/nas/geson/mujou-exp/data` とし、118 GiB の `/` を巨大データで圧迫せず NAS の展開済みデータを直接参照する。
- **コンテナ起動**:
  - `exp-3070-full`: `docker compose -f compose.yaml -f compose.fleet.yaml -f compose.fleet.storage.yaml up -d --build`
  - `exp-5070ti`: `docker compose -f compose.yaml -f compose.fleet.yaml up -d --build`
- **注意点**:
  - `exp-3070-full` の RTX 3070 は VRAM 8 GiB（予算 `7.0 GB`）・180 W 電力制限（変更禁止）。VRAM > 7 GB のモデルや大型バッチは `--res 5070ti` を使う。
  - 両 VM とも swap = 0 のため、`ram_gb` 予算（42 GB / 38 GB）を守る。
