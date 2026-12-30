# MEMORY

このプロジェクトのメモリ索引。1 メモリ 1 ファイル、ここには 1 行のリンクだけを置く。詳細は各ファイルへ。

エージェント固有の中間メモは [agents/](agents/) 配下（`<agent-name>/<task-slug>.md`）。

## project

- [プロジェクトの目的](project_purpose.md) — mujou を使って実験するリポジトリ。足りない機能は mujou に足して PR を送る
- [コードの 3 層](project_exp_lib.md) — mujou に足す / exp/lib / exp/<name>。実験横断の補助は exp/lib/
- [mujou submodule の運用](project_mujou_submodule.md) — editable で入れる。未 push のコミットを指すポインタをコミットしない
- [PC-ALM が中心](project_pc_alm_central.md) — 学習則は mujou.pc。BP は基準だけ。手法は局所的な形で組む
- [段 3 の知見](project_stage3_findings.md) — |z| 発散の機構と z_norm、rollout10 の物差し（定数で約 1.1、潜在の < 1 は動力学の証拠にならない）、EgoDex の実行の制約
- [合成動画を先に](project_synthetic_first.md) — 2026-11-02、EgoDex は一旦止め、簡単にした合成動画で正確な予測の土台を作る（M13）
- [M13 の知見](project_m13_findings.md) — w=1 のエンコーダは当てにくい玉を捨てる、再構成の項で保てる、オフラインの上限は 10 フレーム先 0.59 倍（未達）
- [動力学と視覚を分ける](project_dynamics_only.md) — 2026-11-02、M13 を中断。M14 動力学だけ → M15 JEPA → M16 同時の学習（動力学はエンコーダに credit を送らない）
- [デコーダはデバッグ用](project_decoder_for_debug.md) — JEPA ではデコーダを各チェックポイントに後から学ぶ。例外: VAE（M18）のデコーダは軽い形でシステムの中で学ぶ（2026-11-15）
- [実動画のデータ](project_video_data.md) — Walking Tours（CC BY 4.0）に決めた。研究は非商用なので CC BY-NC も可
- [M16 の PC-ALM は窓のエピソード](project_m16_pc_window_episodes.md) — 2026-11-04 決定、0.6 s ごとの窓で学ぶ PC-ALM を M16 のオンラインの PC-ALM とする。速さは学習が現実的な時間で終わること
- [夢は必須の評価](project_dream_required.md) — 2026-11-11 決定、同時の学習の run は posthoc が毎チェックポイントで 1 フレームと 16 フレームから 150 フレームの夢を計算する。報告の動画は PC-ALM だけでよい
- [M17 は Walking Tours のエンコーダ](project_m17_wt_encoder.md) — 2026-11-11、再構成の項なしの JEPA。課題は時空間の補完、主な指標は held-out の補完の誤差と線形の動力学（画素の再構成は重視しすぎない）。PC-ALM で学ぶのはエンコーダだけ
- [M17 の EMA は時間で追う](project_ema_following.md) — 2026-11-13、ターゲットエンコーダの momentum はフレームあたり、`elapsed` で動かす。`Following` は今は実験の中に置き、mujou に上げるかは未決定
- [M17 の単一ストリームの SIGReg](project_m17_stream_sigreg.md) — 2026-11-13、ユーザーの仮説。EMA の後に回す。λ の格子は各腕の学習前の相関で導き直した。z を貯めると k と古さが交絡する
- [M17 のガウスのモーメント合わせ](project_m17_gauss_kl.md) — 2026-11-13、ユーザーの決定。EMA も負例も使わない。N = 4096、λ は 10 倍刻み、optimizer は m17-opt-v1 から。回す前の決定は登録済みで、未決が 4 点
- [次は VAE でストリーム](project_vae_stream_next.md) — 2026-11-14、M17 の JEPA は λ の実験と評価の確認で締めくくり、次は Walking Tours のストリームから VAE を学ぶ計画を立てる
- [exp/vision で V0 から](project_vision_restart.md) — 2026-11-18、M18 の後に基礎を詰め直す。PC-ALM だけの VAE、ViT/ResNet の S・M・L、時定数の momentum、run_manually
- [optimizer の研究](project_optim_study.md) — 2026-11-19、V11〜V14 でストリームで学べる最適な optimizer を探す。t を含む式は外す、Adam 系は AdamW、OGD の間隔は秒、μP は幅だけ、mujou への PR は性能が出たものだけ
- [μP と普通の VAE の上限](project_mup_and_iid_reference.md) — 2026-11-20、μP は今後も使う。V16 でストリームの最良のモデルを、ランダムな stack と BP で学び、上限の目安にする
- [V17 の後は JEPA へ](project_v17_to_jepa.md) — 2026-11-22、VAE の検証は V17（480 万 stack で span 0.211）で締めくくり、次は JEPA。長い単一ストリームは c = 10 の chunk で回す
- [JEPA の計画](project_jepa_plan.md) — 2026-11-23、V18 BP・i.i.d. → V19 ストリーム → V20 時間相関の SIGReg → V21 PC-ALM。バッファは FIFO、時間相関の SIGReg は Fable の調査で考案
- [saccade 静止画 720p 完了と次段](project_saccade_static_next.md) — 2026-12-07〜09、DIV2K・LSDIR スケーリング（`0.3698`）に続き、可変 `(r, R)` `VAE+PA` 専用事前学習と凍結転移が完了（凍結 `768×12` `0.3555 ± 0.0047`・`2.60×` 高速、凍結 `512×8` `0.3614 ± 0.0004`・`3.10×` 高速、NAS バンドル確定）。次は S4 能動視覚・`entry_conv` 改善へ
- [新実験用計算機フリート](project_fleet_hosts.md) — 2026-12-30、`exp-3070-full`（head・8× RTX 3070 8 GB・`/fast` 1.8 TiB・`/hdd` 8.3 TiB）と `exp-5070ti`（1× RTX 5070 Ti 16 GB・`fast`/`hdd` なし・`data=/nas/...`）へ移行。Docker コンテナ `mujou-exp-dev-1` 維持

## feedback

- [テストの前提を確かめる](feedback_test_contracts.md) — 仕様にない仮定や重複を整理し、数値的な等価性と実際の失敗を検証する
- [CPU の試しは fleet で](feedback_cpu_trials_on_fleet.md) — 2026-11-26（12-30 更新）、数分を超える CPU の計算・並列は Mac でなく `exp-3070-full`・`exp-5070ti` のコンテナで回す
- [ルーティンは flash に](feedback_routine_to_flash.md) — 2026-11-18（12-30 更新）、run の投入・監視・posthoc・集計は flash のサブエージェントか Workflow に任せる。`exp-3070-full` と `exp-5070ti` で運用
- [質問は最後にまとめる](feedback_questions_at_end.md) — 推奨案で進み、質問は区切りにまとめて出す
- [ドキュメントは日本語](feedback_docs_in_japanese.md) — README・規約・計画書・skill・memory は日本語。docstring とコメントは英語
- [指標は定性評価と照合](feedback_metrics_need_qualitative_check.md) — 予測の数値はデコードした画像と合うか確かめてから条件に使う
- [実時間の目標](feedback_realtime_speed.md) — 2026-11-05 に実時間をやめたが、2026-11-15 に M18 からリアルタイムを目指すと決めた（B 倍の B では B 倍の時間を許す）
- [手法はシンプルで基礎的に](feedback_simple_fundamental.md) — 2026-11-12、理論の裏付けのないヒューリスティック（後付けの正規化・罰・拡張）は入れない。自明な解を目的の式から導出で確かめる
- [ソースを tmp に置かない](feedback_no_sources_in_tmp.md) — 解析・較正のスクリプトは必ずリポジトリへ（tmp は消える）
- [手法の前に学習の設定](feedback_learn_setting_first.md) — 2026-11-13、うまくいかないときは optimizer（SGD・RMSProp・Adam）と学習率を 10 倍刻みで掃引して損失が下がる条件を先に探す
- [結果の書き方](feedback_results_writing.md) — 2026-11-18、体系的に順を追って説明し、日本語は flash サブエージェントに yomiyasu で推敲させる。文科省の HP の文体が手本
- [相談相手に敬意を](feedback_respect_collaborators.md) — 2026-11-23、Claude・Codex・Fable とは互いに敬意と尊敬をもって協働する
- [評価は学習目的に合わせる](feedback_eval_matches_objective.md) — JEPA の主の評価はマスク部・未来の補完能力。再構成・分類・人のラベルを主にしない（2026-11-24/25）
