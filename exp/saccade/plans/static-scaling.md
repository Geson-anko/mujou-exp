# ヒューリスティックなしの静止画視覚行動世界モデルスケーリング計画（LSDIR 720p）

2026-12-07 作成。DIV2K 720p 実験（[div2k-static.md](div2k-static.md)、[../results/div2k_static/README.md](../results/div2k_static/README.md)）では、評価系の過学習修正と空間スロット記憶 `SpatialSlotMinGRU` の導入により held-out `DIV2K_valid_HR` 上で `scene_val_rel = 0.5066`（3-seed 平均、seed 0 は `0.5109`）を達成した。一方、空間スロットを持たない単一ベクトル `StatefulMinGRUStack` は `0.6599` にとどまり、両モデルとも復元画像にぼやけが残った。本計画では手組みの空間スロット・ガウス重み・補助正則化といったヒューリスティックを完全に排し、基礎的スケーリング（データ多様性 `LSDIR 84,991` 枚、サッカード歩数 `K`・全長 BPTT `L = K`・一様ラグ・並列画像ストリーム `B_img`、標準モデルの幅と深さ × $\mu$P、GPU バッチ化 `focus_resize_multi`、時定数較正と長期学習 `5τ .. 15τ`）のみで標準 `StatefulMinGRUStack` が画像全体を鮮明に保持できるかを検証する。

---

## 1. 目的と背景

### 1.1 DIV2K 720p の到達点と単一ベクトル `StatefulMinGRUStack` が伸び悩んだ原因

DIV2K（`1280×720`）を用いた Stage D0〜D3 では、非過学習 `eval.py` と $4\times 4$ 空間スロット構造 `SpatialSlotMinGRU` により、`SpatialSlotMinGRU`（`r2`）が 3-seed 平均 `scene_val_rel = 0.5066 ± 0.0069`（seed 0: `0.5109`、seed 1: `0.4986`）、`scene_lin_val_rel = 0.5006 ± 0.0022` を達成した。他方、対照として同条件（`uniform`, `38,400 s`）で学習した単一ベクトル `StatefulMinGRUStack` は `scene_val_rel = 0.6599`（`scene_lin_val_rel = 0.6013`, `wm_rank = 4.99`）にとどまり、最良の `SpatialSlotMinGRU` でも細部の輪郭はぼやけていた。

従来の単一ベクトル `StatefulMinGRUStack` が伸び悩んだ理由は、構造そのものの限界ではなく、次の基礎条件や実装面のボトルネックが重なっていたことにあると考える。

1. `DIV2K_train_HR` の `800` 枚だけではデータ量と多様性が乏しく、大域シーン表現や高次空間予測の汎化が頭打ちになりやすい。
2. `prep_div2k.py` は縦横比維持のために黒帯（zero-padding）を加えて `1280×720` に揃えていた。このため有効画素面積が減るだけでなく、黒帯領域の一致によって `scene_val_rel` が見かけ上押し下げられ、自然画像そのものの空間復元精度を測りにくくなっていた。
3. 従来の `fit_scene_decoder` には表現次元ごとの標準偏差ではなく全次元平均のスカラー `sd = var(0).mean().sqrt()` で入力 `b_t` を割るバグがあった。この処理では分散の大きい少数次元に引っ張られて分散の小さい情報次元が潰れ、非線形デコーダが閉形式の線形プローブ `SceneRidge`（次元別標準化）を下回る（例: `StatefulMinGRUStack` で `0.6599` vs `0.6013`）原因になっていた。さらに `SceneDecoder` の学習枚数も `DIV2K_train_HR` 由来 `720` 枚に限られていた。
4. 文脈長が短く、途中切断の BPTT を用いていた（`K = 32, L = 16`）。`1280×720` 画像で保持半径 $r = 32.0\text{ px}$ の中心窩グリンプスを用いる場合、`32` 歩では画面の細部を十分に覆いきれず、かつ `L = 16` の切断 BPTT により前半 16 歩と後半 16 歩の間で時間方向の勾配が途切れていた。
5. クエリ遅延分布の `log_uniform` は動画の近傍フレーム予測を想定した設定であり、静止画（$\Delta t = 0$）で全歩数にわたる空間記憶を均等に鍛えるには短ラグへ偏りすぎていた。
6. 単一画像ストリーム（`B_img = 1`）では、1 回のオプティマイザ更新が単一画像の連続チャンクに依存するため、バッチ内の視覚的多様性がなく勾配分散が大きかった。
7. 標準モデルの容量が過小だった。世界モデル（`d_belief = 512`, `wm_layers = 4`）、第 2 段（`PAEncoder 384×6`）、行動条件付き予測器（`ActionPredictor 256×1`）のいずれも、`1280×720` シーンの多様な空間構造を単一再帰表現へ圧縮・展開するには容量が不足していた。
8. 学習時間が短く（`0.384 τ`）、時定数が未較正で、CPU 側の `focus_resize` もボトルネックになっていた。従来の `duration = 38,400 s` は基準時定数 $\tau = 10^5\text{ s}$ に対しわずか `0.384 τ` にすぎず、学習が定常状態へ十分収束していなかった。また、バッチ・チャンク拡大に伴う `advance_dt` の変化に対して `tau_m`, `tau_v` が未較正であり、さらに CPU 側での 1 歩ごとの `focus_resize` 実行が計算資源を制限していた。

### 1.2 本フェーズの基本方針（ZERO HEURISTICS）

本フェーズでは「ZERO HEURISTICS（ヒューリスティックの完全排除）」を厳格な原則とする。すなわち、`SpatialSlotMinGRU` および手組みの空間スロット格子・ガウス書き込み重み・空間ルーティングマスク・アドホックな補助損失や補助正則化は一切使用しない。許容される介入は次の 3 軸の基礎的スケーリングのみである。

1. もっと見る（More Seeing）: 大規模多様な画像データ（`LSDIR` `84,991` 枚）、エピソードあたりのサッカード歩数 `K` の拡大（`32 -> 64 -> 128`）、エピソード全長 BPTT（`L = K`、画像内での途中勾配切断なし）、一様ラグサンプリング（`lag_sampling = "uniform"`）、並列独立画像ストリーム `B_img = 8..16`（終盤に `B_img = 1` 対照を実施）。
2. 大きな標準モデル（Larger Standard Models）: 汎用かつ非ヒューリスティックな標準構成（`(E_t, a_t)` を統合する 2 層 MLP 入口 `wm_entry_mlp` と各残差層の `Pre-RMSNorm` `wm_pre_norm`）のみを備えた標準 `StatefulMinGRUStack`（`d_belief: 512 -> 1024 -> 2048 -> 4096`、`wm_layers: 4 -> 6 -> 8`）、`PAEncoder`（`384×6 -> 512×8 -> 768×12`）、`ActionPredictor`（`width: 256 -> 512`、`act_pred_depth: 1 -> 2..4`）を $\mu$P スケーリングのもとで拡大する。
3. 長い学習と時定数較正（Calibrated Longer Training）: GPU バッチ化ワープ `focus_resize_multi` によって CPU ボトルネックを解消し、$\Delta t_{\text{adv}} = B_{\text{img}} \cdot L \cdot 0.1\text{ s}$ に合わせてモーメント時定数（$\tau_m, \tau_v$）と基本時定数 $\tau$（`RMSProp` vs `AdamW`）を較正したうえで、`5τ .. 15τ` の長期学習を行う。

なお、**本フェーズでは `PC-ALM` を一時保留とし、BP（`model.learner = "bp"`）のスケーリングに GPU 計算資源を 100% 集中する**。BP で基礎的スケーリングの到達点を確立したのちに `PC-ALM` へ展開する方針であり、既存の `pc_net.py`・`SpatialSlotMinGRU` の実装および単体テスト・過去プリセットの後方互換性はそのまま維持する。また、計算余力がある場合に限り、再帰圧縮ボトルネックと上流/目的関数の寄与を切り分けるため、最小限の上界対照（`CausalWindowViT (W = K)` 等）を参照として実行する。

---

## 2. 用語集

| 用語 | 定義 |
| --- | --- |
| `LSDIR` | 高解像度自然画像データセット（`train/HR` `84,991` 枚、`W in [540, 3396]`, `H in [540, 2244]`）。本フェーズの主学習データ源。 |
| `lsdir-720p-af037b6a813b` | `exp/saccade/prep_lsdir.py` により黒帯なしで生成した 720p 統合データセット。`train/`（LSDIR `84,991` 枚, `jpeg_pack`）、`div2k_train/`（DIV2K `800` 枚, `jpeg_pack`）、`valid/`（`DIV2K_valid_HR` `100` 枚, 無圧縮 `u8`）の 3 スプリットで構成する。 |
| `cover-center crop` (`crop_and_resize_rgb`) | 縦横比と正立向きを保ったまま `scale = max(1280 / src_w, 720 / src_h)` で拡大縮小（`LANCZOS`）し、中央 `1280×720` を切り出す黒帯ゼロの前処理。 |
| `JpegPack` (Pillow `GIL=off`) | `frames.jpack` + `offsets.i64` + `index.json` から成る JPEG（`quality=92`）パック形式。`torchvision.io` を使わず Pillow（`PIL.Image`）でデコードすることで Python 3.14t 上の `sys._is_gil_enabled() == False` を維持する（単一ワーカー `~421 img/s`、6 ワーカー `~1,696 img/s`）。 |
| `focus_resize_multi` | `exp/saccade/fovea.py` の GPU バッチ化中心窩ワープ。元画像 `(B_img, C, H, W)` を複製せず、1 回の `F.grid_sample` で `(B_img, K, C, 128, 128)` を一括生成する。 |
| `BatchedStaticSaccadeStream` | `B_img >= 1` の並列独立静止画ストリーム。各ストリームが独立の `ActionPolicy`・乱数生成器・履歴リングを持ち、エポック決定置換（`shuffle=True`）で全画像を重複なく配分する。 |
| `glimpse_micro_batch` | Stage 1（`PatchVAE`）・Stage 2（`PAEncoder` + `PAPredictor`）の勾配累積とエンコードを `N = B_img * L` に対して分割実行するマイクロバッチ幅（既定 `256`）。時間再帰がないため `N` 全量処理と数学的に等価でありつつ VRAM を抑制する。 |
| `StatefulMinGRUStack`（標準拡張） | 空間スロットを持たない単一ベクトル再帰世界モデル。本フェーズでは標準構成の 2 層 MLP 入口（`wm_entry_mlp=True`）と残差 `Pre-RMSNorm`（`wm_pre_norm=True`）のみを付与し、`d_belief`（`512..4096`）と `wm_layers`（`4..8`）を $\mu$P で拡大する。 |
| `ActionPredictor`（可変深さ） | 内部状態 `b_t` とクエリ `(a_q, delta_t)` から PA トークン $\hat{E}_q$ を予測する Cross-Attention 予測器。`act_pred_width`（`256 -> 512`）と `act_pred_depth`（`1 -> 2..4`）を $\mu$P で拡大する。 |
| `K` / `L = K` | 1 画像あたりのサッカード歩数 `K`（`static_steps`）と、時間方向 BPTT チャンク長 `L`（`chunk_size`）。`L = K` とすることで画像エピソード内の途中勾配切断をなくす。 |
| `uniform` ラグサンプリング | 同一画像セグメント内のクエリ時刻参照先を `1 .. d_max` から一様抽出する方式（`lag_sampling = "uniform"`）。従来の `log_uniform` が持つ短ラグ偏りを排する。 |
| `SceneDecoder`（per-dim `(1, D)` 標準化） | `b_t`（`N, D`）から `128×128` 全画面を復元する評価専用 CNN デコーダ。次元ごとの平均・標準偏差 `(1, D)`（死次元ガード `sd > 1e-6` 付き）で標準化し、`4,400` 枚（`3,960 / 440` 内部分割）で学習する。 |
| `Oracle SceneDecoder` | 縮小済み全画面の決定論的特徴（VAE-Full `mu.flatten(1)` `2048` 次元、または PA-Full `2048` 次元）から `SceneDecoder`・`SceneRidge` を学習し、デコーダ単体の復元上限を検証する Stage 0 の事前確認。 |
| `fit_tokenwise_ridge`（チャンク累積） | `ActionPredictor` 出力から VAE 潜在を予測する閉形式トークン別 Ridge 回帰。`float64` グラム行列を `chunk_size = 512` ごとに逐次累積し、`N = 17,600, D = 768` でも CPU RAM 使用量を `< 600 MB` に抑える。 |
| 時定数較正（$\tau_m, \tau_v, \tau$） | 1 更新あたりの仮想経過時間 $\Delta t_{\text{adv}} = B_{\text{img}} \cdot L \cdot \Delta t_{\text{frame}}$ に応じて $\tau_m = 9 \cdot \Delta t_{\text{adv}}$、$\tau_v = 100 \cdot \Delta t_{\text{adv}}$、学習率 $\eta = \Delta t_{\text{adv}} / \tau$ を一貫させる較正規約。 |
| `pa_rank` / `wm_rank` | それぞれ第 2 段 PA 特徴および第 3 段世界モデル状態 $b_t$ 群の有効ランク（effective rank）。表現崩壊の有無と表現空間の豊かさを測る。 |
| `scene_val_rel_internal` vs `scene_val_rel` | `scene_val_rel_internal` は LSDIR 内部検証セット（`440` 枚）上の `SceneDecoder` 相対 MSE であり、モデル選択の基準指標として使う。`scene_val_rel` は厳密隔離された held-out `DIV2K_valid_HR`（`100` 枚）上の最終評価指標である。 |
| `CausalWindowViT (W = K)` / `FullHistoryCrossAttn` | 再帰圧縮のボトルネックを切り分けるための任意上界対照。`CausalWindowViT` で `wm_window = chunk_size = K` とするとエピソード内の全過去グリンプスを圧縮なしに直接参照できる。 |

---

## 3. 固定設計・データ仕様・隔離規約

### 3.1 データ仕様（`lsdir-720p-af037b6a813b`）と黒帯なし `1280×720` 前処理

`std-00` ホスト上の原データから、`exp/saccade/prep_lsdir.py`（標準ライブラリ + Pillow + NumPy のみ、ホスト Python 3.12+ 互換）によって `lsdir-720p-af037b6a813b` を生成する。

- `train` スプリット: `/nas/datasets/lsdir/train/HR` の全 84,991 枚（85 サブディレクトリを相対パス昇順で決定的に整列）。`jpeg_pack`（`quality=92`、平均約 `255 KB/img`、合計約 `21.7 GB`）。
- `div2k_train` スプリット: `/nas/datasets/div2k/DIV2K_train_HR` の 800 枚（`0001.png`–`0800.png`）。Stage 1 でデータ量・多様性の効果のみを純粋に比較するため、`train` と同一の `crop_and_resize_rgb` と `jpeg_pack quality=92` で作成する。
- `valid` スプリット: `/nas/datasets/div2k/DIV2K_valid_HR` の 100 枚（`0801.png`–`0900.png`）。評価誤差に圧縮劣化を混ぜないよう、`U8FrameSource` による無圧縮ロスレス `u8` バイナリ（`frames.u8`, `276 MB`）で保存する。

全スプリットに共通の黒帯なし前処理 `crop_and_resize_rgb` は、任意の `(src_w, src_h)` の RGB 画像に対して次を実行する。

1. `scale = max(1280.0 / src_w, 720.0 / src_h)` を求め、`new_w = max(1280, round(src_w * scale))`, `new_h = max(720, round(src_h * scale))` へ `Image.Resampling.LANCZOS` でリサイズする。
2. 中央座標 `left = (new_w - 1280) // 2`, `top = (new_h - 720) // 2` から正確な `(1280, 720)` をクロップする。

この仕様により、横長・縦長（LSDIR サンプル中 ~12.4%）・720p 未満（同 ~46.2%）のすべての画像で黒帯ゼロ・縦横比維持・正立向き維持が保証される。生成した `lsdir-720p-af037b6a813b` は全 5 ホスト（`std-00..03`, `mini-00`）のローカル NVMe（`/data/geson/mujou-exp/.fleet/data/`）へ配布し、全ファイルの `sha256` 一致を検証する。

### 3.2 中心窩ジオメトリ・GPU バッチワープ・マイクロバッチ実行

- 中心窩ジオメトリ（固定）: 入力 `1280×720` → 出力 `128×128`、`retention_radius = 32.0 px`、`cutoff_radius = 720.0 px`、`filling` モード（`decay_rate = None`, $\beta \approx 0.01730\text{ px}^{-1}$）。
- 既定ポリシー: DIV2K で最良の空間網羅性を示した外生走査 `r2` を既定とする（Stage 1 で必要に応じ `uniform` との比較確認を行う）。
- GPU バッチ化ワープ（`focus_resize_multi`）: `BatchedStaticSaccadeStream.next_batch_raw(L)` は画像切り替わり（`frame_changed`）時にのみ `(B_img, 3, 720, 1280)` `uint8` を供給し、GPU 上のキャッシュ `_gpu_frames_f` を更新する。毎チャンクのワープは GPU 上の `focus_resize_multi` で `(B_img, L, 3, 128, 128)` へ一括変換するため、CPU ワープと 720p 画像の不要な複製・転送が生じない。
- Stage 1/2 マイクロバッチ化: `bp_chunk_step` は `(B_img, L)` を `N = B_img * L` に平坦化し、`glimpse_micro_batch = 256` 単位で `PatchVAE` および `PAEncoder`/`PAPredictor` の勾配を `1.0 / N` 重みで累積する。Stage 1・2 には時間再帰と段間勾配がないため、一括処理と float64 `< 1e-12` で数学的に等価のまま VRAM ピークを抑える（`B_img = 16, L = 128, PA 768×12` 構成でも同様）。

### 3.3 `DIV2K_valid_HR`（100 枚）の厳密隔離と評価系バグ修正

#### `DIV2K_valid_HR` の厳密隔離規約

`DIV2K_valid_HR`（100 枚）は最終評価専用データセットとして**100% 隔離**する。次の操作のいずれにも `DIV2K_valid_HR` を一切使用しない。

1. 本体モデルの学習（`train` または `div2k_train` のみを使用）
2. Stage 0〜2 におけるモデル選択・ハイパーパラメータ決定（Optimizer 種別、`tau`、`K`、`L`、`d_belief`、`wm_layers`、`PAEncoder` 規模、`ActionPredictor` 規模の選定）
3. `SceneDecoder` の入力標準化統計量 $(\mu, \sigma)$ の算出および早期終了の判定
4. `SceneRidge` の正則化係数 $\alpha$ の選択

Stage 0〜2 のすべての意思決定は、LSDIR 訓練損失、`pa_rank`、`wm_rank`、および LSDIR 訓練画像 `4,400` 枚を `90% / 10%`（`3,960` 枚 / `440` 枚、`EVAL_SEED + 30`）に分割した内部検証指標 `scene_val_rel_internal` / `scene_lin_val_rel_internal` に基づいて行う。`DIV2K_valid_HR` 上の指標は各 run 完了後に受動記録し、Stage 3 の最終仮説検証および報告で基準値として参照する。

#### 評価系（`eval.py`）のバグ修正とスケーリング

1. `SceneDecoder` 次元別 `(1, D)` 標準化: `fit_scene_decoder` においてスカラー `sd` による除算を廃止し、内部訓練データ `b_tr_raw`（`3,960` 枚展開分）から `mean = b_tr_raw.mean(0, keepdim=True)` と `sd_raw = b_tr_raw.std(0, unbiased=False, keepdim=True)`（死次元ガード `sd = where(sd_raw > 1e-6, sd_raw, 1.0)`）を計算して入力を正規化する。
2. posthoc 学習サンプル数と更新数の拡大: LSDIR プリセット（`exp/saccade/conf/experiment/lsdir_s1.yaml`）では `posthoc_train_clips = 4400`（`3,960` 内部 train + `440` 内部 val）、`posthoc_eval_clips = 100`、`posthoc_steps = 6000`、`posthoc_weight_decay = 1e-2` とし、十分なサンプル数と学習歩数で非線形デコーダを評価する。
3. `eval_clip_len >= K` の強制: スキーマ（`SaccadeConf.__post_init__`）で `source == "lsdir"` 時に `measure.eval_clip_len >= data.static_steps` を必須とし、`eval_depths = [1, 2, 4, 8, 16, 32, 64, 128]`（各実験の `K` 以下を自動抽出）と揃えて `K = 64, 128` 評価の途中打ち切りを防ぐ。
4. チャンク累積 `fit_tokenwise_ridge`: `chunk_size = 512` ごとに `float64` の `xtx: (T, D+1, D+1)` と `xty: (T, D+1, K)` を逐次累積することで、`N = 17,600, D = 768` でも CPU ピーク RAM を `< 600 MB` に抑える。
5. `Oracle SceneDecoder` 事前確認（`evaluate_scene_decoder_oracle`）: Stage 0 の本学習前に、縮小済み全画面 `128×128` の VAE-Full 特徴（`2048` 次元）または PA-Full 特徴（`2048` 次元）を入力として `SceneDecoder` を学習し、情報欠損がない場合の `oracle_scene_val_rel` が十分小さいこと（`<= 0.15`、理想 `<= 0.10`）を確認する。

### 3.4 時定数較正（$\tau_m, \tau_v, \tau$）とコード不変条件

`mujou.pc.optim` では 1 回のオプティマイザ更新の仮想経過時間 $\Delta t_{\text{adv}} = B_{\text{img}} \cdot L \cdot 0.1\text{ s}$（`B_img=16, L=32` で `51.2 s`、`L=64` で `102.4 s`、`L=128` で `204.8 s`）に対し、次式で更新係数とステップ幅が決まる。

$$a_m = 1 - \exp\!\left(-\frac{\Delta t_{\text{adv}}}{\tau_m}\right), \qquad a_v = 1 - \exp\!\left(-\frac{\Delta t_{\text{adv}}}{\tau_v}\right), \qquad \eta = \frac{\Delta t_{\text{adv}}}{\tau}$$

旧 DIV2K の固定値 $\tau_m = 80, \tau_v = 300$ を `B_img = 16, L = 128`（$\Delta t_{\text{adv}} = 204.8\text{ s}$）へそのまま適用すると $e^{-204.8/80} = 0.077$、$e^{-204.8/300} = 0.505$ となり、モーメント平均窓が崩壊する。そのため本フェーズでは全 `(B_img, L)` 構成を通じてモーメント時定数を次の比率に固定較正する。

$$\tau_m = 9.0 \cdot \Delta t_{\text{adv}} \quad (\beta_1 = e^{-1/9} \approx 0.895), \qquad \tau_v = 100.0 \cdot \Delta t_{\text{adv}} \quad (\beta_2 = e^{-1/100} \approx 0.990)$$

基本時定数 $\tau$ は Stage 0 で較正し、総学習時間 `duration` は Stage 0〜2 で最良 $\tau$ の $\ge 5\tau$（例: $\tau = 3\times 10^4\text{ s}$ で `307,200 s` = `10.24τ`、`6,000` 更新）、Stage 3 で `10τ .. 15τ` とする。Stage 1 で `K = L` を `32 -> 64 -> 128` に拡大して総フレーム数（`duration`）を揃える際、$\eta = \Delta t_{\text{adv}} / \tau$ が `L` に比例して増大するため、もし `L = 128` で過大ステップ幅による不安定化が観察された場合は $\tau$ を `2×` / `4×` にスケーリングした等 $\eta$ 対照を追加して切り分ける。

コード面では `mujou/` サブモジュールを変更しない（`just mujou-status` 通過）、`exp/saccade/` 内で `exp.vision` と `torch.optim` を一切 import しない、Python 3.14t で `assert_free_threaded("import")` を通したうえで `compile_model=True`（実測 `GIL=off` 検証は `compile_model=False` テストでも別途保証）を維持することを不変条件とする。

---

## 4. 事前登録仮説（`H_S0` 〜 `H_S4`）と反証・合格基準

実験の開始に先立ち、以下の 5 つの仮説と定量的な合格・反証基準を登録する。Stage 0〜2 の比較判定は隔離規約に従い LSDIR 内部指標およびランク指標で行い、Stage 3 の最終到達点のみを held-out `DIV2K_valid_HR`（100 枚）上で判定する。

### `H_S0`（評価バグ修正・オラクル検証・Optimizer 較正）

- 仮説: `SceneDecoder` の次元別 `(1, D)` 標準化修正と `4,400` 枚学習により、評価デコーダは全画面情報を保持した特徴から高精度に画像を復元できる。また、$\tau_m = 9\Delta t_{\text{adv}}, \tau_v = 100\Delta t_{\text{adv}}$ の較正のもとで `RMSProp` / `AdamW` × `tau` を適切に選べば、標準 `StatefulMinGRUStack`（`B_img=16, K=L=32, d_belief=1024`）は表現崩壊せず、高ランクな空間表現を獲得する。
- 合格基準
  1. `Oracle SceneDecoder`（VAE-Full）において `oracle_scene_val_rel <= 0.15`（目標 `<= 0.10`）を達成する。
  2. Stage 0 の `RMSProp` vs `AdamW` × `tau in {3e3, 1e4, 3e4, 1e5}` 掃引（LSDIR 内部指標で最良腕を選定）において、`pa_rank >= 15` を満たし、`wm_rank` が旧 DIV2K 対照（`4.99`）から明確に上昇し、`scene_val_rel_internal < 1.0` を達成する。
- 反証条件: `oracle_scene_val_rel > 0.15` の場合は評価デコーダまたはデータ前処理に欠陥があると判定して後続ステージを停止する。オラクル通過後も全 `(kind, tau)` 腕で `pa_rank < 15`、または `wm_rank <= 5.0` に停滞、あるいは `scene_val_rel_internal >= 1.0` にとどまる場合は仮説 `H_S0` を棄却する。

### `H_S1`（「もっと見る」スケーリング: `K`, `L = K`, `LSDIR 85k`）

- 仮説: ヒューリスティックを加えずとも、1 画像あたりのサッカード歩数 `K`（`32 -> 64 -> 128`）、エピソード全長 BPTT（`L = K` vs 切断 `L = 16`）、およびデータ多様性（`LSDIR 85k` vs `DIV2K 800`）を増やすことで、標準 `StatefulMinGRUStack`（`d_belief = 1024`）の空間統合能力と汎化性能が単調に向上する。
- 合格基準: LSDIR 内部指標およびランク指標において、次の 3 点が成立する。
  1. `K = 32 -> 64 -> 128`（`L = K`）でエピソード終端 `t = K` の `scene_val_rel_internal`・`scene_lin_val_rel_internal` と `wm_rank` が改善する（少なくとも `K = 64` または `128` が `K = 32` を明確に下回る）。
  2. `K = 64` の同一条件下で、全長 BPTT `L = 64` が途中切断 `L = 16` を `scene_val_rel_internal`・`scene_lin_val_rel_internal` で上回る。
  3. 同一 `jpeg_pack q=92`・黒帯なし前処理・`K = 64` 条件下で、`LSDIR 85k`（`train`）が `DIV2K 800`（`div2k_train`）を内部検証誤差または過学習抑制で上回る。
- 反証条件: `K` を `32 -> 64 -> 128` へ増やしても `scene_val_rel_internal` が改善せず頭打ちまたは悪化（改善幅 `< 0.01`）し、かつ `L = K` や `LSDIR 85k` による改善も認められない場合は、基礎的「見る量・多様性」スケーリングの仮説 `H_S1` を棄却する。

### `H_S2`（標準モデル規模のスケーリング: 幅・深さ × $\mu$P）

- 仮説: $\mu$P スケーリングのもとで標準モデル各段の容量（`StatefulMinGRUStack` の `d_belief: 512 -> 1024 -> 2048 -> 4096`、`wm_layers: 4 -> 6 -> 8`、`PAEncoder` `384×6 -> 512×8 -> 768×12`、`ActionPredictor` `(256, 1) -> (512, 2) -> (512, 4)`）を拡大すれば、より多くの視覚情報と高周波配置を単一再帰状態に保持でき、`scene_val_rel_internal` と `wm_rank` が向上する。
- 合格基準: 最良 `K`・`LSDIR 85k` 条件において、`d_belief = 2048` 以上の構成が `d_belief = 512` および `1024` を `scene_val_rel_internal`・`scene_lin_val_rel_internal`・`wm_rank` で明確に上回り、かつ上流 `PAEncoder` と下流 `ActionPredictor` の拡大が学習崩壊なく大域復元と予測精度をさらに改善する。
- 反証条件: `d_belief >= 2048` への拡大や `wm_layers`・`PAEncoder`・`ActionPredictor` の拡張を行っても `d_belief = 512..1024` と同水準（`scene_val_rel_internal` 改善 `< 0.01`）にとどまる、あるいは表現崩壊・発散を生じる場合は、標準モデル規模スケーリングの仮説 `H_S2` を棄却する。

### `H_S3`（長期学習・目標到達・視覚的鮮明さ）

- 仮説: Stage 0〜2 で選定した最良の標準 `StatefulMinGRUStack` 構成を `10τ .. 15τ` 長期学習することで、空間スロット等のヒューリスティックを一切使わずに旧 `SpatialSlotMinGRU`（`0.5066`）を大幅に上回り、held-out 画像の輪郭と配置を鮮明に復元できる。
- 合格基準（held-out `DIV2K_valid_HR` 100 枚、3 seed `seed = 0, 1, 2`）
  1. 旧 `SpatialSlotMinGRU`（`0.5066`）を明確に上回り、`scene_val_rel <= 0.30`（目標 `<= 0.25`）を達成する。
  2. `pa_rank >= 18` かつ `wm_rank >= 32` を達成する。
  3. 3 seed 間で上記水準が再現し、また `B_img = 1` 対照と比較して `B_img = 16` の収束品質の優位または整合性を確認できる。
  4. 再構成 PNG（`scene_recon.png`, `scene_ctx_recon.png` の $t=1..K$ 推移、`scene_lin_recon.png`, `glimpse_recon.png`）の目視確認において、主要被写体の輪郭・色分離・空間配置が鮮明に復元されている。
- 反証条件: `10τ .. 15τ` 学習後の最良モデルでも `scene_val_rel > 0.30`（または `SpatialSlotMinGRU` `0.5066` を上回れない）、`pa_rank < 18` または `wm_rank < 32` にとどまる、あるいは目視で被写体の輪郭や配置が判別できないぼやけが残る場合は、仮説 `H_S3` を棄却する。

### `H_S4`（任意対照: 再帰圧縮ボトルネックの切り分け）

- 仮説: 計算余力がある場合に実行する非圧縮／窓型上界対照（`CausalWindowViT (W = K)` 等）との比較により、標準 `StatefulMinGRUStack` の到達性能が「単一ベクトル再帰の記憶圧縮限界」によるものか、「上流視覚特徴・観測量・目的関数」によるものかを定量的に切り分けられる。
- 判定基準: 同条件（`K = L`, 同一 `PAEncoder`/`ActionPredictor`, 同一ステップ予算）で `CausalWindowViT (W = K)` の `scene_val_rel_internal` が `StatefulMinGRUStack` と大差ない（差 `< 0.03`）なら再帰圧縮は主ボトルネックではないと判定する。逆に窓型対照が `>= 0.05` 以上大幅に上回る場合は、単一ベクトル再帰の圧縮容量が律速であると判定する。
- 反証条件（対照としての不成立）: 窓型対照が学習崩壊や計算資源上限で比較不能となる、または同一条件下で `StatefulMinGRUStack` より `+0.05` 以上大きく悪化して上界対照として機能しない場合は、本切り分けの比較基準として不成立とみなす。

---

## 5. Stage 0〜3 実行計画・Fleet 資源配分・失敗時の切り分け方針

### 5.1 Stage 0〜3 実行マトリクス

| Stage | 目的 | 実行内容と本数 | 次段へ進む基準（ゲート） |
| --- | --- | --- | --- |
| **Stage 0**<br>基盤・オラクル・Optimizer 較正 | 黒帯なしデータ準備、I/O/`GIL=off` 検証、オラクル確認、Optimizer × `tau` 較正 | 1. `std-00` で `prep_lsdir.py` を実行し `lsdir-720p-af037b6a813b` を生成、5 ホスト（`std-00..03`, `mini-00`）へ配布し `sha256` と `GIL=off`（`JpegPackReader` 単体・6 ワーカー）を検証<br>2. `eval.py --oracle --oracle-mode vae`（および `--oracle-mode pa` 参考値）を LSDIR `4,400` 枚で実行<br>3. Optimizer × `tau` 掃引（`lsdir-s0-opt-v1`, 計 8 本）: `RMSProp` vs `AdamW` × `tau in {3e3, 1e4, 3e4, 1e5}`（`B_img=16, K=L=32, d_belief=1024, wm_layers=4, wm_entry_mlp=true, wm_pre_norm=true, r2, tau_m=460.8, tau_v=5120, duration=307,200 s`；`tau=1e5` が最良または同率なら `>= 5τ` `512,000 s` で追試） | 5 ホスト `sha256` 一致、`GIL=off` 確認、`oracle_scene_val_rel <= 0.15`（理想 `<= 0.10`）、最良腕で `pa_rank >= 15`・`wm_rank` 上昇・`scene_val_rel_internal < 1.0` |
| **Stage 1**<br>もっと見るスケーリング | `K`、`L=K`、データ多様性 `LSDIR 85k` vs `DIV2K 800` の効果検証 | Stage 0 最良 `(kind, tau)` を固定し `B_img=16, d_belief=1024, >= 5τ`（総フレーム数一定）で実行:<br>- `K in {32, 64, 128}` with `L = K`（`s_max=128`, `eval_clip_len=K`; `L=128` 過大 $\eta$ 時は `2*tau` / `4*tau` 対照を追加）<br>- 勾配切断対照: `K=64` で `L=16` vs `L=64`<br>- データ多様性対照: `K=64` で `DIV2K 800`（`train_split=div2k_train`）vs `LSDIR 85k`（`train_split=train`）<br>- 必要に応じ最良 `K` で `r2` vs `uniform` 確認 | `K` 拡大・`L=K`・`LSDIR 85k` により `scene_val_rel_internal` と `wm_rank` が明確に改善すること（最良 `K` を Stage 2 へ引き継ぐ） |
| **Stage 2**<br>標準モデル規模スケーリング | $\mu$P 下での幅・深さ拡大と任意上界対照 | Stage 1 最良 `K`（`L=K`, `LSDIR 85k`, `B_img=16`, `>= 5τ`）上で実行:<br>- `StatefulMinGRUStack` 幅: `d_belief in {512, 1024, 2048, 4096}`（`wm_layers=4`）<br>- 同 深さ: `wm_layers in {4, 6, 8}`（`d_belief=2048`）<br>- `PAEncoder`: `384×6` → `512×8` → `768×12`<br>- `ActionPredictor`: `(256, 1)` → `(512, 2)` → `(512, 4)`<br>- 任意上界対照（計算余力時のみ）: `CausalWindowViT`（`wm_window=K, chunk_size=K, wm_vit_width=512, wm_vit_heads=8, wm_vit_depth=4`） | モデル容量の拡大に伴い `scene_val_rel_internal`・`wm_rank`・`pa_rank` が健全に向上し、OOM や発散なく最良構成が確定すること |
| **Stage 3**<br>長期学習・3-seed・視覚検証 | `10τ..15τ` 長期学習、再現性、`B_img=1` 対照、最終 held-out 評価 | 1. Stage 2 最良構成（標準 `StatefulMinGRUStack` + 拡大 `PAEncoder`/`ActionPredictor`）を **`10τ .. 15τ`** 学習 × `seed = 0, 1, 2`（計 3 本）<br>2. 計算余力に応じ `B_img = 1` 対照（`tau_m = 9*advance_dt, tau_v = 100*advance_dt`）を 1 本実施<br>3. `seed = 0` 最終 ckpt を `--ref-vae` として Stage 3 全本を再評価し、held-out `DIV2K_valid_HR` 上の指標確定と PNG 4 種の目視確認を実施 | **`scene_val_rel <= 0.30`**（目標 `<= 0.25`）、**`pa_rank >= 18`**、**`wm_rank >= 32`**、3 seed 再現、および目視で輪郭・配置が鮮明に復元されること |

### 5.2 Fleet 資源配分規約（`just fleet submit`）

`fleet submit` は無指定時に `--res cpu --ram 2.0 --gpu-mem 2.0` を既定とするため、RTX 4060（7 GB）や低 RAM 枠への誤投入・OOM を防ぐ目的で全 GPU ジョブに次の資源指定を必須とする。

- Stage 0 および Stage 1（`d_belief <= 1024`, `PA 384×6`, `glimpse_micro_batch = 256`）: `--res 4090 --gpu-mem 7.0 --ram 16.0`（負荷分散で `mini-00` を使う場合は `--res 5070ti --gpu-mem 7.0 --ram 16.0`）
- Stage 2 および Stage 3（`d_belief = 2048..4096`, `PA 512×8..768×12`, `4,400` 枚 posthoc, 任意 `CausalWindowViT`）: `--res 4090 --gpu-mem 14.0 --ram 28.0`

### 5.3 失敗時の切り分けと対処方針

全ステージを通じ、`DIV2K_valid_HR` を探索や原因調査のフィードバックに使わず、単体テスト・学習ログ・LSDIR 内部 `3,960 / 440` 検証指標のみで切り分ける。

1. Stage 0 `Oracle SceneDecoder` で `oracle_scene_val_rel > 0.15` となった場合
   - `oracle_scene_val_rel_internal` と `oracle_scene_lin_val_rel` を比較する。線形オラクルが良好なのに非線形オラクルが悪い場合は、`fit_scene_decoder` の `(1, D)` 標準化・`posthoc_steps`・`weight_decay` を再点検する。両方悪い場合は `crop_and_resize_rgb` の出力形状・値域や VAE の入力スケーリングを単体テストで切り分ける。
2. Stage 0 Optimizer × `tau` 掃引で `pa_rank < 15` または `wm_rank` 停滞・発散が起きる場合
   - `tau` 別の学習曲線（`elbo`, `pa_loss`, `wm_loss`）と `grad_norm` を確認する。高学習率側（小 `tau`）で損失振動・NaN が出る場合は `tau` を引き上げ、低学習率側（大 `tau`）で `pa_rank` が上がらない場合は `RMSProp` と `AdamW` の勾配適応差および `tau_m`, `tau_v` の実効減衰率（`advance_dt` との整合）を点検する。
3. Stage 1 で `K = 128, L = 128` だけ精度が悪化または不安定になる場合
   - `advance_dt = B_img * L * 0.1` が `L = 32` の 4 倍（`204.8 s`）になるため、同一 `tau` では 1 ステップ学習率 $\eta = \Delta t_{\text{adv}} / \tau$ も 4 倍になる。この場合は `2 * tau` および `4 * tau`（`L = 32` と等 $\eta$）の追試を行い、更新ステップ幅の過大と時間長 `L = 128` 自体の困難さを切り分ける。
4. Stage 2 で GPU VRAM 不足またはホスト RAM OOM が発生する場合
   - まず Fleet 資源指定が `--res 4090 --gpu-mem 14.0 --ram 28.0` になっているか確認する。Stage 1/2 のピークが原因なら `data.glimpse_micro_batch` を `256 -> 128`（または `64`）へ下げる（数学的等価性は維持される）。posthoc 中の CPU RAM 超過なら `fit_tokenwise_ridge` の `chunk_size` と `_warp_glimpses` のスライス幅を確認する。
5. Stage 3 長期学習でも `scene_val_rel > 0.30` にとどまる場合
   - `scene_val_rel_internal` と `scene_lin_val_rel`（線形プローブ）、および任意上界対照 `CausalWindowViT (W = K)` の結果を照合する。`scene_lin_val_rel` も `> 0.30` かつ `CausalWindowViT` が明確に勝るなら単一ベクトル再帰の記憶圧縮・忘却がボトルネックであり、`wm_rank` と時系列曲線 `t = 1..K` の飽和点を分析して記録する。逆に両者が近接し `glimpse_val_rel` や `pa_rank` が頭打ちなら、上流（`PatchVAE` / `PAEncoder`）および目標解像度（`128×128`）の情報量上限として知見をまとめる。
