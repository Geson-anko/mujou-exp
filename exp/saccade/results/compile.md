# S3 の PC-ALM でコンパイルが学習速度に与える影響

**RTX 5070 Ti で S3 を実行する場合は、既定の `model.compile_model=false` を維持する。**
コンパイルなしで GIL が無効なときの学習速度は、コンパイル時を 2 回とも約 37% 上回った。モデルの構築時間を除いた比較でも同じ結論になる。

| 実行条件 | 学習中の GIL | 1 回目の中央値 (fps) | 逆順での中央値 (fps) | 構築時間 (秒、1 回目 / 逆順) |
| --- | --- | ---: | ---: | ---: |
| 通常実行 | 無効 | 166.34 | 163.57 | 7.95 / 1.52 |
| `torch.compile` | 有効 | 121.39 | 119.14 | 60.23 / 7.19 |
| 通常実行で `PYTHON_GIL=1` | 有効 | 128.63 | 122.49 | 1.51 / 1.53 |

`torch.compile` の条件では、モデル構築時に `triton._C.libtriton` のロードが GIL を有効にした。GIL を有効にそろえた場合もコンパイルによる速度の改善は観測できなかった。コンパイル設定は minGRU の Triton 経路の選択にも影響するので、差のすべてを GIL やコンパイラ単体に帰することはできない。

各条件は別プロセスで、同じ seed を使った。2 回目は実行順を反転した。同じホストでテストも実行中だったため、他の負荷やキャッシュの影響は残る。速度は合成データの読み出し・前処理・学習を含む 1 秒あたりのフレーム数で、評価や保存の時間を含まない。すべての区間で損失は有限だった。BP や異なるバッチサイズにはこの結論を適用しない。

## 判定条件と再現手順

`run_manually` ではステップ内のノードが並列に動く。コンパイルのため GIL が有効になっても、定常時の処理速度が上がるかを調べる。
同じ合成入力・初期値で 3 チャンクの準備後に 10 チャンクずつ 3 区間を測る。損失が有限で全区間を完走し、速度の中央値が通常実行を上回れば、この条件での定常速度の改善とする。精度や長期の安定性は判定しない。

`exp-5070ti`、snapshot `a5f2039f15b4`、mujou `2590bc13b5e6be91edb2d99b4abff037562a4ad3`、Python 3.14.8t、PyTorch 2.15.0+cu132。実験コードに変更なし。ビルド時間はモデルの生成と初期化を含み、コンパイルキャッシュは消さない。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTHON_GIL
for mode in eager compile eager-gil; do
  (
    if [ "$mode" = eager-gil ]; then export PYTHON_GIL=1; fi
    python -u - "$mode" <<'PY'
import json, sys, time
from pathlib import Path
import torch
from exp.lib.provenance import configure_determinism
from exp.saccade.compose import compose
from exp.saccade.program import SaccadeProgram

mode = sys.argv[1]
conf = compose(["+experiment=s3", "data.source=synthetic", "device=cuda",
                "measure.eval_n_clips=2", "seed=0", f"model.compile_model={mode == 'compile'}"])
configure_determinism("cuda")
def now():
    torch.cuda.synchronize()
    return time.perf_counter()

print(mode, "initial GIL", sys._is_gil_enabled())
start = now()
run = SaccadeProgram().build(conf, Path.cwd(), None)
try:
    print(mode, "build", now() - start, "GIL", sys._is_gil_enabled())
    for n in [3, 10, 10, 10]:
        start = now()
        for _ in range(n):
            run.advance()
        elapsed = now() - start
        print(mode, n, "fps", 16*n/elapsed, "GIL", sys._is_gil_enabled(),
              json.dumps(run.log(), allow_nan=False))
finally:
    run.close()
PY
  )
done
```
