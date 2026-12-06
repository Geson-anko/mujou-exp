"""Coverage benchmarking and standalone HTML visualization for saccade policies.

Evaluates each 2-D action-space traversal policy under the exact Walking Tours
480p (854x480) + ``focus-resize`` (128x128, r=28, R=480) foveation geometry,
and emits a self-contained interactive HTML report.

Run:
    uv run python -m exp.saccade.policy_viz --out exp/saccade/policy-viz.html
"""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from exp.saccade.fovea import ExponentialFoveation, action_to_focus
from exp.saccade.policies import POLICY_META, POLICY_NAMES, make_policy, rollout

__all__ = [
    "CoverageConfig",
    "build_report_html",
    "evaluate_policy_suite",
    "evaluate_trajectory_coverage",
]


@dataclass(frozen=True)
class CoverageConfig:
    """Geometry for evaluating cumulative foveated coverage on a video frame."""

    src_size: tuple[int, int] = (854, 480)
    out_size: tuple[int, int] = (128, 128)
    retention_radius: float = 28.0
    cutoff_radius: float = 480.0
    eval_grid: tuple[int, int] = (120, 68)

    def foveation(self) -> ExponentialFoveation:
        out_w, out_h = self.out_size
        out_hd = math.hypot((out_w - 1) * 0.5, (out_h - 1) * 0.5)
        return ExponentialFoveation.filling(
            self.retention_radius, self.cutoff_radius, out_hd
        )


def _make_eval_points(cfg: CoverageConfig) -> tuple[Tensor, Tensor]:
    """Grid coordinates ``(gx, gy)`` covering ``[0, W-1] x [0, H-1]``, shape ``(N,)``."""
    src_w, src_h = cfg.src_size
    gw, gh = cfg.eval_grid
    xs = torch.linspace(0.0, src_w - 1.0, gw, dtype=torch.float64)
    ys = torch.linspace(0.0, src_h - 1.0, gh, dtype=torch.float64)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return xx.reshape(-1), yy.reshape(-1)


def evaluate_trajectory_coverage(
    traj: Tensor, cfg: CoverageConfig
) -> dict[str, list[float]]:
    """Compute cumulative foveated coverage curves for one ``(T, 2)`` trajectory.

    Returns lists of length ``T``:
        - ``fovea_cov``: fraction of pixels seen at 1:1 native scale (``d <= r``).
        - ``hires_cov``: fraction of pixels with cumulative ``d(rho)/dd >= 0.5``.
        - ``mean_res``: mean cumulative ``max_{tau <= t} d(rho)/dd`` over the frame.
        - ``covering_radius``: ``max_p min_{tau <= t} ||p - P_tau||_2`` in pixels.
    """
    if traj.ndim != 2 or traj.shape[-1] != 2:
        raise ValueError(f"traj must have shape (T, 2), got {tuple(traj.shape)}")

    fov = cfg.foveation()
    gx, gy = _make_eval_points(cfg)  # (N,)
    focus = action_to_focus(traj.to(torch.float64), cfg.src_size)  # (T, 2)

    # Pairwise distances (T, N) in source pixels.
    dx = focus[:, 0:1] - gx.unsqueeze(0)
    dy = focus[:, 1:2] - gy.unsqueeze(0)
    dists = torch.hypot(dx, dy)  # (T, N)

    min_dists = torch.cummin(dists, dim=0).values  # (T, N)
    max_res = fov.local_resolution(
        min_dists
    )  # (T, N) since local_res is non-increasing

    fovea_cov = (min_dists <= cfg.retention_radius + 1e-6).to(torch.float64).mean(dim=1)
    hires_cov = (max_res >= 0.5).to(torch.float64).mean(dim=1)
    mean_res = max_res.mean(dim=1)
    covering_radius = min_dists.max(dim=1).values

    return {
        "fovea_cov": [float(v) for v in fovea_cov.tolist()],
        "hires_cov": [float(v) for v in hires_cov.tolist()],
        "mean_res": [float(v) for v in mean_res.tolist()],
        "covering_radius": [float(v) for v in covering_radius.tolist()],
    }


def _motion_stats(traj: Tensor, cfg: CoverageConfig) -> dict[str, float]:
    """Compute motion and spatial-distribution statistics for one ``(T, 2)`` trajectory."""
    diffs = (traj[1:] - traj[:-1]).norm(dim=-1)  # (T-1,) normalized [-1, 1]^2
    focus = action_to_focus(traj, cfg.src_size)
    px_diffs = (focus[1:] - focus[:-1]).norm(dim=-1)

    # 4x4 grid visitation coefficient of variation (lower = more spatially uniform).
    bins = 4
    idx = ((traj + 1.0) * 0.5 * bins).long().clamp(0, bins - 1)
    counts = torch.bincount(idx[:, 0] * bins + idx[:, 1], minlength=bins * bins).to(
        torch.float64
    )
    grid_cv = float((counts.std(unbiased=False) / counts.mean().clamp_min(1e-9)).item())

    return {
        "step_mean": float(diffs.mean().item()),
        "step_median": float(diffs.quantile(0.50).item()),
        "step_p90": float(diffs.quantile(0.90).item()),
        "step_px_mean": float(px_diffs.mean().item()),
        "fixation_rate": float((diffs < 0.08).to(torch.float64).mean().item()),
        "jump_rate": float((diffs > 0.50).to(torch.float64).mean().item()),
        "fovea_overlap_rate": float(
            (px_diffs <= 2.0 * cfg.retention_radius).to(torch.float64).mean().item()
        ),
        "grid_cv": grid_cv,
    }


def evaluate_policy_suite(
    *,
    steps: int = 128,
    n_seeds: int = 32,
    cfg: CoverageConfig | None = None,
    names: tuple[str, ...] = POLICY_NAMES,
) -> dict[str, Any]:
    """Benchmark all policies across ``n_seeds`` and package payload for reporting."""
    cfg = cfg or CoverageConfig()
    fov = cfg.foveation()
    hist_edges = [i * 0.1 for i in range(21)]  # 0.0 .. 2.0 in 20 bins

    policies_payload: list[dict[str, Any]] = []
    for name in names:
        meta = POLICY_META[name]
        curves: dict[str, list[list[float]]] = {
            "fovea_cov": [],
            "hires_cov": [],
            "mean_res": [],
            "covering_radius": [],
        }
        stats_list: list[dict[str, float]] = []
        all_step_dists: list[Tensor] = []
        sample_traj: list[list[float]] = []

        for seed in range(n_seeds):
            gen = torch.Generator().manual_seed(1000 + seed)
            traj = rollout(make_policy(name), steps=steps, gen=gen)
            if seed == 0:
                sample_traj = [
                    [round(float(x), 4), round(float(y), 4)] for x, y in traj.tolist()
                ]
            cov = evaluate_trajectory_coverage(traj, cfg)
            for k in curves:
                curves[k].append(cov[k])
            stats_list.append(_motion_stats(traj, cfg))
            all_step_dists.append((traj[1:] - traj[:-1]).norm(dim=-1))

        summary_curves: dict[str, dict[str, list[float]]] = {}
        for k, runs in curves.items():
            mat = torch.tensor(runs, dtype=torch.float64)  # (S, T)
            mean = mat.mean(dim=0)
            sd = mat.std(dim=0, unbiased=False)
            summary_curves[k] = {
                "mean": [round(float(v), 5) for v in mean.tolist()],
                "sd": [round(float(v), 5) for v in sd.tolist()],
            }

        motion_mean: dict[str, float] = {}
        for k in stats_list[0]:
            vals = [s[k] for s in stats_list]
            motion_mean[k] = round(sum(vals) / len(vals), 4)

        cat_dists = torch.cat(all_step_dists, dim=0)
        counts = torch.histc(cat_dists.clamp(0.0, 2.0), bins=20, min=0.0, max=2.0)
        hist_frac = [
            round(float(v), 5) for v in (counts / counts.sum().clamp_min(1.0)).tolist()
        ]

        policies_payload.append(
            {
                "name": name,
                "label": meta.label,
                "color": meta.color,
                "category": meta.category,
                "description": meta.description,
                "curves": summary_curves,
                "motion": motion_mean,
                "step_hist": hist_frac,
                "sample_traj": sample_traj,
            }
        )

    return {
        "config": {
            "src_w": cfg.src_size[0],
            "src_h": cfg.src_size[1],
            "out_w": cfg.out_size[0],
            "out_h": cfg.out_size[1],
            "retention_radius": cfg.retention_radius,
            "cutoff_radius": cfg.cutoff_radius,
            "decay_rate": round(fov.decay_rate, 6),
            "steps": steps,
            "n_seeds": n_seeds,
            "hist_edges": hist_edges,
        },
        "policies": policies_payload,
    }


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>exp/saccade: 2D 行動空間走査ポリシーの可視化とカバレッジ比較</title>
<style>
  :root {
    --bg: #f8fafc;
    --card: #ffffff;
    --ink: #0f172a;
    --muted: #475569;
    --border: #e2e8f0;
    --accent: #0284c7;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 28px 24px 64px;
    font-family: -apple-system, BlinkMacSystemFont, "Hiragino Sans", "Yu Gothic", sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.6;
  }
  .wrap { max-width: 1280px; margin: 0 auto; }
  h1 { font-size: 1.55rem; margin: 0 0 6px; letter-spacing: -0.01em; }
  h2 { font-size: 1.15rem; margin: 28px 0 10px; border-bottom: 1px solid var(--border); padding-bottom: 6px; }
  .subtitle { color: var(--muted); font-size: 0.92rem; margin: 0 0 18px; }
  .meta-bar {
    display: flex; flex-wrap: wrap; gap: 10px;
    background: var(--card); border: 1px solid var(--border);
    border-radius: 10px; padding: 10px 14px; font-size: 0.85rem; color: var(--muted);
    margin-bottom: 20px;
  }
  .meta-bar strong { color: var(--ink); }
  .glossary {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 8px 18px;
    background: var(--card); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px 16px; margin-bottom: 18px; font-size: 0.82rem;
  }
  .glossary dt { font-weight: 700; color: var(--ink); margin-top: 4px; }
  .glossary dd { margin: 2px 0 6px; color: var(--muted); }
  .controls {
    display: flex; flex-wrap: wrap; align-items: center; gap: 14px;
    background: var(--card); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px 16px; margin-bottom: 16px;
    position: sticky; top: 8px; z-index: 10;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
  }
  .controls button {
    background: var(--ink); color: #fff; border: none; border-radius: 7px;
    padding: 7px 14px; font-size: 0.86rem; cursor: pointer; font-weight: 600;
  }
  .controls button.secondary { background: #e2e8f0; color: var(--ink); }
  .controls label { font-size: 0.85rem; color: var(--muted); display: inline-flex; align-items: center; gap: 6px; }
  .controls input[type="range"] { width: 240px; accent-color: var(--accent); }
  .step-badge {
    font-variant-numeric: tabular-nums; font-weight: 700; color: var(--ink);
    min-width: 96px;
  }
  .grid-8 {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(285px, 1fr));
    gap: 14px;
  }
  .card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px;
  }
  .card-head {
    display: flex; justify-content: space-between; align-items: baseline;
    margin-bottom: 4px;
  }
  .card-title { font-weight: 700; font-size: 0.95rem; display: flex; align-items: center; gap: 7px; }
  .swatch { width: 11px; height: 11px; border-radius: 3px; display: inline-block; flex-shrink: 0; }
  .cat-tag {
    font-size: 0.72rem; color: var(--muted); background: #f1f5f9;
    padding: 2px 7px; border-radius: 999px;
  }
  .card-desc { font-size: 0.78rem; color: var(--muted); margin: 0 0 8px; min-height: 2.4em; }
  canvas.traj {
    width: 100%; aspect-ratio: 854 / 480;
    border-radius: 6px; border: 1px solid var(--border);
    display: block; background: #0f172a;
  }
  .live-stats {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px;
    margin-top: 8px; font-size: 0.76rem; font-variant-numeric: tabular-nums;
  }
  .live-stats div { background: #f8fafc; border-radius: 6px; padding: 4px 6px; text-align: center; }
  .live-stats span { display: block; color: var(--muted); font-size: 0.68rem; }
  .live-stats strong { font-size: 0.86rem; }
  .legend-bar {
    display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px;
  }
  .legend-pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 5px 10px; border-radius: 999px; font-size: 0.82rem;
    border: 1px solid var(--border); background: var(--card);
    cursor: pointer; user-select: none;
  }
  .legend-pill.off { opacity: 0.35; }
  .charts-3 {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 14px;
  }
  .chart-box {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px 14px;
  }
  .chart-box h3 { margin: 0 0 4px; font-size: 0.94rem; }
  .chart-box p { margin: 0 0 8px; font-size: 0.78rem; color: var(--muted); }
  canvas.plot { width: 100%; height: 260px; display: block; }
  .charts-2 {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 14px;
  }
  table {
    width: 100%; border-collapse: collapse; font-size: 0.83rem;
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    overflow: hidden; font-variant-numeric: tabular-nums;
  }
  th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: right; }
  th { background: #f1f5f9; font-weight: 600; color: var(--ink); font-size: 0.78rem; }
  th:first-child, td:first-child { text-align: left; }
  th:nth-child(2), td:nth-child(2) { text-align: left; color: var(--muted); }
  tr:last-child td { border-bottom: none; }
  .best { font-weight: 700; color: #0369a1; }
  .note {
    margin-top: 14px; padding: 12px 14px; border-radius: 8px;
    background: #eff6ff; border: 1px solid #bfdbfe; font-size: 0.85rem;
  }
</style>
</head>
<body>
<div class="wrap">
  <h1>exp/saccade: 2D 行動空間走査ポリシーの可視化とカバレッジ比較</h1>
  <p class="subtitle">
    Walking Tours 480p（854×480）上で <code>focus-resize</code>（128×128 出力, 1:1 保持半径 r=28 px, カットオフ R=480 px）を動かしたときの、8 種の外生サッカードポリシーの軌道・累積解像度カバレッジ・運動特性。
  </p>
  <div class="meta-bar" id="metaBar"></div>

  <h2>0. 言葉の定義</h2>
  <dl class="glossary">
    <div>
      <dt>注視点 a_t = (x, y)</dt>
      <dd>いま中心に見る点の位置です。横 x と縦 y はどちらも -1 から +1 です。</dd>
      <dt>1:1 中心窩（半径 r = 28 px）</dt>
      <dd>注視点の周りで、元画像を縮めず等倍のまま見る円です。</dd>
      <dt>実効解像度（dρ/dd）</dt>
      <dd>各画素をどれだけ細かく見られたかを表す値です。中心窩の内側は 1.0 で、外側は距離とともに下がり、R = 480 px より外は 0 になります。</dd>
      <dt>1:1 網羅率</dt>
      <dd>ステップ t までに 1:1 中心窩に入った画素の割合です。高いほど良いです。</dd>
    </div>
    <div>
      <dt>平均解像度</dt>
      <dd>ステップ t までの各画素で最も高い実効解像度を、画面全体で平均した値です。高いほど良いです。</dd>
      <dt>最大死角（Covering Radius）</dt>
      <dd>どの注視点からも最も遠い点までの距離です。小さいほど見残しが少ないです。</dd>
      <dt>停留率 / 大跳躍率 / 中心窩重複率</dt>
      <dd>停留率は 1 ステップの移動が &lt; 0.08 と小さい割合、大跳躍率は &gt; 0.50 と大きい割合、中心窩重複率は連続する 2 ステップで 1:1 中心窩が重なる割合（≤ 56 px）です。</dd>
      <dt>空間偏り（CV）</dt>
      <dd>4×4 マスの訪問回数のばらつきです。0 に近いほど均等です。</dd>
    </div>
  </dl>

  <h2>1. インタラクティブ軌道・中心窩カバレッジ再生（seed 0, 854×480 空間）</h2>
  <div class="controls">
    <button id="btnPlay">再生</button>
    <button id="btnReset" class="secondary">先頭へ</button>
    <input type="range" id="stepSlider" min="1" max="128" value="32" />
    <span class="step-badge" id="stepBadge">t = 32 / 128</span>
    <label><input type="checkbox" id="chkHeat" checked /> 累積解像度ヒートマップ</label>
    <label><input type="checkbox" id="chkDisks" checked /> 1:1 中心窩円</label>
    <label><input type="checkbox" id="chkPath" checked /> 軌道線</label>
  </div>
  <div class="grid-8" id="trajGrid"></div>

  <h2>2. 累積カバレッジ曲線（32 seed 平均 ± 1 SD）</h2>
  <div class="legend-bar" id="legendBar"></div>
  <div class="charts-3">
    <div class="chart-box">
      <h3>1:1 中心窩カバレッジ率（d ≤ r = 28 px）</h3>
      <p>ネイティブ解像度で 1 回以上捉えた画素の割合。高いほど高精細な網羅が速い。</p>
      <canvas class="plot" id="plotFovea"></canvas>
    </div>
    <div class="chart-box">
      <h3>全画面平均実効解像度（mean max dρ/dd）</h3>
      <p>中心窩＋周辺圧縮を合わせた累積最高解像度の画面平均。高いほど全体把握が速い。</p>
      <canvas class="plot" id="plotRes"></canvas>
    </div>
    <div class="chart-box">
      <h3>最大未探索距離 Covering Radius [px]</h3>
      <p>画面内で最も近い注視点までの最大距離（最大の死角）。低いほど取り残しが少ない。</p>
      <canvas class="plot" id="plotCover"></canvas>
    </div>
  </div>

  <h2>3. 運動特性（ステップ移動距離分布 &amp; 時間/空間バランス）</h2>
  <div class="charts-2">
    <div class="chart-box">
      <h3>隣接ステップ移動距離 ‖Δa_t‖ の分布（正規化座標）</h3>
      <p>左端（&lt; 0.08）は停留＝時間ダイナミクス学習、右（&gt; 0.5）は大跳躍＝遠隔空間統合。</p>
      <canvas class="plot" id="plotHist"></canvas>
    </div>
    <div class="chart-box">
      <h3>連続重複率 vs 1:1 カバレッジ（t = 32）</h3>
      <p>右上ほど「隣接ステップで視野が重なって局所幾何を学びやすく、かつ画面全体も速く覆える」。</p>
      <canvas class="plot" id="plotScatter"></canvas>
    </div>
  </div>

  <h2>4. 定量比較表（32 seed 平均）</h2>
  <div style="overflow-x:auto">
    <table id="summaryTable"></table>
  </div>

  <div class="note">
    <strong>読み方のポイント（動画ストリーム学習への接続）</strong>:
    1 枚の静止画カバレッジ効率だけなら <strong>準乱数 R2 列</strong> と <strong>復帰抑制 (IOR)</strong> が上限を与えます。
    一方、連続動画ストリーム（10 fps）では「停留（時間変化のみ）」「連続移動（局所幾何対応）」「大跳躍（遠隔空間統合）」のバランスが効くため、
    <strong>停留＋サッカード</strong>・<strong>レヴィフライト</strong>・<strong>ルンバ走行</strong>・<strong>IOR</strong> を <strong>一様ランダム</strong> と並べて S1〜S2 で比較すると性質の違いが最も明確に出ます。
  </div>
</div>

<script>
const DATA = __PAYLOAD_JSON__;
const CFG = DATA.config;
const POLICIES = DATA.policies;
const enabled = new Set(POLICIES.map(p => p.name));

document.getElementById("metaBar").innerHTML = [
  `<span>ソース解像度: <strong>${CFG.src_w}×${CFG.src_h}</strong></span>`,
  `<span>中心窩出力: <strong>${CFG.out_w}×${CFG.out_h}</strong></span>`,
  `<span>1:1 保持半径 r: <strong>${CFG.retention_radius} px</strong></span>`,
  `<span>カットオフ R: <strong>${CFG.cutoff_radius} px</strong></span>`,
  `<span>自動解 β: <strong>${CFG.decay_rate}</strong></span>`,
  `<span>評価長 / seed: <strong>T = ${CFG.steps} / ${CFG.n_seeds} seeds</strong></span>`
].join("");

// High-res grid aligned exactly to pixel centers so heatmap peaks and trajectory vertices match with 0 px offset.
const HM_W = 214, HM_H = 120;
const hmX = Array.from({length: HM_W}, (_, i) => ((i + 0.5) / HM_W) * CFG.src_w - 0.5);
const hmY = Array.from({length: HM_H}, (_, j) => ((j + 0.5) / HM_H) * CFG.src_h - 0.5);
function localRes(d) {
  if (d <= CFG.retention_radius) return 1.0;
  if (d > CFG.cutoff_radius) return 0.0;
  return Math.exp(-CFG.decay_rate * (d - CFG.retention_radius));
}
function actionToPx(a) {
  return [(a[0] + 1) * 0.5 * (CFG.src_w - 1), (a[1] + 1) * 0.5 * (CFG.src_h - 1)];
}
function srcToCanvasX(px, W) {
  return ((px + 0.5) / CFG.src_w) * W;
}
function srcToCanvasY(py, H) {
  return ((py + 0.5) / CFG.src_h) * H;
}

// Build trajectory cards.
const trajGrid = document.getElementById("trajGrid");
const cardCanvases = {};
const cardStats = {};
for (const p of POLICIES) {
  const card = document.createElement("div");
  card.className = "card";
  card.innerHTML = `
    <div class="card-head">
      <div class="card-title"><span class="swatch" style="background:${p.color}"></span>${p.label}</div>
      <span class="cat-tag">${p.category}</span>
    </div>
    <p class="card-desc">${p.description}</p>
    <canvas class="traj" width="427" height="240"></canvas>
    <div class="live-stats">
      <div><span>1:1 網羅</span><strong data-k="fovea">-</strong></div>
      <div><span>平均解像度</span><strong data-k="res">-</strong></div>
      <div><span>最大死角</span><strong data-k="cov">-</strong></div>
    </div>
  `;
  trajGrid.appendChild(card);
  cardCanvases[p.name] = card.querySelector("canvas");
  cardStats[p.name] = {
    fovea: card.querySelector('[data-k="fovea"]'),
    res: card.querySelector('[data-k="res"]'),
    cov: card.querySelector('[data-k="cov"]'),
  };
}

function drawTrajectories(step) {
  const showHeat = document.getElementById("chkHeat").checked;
  const showDisks = document.getElementById("chkDisks").checked;
  const showPath = document.getElementById("chkPath").checked;
  const off = document.createElement("canvas");
  off.width = HM_W; off.height = HM_H;
  const octx = off.getContext("2d");

  for (const p of POLICIES) {
    const cv = cardCanvases[p.name];
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    const sx = W / CFG.src_w;
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, W, H);

    const pts = p.sample_traj.slice(0, step).map(actionToPx);

    if (showHeat) {
      const img = octx.createImageData(HM_W, HM_H);
      const nPts = pts.length;
      for (let j = 0; j < HM_H; j++) {
        const y = hmY[j];
        for (let i = 0; i < HM_W; i++) {
          const x = hmX[i];
          let minD2 = 1e18;
          for (let k = 0; k < nPts; k++) {
            const dx = x - pts[k][0];
            const dy = y - pts[k][1];
            const d2 = dx * dx + dy * dy;
            if (d2 < minD2) minD2 = d2;
          }
          const r = localRes(Math.sqrt(minD2));
          const idx = (j * HM_W + i) * 4;
          // Dark navy -> teal -> warm amber -> bright white at 1:1 fovea.
          img.data[idx] = Math.round(15 + 235 * Math.pow(r, 1.4));
          img.data[idx + 1] = Math.round(23 + 210 * Math.pow(r, 0.85));
          img.data[idx + 2] = Math.round(42 + 150 * Math.sin(r * Math.PI * 0.75) + 60 * Math.pow(r, 3));
          img.data[idx + 3] = 255;
        }
      }
      octx.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(off, 0, 0, W, H);
    }

    if (showDisks) {
      const rPx = CFG.retention_radius * sx;
      for (let k = 0; k < pts.length; k++) {
        const isLast = k === pts.length - 1;
        ctx.beginPath();
        ctx.arc(srcToCanvasX(pts[k][0], W), srcToCanvasY(pts[k][1], H), rPx, 0, Math.PI * 2);
        ctx.strokeStyle = isLast ? "#ffffff" : "rgba(255,255,255,0.32)";
        ctx.lineWidth = isLast ? 2.0 : 0.9;
        ctx.stroke();
      }
    }

    if (showPath && pts.length > 1) {
      for (let k = 1; k < pts.length; k++) {
        const alpha = 0.25 + 0.72 * (k / pts.length);
        ctx.beginPath();
        ctx.moveTo(srcToCanvasX(pts[k - 1][0], W), srcToCanvasY(pts[k - 1][1], H));
        ctx.lineTo(srcToCanvasX(pts[k][0], W), srcToCanvasY(pts[k][1], H));
        ctx.strokeStyle = p.color;
        ctx.globalAlpha = alpha;
        ctx.lineWidth = 1.6;
        ctx.stroke();
      }
      ctx.globalAlpha = 1.0;
    }

    // Mark every visited fixation vertex so the alignment with each bright fovea disk is unambiguous.
    for (let k = 0; k < pts.length - 1; k++) {
      ctx.beginPath();
      ctx.arc(srcToCanvasX(pts[k][0], W), srcToCanvasY(pts[k][1], H), 2.1, 0, Math.PI * 2);
      ctx.fillStyle = p.color;
      ctx.fill();
      ctx.strokeStyle = "rgba(255,255,255,0.85)";
      ctx.lineWidth = 0.8;
      ctx.stroke();
    }

    // Highlight current fixation point.
    const last = pts[pts.length - 1];
    ctx.beginPath();
    ctx.arc(srcToCanvasX(last[0], W), srcToCanvasY(last[1], H), 4.4, 0, Math.PI * 2);
    ctx.fillStyle = p.color;
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.8;
    ctx.stroke();

    const sIdx = step - 1;
    cardStats[p.name].fovea.textContent = (p.curves.fovea_cov.mean[sIdx] * 100).toFixed(1) + "%";
    cardStats[p.name].res.textContent = p.curves.mean_res.mean[sIdx].toFixed(3);
    cardStats[p.name].cov.textContent = Math.round(p.curves.covering_radius.mean[sIdx]) + " px";
  }
}

// Legend pills for curves/histograms.
const legendBar = document.getElementById("legendBar");
for (const p of POLICIES) {
  const pill = document.createElement("div");
  pill.className = "legend-pill";
  pill.innerHTML = `<span class="swatch" style="background:${p.color}"></span>${p.label}`;
  pill.addEventListener("click", () => {
    if (enabled.has(p.name)) {
      if (enabled.size > 1) { enabled.delete(p.name); pill.classList.add("off"); }
    } else {
      enabled.add(p.name); pill.classList.remove("off");
    }
    drawAllPlots();
  });
  legendBar.appendChild(pill);
}

function setupCanvas(id) {
  const cv = document.getElementById(id);
  const dpr = window.devicePixelRatio || 1;
  const rect = cv.getBoundingClientRect();
  cv.width = Math.max(320, Math.round(rect.width * dpr));
  cv.height = Math.round(260 * dpr);
  const ctx = cv.getContext("2d");
  ctx.scale(dpr, dpr);
  return {ctx, W: rect.width || 360, H: 260};
}

function drawCurvePlot(id, metricKey, yMin, yMax, yFmt, currentStep) {
  const {ctx, W, H} = setupCanvas(id);
  const pad = {l: 46, r: 14, t: 12, b: 30};
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  ctx.clearRect(0, 0, W, H);

  // Grid lines.
  ctx.strokeStyle = "#e2e8f0"; ctx.lineWidth = 1;
  ctx.fillStyle = "#64748b"; ctx.font = "11px sans-serif";
  for (let i = 0; i <= 4; i++) {
    const frac = i / 4;
    const y = pad.t + ph * (1 - frac);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    const val = yMin + (yMax - yMin) * frac;
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    ctx.fillText(yFmt(val), pad.l - 6, y);
  }
  const xTicks = [1, 16, 32, 64, 96, CFG.steps].filter((v, i, a) => v <= CFG.steps && a.indexOf(v) === i);
  for (const t of xTicks) {
    const x = pad.l + ((t - 1) / Math.max(1, CFG.steps - 1)) * pw;
    ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + ph); ctx.stroke();
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    ctx.fillText(String(t), x, pad.t + ph + 6);
  }

  // Current slider cursor.
  const cx = pad.l + ((currentStep - 1) / Math.max(1, CFG.steps - 1)) * pw;
  ctx.save();
  ctx.setLineDash([4, 4]); ctx.strokeStyle = "#94a3b8";
  ctx.beginPath(); ctx.moveTo(cx, pad.t); ctx.lineTo(cx, pad.t + ph); ctx.stroke();
  ctx.restore();

  for (const p of POLICIES) {
    if (!enabled.has(p.name)) continue;
    const mean = p.curves[metricKey].mean;
    const sd = p.curves[metricKey].sd;

    // Shaded +-1 SD band.
    ctx.beginPath();
    for (let t = 0; t < mean.length; t++) {
      const x = pad.l + (t / Math.max(1, mean.length - 1)) * pw;
      const v = Math.min(yMax, Math.max(yMin, mean[t] + sd[t]));
      const y = pad.t + ph * (1 - (v - yMin) / (yMax - yMin));
      if (t === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    for (let t = mean.length - 1; t >= 0; t--) {
      const x = pad.l + (t / Math.max(1, mean.length - 1)) * pw;
      const v = Math.min(yMax, Math.max(yMin, mean[t] - sd[t]));
      const y = pad.t + ph * (1 - (v - yMin) / (yMax - yMin));
      ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.fillStyle = p.color; ctx.globalAlpha = 0.10; ctx.fill(); ctx.globalAlpha = 1.0;

    // Mean line.
    ctx.beginPath();
    for (let t = 0; t < mean.length; t++) {
      const x = pad.l + (t / Math.max(1, mean.length - 1)) * pw;
      const v = Math.min(yMax, Math.max(yMin, mean[t]));
      const y = pad.t + ph * (1 - (v - yMin) / (yMax - yMin));
      if (t === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = p.color; ctx.lineWidth = 2.1; ctx.stroke();
  }
}

function drawHistPlot() {
  const {ctx, W, H} = setupCanvas("plotHist");
  const pad = {l: 44, r: 14, t: 12, b: 30};
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  ctx.clearRect(0, 0, W, H);

  let yMax = 0.1;
  for (const p of POLICIES) {
    if (!enabled.has(p.name)) continue;
    for (const v of p.step_hist) if (v > yMax) yMax = v;
  }
  yMax = Math.min(1.0, Math.ceil(yMax * 10) / 10 + 0.05);

  ctx.strokeStyle = "#e2e8f0"; ctx.lineWidth = 1;
  ctx.fillStyle = "#64748b"; ctx.font = "11px sans-serif";
  for (let i = 0; i <= 4; i++) {
    const f = i / 4;
    const y = pad.t + ph * (1 - f);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    ctx.fillText(Math.round(yMax * f * 100) + "%", pad.l - 6, y);
  }
  for (let i = 0; i <= 4; i++) {
    const v = i * 0.5;
    const x = pad.l + (v / 2.0) * pw;
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    ctx.fillText(v.toFixed(1), x, pad.t + ph + 6);
  }

  for (const p of POLICIES) {
    if (!enabled.has(p.name)) continue;
    ctx.beginPath();
    p.step_hist.forEach((v, i) => {
      const x = pad.l + ((i + 0.5) / 20) * pw;
      const y = pad.t + ph * (1 - v / yMax);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = p.color; ctx.lineWidth = 2.1; ctx.stroke();
  }
}

function drawScatterPlot() {
  const {ctx, W, H} = setupCanvas("plotScatter");
  const pad = {l: 50, r: 22, t: 16, b: 34};
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  ctx.clearRect(0, 0, W, H);
  const tIdx = Math.min(31, CFG.steps - 1);

  ctx.strokeStyle = "#e2e8f0"; ctx.lineWidth = 1;
  ctx.fillStyle = "#64748b"; ctx.font = "11px sans-serif";
  for (let i = 0; i <= 4; i++) {
    const f = i / 4;
    const y = pad.t + ph * (1 - f);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    ctx.fillText(Math.round(f * 35) + "%", pad.l - 6, y);
    const x = pad.l + f * pw;
    ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + ph); ctx.stroke();
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    ctx.fillText(Math.round(f * 100) + "%", x, pad.t + ph + 6);
  }
  ctx.textAlign = "center"; ctx.fillText("隣接中心窩重複率 (d ≤ 2r)", pad.l + pw / 2, H - 10);

  for (const p of POLICIES) {
    if (!enabled.has(p.name)) continue;
    const xVal = p.motion.fovea_overlap_rate;
    const yVal = p.curves.fovea_cov.mean[tIdx];
    const x = pad.l + xVal * pw;
    const y = pad.t + ph * (1 - Math.min(0.35, yVal) / 0.35);
    ctx.beginPath(); ctx.arc(x, y, 6.5, 0, Math.PI * 2);
    ctx.fillStyle = p.color; ctx.fill();
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5; ctx.stroke();
    ctx.fillStyle = "#0f172a"; ctx.font = "11px sans-serif";
    ctx.textAlign = xVal > 0.72 ? "right" : "left";
    ctx.textBaseline = "bottom";
    ctx.fillText(p.label, x + (xVal > 0.72 ? -9 : 9), y - 3);
  }
}

function buildTable() {
  const idx = t => Math.min(t - 1, CFG.steps - 1);
  const bestMax = fn => Math.max(...POLICIES.map(fn));
  const bestMin = fn => Math.min(...POLICIES.map(fn));
  const bF16 = bestMax(p => p.curves.fovea_cov.mean[idx(16)]);
  const bF64 = bestMax(p => p.curves.fovea_cov.mean[idx(64)]);
  const bF128 = bestMax(p => p.curves.fovea_cov.mean[idx(128)]);
  const bR32 = bestMax(p => p.curves.mean_res.mean[idx(32)]);
  const bC32 = bestMin(p => p.curves.covering_radius.mean[idx(32)]);
  const bCV = bestMin(p => p.motion.grid_cv);

  const cls = (v, b) => Math.abs(v - b) < 1e-6 ? ' class="best"' : '';
  const rows = POLICIES.map(p => {
    const f16 = p.curves.fovea_cov.mean[idx(16)];
    const f64 = p.curves.fovea_cov.mean[idx(64)];
    const f128 = p.curves.fovea_cov.mean[idx(128)];
    const r32 = p.curves.mean_res.mean[idx(32)];
    const c32 = p.curves.covering_radius.mean[idx(32)];
    const m = p.motion;
    return `<tr>
      <td><span class="swatch" style="background:${p.color};vertical-align:-1px;margin-right:6px"></span><strong>${p.label}</strong></td>
      <td>${p.category}</td>
      <td${cls(f16, bF16)}>${(f16 * 100).toFixed(1)}%</td>
      <td${cls(f64, bF64)}>${(f64 * 100).toFixed(1)}%</td>
      <td${cls(f128, bF128)}>${(f128 * 100).toFixed(1)}%</td>
      <td${cls(r32, bR32)}>${r32.toFixed(3)}</td>
      <td${cls(c32, bC32)}>${Math.round(c32)} px</td>
      <td>${m.step_median.toFixed(2)} / ${m.step_p90.toFixed(2)}</td>
      <td>${(m.fixation_rate * 100).toFixed(0)}%</td>
      <td>${(m.jump_rate * 100).toFixed(0)}%</td>
      <td>${(m.fovea_overlap_rate * 100).toFixed(0)}%</td>
      <td${cls(m.grid_cv, bCV)}>${m.grid_cv.toFixed(2)}</td>
    </tr>`;
  }).join("");

  document.getElementById("summaryTable").innerHTML = `
    <thead><tr>
      <th>ポリシー</th><th>系統</th>
      <th>1:1網羅 @16</th><th>1:1網羅 @64</th><th>1:1網羅 @128</th>
      <th>平均解像度 @32</th><th>最大死角 @32</th>
      <th>ステップ長 (中央/90%)</th><th>停留率 (&lt;0.08)</th><th>大跳躍率 (&gt;0.5)</th>
      <th>中心窩重複率</th><th>空間偏り CV</th>
    </tr></thead>
    <tbody>${rows}</tbody>
  `;
}

const slider = document.getElementById("stepSlider");
slider.max = String(CFG.steps);
slider.value = String(Math.min(32, CFG.steps));
const badge = document.getElementById("stepBadge");

function drawAllPlots() {
  const step = Number(slider.value);
  const maxCov = Math.ceil(Math.hypot(CFG.src_w, CFG.src_h) / 100) * 100;
  drawCurvePlot("plotFovea", "fovea_cov", 0, 0.7, v => Math.round(v * 100) + "%", step);
  drawCurvePlot("plotRes", "mean_res", 0, 1.0, v => v.toFixed(2), step);
  drawCurvePlot("plotCover", "covering_radius", 0, maxCov, v => String(Math.round(v)), step);
  drawHistPlot();
  drawScatterPlot();
}

function render(step) {
  badge.textContent = `t = ${step} / ${CFG.steps}`;
  drawTrajectories(step);
  drawAllPlots();
}

let playing = false, timer = null;
const btnPlay = document.getElementById("btnPlay");
btnPlay.addEventListener("click", () => {
  playing = !playing;
  btnPlay.textContent = playing ? "一時停止" : "再生";
  if (playing) {
    timer = setInterval(() => {
      let next = Number(slider.value) + 1;
      if (next > CFG.steps) next = 1;
      slider.value = String(next);
      render(next);
    }, 140);
  } else if (timer) {
    clearInterval(timer); timer = null;
  }
});
document.getElementById("btnReset").addEventListener("click", () => {
  slider.value = "1";
  render(1);
});
slider.addEventListener("input", () => render(Number(slider.value)));
for (const id of ["chkHeat", "chkDisks", "chkPath"]) {
  document.getElementById(id).addEventListener("change", () => drawTrajectories(Number(slider.value)));
}
window.addEventListener("resize", () => drawAllPlots());

buildTable();
render(Number(slider.value));
</script>
</body>
</html>
"""


def build_report_html(
    *,
    steps: int = 128,
    n_seeds: int = 32,
    cfg: CoverageConfig | None = None,
) -> str:
    """Evaluate all policies and render a self-contained HTML comparison report."""
    payload = evaluate_policy_suite(steps=steps, n_seeds=n_seeds, cfg=cfg)
    raw_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    # Escape closing script tag defensively.
    safe_json = raw_json.replace("</", "<\\/")
    return _HTML_TEMPLATE.replace("__PAYLOAD_JSON__", safe_json)


def _format_console_table(payload: dict[str, Any]) -> str:
    steps = int(payload["config"]["steps"])

    def idx(t: int) -> int:
        return min(t - 1, steps - 1)

    header = (
        f"{'policy':<18} {'fovea@16':>8} {'fovea@64':>8} {'fovea@128':>9} "
        f"{'res@32':>7} {'cov@32':>7} {'fix%':>6} {'jmp%':>6} {'ovlp%':>6} {'cv':>6}"
    )
    lines = [header, "-" * len(header)]
    for p in payload["policies"]:
        c = p["curves"]
        m = p["motion"]
        lines.append(
            f"{p['name']:<18} "
            f"{c['fovea_cov']['mean'][idx(16)] * 100:7.1f}% "
            f"{c['fovea_cov']['mean'][idx(64)] * 100:7.1f}% "
            f"{c['fovea_cov']['mean'][idx(128)] * 100:8.1f}% "
            f"{c['mean_res']['mean'][idx(32)]:7.3f} "
            f"{c['covering_radius']['mean'][idx(32)]:6.0f}px "
            f"{m['fixation_rate'] * 100:5.0f}% "
            f"{m['jump_rate'] * 100:5.0f}% "
            f"{m['fovea_overlap_rate'] * 100:5.0f}% "
            f"{m['grid_cv']:6.2f}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("exp/saccade/policy-viz.html"),
        help="Output HTML path.",
    )
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--seeds", type=int, default=32)
    args = parser.parse_args(argv)

    cfg = CoverageConfig()
    payload = evaluate_policy_suite(steps=args.steps, n_seeds=args.seeds, cfg=cfg)
    raw_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    html = _HTML_TEMPLATE.replace("__PAYLOAD_JSON__", raw_json.replace("</", "<\\/"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"Wrote {args.out} ({len(html):,} bytes)\n")
    print(_format_console_table(payload))


if __name__ == "__main__":
    main()
