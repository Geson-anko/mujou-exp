"""Build the standalone HTML report ``exp/saccade/report.html`` from ``runs/``."""

import argparse
import base64
import io
import json
import math
import statistics
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

POLICY_ORDER = ("uniform", "r2", "roomba", "fixation_saccade")

POLICY_COVERAGE: list[dict[str, Any]] = [
    {
        "policy": "uniform",
        "label": "uniform（一様ランダム）",
        "nature": "記憶なしのランダム跳躍",
        "cov": "8.8% / 30.8% / 52.1%",
        "res32": 0.643,
        "blind32": 200,
        "fix_rate": "1%",
        "jump_rate": "84%",
        "overlap": "2%",
        "cv": 0.34,
        "role": "偏りのない基準線",
    },
    {
        "policy": "r2",
        "label": "r2（準乱数 R2 列）",
        "nature": "偏りを抑えた均等跳躍",
        "cov": "9.2% / 35.1% / 64.6%",
        "res32": 0.721,
        "blind32": 146,
        "fix_rate": "0%",
        "jump_rate": "100%",
        "overlap": "0%",
        "cv": 0.15,
        "role": "空間網羅効率の上限対照",
    },
    {
        "policy": "roomba",
        "label": "roomba（ルンバ走行）",
        "nature": "等速直進＋壁反射の連続移動",
        "cov": "8.5% / 30.6% / 51.7%",
        "res32": 0.495,
        "blind32": 373,
        "fix_rate": "2%",
        "jump_rate": "0%",
        "overlap": "23%",
        "cv": 0.51,
        "role": "連続移動と視野重複による局所幾何学習",
    },
    {
        "policy": "fixation_saccade",
        "label": "fixation_saccade（停留＋サッカード）",
        "nature": "平均 4 ステップの停留＋大跳躍",
        "cov": "3.9% / 12.8% / 23.5%",
        "res32": 0.386,
        "blind32": 339,
        "fix_rate": "76%",
        "jump_rate": "20%",
        "overlap": "76%",
        "cv": 0.89,
        "role": "動画での時間変化と眼球運動の分離（想定本命）",
    },
]

_GPU_MICROBENCH: list[dict[str, Any]] = [
    {
        "label": "BP (compile=True)",
        "fps": 502.2,
        "note": "学習ループ単体スループット",
    },
    {
        "label": "5-node PC-ALM (compile=False)",
        "fps": 295.9,
        "note": "Triton スレッド競合回避のため非 compile",
    },
]


def _round_sig(val: Any, sig: int = 5) -> Any:
    """Round floats to ``sig`` significant figures for compact JSON embedding."""
    if isinstance(val, bool) or val is None:
        return val
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            return None
        if val == 0.0:
            return 0.0
        return float(f"{val:.{sig}g}")
    if isinstance(val, list):
        return [_round_sig(v, sig) for v in val]
    if isinstance(val, dict):
        return {str(k): _round_sig(v, sig) for k, v in val.items()}
    return val


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(dict(json.loads(line)))
    return out


def _encode_jpeg_uri(
    path: Path, *, max_width: int = 780, quality: int = 82
) -> str | None:
    """Encode a posthoc PNG as a compact base64 JPEG data URI."""
    if not path.exists():
        return None
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        if rgb.width > max_width:
            new_h = max(1, round(rgb.height * (max_width / rgb.width)))
            rgb = rgb.resize((max_width, new_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _read_run(run_dir: Path) -> dict[str, Any]:
    """Load config, eval trajectory, result, and posthoc metrics from a run dir."""
    cfg_path = run_dir / "config.yaml"
    cfg: dict[str, Any] = (
        dict(yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {})
        if cfg_path.exists()
        else {}
    )
    res = _read_json(run_dir / "result.json")
    code = _read_json(run_dir / "CODE.json")
    evals = _read_jsonl(run_dir / "evals.jsonl")
    ph_list = _read_jsonl(run_dir / "posthoc" / "evals.jsonl")
    data_cfg = dict(cfg.get("data", {}))
    model_cfg = dict(cfg.get("model", {}))
    optim_cfg = dict(cfg.get("optim", {}))
    measure_cfg = dict(cfg.get("measure", {}))

    last_eval = evals[-1] if evals else {}
    last_ph = ph_list[-1] if ph_list else {}
    timing = dict(dict(res.get("final", {})).get("timing", {}))

    return {
        "id": run_dir.name,
        "name": cfg.get("name", ""),
        "seed": cfg.get("seed", 0),
        "policy": data_cfg.get("policy", ""),
        "static_steps": data_cfg.get("static_steps", 1),
        "chunk_size": data_cfg.get("chunk_size", 16),
        "learner": model_cfg.get("learner", "bp"),
        "backbone": model_cfg.get("backbone", "mingru"),
        "use_pa": model_cfg.get("use_pa", True),
        "use_trace": model_cfg.get("use_trace", False),
        "compile_model": model_cfg.get("compile_model", True),
        "optim": optim_cfg.get("kind", "rmsprop"),
        "tau": optim_cfg.get("tau", 1e5),
        "duration": measure_cfg.get("duration", res.get("t_end")),
        "t_end": res.get("t_end"),
        "status": res.get("status", "unknown"),
        "fps": timing.get("fps"),
        "snap": str(code.get("snap", ""))[:12],
        "mujou_sha": str(code.get("mujou_base", ""))[:12],
        "traj": [
            {
                "t": row.get("t"),
                "val_rel": row.get("val_rel"),
                "pa_val_rel": row.get("pa_val_rel"),
                "wm_rank": row.get("wm_rank"),
                "pure_spatial": row.get("pure_spatial_val_rel"),
                "pure_temp_own": row.get("pure_temporal_own_val_rel"),
                "pure_temp_fix": row.get("pure_temporal_fixed_val_rel"),
                "simultaneous": row.get("simultaneous_val_rel"),
            }
            for row in evals
        ],
        "last": last_eval,
        "posthoc": last_ph,
    }


def _iter_runs(batch_dir: Path) -> list[dict[str, Any]]:
    if not batch_dir.exists():
        return []
    runs: list[dict[str, Any]] = []
    for d in sorted(batch_dir.iterdir()):
        if d.is_dir() and (d / "config.yaml").exists():
            runs.append(_read_run(d))
    return runs


def _classify_s1_arm(r: dict[str, Any]) -> str:
    if r.get("backbone") == "window_vit":
        return "window_vit"
    if not r.get("use_pa", True):
        return "no_pa"
    if r.get("optim") == "adamw":
        return "adamw"
    return str(r.get("policy", ""))


def _classify_equiv_arm(r: dict[str, Any]) -> str:
    if r.get("use_trace"):
        return f"trace_{r.get('policy', '')}"
    c = r.get("chunk_size")
    if c == 1:
        return "b1"
    if c == 10:
        return "c10"
    return str(r.get("name", r.get("id", "")))


def _s2_seed_summary(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate 3-seed S2 runs at 48,000 s into mean and sample std."""
    metrics = (
        ("val_rel", "last", "val_rel"),
        ("pure_spatial", "last", "pure_spatial_val_rel"),
        ("pure_temp_own", "last", "pure_temporal_own_val_rel"),
        ("pure_temp_fix", "last", "pure_temporal_fixed_val_rel"),
        ("simultaneous", "last", "simultaneous_val_rel"),
        ("val_rel_near", "last", "val_rel_near"),
        ("val_rel_far", "last", "val_rel_far"),
        ("pa_val_rel", "last", "pa_val_rel"),
        ("wm_rank", "last", "wm_rank"),
        ("ref_fixed", "posthoc", "ref_fixed_val_rel"),
        ("fixed", "posthoc", "fixed_val_rel"),
        ("glimpse", "posthoc", "glimpse_val_rel"),
        ("scene_rel", "posthoc", "scene_val_rel"),
    )
    out: list[dict[str, Any]] = []
    for pol in POLICY_ORDER:
        sub = sorted(
            (r for r in runs if r.get("policy") == pol),
            key=lambda x: int(x.get("seed", 0)),
        )
        if not sub:
            continue
        row: dict[str, Any] = {"policy": pol, "n": len(sub), "stats": {}}
        for alias, src, key in metrics:
            vals = [
                float(r[src][key])
                for r in sub
                if isinstance(r.get(src), dict) and r[src].get(key) is not None
            ]
            if vals:
                mean_v = statistics.mean(vals)
                std_v = statistics.stdev(vals) if len(vals) > 1 else 0.0
                row["stats"][alias] = {
                    "mean": _round_sig(mean_v, 5),
                    "std": _round_sig(std_v, 4),
                    "vals": [_round_sig(v, 5) for v in vals],
                }
        out.append(row)
    return out


def _detect_mujou_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "submodule", "status", "mujou"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            return out.lstrip("+- ").split()[0]
    except OSError, subprocess.SubprocessError:
        pass
    return "2590bc13b5e6be91edb2d99b4abff037562a4ad3"


def extract_report_data(
    runs_dir: Path,
    *,
    bench_io_path: Path | None = None,
    mujou_sha: str | None = None,
) -> dict[str, Any]:
    """Extract all Stage 0-3 data and compact reconstruction images from ``runs_dir``."""
    io_path = (
        bench_io_path
        if bench_io_path is not None
        else runs_dir / "saccade_bench_io.json"
    )
    io_raw = _read_json(io_path)
    io_results = _round_sig(io_raw.get("results", []))

    canary = _iter_runs(runs_dir / "saccade-canary-v1")
    s1_runs = _iter_runs(runs_dir / "saccade-s1-v1")
    for r in s1_runs:
        r["arm"] = _classify_s1_arm(r)

    s2_1loop_runs = (
        _iter_runs(runs_dir / "saccade-s2-v1")
        + _iter_runs(runs_dir / "saccade-s2-seeds-v1")
        + _iter_runs(runs_dir / "saccade-s2-seeds2-v1")
    )
    s2_summary = _s2_seed_summary(s2_1loop_runs)
    s2_3loop = _iter_runs(runs_dir / "saccade-s2-3loop-v1")
    s2_equiv = _iter_runs(runs_dir / "saccade-s2-equiv-v1")
    for r in s2_equiv:
        r["arm"] = _classify_equiv_arm(r)
    s3_runs = _iter_runs(runs_dir / "saccade-s3-v1")

    # Embed compact JPEGs of representative posthoc reconstructions.
    images: dict[str, str] = {}
    s1_by_arm = {r["arm"]: r["id"] for r in s1_runs}
    for arm, kind in (
        ("uniform", "glimpse"),
        ("no_pa", "glimpse"),
        ("uniform", "scene"),
        ("r2", "scene"),
        ("roomba", "scene"),
        ("fixation_saccade", "scene"),
    ):
        rid = s1_by_arm.get(arm)
        if rid:
            uri = _encode_jpeg_uri(
                runs_dir
                / "saccade-s1-v1"
                / rid
                / "posthoc"
                / "32000.0"
                / f"{kind}_recon.png"
            )
            if uri:
                images[f"s1_{arm}_{kind}"] = uri

    for r in s2_3loop:
        pol = r["policy"]
        for kind in ("glimpse", "scene"):
            uri = _encode_jpeg_uri(
                runs_dir
                / "saccade-s2-3loop-v1"
                / r["id"]
                / "posthoc"
                / "144000.0"
                / f"{kind}_recon.png"
            )
            if uri:
                images[f"s2_3loop_{pol}_{kind}"] = uri

    s2_s0_by_pol = {
        r["policy"]: r["id"] for r in s2_1loop_runs if int(r.get("seed", 0)) == 0
    }
    for r in s3_runs:
        pol = r["policy"]
        uri = _encode_jpeg_uri(
            runs_dir
            / "saccade-s3-v1"
            / r["id"]
            / "posthoc"
            / "48000.0"
            / "scene_recon.png"
        )
        if uri:
            images[f"s3_pc_{pol}_scene"] = uri
        bp_id = s2_s0_by_pol.get(pol)
        if bp_id:
            bp_uri = _encode_jpeg_uri(
                runs_dir
                / "saccade-s2-v1"
                / bp_id
                / "posthoc"
                / "48000.0"
                / "scene_recon.png"
            )
            if bp_uri:
                images[f"s2_bp_{pol}_scene"] = bp_uri

    return {
        "meta": {
            "branch": "exp/2026-12-06/saccade-policies",
            "dataset": "saccade-8e9f6cec8b42",
            "mujou_sha": mujou_sha or _detect_mujou_sha(),
        },
        "policies": POLICY_COVERAGE,
        "s0": {
            "io": io_results,
            "gpu_microbench": _GPU_MICROBENCH,
            "canary": _round_sig(canary[0]) if canary else None,
        },
        "s1": _round_sig(s1_runs),
        "s2_1loop": _round_sig(s2_1loop_runs),
        "s2_summary": s2_summary,
        "s2_3loop": _round_sig(s2_3loop),
        "s2_equiv": _round_sig(s2_equiv),
        "s3": _round_sig(s3_runs),
        "img": images,
    }


_HTML_HEAD = """<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>saccade 実験報告</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Zen+Kaku+Gothic+New:wght@400;500;700;900&display=swap">
<style>
/* Layout: reading column ~46rem; figures widen to 60rem. */
:root {
  --bg: #f3f5f8;
  --panel: #ffffff;
  --ink: #13171e;
  --ink-2: #4b5462;
  --ink-3: #6f7886;
  --rule: #d7dce4;
  --grid: #e6e9ee;
  --accent: #2a78d6;
  --shade: rgba(42, 120, 214, 0.07);
  --n-in: #eef1f5;
  --n-vae: #e3eefb;
  --n-pa: #e2f4ec;
  --n-wm: #fbeedd;
  --n-pred: #f2eafa;
  --s1: #2a78d6;
  --s2: #eb6834;
  --s3: #1baf7a;
  --s4: #6250d6;
  --neutral: #8d96a3;
  --good: #0a7d0a;
  --bad: #c03434;
  --warn: #9a6400;
  --good-bg: #e3f3e3;
  --bad-bg: #fbe5e5;
  --warn-bg: #fbf0d9;
  --font-display: "Zen Kaku Gothic New", "Hiragino Sans", "Noto Sans JP", sans-serif;
  --font-body: "Zen Kaku Gothic New", "Hiragino Sans", "Noto Sans JP", "Yu Gothic", sans-serif;
  --font-mono: "IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #111418; --panel: #181c22; --ink: #e8ebef; --ink-2: #b3bac5; --ink-3: #8b94a1;
    --rule: #2b313a; --grid: #232830; --accent: #3987e5; --shade: rgba(57, 135, 229, 0.12);
    --n-in: #20252c; --n-vae: #1b2a3d; --n-pa: #17332a; --n-wm: #3a2c18; --n-pred: #2c213d;
    --s1: #3987e5; --s2: #eb6834; --s3: #199e70; --s4: #8a7cf0; --neutral: #6c7582;
    --good: #4cc24c; --bad: #ec6b6b; --warn: #e0a23a;
    --good-bg: #16301a; --bad-bg: #3a1c1c; --warn-bg: #3a2c12;
    color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --bg: #111418; --panel: #181c22; --ink: #e8ebef; --ink-2: #b3bac5; --ink-3: #8b94a1;
  --rule: #2b313a; --grid: #232830; --accent: #3987e5; --shade: rgba(57, 135, 229, 0.12);
  --n-in: #20252c; --n-vae: #1b2a3d; --n-pa: #17332a; --n-wm: #3a2c18; --n-pred: #2c213d;
  --s1: #3987e5; --s2: #eb6834; --s3: #199e70; --s4: #8a7cf0; --neutral: #6c7582;
  --good: #4cc24c; --bad: #ec6b6b; --warn: #e0a23a;
  --good-bg: #16301a; --bad-bg: #3a1c1c; --warn-bg: #3a2c12;
  color-scheme: dark;
}
* { box-sizing: border-box; }
body {
  background: var(--bg); color: var(--ink);
  font-family: var(--font-body); font-size: 16px; line-height: 1.85;
  padding-left: max(16px, env(safe-area-inset-left, 0px));
  padding-right: max(16px, env(safe-area-inset-right, 0px));
  padding-block: 0 72px; margin: 0;
  -webkit-font-smoothing: antialiased;
}
main { max-width: 60rem; margin: 0 auto; display: flex; flex-direction: column; gap: 60px; }
h1, h2, h3 { font-family: var(--font-display); text-wrap: balance; line-height: 1.35; margin: 0; }
h1 { font-weight: 900; font-size: clamp(1.8rem, 4.5vw, 2.6rem); letter-spacing: 0.01em; }
h2 { font-weight: 900; font-size: 1.5rem; }
h3 { font-weight: 700; font-size: 1.08rem; }
p { margin: 0; }
code, .mono { font-family: var(--font-mono); font-size: 0.86em; }
code { background: var(--grid); padding: 0.05em 0.35em; border-radius: 3px; }
.num { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
section { display: flex; flex-direction: column; gap: 18px; }
.eyebrow { font-family: var(--font-mono); font-size: 0.78rem; letter-spacing: 0.08em; color: var(--ink-3); text-transform: uppercase; }
.sec-head { display: flex; flex-direction: column; gap: 6px; border-top: 2px solid var(--ink); padding-top: 14px; }
.prose { display: flex; flex-direction: column; gap: 12px; max-width: 46rem; }
.prose ul, .prose ol { margin: 0; padding-left: 1.3em; display: flex; flex-direction: column; gap: 6px; }
.muted { color: var(--ink-2); }
.small { font-size: 0.88rem; }

header.hero { padding-top: 44px; display: flex; flex-direction: column; gap: 16px; }
.hero-top { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }
.theme-btn {
  font: inherit; font-family: var(--font-mono); font-size: 0.78rem;
  background: var(--panel); color: var(--ink-2); border: 1px solid var(--rule);
  border-radius: 999px; padding: 4px 12px; cursor: pointer;
}
.theme-btn:hover { border-color: var(--accent); color: var(--ink); }
.hero .lead { font-size: 1.08rem; max-width: 46rem; color: var(--ink-2); }
.meta { display: flex; flex-wrap: wrap; gap: 6px 20px; font-family: var(--font-mono); font-size: 0.8rem; color: var(--ink-3); }
.meta span b { color: var(--ink-2); font-weight: 500; }
nav.toc { display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 0.9rem; }
nav.toc a { color: var(--accent); text-decoration: none; }
nav.toc a:hover, nav.toc a:focus-visible { text-decoration: underline; }

.findings { display: grid; grid-template-columns: repeat(auto-fit, minmax(15.5rem, 1fr)); gap: 14px; }
.finding { background: var(--panel); border: 1px solid var(--rule); border-radius: 6px; padding: 18px 20px; display: flex; flex-direction: column; gap: 8px; min-width: 0; }
.finding .k { font-family: var(--font-mono); font-size: 0.75rem; color: var(--ink-3); letter-spacing: 0.06em; }

.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(14rem, 1fr)); gap: 14px; }
.tile { background: var(--panel); border: 1px solid var(--rule); border-radius: 6px; padding: 16px 18px; display: flex; flex-direction: column; gap: 4px; }
.tile .big { font-family: var(--font-mono); font-size: 1.65rem; font-weight: 500; font-variant-numeric: tabular-nums; }
.tile .sub { font-size: 0.84rem; color: var(--ink-2); }

figure { margin: 0; display: flex; flex-direction: column; gap: 10px; min-width: 0; }
figcaption { font-size: 0.86rem; color: var(--ink-2); line-height: 1.7; max-width: 46rem; }
.fig-title { font-weight: 700; font-size: 0.96rem; }
.chart { width: 100%; overflow-x: auto; }
.chart svg { display: block; width: 100%; height: auto; overflow: visible; }
.chart text { font-family: var(--font-mono); fill: var(--ink-2); }
.chart text.lbl { fill: var(--ink-3); font-family: var(--font-body); }
.legend { display: flex; flex-wrap: wrap; gap: 4px 16px; font-size: 0.82rem; color: var(--ink-2); margin-bottom: 4px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.legend svg { width: 22px; height: 10px; flex: none; overflow: visible; }
.duo { display: grid; grid-template-columns: repeat(auto-fit, minmax(18rem, 1fr)); gap: 22px; }
.duo > * { min-width: 0; }

ol.timeline { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; max-width: 46rem; }
ol.timeline li { display: grid; grid-template-columns: 7rem 1fr; gap: 14px; padding: 12px 0; border-top: 1px solid var(--rule); }
ol.timeline li:last-child { border-bottom: 1px solid var(--rule); }
ol.timeline .when { font-family: var(--font-mono); font-size: 0.82rem; color: var(--ink-3); padding-top: 3px; }

.tablewrap { overflow-x: auto; }
table { border-collapse: collapse; border-top: 1px solid var(--rule); font-size: 0.86rem; width: 100%; }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--rule); vertical-align: top; }
th + th, td + td { border-left: 1px solid var(--rule); }
th { font-weight: 700; color: var(--ink-2); font-size: 0.79rem; }
td.num, th.num { text-align: right; font-family: var(--font-mono); font-variant-numeric: tabular-nums; white-space: nowrap; }
.chip { display: inline-block; font-size: 0.77rem; font-weight: 700; padding: 1px 8px; border-radius: 999px; white-space: nowrap; }
.chip.ok { background: var(--good-bg); color: var(--good); }
.chip.ng { background: var(--bad-bg); color: var(--bad); }
.chip.mid { background: var(--warn-bg); color: var(--warn); }

.dots { overflow-x: auto; display: flex; flex-direction: column; }
.dots .row { display: grid; gap: 10px; align-items: center; min-height: 32px; border-bottom: 1px solid var(--grid); min-width: 40rem; }
.dots .row.head { border-bottom: 1px solid var(--rule); min-height: 0; padding-bottom: 6px; align-items: end; }
.dots .row.group { border-bottom: none; padding-top: 12px; min-height: 0; }
.dots .group span { font-family: var(--font-mono); font-size: 0.75rem; font-weight: 700; letter-spacing: 0.04em; }
.dots .name { font-size: 0.82rem; line-height: 1.35; min-width: 0; }
.dots .axis { position: relative; height: 34px; font-family: var(--font-mono); font-size: 0.7rem; color: var(--ink-3); margin: 0 12px; }
.dots .axis::before { content: ""; position: absolute; left: -8px; top: -6px; bottom: -7px; border-left: 1px solid var(--rule); }
.dots .axis span { position: absolute; bottom: 0; transform: translateX(-50%); white-space: nowrap; }
.dots .axis .t { bottom: 16px; font-family: var(--font-body); font-size: 0.78rem; color: var(--ink-2); font-weight: 700; transform: none; left: 0; }
.dots .track { position: relative; height: 26px; margin: 0 12px; }
.dots .track::before { content: ""; position: absolute; left: -8px; top: -3px; bottom: -3px; border-left: 1px solid var(--rule); }
.dots .track .ref { position: absolute; top: 2px; bottom: 2px; border-left: 1px dashed var(--ink-3); }
.dots .dot { position: absolute; top: 50%; width: 11px; height: 11px; margin: -5.5px 0 0 -5.5px; border-radius: 50%; background: var(--c); border: 2px solid var(--c); cursor: default; }

dl.terms { display: grid; grid-template-columns: minmax(8rem, 11rem) 1fr; gap: 10px 18px; margin: 0; max-width: 46rem; }
dl.terms dt { font-family: var(--font-mono); font-size: 0.84rem; font-weight: 500; padding-top: 2px; }
dl.terms dd { margin: 0; min-width: 0; }

.diagram { overflow-x: auto; }
.diagram svg { display: block; width: 100%; height: auto; max-width: 56rem; min-width: 560px; }
.diagram text { font-family: var(--font-body); fill: var(--ink); }
.diagram text.m { font-family: var(--font-mono); fill: var(--ink-3); }

.recon { display: grid; grid-template-columns: 7.5rem 1fr; gap: 10px; align-items: stretch; }
.recon .rows { display: grid; font-size: 0.78rem; color: var(--ink-2); line-height: 1.35; }
.recon .rows span { display: flex; align-items: center; border-top: 1px solid var(--rule); padding: 4px 0; }
.recon .rows span:first-child { border-top: none; }
.recon img { width: 100%; height: auto; display: block; border-radius: 4px; border: 1px solid var(--rule); }

.seg { display: flex; flex-wrap: wrap; gap: 6px; }
.seg button { font: inherit; font-size: 0.82rem; background: var(--panel); color: var(--ink-2); border: 1px solid var(--rule); border-radius: 999px; padding: 3px 12px; cursor: pointer; }
.seg button[aria-pressed="true"] { background: var(--accent); border-color: var(--accent); color: #fff; }
.seg button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

#tip { position: fixed; pointer-events: none; z-index: 20; background: var(--panel); color: var(--ink); border: 1px solid var(--rule); border-radius: 4px; padding: 6px 9px; font-family: var(--font-mono); font-size: 0.74rem; line-height: 1.55; box-shadow: 0 4px 14px rgba(0,0,0,0.12); max-width: 18rem; }
pre.cmd { background: var(--panel); border: 1px solid var(--rule); border-radius: 6px; padding: 12px 14px; overflow-x: auto; font-family: var(--font-mono); font-size: 0.8rem; line-height: 1.7; margin: 0; }
details.full summary { cursor: pointer; color: var(--accent); font-size: 0.9rem; }
@media (max-width: 560px) {
  ol.timeline li { grid-template-columns: 1fr; gap: 2px; }
  dl.terms { grid-template-columns: 1fr; gap: 2px 0; }
  dl.terms dd { margin-bottom: 10px; }
  .recon { grid-template-columns: 5rem 1fr; gap: 6px; }
  .recon .rows { font-size: 0.68rem; }
  .chart svg { min-width: 520px; }
}
</style>
</head>
<body>
<main>
<header class="hero">
  <div class="hero-top">
    <div class="eyebrow">mujou-exp · exp/saccade · 2026-12-06</div>
    <button type="button" class="theme-btn" id="theme-toggle">テーマ切替</button>
  </div>
  <h1>小さな中心窩だけを見て、3 段のローカル学習で世界モデルを作れるか</h1>
  <p class="lead">854×480 の映像から 128×128 の中心窩観測だけを受け取り、4 種類の走査ポリシーで静止画（S1）と連続動画（S2・S3）を学習しました。BP による 3 周連続学習の結果と、ノード間で誤差逆伝播を使わない 3 段・5 ノード局所 PC-ALM（S3）と BP の比較を報告します。</p>
  <div class="meta">
    <span><b>学習則</b> BP / 5 ノード局所 PC-ALM</span>
    <span><b>mujou</b> <span id="m-sha">2590bc13</span></span>
    <span><b>データ</b> saccade-8e9f6cec8b42（854×480, 10 fps）</span>
    <span><b>計算</b> RTX 4090 / 4060 / 5070 Ti</span>
  </div>
  <nav class="toc" aria-label="目次">
    <a href="#findings">分かったこと</a>
    <a href="#setup">実験の仕組み</a>
    <a href="#policies">4 つの走査ポリシー</a>
    <a href="#path">進め方</a>
    <a href="#s0">Stage 0 供給と速度</a>
    <a href="#s1">Stage 1 静止フレーム</a>
    <a href="#s2-seeds">Stage 2a 3 seed 再現</a>
    <a href="#s2-3loop">Stage 2b 3 周連続学習</a>
    <a href="#s2-equiv">Stage 2c チャンクと Trace</a>
    <a href="#s3">Stage 3 5 ノード PC-ALM</a>
    <a href="#verdict">仮説の判定</a>
    <a href="#next">残る課題</a>
    <a href="#repro">再現</a>
  </nav>
</header>

<section id="findings" aria-labelledby="h-findings">
  <div class="sec-head"><div class="eyebrow">結論</div><h2 id="h-findings">分かったこと</h2></div>
  <div class="findings">
    <article class="finding">
      <div class="k">Stage 1 · H1 棄却 / H4 支持</div>
      <h3>静止画でも PA は効くが、均等走査は最良ではない</h3>
      <p>第 2 段 PA を外した <code>no_pa</code> では <code>val_rel</code> が 0.9442 に悪化し、文字の復元も崩れました（H4 支持）。一方、網羅効率が最大の <code>r2</code>（0.8924）は <code>fixation_saccade</code>（0.8524）より悪く、H1 は棄却されました。</p>
    </article>
    <article class="finding">
      <div class="k">Stage 2 · 3 周（144,000 s）· H2 / H3 棄却</div>
      <h3>連続動画では一様ランダムが 3 軸すべてで首位</h3>
      <p>3 周学習すると、<code>uniform</code>（0.6937）が純空間・純時間・同時の 3 軸すべてで首位になりました。<code>fixation_saccade</code>（0.7557）は時間軸でも及ばず H2 は棄却され、近傍予測 <code>val_rel_near</code>（<code>uniform</code>）と共有クエリ <code>ref_fixed_val_rel</code>（<code>r2</code>・<code>uniform</code>）のいずれでも <code>roomba</code> を上回り H3 も棄却されました。</p>
    </article>
    <article class="finding">
      <div class="k">Stage 2 · チャンク長・MinGRUTrace</div>
      <h3>c = 10 は L = 16 と揃うが、L = 1 と Trace は伸びない</h3>
      <p>48,000 秒時点で <code>c = 10</code>（0.8045）は <code>L = 16</code>（0.7942）に近い値になりました。一方、24,000 秒時点の <code>L = 1</code>（<code>B = 1</code>: 0.9994、<code>MinGRUTrace</code>: 1.0107）では未来クエリがすべて勾配遮断された過去状態を参照するため、世界モデルに未来誤差が届かず約 1.0 にとどまりました。</p>
    </article>
    <article class="finding">
      <div class="k">Stage 3 · H5 支持</div>
      <h3>5 ノード局所 PC-ALM は BP と差 0.001 未満で一致</h3>
      <p><code>uniform</code>（0.7946 vs 0.7942）、<code>r2</code>（0.7950 vs 0.7959）、<code>fixation_saccade</code>（0.8298 vs 0.8298）の 3 ポリシーとも、48,000 秒終了時の差が 0.001 未満でした。この差は目標の 0.05 よりはるかに小さく、全段で表現崩壊を起こさずに学習を終えました。</p>
    </article>
  </div>
</section>

<section id="setup" aria-labelledby="h-setup">
  <div class="sec-head"><div class="eyebrow">構成</div><h2 id="h-setup">実験の仕組み</h2></div>
  <div class="prose">
    <p>854×480 の映像から 1 ステップ（0.1 秒）につき 1 枚だけ、128×128 の中心窩画像 <code>o_t</code> を切り出します。中心の半径 28 画素は 1:1 の解像度を保ち、外側 480 画素までを指数関数で圧縮します。モデルは 3 段・5 ノードで構成され、段の間（1→2、2→3）は勾配を遮断します。</p>
  </div>
  <div class="diagram">
    <svg viewBox="0 0 880 230" role="img" aria-label="3 段 5 ノード PC-ALM の構成図">
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="var(--ink-2)"/></marker>
        <marker id="arr-rev" viewBox="0 0 10 10" refX="1" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M10,0 L0,5 L10,10 z" fill="var(--accent)"/></marker>
      </defs>
      <g class="nodes"></g>
    </svg>
  </div>
  <div class="prose"><h3>指標の読み方（held-out Zurich で評価）</h3></div>
  <dl class="terms">
    <dt><code>val_rel</code></dt>
    <dd>世界モデルの予測器 <code>ActionPredictor</code> が PA 空間で予測した誤差を、定数予測の分散で割った値です。<b>小さいほど良く</b>、1.0 未満なら定数予測より優れています。</dd>
    <dt><code>pa_val_rel</code></dt>
    <dd>第 2 段 PA が空間マスク領域を補完した誤差の比です。<b>1.0 未満</b>で第 2 段の特徴抽出が健全に働いています。</dd>
    <dt><code>ref_fixed_val_rel</code></dt>
    <dd>各モデルの予測器出力 <code>Ê_q</code> を、全腕共通で凍結した参照 VAE の潜在 <code>y_q</code> へ線形射影したときの予測誤差比です。<b>小さいほど良く</b>、第 2 段表現の違いを除いて比較できます。</dd>
    <dt><code>glimpse_val_rel</code></dt>
    <dd>第 2 段出力 <code>E_t</code> から元の 128×128 中心窩画像を復元する事後デコーダの誤差比です。<b>小さいほど良い</b>値です。</dd>
    <dt><code>scene_val_rel</code></dt>
    <dd>世界モデルの状態 <code>b_t</code> だけから 854×480 全体の縮小画像を復元する事後デコーダの誤差比です。<b>1.0 未満</b>が目標です。</dd>
    <dt><code>wm_rank</code> / <code>used</code></dt>
    <dd><code>wm_rank</code> は状態 <code>b_t</code> の実効次元数（<b>1 より大きい</b>と崩壊なし）、<code>used</code> は第 1 段 VAE の有効チャネル数（最大 8）です。</dd>
  </dl>
</section>

<section id="policies" aria-labelledby="h-policies">
  <div class="sec-head"><div class="eyebrow">入力と方策</div><h2 id="h-policies">比較した 4 つの走査ポリシー</h2></div>
  <div class="prose">
    <p>画像の中身を見ずに注視点 <code>a_t = (x_t, y_t)</code> を動かす外生ポリシー 8 種のうち、動きの性質が直交する 4 つを選びました（詳細は <a href="policy-viz.html">policy-viz.html</a>）。</p>
  </div>
  <div class="tablewrap"><table id="t-policies"></table></div>
</section>

<section id="path" aria-labelledby="h-path">
  <div class="sec-head"><div class="eyebrow">実験の順序</div><h2 id="h-path">進め方</h2></div>
  <ol class="timeline">
    <li><div class="when">Stage 0</div><div>480p I/O ベンチ（Mode A/B/C）、GPU 速度計測、Canary（320 秒）で実行環境とフリースレッド（GIL 無効）の動作を確認しました。</div></li>
    <li><div class="when">Stage 1</div><div>1 フレームを <code>K = 32</code> ステップ止めて走査し、4 ポリシーと 3 対照（<code>window_vit</code>・<code>no_pa</code>・<code>adamw</code>）の計 7 本を 32,000 秒学習しました。</div></li>
    <li><div class="when">Stage 2</div><div>10 fps の連続動画を使い、1 周（48,000 秒）× 3 seed、3 周（144,000 秒）× seed 0、さらに <code>c = 10</code>・<code>B = 1</code>・<code>MinGRUTrace</code> を実行しました。</div></li>
    <li><div class="when">Stage 3</div><div><code>uniform</code>・<code>r2</code>・<code>fixation_saccade</code> の 3 ポリシーを 5 ノード局所 PC-ALM で 48,000 秒学習し、同じ seed 0 の BP と比べました。</div></li>
  </ol>
</section>

<section id="s0" aria-labelledby="h-s0">
  <div class="sec-head"><div class="eyebrow">Stage 0</div><h2 id="h-s0">480p 供給方式の選定と GPU スループット</h2></div>
  <div class="prose">
    <p>Walking Tours 全 10 本（計 518,346 フレーム）を 854×480・10 fps に統一した際の供給速度を、<code>std-00</code> で計測しました。JpegPack（Mode C）は最速ですが、<code>torchvision.io.decode_jpeg</code> が Python 3.14t で GIL を再有効化するため除外しました。すべてのゲートを通過した <b>Mode B（事前トランスコード H.264, 28.41 GB）</b>を採用しました。</p>
  </div>
  <div class="tablewrap"><table id="t-io"></table></div>
  <div class="tiles" id="s0-tiles"></div>
</section>

<section id="s1" aria-labelledby="h-s1">
  <div class="sec-head"><div class="eyebrow">Stage 1 · K = 32 静止フレーム</div><h2 id="h-s1">静止場面で空間統合と PA の効果を確かめる</h2></div>
  <div class="prose">
    <p><b>問い</b>　時間変化を止めた静止フレーム（32 ステップ保持）では、空間網羅効率の高い <code>r2</code> が最も良いか。また、第 2 段 PA（<code>no_pa</code> との差）や主軸 <code>minGRU</code>（<code>window_vit</code> との差）、<code>RMSProp</code>（<code>adamw</code> との差）はどう効くか。</p>
    <p><b>条件</b>　4 ポリシー＋対照 3 本の計 7 本（seed 0, 32,000 秒 = 20,000 ステップ）。held-out <code>Zurich</code> の 64 場面・各 16 クエリで評価しました。</p>
  </div>
  <figure>
    <div class="fig-title">Stage 1 文脈ステップ数ごとの予測誤差（val_rel_t1 〜 t32、t = 32,000 秒）</div>
    <div class="chart" id="c-s1-ctx"></div>
    <figcaption>各折れ線は 32,000 秒終了時の held-out Zurich 評価です。値が小さいほど良く、破線（1.0）が定数予測です。横軸は 1 場面で見たステップ数 <i>t</i> です。<code>fixation_saccade</code> のみ緩やかに低下し、他はほぼ平坦です。</figcaption>
  </figure>
  <div class="tablewrap"><table id="t-s1"></table></div>
  <figure>
    <div class="fig-title">Stage 1 事後デコーダによる復元画像（32,000 秒）</div>
    <div class="seg" id="s1-img-ctrl" role="group" aria-label="Stage 1 画像選択">
      <button type="button" data-key="s1_uniform_glimpse" aria-pressed="true">中心窩復元: uniform（PA あり）</button>
      <button type="button" data-key="s1_no_pa_glimpse" aria-pressed="false">中心窩復元: no_pa（PA なし）</button>
      <button type="button" data-key="s1_uniform_scene" aria-pressed="false">全画面復元: uniform</button>
      <button type="button" data-key="s1_r2_scene" aria-pressed="false">全画面復元: r2</button>
      <button type="button" data-key="s1_roomba_scene" aria-pressed="false">全画面復元: roomba</button>
      <button type="button" data-key="s1_fixation_saccade_scene" aria-pressed="false">全画面復元: fixation_saccade</button>
    </div>
    <div class="recon" id="s1-recon"></div>
    <figcaption id="s1-recon-cap"></figcaption>
  </figure>
  <div class="prose">
    <p><b>図と表から読めること</b></p>
    <ul>
      <li><b>H1 は棄却されました。</b><code>val_rel</code> は <code>fixation_saccade</code>（0.8524）&lt; <code>roomba</code>（0.8677）&lt; <code>uniform</code>（0.8861）&lt; <code>r2</code>（0.8924）となり、<code>r2</code> が最下位でした。</li>
      <li><b>H4 は支持されました。</b><code>no_pa</code> では <code>uniform</code> に比べ、<code>val_rel</code>（0.9442 vs 0.8861）、<code>glimpse_val_rel</code>（0.1263 vs 0.0694）、<code>wm_rank</code>（3.82 vs 8.08）のすべてが悪化し、復元画像でも文字が崩れます。</li>
      <li><b>主軸 <code>minGRU</code> は <code>window_vit</code> より優れていました。</b><code>val_rel</code>（0.8861 vs 0.8982）と <code>scene_val_rel</code>（1.1331 vs 1.2746）の両方で上回っています。</li>
    </ul>
  </div>
</section>

<section id="s2-seeds" aria-labelledby="h-s2-seeds">
  <div class="sec-head"><div class="eyebrow">Stage 2a · 1 周（48,000 s）× 3 seed</div><h2 id="h-s2-seeds">連続動画での seed 間の再現性</h2></div>
  <div class="prose">
    <p><b>問い</b>　10 fps の連続動画を 1 周（48,000 秒）学んだとき、4 ポリシーの順位は 3 つの乱数 seed（0, 1, 2）で再現するか。</p>
  </div>
  <figure>
    <div class="fig-title">48,000 秒時点の指標分布（全 12 本、seed ごとの点）</div>
    <div class="dots" id="c-s2-dots"></div>
    <figcaption>点 1 つが run 1 本（seed 0, 1, 2）です。左にあるほど誤差が小さく、良い結果を示します。破線は定数予測 1.0 です。点に触れると数値が出ます。</figcaption>
  </figure>
  <div class="tablewrap"><table id="t-s2-summary"></table></div>
  <details class="full">
    <summary>全 12 本の個別 seed 数値を開く</summary>
    <div class="tablewrap" style="margin-top:10px;"><table id="t-s2-all"></table></div>
  </details>
  <div class="prose">
    <p><b>図と表から読めること</b></p>
    <ul>
      <li>1 周時点の <code>val_rel</code> は <code>r2</code>（0.7894 ± 0.0058）と <code>uniform</code>（0.7943 ± 0.0049）が近い値となり、<code>roomba</code>（0.8032 ± 0.0081）、<code>fixation_saccade</code>（0.8177 ± 0.0119）が続きます。</li>
      <li>固定ターゲット <code>ref_fixed_val_rel</code> は <code>r2</code>（0.8571 ± 0.0021）と <code>uniform</code>（0.8619 ± 0.0090）が小さく、<code>roomba</code>（0.8701 ± 0.0043）を上回りました。</li>
      <li>大域復元 <code>scene_val_rel</code> は <code>r2</code>（1.1007 ± 0.0148）が最小ですが、全 12 本が 1.0 を超えています。</li>
    </ul>
  </div>
</section>

<section id="s2-3loop" aria-labelledby="h-s2-3loop">
  <div class="sec-head"><div class="eyebrow">Stage 2b · 3 周（144,000 s = 1.44 τ）</div><h2 id="h-s2-3loop">3 周連続学習と 3 軸分解評価</h2></div>
  <div class="prose">
    <p><b>問い</b>　時定数 <code>τ = 100,000 s</code> を超える 3 周（144,000 秒）まで学び続けたとき、各ポリシーの純空間・純時間・同時予測はどう分かれるか。</p>
  </div>
  <div class="duo">
    <figure>
      <div class="fig-title">Stage 2 3 周の <code>val_rel</code> 推移</div>
      <div class="chart" id="c-s2-3loop-val"></div>
      <figcaption>14,400 秒〜144,000 秒（seed 0）。1 周目（48,000 秒）以降、<code>uniform</code> が他ポリシーを引き離します。</figcaption>
    </figure>
    <figure>
      <div class="fig-title">Stage 2 3 周の <code>pa_val_rel</code> 推移</div>
      <div class="chart" id="c-s2-3loop-pa"></div>
      <figcaption>第 2 段 PA のマスク予測誤差比です。全ポリシーが 0.60〜0.62 台まで低下し続けました。</figcaption>
    </figure>
  </div>
  <div class="tablewrap"><table id="t-s2-3loop"></table></div>
  <figure>
    <div class="fig-title">Stage 2 3 周（144,000 秒）の事後復元画像</div>
    <div class="seg" id="s2-img-pol" role="group" aria-label="ポリシー">
      <button type="button" data-key="uniform" aria-pressed="true">uniform</button>
      <button type="button" data-key="r2" aria-pressed="false">r2</button>
      <button type="button" data-key="roomba" aria-pressed="false">roomba</button>
      <button type="button" data-key="fixation_saccade" aria-pressed="false">fixation_saccade</button>
    </div>
    <div class="seg" id="s2-img-kind" role="group" aria-label="種別">
      <button type="button" data-key="glimpse" aria-pressed="true">中心窩復元（3 段）</button>
      <button type="button" data-key="scene" aria-pressed="false">全画面復元（2 段）</button>
    </div>
    <div class="recon" id="s2-recon"></div>
    <figcaption id="s2-recon-cap"></figcaption>
  </figure>
  <div class="prose">
    <p><b>図と表から読めること</b></p>
    <ul>
      <li><b><code>uniform</code> が 3 軸すべてで首位になりました。</b><code>val_rel = 0.6937</code>、純空間 <code>0.6915</code>、純時間 own <code>0.6538</code> / fixed <code>0.7007</code>、同時 <code>0.7183</code> と、1 周目で僅差だった <code>r2</code>（0.7259）を大きく上回りました。</li>
      <li><b>H2（<code>fixation_saccade</code> の時間予測優位）は棄却されました。</b><code>fixation_saccade</code> は最も高い <code>wm_rank = 32.71</code> と最小の <code>pa_val_rel = 0.6023</code> を得ましたが、純時間軸（0.7337）でも全体の予測誤差（0.7557）でも最下位でした。</li>
      <li><b><code>r2</code> と <code>uniform</code> は共有クエリ <code>ref_fixed_val_rel</code> でも優位でした。</b><code>r2</code> が <code>0.8088</code>、<code>uniform</code> が <code>0.8094</code>（<code>fixed_val_rel = 0.8302</code> で首位）となり、<code>roomba</code>（<code>0.8292</code>）を上回りました。近傍誤差 <code>val_rel_near</code> でも <code>uniform</code>（0.7038）が <code>roomba</code>（0.7165）を下回っています。</li>
      <li><b>大域復元 <code>scene_val_rel</code> はなお 1.0 以上です。</b>最良の <code>r2</code> でも <code>1.0674</code> にとどまり、全画面画像はぼやけた明暗の塊です。</li>
    </ul>
  </div>
</section>

<section id="s2-equiv" aria-labelledby="h-s2-equiv">
  <div class="sec-head"><div class="eyebrow">Stage 2c · チャンク長・B=1・MinGRUTrace</div><h2 id="h-s2-equiv">時間チャンク長と eligibility trace の比較</h2></div>
  <div class="prose">
    <p><b>問い</b>　連続チャンク <code>c = 10</code> は主軸 <code>L = 16</code> と等価に学べるか。また、BPTT を使わない <code>L = 1</code>（<code>B = 1</code> と <code>MinGRUTrace</code>）は連続動画でどこまで学べるか。</p>
  </div>
  <figure>
    <div class="fig-title">チャンク長別の <code>val_rel</code> 推移（24,000〜48,000 秒）</div>
    <div class="chart" id="c-s2-equiv"></div>
    <figcaption><code>L = 16</code>・<code>c = 10</code>（48,000 秒まで）と <code>B = 1</code>・<code>MinGRUTrace</code>（24,000 秒まで）の推移です。</figcaption>
  </figure>
  <div class="tablewrap"><table id="t-s2-equiv"></table></div>
  <div class="prose">
    <p><b>図と表から読めること</b></p>
    <ul>
      <li><code>c = 10</code> は 48,000 秒時点で 0.8045 となり、<code>L = 16</code>（0.7942）との差は 0.0103 でした。</li>
      <li><code>L = 1</code> の <code>B = 1</code>（24,000 秒で 0.9994）と <code>MinGRUTrace uniform</code>（1.0107）は、いずれも約 1.0 にとどまりました。チャンク長 <code>L = 1</code> では未来クエリ（Δt &gt; 0）がすべて勾配遮断された過去状態 <code>b_{t-d}</code> を参照するため、世界モデルへ未来誤差の勾配が返らないためです。</li>
    </ul>
  </div>
</section>

<section id="s3" aria-labelledby="h-s3">
  <div class="sec-head"><div class="eyebrow">Stage 3 · 5 ノード局所 PC-ALM</div><h2 id="h-s3">誤差逆伝播をノード間で使わない同時学習の検証</h2></div>
  <div class="prose">
    <p><b>問い</b>　<code>VAENode -> [PAEncoderNode ⇄ PAPredictorNode] -> [WorldModelNode ⇄ ActionPredictorNode]</code> の 5 ノードを <code>mujou.run_manually</code> で同時学習したとき、BP との差は 0.05 未満に収まり、全段が崩壊なく動くか。</p>
  </div>
  <figure>
    <div class="fig-title">5 ノード PC-ALM（実線）と BP（破線）の学習軌跡（4,800〜48,000 秒, seed 0）</div>
    <div class="chart" id="c-s3"></div>
    <figcaption>同じ seed 0 での比較です。実線（PC-ALM）と破線（BP）が 48,000 秒までほぼ完全に重なっています。</figcaption>
  </figure>
  <div class="tablewrap"><table id="t-s3"></table></div>
  <figure>
    <div class="fig-title">Stage 3（48,000 秒）PC-ALM と BP の全画面復元比較</div>
    <div class="seg" id="s3-img-pol" role="group" aria-label="Stage 3 ポリシー">
      <button type="button" data-key="uniform" aria-pressed="true">uniform</button>
      <button type="button" data-key="r2" aria-pressed="false">r2</button>
      <button type="button" data-key="fixation_saccade" aria-pressed="false">fixation_saccade</button>
    </div>
    <div class="seg" id="s3-img-algo" role="group" aria-label="学習則">
      <button type="button" data-key="s3_pc" aria-pressed="true">5 ノード PC-ALM</button>
      <button type="button" data-key="s2_bp" aria-pressed="false">BP（対照）</button>
    </div>
    <div class="recon" id="s3-recon"></div>
    <figcaption id="s3-recon-cap"></figcaption>
  </figure>
  <div class="prose">
    <p><b>図と表から読めること</b></p>
    <p><code>uniform</code>（0.7946 vs 0.7942、差 0.00043）、<code>r2</code>（0.7950 vs 0.7959、差 0.00088）、<code>fixation_saccade</code>（0.8298 vs 0.8298、差 0.00004）の 3 ポリシーすべてで、BP との差は 0.001 未満でした。共有クエリ <code>ref_fixed_val_rel</code> も <code>0.8552 vs 0.8552</code>・<code>0.8594 vs 0.8592</code>・<code>0.9052 vs 0.9052</code> と一致し、H5 は支持されました。</p>
  </div>
</section>

<section id="verdict" aria-labelledby="h-verdict">
  <div class="sec-head"><div class="eyebrow">判定</div><h2 id="h-verdict">事前登録仮説 H1〜H5 の最終判定</h2></div>
  <div class="tablewrap">
    <table>
      <thead><tr><th>仮説</th><th>事前に立てた予想</th><th>判定</th><th>held-out Zurich の根拠</th></tr></thead>
      <tbody id="t-verdict"></tbody>
    </table>
  </div>
</section>

<section id="next" aria-labelledby="h-next">
  <div class="sec-head"><div class="eyebrow">展望</div><h2 id="h-next">次に持ち込むものと、残る課題</h2></div>
  <div class="prose">
    <p><b>持ち込むもの</b>　ベースラインの外生走査方策には 3 周首位の <code>uniform</code>（または <code>ref_fixed_val_rel</code>・<code>scene_val_rel</code> 最良の <code>r2</code>）、Optimizer には <code>RMSProp (τ = 10⁵ s, τ_v = 300 s)</code> + μP <code>ScaledLR</code> + <code>TimeScaled</code>、学習則には BP と一致した 5 ノード局所 PC-ALM を採用します。</p>
    <p><b>残る課題</b></p>
    <ul>
      <li><b>全画面復元（<code>scene_val_rel &gt; 1.0</code>）</b>　3 周学習後も全ポリシーで 1.07〜1.28 にとどまり、512 次元の単一ベクトル状態 <code>b_t</code> に画面全体の空間情報を保持する構成がボトルネックになっています。</li>
      <li><b>S1 文脈曲線の平坦さ</b>　128×128 <code>filling</code> 観測に既に周辺圧縮（R = 480 px）が含まれるため、1 ステップ目から 32 ステップ目の差が小さくなりました。</li>
      <li><b><code>L = 1</code> / <code>MinGRUTrace</code> の未来勾配</b>　過去の参照だけに偏らず、前向き感度を使って未来誤差を伝える定式化が必要です。</li>
      <li><b>S4（能動視覚・ズーム）</b>　予測誤差や不確実性に応じた能動探索・ズーム制御の検証は次段階へ送ります。</li>
    </ul>
  </div>
</section>

<section id="repro" aria-labelledby="h-repro">
  <div class="sec-head"><div class="eyebrow">付録</div><h2 id="h-repro">再現</h2></div>
  <div class="prose">
    <p>全 run の数値と設定の正本は <a href="results/README.md">results/README.md</a>、全体計画は <a href="PLAN.md">PLAN.md</a> にあります。チェックポイントやログは <code>runs/</code> に置き、git には含めていません。</p>
  </div>
<pre class="cmd"># Stage 1 / 2 / 3 実行例
just fleet submit --batch saccade-s1-v1 --entry exp.saccade.main +experiment=s1 data.tours.data_version=saccade-8e9f6cec8b42 --sweep data.policy=uniform,r2,roomba,fixation_saccade --seeds 0
just fleet submit --batch saccade-s2-3loop-v1 --entry exp.saccade.main +experiment=s2 data.tours.data_version=saccade-8e9f6cec8b42 measure.duration=144000.0 --sweep data.policy=uniform,r2,roomba,fixation_saccade --seeds 0
just fleet submit --batch saccade-s3-v1 --entry exp.saccade.main +experiment=s3 data.tours.data_version=saccade-8e9f6cec8b42 --sweep data.policy=uniform,r2,fixation_saccade --seeds 0
# このレポートの再生成
uv run python -m exp.saccade.report.build</pre>
</section>
</main>
<div id="tip" hidden></div>
"""

_HTML_TAIL = """
<script>
(() => {
const D = JSON.parse(document.getElementById('data').textContent);
const NS = 'http://www.w3.org/2000/svg';
const tip = document.getElementById('tip');
const fmt = (v, d = 4) => v == null ? '—' : (+v).toFixed(d);

// Theme toggle
{
  const btn = document.getElementById('theme-toggle');
  btn.addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme');
    const dark = cur === 'dark' || (!cur && matchMedia('(prefers-color-scheme: dark)').matches);
    document.documentElement.setAttribute('data-theme', dark ? 'light' : 'dark');
  });
}

if (D.meta && D.meta.mujou_sha) {
  document.getElementById('m-sha').textContent = D.meta.mujou_sha.slice(0, 8);
}

function showTip(ev, html) {
  tip.innerHTML = html; tip.hidden = false;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let x = ev.clientX + 14, y = ev.clientY + 14;
  if (x + w > innerWidth - 8) x = ev.clientX - w - 14;
  if (y + h > innerHeight - 8) y = ev.clientY - h - 14;
  tip.style.left = Math.max(8, x) + 'px'; tip.style.top = Math.max(8, y) + 'px';
}
const hideTip = () => { tip.hidden = true; };

function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) {
    const v = attrs[k];
    if ((k === 'fill' || k === 'stroke') && typeof v === 'string' && v.startsWith('var(')) e.style[k] = v;
    else e.setAttribute(k, v);
  }
  if (parent) parent.appendChild(e);
  return e;
}

const POL_COLOR = {
  uniform: 'var(--s1)',
  r2: 'var(--s2)',
  roomba: 'var(--s3)',
  fixation_saccade: 'var(--s4)',
};
const POL_LABEL = {
  uniform: 'uniform',
  r2: 'r2',
  roomba: 'roomba',
  fixation_saccade: 'fixation_saccade',
};

function legend(host, items) {
  const lg = document.createElement('div'); lg.className = 'legend';
  for (const it of items) {
    const s = document.createElement('span');
    const dash = it.dash ? `stroke-dasharray="${it.dash}"` : '';
    s.innerHTML = `<svg width="22" height="10" aria-hidden="true"><line x1="1" x2="21" y1="5" y2="5" style="stroke:${it.color}" stroke-width="${it.width || 2.5}" ${dash}/></svg>${it.label}`;
    lg.appendChild(s);
  }
  host.appendChild(lg);
}

let clipN = 0;
function lineChart(host, o) {
  host.innerHTML = '';
  if (o.legend) legend(host, o.legend);
  const W = o.width || 700, H = o.height || 260, m = {l: 52, r: 24, t: 22, b: 38};
  const svg = el('svg', {viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': o.aria || ''});
  host.appendChild(svg);
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const ty = v => o.log ? Math.log10(v) : v;
  const tx = x => o.logx ? Math.log2(x) : x;
  const y0 = ty(o.ymin), y1 = ty(o.ymax), x0 = tx(o.xmin), x1 = tx(o.xmax);
  const X = x => m.l + (tx(x) - x0) / (x1 - x0) * iw;
  const Y = v => m.t + ih - (Math.min(Math.max(ty(v), y0), y1) - y0) / (y1 - y0) * ih;
  const g = el('g', {}, svg);
  for (const t of o.yticks) {
    el('line', {x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), stroke: 'var(--grid)', 'stroke-width': 1}, g);
    const e = el('text', {x: m.l - 8, y: Y(t) + 4, 'text-anchor': 'end', 'font-size': 11}, g);
    e.textContent = o.yfmt ? o.yfmt(t) : t;
  }
  for (const t of o.xticks) {
    const e = el('text', {x: X(t), y: H - m.b + 18, 'text-anchor': 'middle', 'font-size': 11}, g);
    e.textContent = o.xfmt ? o.xfmt(t) : t;
  }
  el('line', {x1: m.l, x2: W - m.r, y1: m.t + ih, y2: m.t + ih, stroke: 'var(--ink-3)', 'stroke-width': 1}, g);
  if (o.xlabel) { const t = el('text', {x: W - m.r, y: H - 3, 'text-anchor': 'end', 'font-size': 11, class: 'lbl'}, g); t.textContent = o.xlabel; }
  if (o.ylabel) { const t = el('text', {x: m.l - 44, y: 12, 'font-size': 11, class: 'lbl'}, g); t.textContent = o.ylabel; }
  for (const r of (o.refs || [])) {
    el('line', {x1: m.l, x2: W - m.r, y1: Y(r.y), y2: Y(r.y), stroke: 'var(--ink-3)', 'stroke-width': 1, 'stroke-dasharray': '4 4'}, g);
    if (r.label) { const t = el('text', {x: W - m.r, y: Y(r.y) - 5, 'text-anchor': 'end', 'font-size': 11, class: 'lbl'}, g); t.textContent = r.label; }
  }
  const cid = 'clip' + (++clipN);
  el('rect', {x: m.l, y: m.t - 6, width: iw, height: ih + 12}, el('clipPath', {id: cid}, el('defs', {}, svg)));
  const plot = el('g', {'clip-path': `url(#${cid})`}, svg);
  for (const s of o.series) {
    let d = '', pen = false;
    s.xs.forEach((x, i) => {
      const v = s.ys[i];
      if (v == null || (o.log && v <= 0)) { pen = false; return; }
      d += (pen ? 'L' : 'M') + X(x).toFixed(1) + ',' + Y(v).toFixed(1);
      pen = true;
    });
    el('path', {d, fill: 'none', stroke: s.color, 'stroke-width': s.width || 2.2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round', opacity: s.opacity || 1, 'stroke-dasharray': s.dash || ''}, plot);
    if (s.marker) s.xs.forEach((x, i) => { const v = s.ys[i]; if (v != null) el('circle', {cx: X(x), cy: Y(v), r: 3.5, fill: s.color, stroke: 'var(--panel)', 'stroke-width': 1.5}, plot); });
  }
  const cross = el('line', {y1: m.t, y2: m.t + ih, stroke: 'var(--ink-3)', 'stroke-width': 1, visibility: 'hidden'}, svg);
  const hit = el('rect', {x: m.l, y: m.t, width: iw, height: ih, fill: 'transparent'}, svg);
  const near = (s, x) => { let bi = -1, bd = Infinity; s.xs.forEach((xx, i) => { if (s.ys[i] == null) return; const dd = Math.abs(tx(xx) - tx(x)); if (dd < bd) { bd = dd; bi = i; } }); return bi; };
  hit.addEventListener('pointermove', ev => {
    const r = svg.getBoundingClientRect();
    const px = (ev.clientX - r.left) / r.width * W;
    const tv = x0 + (px - m.l) / iw * (x1 - x0);
    const x = o.logx ? 2 ** tv : tv;
    const rows = []; let bx = null;
    for (const s of o.series) {
      const i = near(s, x); if (i < 0) continue;
      bx = bx ?? s.xs[i];
      rows.push(`<span style="color:${s.color}">●</span> ${s.label}: <b>${fmt(s.ys[i], o.digits || 4)}</b>`);
    }
    if (bx == null) return;
    cross.setAttribute('x1', X(bx)); cross.setAttribute('x2', X(bx)); cross.setAttribute('visibility', 'visible');
    showTip(ev, `<b>${o.xfmt ? o.xfmt(bx) : bx}</b><br>` + rows.join('<br>'));
  });
  hit.addEventListener('pointerleave', () => { cross.setAttribute('visibility', 'hidden'); hideTip(); });
}

function dotPlot(host, groups, cols) {
  host.innerHTML = '';
  const gridCols = `minmax(8rem, 11rem) ${cols.map(() => '1fr').join(' ')}`;
  const head = document.createElement('div'); head.className = 'row head';
  head.style.gridTemplateColumns = gridCols;
  head.innerHTML = '<div class="name muted small">ポリシー / seed</div>';
  for (const c of cols) {
    const ax = document.createElement('div'); ax.className = 'axis';
    let h = `<span class="t">${c.title}</span>`;
    for (const v of c.ticks) h += `<span style="left:${(v - c.min) / (c.max - c.min) * 100}%">${v}</span>`;
    ax.innerHTML = h; head.appendChild(ax);
  }
  host.appendChild(head);
  for (const [gname, rows] of groups) {
    const gr = document.createElement('div'); gr.className = 'row group'; gr.innerHTML = `<span>${gname}</span>`; host.appendChild(gr);
    for (const r of rows) {
      const row = document.createElement('div'); row.className = 'row';
      row.style.gridTemplateColumns = gridCols;
      const nm = document.createElement('div'); nm.className = 'name'; nm.textContent = r.name; row.appendChild(nm);
      cols.forEach((c, j) => {
        const tr = document.createElement('div'); tr.className = 'track';
        if (c.ref != null) { const l = document.createElement('i'); l.className = 'ref'; l.style.left = (c.ref - c.min) / (c.max - c.min) * 100 + '%'; tr.appendChild(l); }
        const v = r.vals[j];
        if (v != null) {
          const p = Math.min(Math.max((v - c.min) / (c.max - c.min), 0), 1) * 100;
          const d = document.createElement('b'); d.className = 'dot';
          d.style.left = p + '%'; d.style.setProperty('--c', r.color);
          d.addEventListener('pointerenter', ev => showTip(ev, `${r.name}<br>${c.title}: <b>${fmt(v, c.digits || 4)}</b>`));
          d.addEventListener('pointerleave', hideTip);
          tr.appendChild(d);
        }
        row.appendChild(tr);
      });
      host.appendChild(row);
    }
  }
}

function segment(host, onPick) {
  host.querySelectorAll('button').forEach(b => b.addEventListener('click', () => {
    host.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    onPick(b.dataset.key);
  }));
}

function setRecon(box, key, rowLabels) {
  const uri = (D.img || {})[key];
  box.innerHTML = '';
  if (!uri) {
    box.innerHTML = '<div class="muted small">（画像なし）</div>';
    return;
  }
  const labs = document.createElement('div'); labs.className = 'rows';
  labs.style.gridTemplateRows = `repeat(${rowLabels.length}, 1fr)`;
  for (const t of rowLabels) { const s = document.createElement('span'); s.textContent = t; labs.appendChild(s); }
  const img = document.createElement('img'); img.src = uri; img.alt = key;
  box.appendChild(labs); box.appendChild(img);
}

// ---- Architecture diagram ----
{
  const g = document.querySelector('#setup svg .nodes');
  const nodes = [
    ['観測 o_t', '128×128', 16, 'in', 96],
    ['VAENode', 'p8c8 / β-ELBO', 136, 'vae', 124],
    ['PAEncoder', 'ViT-384 / 6B', 292, 'pa', 126],
    ['PAPredictor', '1B / mask', 292, 'pa', 126, 132],
    ['WorldModel', 'minGRU d=512', 456, 'wm', 142],
    ['ActionPred', '1B Cross-Attn', 636, 'pred', 146],
  ];
  for (const [title, sub, x, kind, w, yy] of nodes) {
    const y = yy ?? 36, bh = 54;
    el('rect', {x, y, width: w, height: bh, rx: 6, fill: `var(--n-${kind})`, stroke: 'var(--ink-3)', 'stroke-width': 1}, g);
    const t = el('text', {x: x + w / 2, y: y + 23, 'text-anchor': 'middle', 'font-weight': 700, 'font-size': 13}, g); t.textContent = title;
    const u = el('text', {x: x + w / 2, y: y + 41, 'text-anchor': 'middle', 'font-size': 11, class: 'm'}, g); u.textContent = sub;
  }
  // Unidirectional arrows (no upstream credit)
  for (const [x1, x2, lbl] of [[112, 136, ''], [260, 292, 'y_t (detach)'], [418, 456, 'E_t (detach)']]) {
    el('line', {x1, x2, y1: 63, y2: 63, stroke: 'var(--ink-2)', 'stroke-width': 1.5, 'marker-end': 'url(#arr)'}, g);
    if (lbl) { const t = el('text', {x: (x1 + x2) / 2, y: 22, 'text-anchor': 'middle', 'font-size': 10, class: 'm'}, g); t.textContent = lbl; }
  }
  // Bidirectional PC-ALM between PAEncoder <-> PAPredictor
  el('line', {x1: 355, x2: 355, y1: 90, y2: 132, stroke: 'var(--accent)', 'stroke-width': 1.5, 'marker-end': 'url(#arr)', 'marker-start': 'url(#arr-rev)'}, g);
  const tpa = el('text', {x: 365, y: 115, 'font-size': 10, class: 'm'}, g); tpa.textContent = 'PC-ALM';
  // Bidirectional PC-ALM between WorldModel <-> ActionPred
  el('line', {x1: 598, x2: 636, y1: 63, y2: 63, stroke: 'var(--accent)', 'stroke-width': 1.5, 'marker-end': 'url(#arr)', 'marker-start': 'url(#arr-rev)'}, g);
  const twm = el('text', {x: 617, y: 48, 'text-anchor': 'middle', 'font-size': 10, class: 'm'}, g); twm.textContent = 'PC-ALM';
  // Posthoc decoders
  el('rect', {x: 456, y: 148, width: 326, height: 42, rx: 6, fill: 'var(--panel)', stroke: 'var(--ink-3)', 'stroke-width': 1, 'stroke-dasharray': '4 3'}, g);
  const tp = el('text', {x: 619, y: 173, 'text-anchor': 'middle', 'font-size': 12}, g); tp.textContent = '評価専用 (凍結): GlimpseDecoder / SceneDecoder / Ridge y_q';
  el('line', {x1: 527, x2: 527, y1: 90, y2: 148, stroke: 'var(--ink-3)', 'stroke-width': 1.2, 'stroke-dasharray': '4 3', 'marker-end': 'url(#arr)'}, g);
}

// ---- Policies table ----
{
  const rows = D.policies || [];
  document.getElementById('t-policies').innerHTML =
    '<thead><tr><th>ポリシー</th><th>動きの性質</th><th>1:1 網羅 @16/@64/@128</th><th class="num">平均解像度 @32</th><th class="num">最大死角 @32</th><th class="num">停留率</th><th class="num">大跳躍率</th><th class="num">重複率</th><th class="num">偏り CV</th><th>実験での役割</th></tr></thead><tbody>' +
    rows.map(r => `<tr><td><code>${r.policy}</code></td><td>${r.nature}</td><td class="num">${r.cov}</td><td class="num">${r.res32}</td><td class="num">${r.blind32} px</td><td class="num">${r.fix_rate}</td><td class="num">${r.jump_rate}</td><td class="num">${r.overlap}</td><td class="num">${r.cv}</td><td>${r.role}</td></tr>`).join('') +
    '</tbody>';
}

// ---- Stage 0 I/O & GPU tiles ----
{
  const io = (D.s0 || {}).io || [];
  document.getElementById('t-io').innerHTML =
    '<thead><tr><th>モード</th><th>方式</th><th class="num">1 worker (fps)</th><th class="num">6 workers (fps)</th><th class="num">予測容量</th><th class="num">シーク (ms)</th><th>GIL 無効</th><th>判定</th></tr></thead><tbody>' +
    io.map(r => `<tr><td><b>Mode ${r.mode}</b></td><td>${r.description}</td><td class="num">${fmt(r.single_fps, 1)}</td><td class="num">${fmt(r.multi_fps, 1)}</td><td class="num">${fmt(r.projected_gb, 2)} GB</td><td class="num">${fmt(r.seek_ms, 2)}</td><td>${r.gil_disabled ? '<span class="chip ok">○</span>' : '<span class="chip ng">×</span>'}</td><td>${r.passes_gates ? (r.mode === 'B' ? '<span class="chip ok">採用</span>' : '<span class="chip mid">予備</span>') : '<span class="chip ng">不採用</span>'}</td></tr>`).join('') +
    '</tbody>';
  const tiles = ((D.s0 || {}).gpu_microbench || []).map(g => `<div class="tile"><div class="eyebrow">${g.label}</div><div class="big">${fmt(g.fps, 1)} fps</div><div class="sub">${g.note}</div></div>`);
  const can = (D.s0 || {}).canary;
  if (can && can.last) {
    tiles.push(`<div class="tile"><div class="eyebrow">Canary (320 s)</div><div class="big">used=${fmt(can.last.used, 0)}</div><div class="sub">pa_val_rel=${fmt(can.last.pa_val_rel, 3)} / ${can.status}</div></div>`);
  }
  document.getElementById('s0-tiles').innerHTML = tiles.join('');
}

// ---- Stage 1 ----
{
  const runs = D.s1 || [];
  const ks = [1, 2, 4, 8, 16, 32];
  const cfgMap = {
    uniform: ['uniform', POL_COLOR.uniform, null],
    r2: ['r2', POL_COLOR.r2, null],
    roomba: ['roomba', POL_COLOR.roomba, null],
    fixation_saccade: ['fixation_saccade', POL_COLOR.fixation_saccade, null],
    window_vit: ['window_vit (対照)', POL_COLOR.uniform, '6 4'],
    no_pa: ['no_pa (対照)', 'var(--neutral)', '2 3'],
    adamw: ['adamw (対照)', POL_COLOR.uniform, '2 4'],
  };
  const series = runs.map(r => {
    const [label, color, dash] = cfgMap[r.arm] || [r.arm, 'var(--neutral)', null];
    return {label, color, dash, xs: ks, ys: ks.map(k => (r.last || {})['val_rel_t' + k]), marker: true};
  });
  lineChart(document.getElementById('c-s1-ctx'), {
    series, xmin: 1, xmax: 32, logx: true, ymin: 0.80, ymax: 1.05,
    xticks: ks, xfmt: x => 't=' + x, yticks: [0.80, 0.85, 0.90, 0.95, 1.00, 1.05],
    refs: [{y: 1.0, label: '定数予測 (1.0)'}], xlabel: '文脈ステップ数', ylabel: 'val_rel',
    legend: series.map(s => ({label: s.label, color: s.color, dash: s.dash})),
    aria: 'Stage 1 文脈ステップ数ごとの予測誤差',
  });
  const order = ['fixation_saccade', 'roomba', 'uniform', 'r2', 'window_vit', 'no_pa', 'adamw'];
  const sorted = [...runs].sort((a, b) => order.indexOf(a.arm) - order.indexOf(b.arm));
  document.getElementById('t-s1').innerHTML =
    '<thead><tr><th>腕</th><th class="num">val_rel</th><th class="num">no_action</th><th class="num">copy</th><th class="num">pa_val_rel</th><th class="num">wm_rank</th><th class="num">ref_fixed</th><th class="num">glimpse</th><th class="num">scene_val_rel</th></tr></thead><tbody>' +
    sorted.map(r => {
      const l = r.last || {}, p = r.posthoc || {};
      return `<tr><td><code>${r.arm}</code></td><td class="num">${fmt(l.val_rel)}</td><td class="num">${fmt(l.val_rel_no_action)}</td><td class="num">${fmt(l.val_rel_copy)}</td><td class="num">${fmt(l.pa_val_rel)}</td><td class="num">${fmt(l.wm_rank, 2)}</td><td class="num">${fmt(p.ref_fixed_val_rel)}</td><td class="num">${fmt(p.glimpse_val_rel)}</td><td class="num">${fmt(p.scene_val_rel)}</td></tr>`;
    }).join('') + '</tbody>';

  const box = document.getElementById('s1-recon'), cap = document.getElementById('s1-recon-cap');
  const CAPS = {
    s1_uniform_glimpse: ['uniform（PA あり）の中心窩復元（glimpse_val_rel = 0.0694）。下段の事後デコーダでも「www.poptravel」の文字が読めます。', ['本物 o_t', 'Stage 1 VAE', 'Stage 2 PA (事後)']],
    s1_no_pa_glimpse: ['no_pa（PA なし）の中心窩復元（glimpse_val_rel = 0.1263）。下段の文字列や細部が崩れて判読できません。', ['本物 o_t', 'Stage 1 VAE', 'VAE 潜在のみ (事後)']],
    s1_uniform_scene: ['uniform の全画面復元（scene_val_rel = 1.1331）。ぼやけた明暗の塊に留まります。', ['本物 (全体)', 'b_t 復元 (事後)']],
    s1_r2_scene: ['r2 の全画面復元（scene_val_rel = 1.1568）。uniform と同様に、大まかな明暗だけにとどまります。', ['本物 (全体)', 'b_t 復元 (事後)']],
    s1_roomba_scene: ['roomba の全画面復元（scene_val_rel = 1.2532）。', ['本物 (全体)', 'b_t 復元 (事後)']],
    s1_fixation_saccade_scene: ['fixation_saccade の全画面復元（scene_val_rel = 1.3207）。', ['本物 (全体)', 'b_t 復元 (事後)']],
  };
  const showS1Img = k => {
    const [txt, rows] = CAPS[k] || ['', ['本物', '復元']];
    setRecon(box, k, rows);
    cap.textContent = txt;
  };
  segment(document.getElementById('s1-img-ctrl'), showS1Img);
  showS1Img('s1_uniform_glimpse');
}

// ---- Stage 2a 3-seed ----
{
  const pols = ['r2', 'uniform', 'roomba', 'fixation_saccade'];
  const all = D.s2_1loop || [];
  const groups = pols.map(p => [p, all.filter(r => r.policy === p).sort((a, b) => a.seed - b.seed).map(r => ({
    name: `${p} · seed ${r.seed}`,
    color: POL_COLOR[p],
    vals: [
      r.last.val_rel,
      r.last.pure_temporal_own_val_rel,
      r.last.val_rel_near,
      r.posthoc.ref_fixed_val_rel,
      r.posthoc.scene_val_rel,
    ],
  }))]);
  dotPlot(document.getElementById('c-s2-dots'), groups, [
    {title: 'val_rel', min: 0.75, max: 0.86, ticks: [0.76, 0.80, 0.84], digits: 4},
    {title: '純時間 (own)', min: 0.75, max: 0.86, ticks: [0.76, 0.80, 0.84], digits: 4},
    {title: '近傍 (<=0.3)', min: 0.75, max: 0.90, ticks: [0.76, 0.82, 0.88], digits: 4},
    {title: 'ref_fixed', min: 0.78, max: 0.88, ticks: [0.80, 0.84, 0.88], digits: 4},
    {title: 'scene_val_rel', min: 0.95, max: 1.40, ticks: [1.0, 1.15, 1.30], ref: 1.0, digits: 3},
  ]);

  const sum = D.s2_summary || [];
  const ms = (s, k) => s[k] ? `${fmt(s[k].mean)} ± ${fmt(s[k].std)}` : '—';
  document.getElementById('t-s2-summary').innerHTML =
    '<thead><tr><th>ポリシー</th><th class="num">val_rel</th><th class="num">純空間</th><th class="num">純時間 own</th><th class="num">同時</th><th class="num">近傍 (&lt;=0.3)</th><th class="num">ref_fixed</th><th class="num">scene_val_rel</th><th class="num">wm_rank</th></tr></thead><tbody>' +
    sum.map(r => `<tr><td><code>${r.policy}</code></td><td class="num">${ms(r.stats, 'val_rel')}</td><td class="num">${ms(r.stats, 'pure_spatial')}</td><td class="num">${ms(r.stats, 'pure_temp_own')}</td><td class="num">${ms(r.stats, 'simultaneous')}</td><td class="num">${ms(r.stats, 'val_rel_near')}</td><td class="num">${ms(r.stats, 'ref_fixed')}</td><td class="num">${ms(r.stats, 'scene_rel')}</td><td class="num">${r.stats.wm_rank ? fmt(r.stats.wm_rank.mean, 2) + ' ± ' + fmt(r.stats.wm_rank.std, 2) : '—'}</td></tr>`).join('') + '</tbody>';

  document.getElementById('t-s2-all').innerHTML =
    '<thead><tr><th>ポリシー</th><th class="num">seed</th><th>run</th><th class="num">val_rel</th><th class="num">純空間</th><th class="num">純時間 own</th><th class="num">近傍</th><th class="num">ref_fixed</th><th class="num">scene_val_rel</th><th class="num">wm_rank</th></tr></thead><tbody>' +
    all.map(r => `<tr><td><code>${r.policy}</code></td><td class="num">${r.seed}</td><td><code>${r.id}</code></td><td class="num">${fmt(r.last.val_rel)}</td><td class="num">${fmt(r.last.pure_spatial_val_rel)}</td><td class="num">${fmt(r.last.pure_temporal_own_val_rel)}</td><td class="num">${fmt(r.last.val_rel_near)}</td><td class="num">${fmt(r.posthoc.ref_fixed_val_rel)}</td><td class="num">${fmt(r.posthoc.scene_val_rel)}</td><td class="num">${fmt(r.last.wm_rank, 2)}</td></tr>`).join('') + '</tbody>';
}

// ---- Stage 2b 3-loop ----
{
  const runs = D.s2_3loop || [];
  const polOrder = ['uniform', 'roomba', 'r2', 'fixation_saccade'];
  const ordered = [...runs].sort((a, b) => polOrder.indexOf(a.policy) - polOrder.indexOf(b.policy));
  lineChart(document.getElementById('c-s2-3loop-val'), {
    series: ordered.map(r => ({label: r.policy, color: POL_COLOR[r.policy], xs: r.traj.map(p => p.t), ys: r.traj.map(p => p.val_rel), marker: true})),
    xmin: 0, xmax: 144000, ymin: 0.65, ymax: 1.20,
    xticks: [0, 48000, 96000, 144000], xfmt: t => (t / 1000) + 'k s', yticks: [0.65, 0.75, 0.85, 1.0, 1.15],
    refs: [{y: 1.0, label: '1.0'}], xlabel: 'ストリーム時刻', ylabel: 'val_rel',
    legend: ordered.map(r => ({label: r.policy, color: POL_COLOR[r.policy]})),
    aria: 'Stage 2 3 周の val_rel 推移',
  });
  lineChart(document.getElementById('c-s2-3loop-pa'), {
    series: ordered.map(r => ({label: r.policy, color: POL_COLOR[r.policy], xs: r.traj.map(p => p.t), ys: r.traj.map(p => p.pa_val_rel), marker: true})),
    xmin: 0, xmax: 144000, ymin: 0.58, ymax: 0.70,
    xticks: [0, 48000, 96000, 144000], xfmt: t => (t / 1000) + 'k s', yticks: [0.60, 0.64, 0.68],
    xlabel: 'ストリーム時刻', ylabel: 'pa_val_rel',
    legend: ordered.map(r => ({label: r.policy, color: POL_COLOR[r.policy]})),
    aria: 'Stage 2 3 周の pa_val_rel 推移',
  });
  document.getElementById('t-s2-3loop').innerHTML =
    '<thead><tr><th>ポリシー</th><th class="num">val_rel</th><th class="num">純空間</th><th class="num">純時間 own</th><th class="num">純時間 fixed</th><th class="num">同時</th><th class="num">近傍</th><th class="num">ref_fixed</th><th class="num">glimpse</th><th class="num">scene_val_rel</th><th class="num">wm_rank</th></tr></thead><tbody>' +
    ordered.map(r => `<tr><td><code>${r.policy}</code></td><td class="num">${fmt(r.last.val_rel)}</td><td class="num">${fmt(r.last.pure_spatial_val_rel)}</td><td class="num">${fmt(r.last.pure_temporal_own_val_rel)}</td><td class="num">${fmt(r.last.pure_temporal_fixed_val_rel)}</td><td class="num">${fmt(r.last.simultaneous_val_rel)}</td><td class="num">${fmt(r.last.val_rel_near)}</td><td class="num">${fmt(r.posthoc.ref_fixed_val_rel)}</td><td class="num">${fmt(r.posthoc.glimpse_val_rel)}</td><td class="num">${fmt(r.posthoc.scene_val_rel)}</td><td class="num">${fmt(r.last.wm_rank, 2)}</td></tr>`).join('') + '</tbody>';

  let pol = 'uniform', kind = 'glimpse';
  const box = document.getElementById('s2-recon'), cap = document.getElementById('s2-recon-cap');
  const drawS2Img = () => {
    const r = runs.find(x => x.policy === pol);
    const rows = kind === 'glimpse' ? ['本物 o_t', 'Stage 1 VAE', 'Stage 2 PA (事後)'] : ['本物 (全体)', 'b_t 復元 (事後)'];
    setRecon(box, `s2_3loop_${pol}_${kind}`, rows);
    const v = r ? (kind === 'glimpse' ? `glimpse_val_rel = ${fmt(r.posthoc.glimpse_val_rel)}` : `scene_val_rel = ${fmt(r.posthoc.scene_val_rel)}`) : '';
    cap.textContent = `${pol}（144,000 秒、${v}）。中心窩（glimpse）の細部は鮮明ですが、全画面（scene）はぼやけた明暗に留まります。`;
  };
  segment(document.getElementById('s2-img-pol'), k => { pol = k; drawS2Img(); });
  segment(document.getElementById('s2-img-kind'), k => { kind = k; drawS2Img(); });
  drawS2Img();
}

// ---- Stage 2c equiv & trace ----
{
  const s2u = (D.s2_1loop || []).find(r => r.policy === 'uniform' && r.seed === 0);
  const eq = D.s2_equiv || [];
  const items = [
    s2u ? {label: 'L=16 (uniform)', color: POL_COLOR.uniform, dash: null, r: s2u} : null,
    ...eq.map(r => ({
      label: r.arm === 'c10' ? 'c=10 (uniform)' : r.arm === 'b1' ? 'B=1 (L=1, uniform)' : r.arm === 'trace_uniform' ? 'MinGRUTrace (uniform)' : 'MinGRUTrace (fixation_saccade)',
      color: r.arm === 'trace_fixation_saccade' ? POL_COLOR.fixation_saccade : r.arm === 'b1' ? 'var(--neutral)' : r.arm === 'trace_uniform' ? POL_COLOR.r2 : POL_COLOR.roomba,
      dash: (r.arm === 'b1' || r.arm.startsWith('trace')) ? '5 4' : null,
      r,
    })),
  ].filter(Boolean);
  lineChart(document.getElementById('c-s2-equiv'), {
    series: items.map(it => ({label: it.label, color: it.color, dash: it.dash, xs: it.r.traj.map(p => p.t), ys: it.r.traj.map(p => p.val_rel), marker: true})),
    xmin: 0, xmax: 48000, ymin: 0.75, ymax: 1.25,
    xticks: [0, 12000, 24000, 36000, 48000], xfmt: t => (t / 1000) + 'k s', yticks: [0.8, 0.9, 1.0, 1.1, 1.2],
    refs: [{y: 1.0, label: '1.0'}], xlabel: 'ストリーム時刻', ylabel: 'val_rel',
    legend: items.map(it => ({label: it.label, color: it.color, dash: it.dash})),
    aria: 'チャンク長と MinGRUTrace の比較',
  });
  document.getElementById('t-s2-equiv').innerHTML =
    '<thead><tr><th>腕</th><th class="num">到達時刻</th><th class="num">val_rel</th><th class="num">純空間</th><th class="num">純時間 own</th><th class="num">ref_fixed</th><th class="num">pa_val_rel</th><th class="num">wm_rank</th></tr></thead><tbody>' +
    items.map(it => {
      const r = it.r;
      return `<tr><td>${it.label}</td><td class="num">${fmt(r.t_end, 0)} s</td><td class="num">${fmt(r.last.val_rel)}</td><td class="num">${fmt(r.last.pure_spatial_val_rel)}</td><td class="num">${fmt(r.last.pure_temporal_own_val_rel)}</td><td class="num">${fmt(r.posthoc.ref_fixed_val_rel)}</td><td class="num">${fmt(r.last.pa_val_rel)}</td><td class="num">${fmt(r.last.wm_rank, 2)}</td></tr>`;
    }).join('') + '</tbody>';
}

// ---- Stage 3 PC-ALM vs BP ----
{
  const s3 = D.s3 || [];
  const s2 = (D.s2_1loop || []).filter(r => r.seed === 0);
  const pols = ['uniform', 'r2', 'fixation_saccade'];
  const series = [];
  const rows = [];
  for (const p of pols) {
    const pc = s3.find(r => r.policy === p);
    const bp = s2.find(r => r.policy === p);
    if (pc) series.push({label: `${p} PC-ALM`, color: POL_COLOR[p], dash: null, xs: pc.traj.map(x => x.t), ys: pc.traj.map(x => x.val_rel), marker: false});
    if (bp) series.push({label: `${p} BP`, color: POL_COLOR[p], dash: '5 4', xs: bp.traj.map(x => x.t), ys: bp.traj.map(x => x.val_rel), marker: false});
    if (pc && bp) {
      const diff = Math.abs(pc.last.val_rel - bp.last.val_rel);
      rows.push({p, pc, bp, diff});
    }
  }
  lineChart(document.getElementById('c-s3'), {
    series, xmin: 0, xmax: 48000, ymin: 0.75, ymax: 1.20,
    xticks: [0, 12000, 24000, 36000, 48000], xfmt: t => (t / 1000) + 'k s', yticks: [0.8, 0.9, 1.0, 1.1],
    refs: [{y: 1.0, label: '1.0'}], xlabel: 'ストリーム時刻', ylabel: 'val_rel',
    legend: [
      {label: 'uniform', color: POL_COLOR.uniform},
      {label: 'r2', color: POL_COLOR.r2},
      {label: 'fixation_saccade', color: POL_COLOR.fixation_saccade},
      {label: '実線: 5 ノード PC-ALM / 破線: BP', color: 'var(--ink-2)', dash: '5 4'},
    ],
    aria: 'Stage 3 PC-ALM と BP の軌跡比較',
  });
  document.getElementById('t-s3').innerHTML =
    '<thead><tr><th>ポリシー</th><th class="num">PC-ALM val_rel</th><th class="num">BP val_rel</th><th class="num">差 |Δ|</th><th class="num">PC-ALM ref_fixed</th><th class="num">BP ref_fixed</th><th class="num">PC-ALM pa_val_rel</th><th class="num">PC-ALM wm_rank</th></tr></thead><tbody>' +
    rows.map(({p, pc, bp, diff}) => `<tr><td><code>${p}</code></td><td class="num">${fmt(pc.last.val_rel)}</td><td class="num">${fmt(bp.last.val_rel)}</td><td class="num">${diff.toFixed(5)}</td><td class="num">${fmt(pc.posthoc.ref_fixed_val_rel)}</td><td class="num">${fmt(bp.posthoc.ref_fixed_val_rel)}</td><td class="num">${fmt(pc.last.pa_val_rel)}</td><td class="num">${fmt(pc.last.wm_rank, 2)}</td></tr>`).join('') + '</tbody>';

  let pol = 'uniform', algo = 's3_pc';
  const box = document.getElementById('s3-recon'), cap = document.getElementById('s3-recon-cap');
  const drawS3Img = () => {
    setRecon(box, `${algo}_${pol}_scene`, ['本物 (全体)', 'b_t 復元 (事後)']);
    cap.textContent = `${pol}・${algo === 's3_pc' ? '5 ノード PC-ALM' : 'BP'}（48,000 秒）の全画面復元です。`;
  };
  segment(document.getElementById('s3-img-pol'), k => { pol = k; drawS3Img(); });
  segment(document.getElementById('s3-img-algo'), k => { algo = k; drawS3Img(); });
  drawS3Img();
}

// ---- H1-H5 Verdicts ----
{
  const C = {
    ok: '<span class="chip ok">支持</span>',
    ng: '<span class="chip ng">棄却</span>',
  };
  const rows = [
    ['H1', 'S1 静止画では網羅効率最大の <code>r2</code> が誤差最小になる', 'ng', '<code>r2</code>（0.8924）が 4 ポリシー中最下位で、<code>fixation_saccade</code>（0.8524）が最小でした。'],
    ['H2', 'S2 動画では <code>fixation_saccade</code> が純時間軸で <code>uniform</code>・<code>r2</code> を上回る', 'ng', '3 周純時間軸で <code>fixation_saccade</code>（0.7337）は <code>uniform</code>（0.6538）に及びませんでした。'],
    ['H3', '<code>roomba</code> は近傍移動（||Δa|| ≤ 0.3）の予測で <code>uniform</code> を上回る', 'ng', '<code>val_rel_near</code> では <code>uniform</code>（3 周 0.7038 vs <code>roomba</code> 0.7165）が上回り、共有クエリ <code>ref_fixed_val_rel</code> でも <code>r2</code>（0.8088）と <code>uniform</code>（0.8094）が <code>roomba</code>（0.8292）を上回りました。'],
    ['H4', '第 2 段 PA 特徴 <code>E_t</code> の同時学習は <code>no_pa</code> を上回る', 'ok', 'S1 で <code>val_rel</code>（0.8861 vs 0.9442）、<code>ref_fixed_val_rel</code>（0.8641 vs 0.8732）、<code>glimpse_val_rel</code>（0.0694 vs 0.1263）、<code>wm_rank</code>（8.08 vs 3.82）のすべてで優位でした。'],
    ['H5', '5 ノード局所 PC-ALM は BP と差 0.05 未満で崩壊なく一致する', 'ok', '3 ポリシーすべてで <code>|Δ val_rel| &lt; 0.001</code>（0.00004〜0.00088）、<code>ref_fixed_val_rel</code> も <code>0.8552 vs 0.8552</code>・<code>0.8594 vs 0.8592</code>・<code>0.9052 vs 0.9052</code>、<code>used = 8.0</code>、<code>pa_val_rel &lt; 1.0</code>、<code>wm_rank &gt; 1</code> でした。'],
  ];
  document.getElementById('t-verdict').innerHTML = rows.map(([h, desc, v, why]) => `<tr><td class="mono"><b>${h}</b></td><td>${desc}</td><td>${C[v]}</td><td class="small">${why}</td></tr>`).join('');
}
})();
</script>
</body>
</html>
"""


def render_report_html(data: dict[str, Any]) -> str:
    """Render the standalone HTML document from extracted report ``data``."""
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    payload = payload.replace("</", "<\\/")
    return (
        _HTML_HEAD
        + f'<script type="application/json" id="data">{payload}</script>'
        + _HTML_TAIL
    )


def build_report(
    runs_dir: Path,
    out_path: Path,
    *,
    bench_io_path: Path | None = None,
    mujou_sha: str | None = None,
) -> Path:
    """Extract metrics from ``runs_dir`` and write standalone HTML to ``out_path``."""
    data = extract_report_data(
        runs_dir,
        bench_io_path=bench_io_path,
        mujou_sha=mujou_sha,
    )
    html = render_report_html(data)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for building ``exp/saccade/report.html``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("runs"),
        help="Root runs directory containing saccade-* batches.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("exp/saccade/report.html"),
        help="Output HTML file path.",
    )
    args = parser.parse_args(argv)
    out = build_report(args.runs_dir, args.out)
    print(f"Wrote {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
