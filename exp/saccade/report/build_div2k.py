"""Build the standalone HTML report ``exp/saccade/report-div2k.html`` from ``runs/``."""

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

POLICY_ORDER = ("r2", "uniform", "roomba", "fixation_saccade")
_CROP_COLS = (0, 3, 4, 6)
_EXPECTED_GRID_COLS = 8
_NATIVE_TILE_PX = 130  # 128 px tile + 1 px grey border on each side

_PROVENANCE = {
    "branch": "exp/2026-12-07/saccade-div2k-static",
    "dataset": "div2k-720p-10e7fd7e4048",
    "mujou_sha_default": "2590bc13b5e6be91edb2d99b4abff037562a4ad3",
    "snap_default": "594b0fbf637028c0f155a34a52144944e9c350ca",
    "fleet": "std-00..03 (RTX 4090) / mini-00 (RTX 5070 Ti)",
}

_IO_BENCH = [
    {
        "mode": "iter_from(0) ゼロコピー (mmap)",
        "workers_1_fps": 1659131.5,
        "workers_6_fps": 1837580.8,
        "zero_copy": True,
        "gil_disabled": True,
        "note": "連続 read_slice が mmap ビューを直接返します",
    },
    {
        "mode": "iter_from(0) + .clone() (実物理コピー)",
        "workers_1_fps": 3617.4,
        "workers_6_fps": 13186.0,
        "zero_copy": False,
        "gil_disabled": True,
        "note": "各フレーム 2.76 MB のコピーを含みます（学習の約 20 fps に対し十分高速です）",
    },
]

_PARAM_COUNTS: dict[str, dict[str, int]] = {
    "r2": {"total": 14451828, "wm_stage": 2583360},
    "uniform": {"total": 14451828, "wm_stage": 2583360},
    "roomba": {"total": 14451828, "wm_stage": 2583360},
    "fixation_saccade": {"total": 14451828, "wm_stage": 2583360},
    "mingru": {"total": 19095092, "wm_stage": 7226624},
    "window_vit": {"total": 19950644, "wm_stage": 8082176},
    "no_pa": {"total": 2629748, "wm_stage": 2312672},
}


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


def _encode_png_uri(
    path: Path,
    *,
    cols: Sequence[int] = _CROP_COLS,
    max_width: int = 520,
) -> str | None:
    """Encode a posthoc PNG as a lossless base64 PNG data URI.

    For standard 8-column DIV2K tiled grids (width >= 1040 and divisible by 8),
    crops cleanly to ``cols`` at native 1:1 pixel resolution (520 px for 4 cols)
    so there is zero downscale blur. Smaller synthetic images are preserved as-is.
    """
    if not path.exists():
        return None
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        if (
            rgb.width >= _EXPECTED_GRID_COLS * _NATIVE_TILE_PX
            and rgb.width % _EXPECTED_GRID_COLS == 0
        ):
            tile_w = rgb.width // _EXPECTED_GRID_COLS
            valid_cols = [c for c in cols if 0 <= c < _EXPECTED_GRID_COLS]
            if valid_cols:
                cropped = Image.new("RGB", (tile_w * len(valid_cols), rgb.height))
                for idx, col in enumerate(valid_cols):
                    box = (col * tile_w, 0, (col + 1) * tile_w, rgb.height)
                    cropped.paste(rgb.crop(box), (idx * tile_w, 0))
                rgb = cropped
        elif rgb.width > max_width:
            new_h = max(1, round(rgb.height * (max_width / rgb.width)))
            rgb = rgb.resize((max_width, new_h), Image.Resampling.NEAREST)
        buf = io.BytesIO()
        rgb.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _resolve_posthoc_png(run_dir: Path, t_end: Any, kind: str) -> Path:
    """Locate ``<kind>.png`` under ``posthoc/<t_end>/`` or fallback ``posthoc/``."""
    ph_dir = run_dir / "posthoc"
    if isinstance(t_end, (int, float)):
        cand = ph_dir / f"{float(t_end):.1f}" / f"{kind}.png"
        if cand.exists():
            return cand
    return ph_dir / f"{kind}.png"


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
    final_block = dict(res.get("final", {}))

    last_eval = evals[-1] if evals else dict(final_block.get("val", {}))
    # Prefer posthoc/evals.jsonl when present so --ref-vae metrics are included.
    last_ph = ph_list[-1] if ph_list else dict(final_block.get("posthoc", {}))
    timing = dict(final_block.get("timing", {}))

    return {
        "id": run_dir.name,
        "name": cfg.get("name", ""),
        "seed": cfg.get("seed", 0),
        "policy": data_cfg.get("policy", ""),
        "static_steps": data_cfg.get("static_steps", 32),
        "chunk_size": data_cfg.get("chunk_size", 16),
        "learner": model_cfg.get("learner", "bp"),
        "backbone": model_cfg.get("backbone", "spatial_slot"),
        "use_pa": model_cfg.get("use_pa", True),
        "compile_model": model_cfg.get("compile_model", True),
        "d_belief": model_cfg.get("d_belief", 1024),
        "optim": optim_cfg.get("kind", "rmsprop"),
        "tau": optim_cfg.get("tau", 1e5),
        "duration": measure_cfg.get("duration", res.get("t_end")),
        "t_end": res.get("t_end", measure_cfg.get("duration")),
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
                "val_rel_no_action": row.get("val_rel_no_action"),
                "val_rel_copy": row.get("val_rel_copy"),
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


def _classify_d1_arm(r: dict[str, Any]) -> str:
    bb = str(r.get("backbone", "spatial_slot"))
    if bb == "mingru":
        return "mingru"
    if bb == "window_vit":
        return "window_vit"
    if not r.get("use_pa", True):
        return "no_pa"
    return str(r.get("policy", ""))


def _d2_seed_summary(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate 3-seed Stage D2 runs into mean and sample std."""
    metrics = (
        ("val_rel", "posthoc", "val_rel"),
        ("ref_fixed", "posthoc", "ref_fixed_val_rel"),
        ("fixed", "posthoc", "fixed_val_rel"),
        ("glimpse", "posthoc", "glimpse_val_rel"),
        ("scene_rel", "posthoc", "scene_val_rel"),
        ("scene_lin", "posthoc", "scene_lin_val_rel"),
        ("pa_val_rel", "posthoc", "pa_val_rel"),
        ("used", "posthoc", "used"),
        ("wm_rank", "posthoc", "wm_rank"),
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
            vals: list[float] = []
            for r in sub:
                blk = r.get(src)
                v = blk.get(key) if isinstance(blk, dict) else None
                if v is None and src == "posthoc":
                    last_blk = r.get("last")
                    v = last_blk.get(key) if isinstance(last_blk, dict) else None
                if v is not None:
                    vals.append(float(v))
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
    return _PROVENANCE["mujou_sha_default"]


def extract_report_data(
    runs_dir: Path,
    *,
    mujou_sha: str | None = None,
) -> dict[str, Any]:
    """Extract Stage D0-D3 metrics and lossless cropped PNGs from ``runs_dir``."""
    canary_runs = _iter_runs(runs_dir / "div2k-canary-v1")
    d1_runs = _iter_runs(runs_dir / "div2k-d1-v1")
    for r in d1_runs:
        r["arm"] = _classify_d1_arm(r)
        r["batch"] = "d1"
        r["params"] = _PARAM_COUNTS.get(r["arm"], {})

    d2_raw = _iter_runs(runs_dir / "div2k-d2-v1")
    d2_no_pa: list[dict[str, Any]] = []
    d2_seeds_only: list[dict[str, Any]] = []
    for r in d2_raw:
        r["batch"] = "d2"
        if not r.get("use_pa", True):
            r["arm"] = "no_pa"
            d2_no_pa.append(r)
        else:
            r["arm"] = str(r.get("policy", ""))
            d2_seeds_only.append(r)

    d1_spatial_s0 = [
        r
        for r in d1_runs
        if r.get("backbone") == "spatial_slot" and r.get("use_pa", True)
    ]
    d2_all = sorted(
        d1_spatial_s0 + d2_seeds_only,
        key=lambda r: (
            POLICY_ORDER.index(r["policy"]) if r.get("policy") in POLICY_ORDER else 99,
            int(r.get("seed", 0)),
        ),
    )
    d2_summary = _d2_seed_summary(d2_all)

    d3_runs = _iter_runs(runs_dir / "div2k-d3-v1")
    for r in d3_runs:
        r["arm"] = f"pc_{r.get('policy', '')}"
        r["batch"] = "d3"

    # Detect snap SHA from runs if present.
    snap = _PROVENANCE["snap_default"]
    for r in d1_runs + d2_raw + d3_runs + canary_runs:
        if r.get("snap"):
            snap = str(r["snap"])
            break

    # Embed lossless 4-column cropped PNGs (520 px native width, zero downscale blur).
    images: dict[str, str] = {}

    def _add_run_img(
        batch_name: str,
        run: dict[str, Any],
        key_prefix: str,
        kinds: Sequence[str],
    ) -> None:
        rdir = runs_dir / batch_name / str(run["id"])
        for kind in kinds:
            png_path = _resolve_posthoc_png(rdir, run.get("t_end"), kind)
            uri = _encode_png_uri(png_path)
            if uri:
                images[f"{key_prefix}_{kind}"] = uri

    for r in d1_runs:
        arm = str(r["arm"])
        if arm in ("r2", "uniform"):
            _add_run_img(
                "div2k-d1-v1",
                r,
                f"d1_{arm}",
                ("scene_ctx_recon", "scene_recon", "scene_lin_recon", "glimpse_recon"),
            )
        elif arm in ("mingru", "window_vit"):
            _add_run_img(
                "div2k-d1-v1",
                r,
                f"d1_{arm}",
                ("scene_ctx_recon", "scene_recon", "scene_lin_recon"),
            )
        else:
            _add_run_img(
                "div2k-d1-v1",
                r,
                f"d1_{arm}",
                ("scene_recon", "scene_lin_recon"),
            )

    for r in d2_no_pa:
        _add_run_img(
            "div2k-d2-v1",
            r,
            "d2_no_pa",
            ("scene_recon", "scene_lin_recon", "glimpse_recon"),
        )

    for r in d3_runs:
        pol = str(r.get("policy", ""))
        kinds = (
            ("scene_ctx_recon", "scene_recon", "scene_lin_recon", "glimpse_recon")
            if pol == "r2"
            else ("scene_recon", "scene_lin_recon")
        )
        _add_run_img("div2k-d3-v1", r, f"d3_pc_{pol}", kinds)

    return {
        "meta": {
            "branch": _PROVENANCE["branch"],
            "dataset": _PROVENANCE["dataset"],
            "mujou_sha": mujou_sha or _detect_mujou_sha(),
            "snap": snap,
            "fleet": _PROVENANCE["fleet"],
        },
        "d0": {
            "io": _IO_BENCH,
            "canary": _round_sig(canary_runs[0]) if canary_runs else None,
        },
        "d1": _round_sig(d1_runs),
        "d2_all": _round_sig(d2_all),
        "d2_summary": d2_summary,
        "d2_no_pa": _round_sig(d2_no_pa[0]) if d2_no_pa else None,
        "d3": _round_sig(d3_runs),
        "img": images,
    }


_HTML_HEAD = """<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DIV2K 静止画（720p）空間統合・5 ノード局所 PC-ALM 実験報告</title>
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
h1 { font-weight: 900; font-size: clamp(1.8rem, 4.5vw, 2.55rem); letter-spacing: 0.01em; }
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

.findings { display: grid; grid-template-columns: repeat(auto-fit, minmax(14rem, 1fr)); gap: 14px; }
.finding { background: var(--panel); border: 1px solid var(--rule); border-radius: 6px; padding: 18px 20px; display: flex; flex-direction: column; gap: 8px; min-width: 0; }
.finding .k { font-family: var(--font-mono); font-size: 0.75rem; color: var(--ink-3); letter-spacing: 0.06em; }

.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(14rem, 1fr)); gap: 14px; }
.tile { background: var(--panel); border: 1px solid var(--rule); border-radius: 6px; padding: 16px 18px; display: flex; flex-direction: column; gap: 4px; }
.tile .big { font-family: var(--font-mono); font-size: 1.55rem; font-weight: 500; font-variant-numeric: tabular-nums; }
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

.tablewrap { overflow-x: auto; }
table { border-collapse: collapse; border-top: 1px solid var(--rule); font-size: 0.85rem; width: 100%; }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--rule); vertical-align: top; }
th + th, td + td { border-left: 1px solid var(--rule); }
th { font-weight: 700; color: var(--ink-2); font-size: 0.78rem; }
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

dl.terms { display: grid; grid-template-columns: minmax(9rem, 12.5rem) 1fr; gap: 10px 18px; margin: 0; max-width: 46rem; }
dl.terms dt { font-family: var(--font-mono); font-size: 0.84rem; font-weight: 500; padding-top: 2px; }
dl.terms dd { margin: 0; min-width: 0; }

.diagram { overflow-x: auto; }
.diagram svg { display: block; width: 100%; height: auto; max-width: 58rem; min-width: 560px; }
.diagram text { font-family: var(--font-body); fill: var(--ink); }
.diagram text.m { font-family: var(--font-mono); fill: var(--ink-3); }

.recon { display: grid; grid-template-columns: 7.5rem 1fr; gap: 10px; align-items: stretch; }
.recon .rows { display: grid; font-size: 0.78rem; color: var(--ink-2); line-height: 1.35; }
.recon .rows span { display: flex; align-items: center; border-top: 1px solid var(--rule); padding: 4px 0; }
.recon .rows span:first-child { border-top: none; }
.recon .frame { overflow-x: auto; }
.recon img { width: 520px; max-width: 100%; height: auto; display: block; border-radius: 4px; border: 1px solid var(--rule); image-rendering: auto; }
.col-labels { display: grid; grid-template-columns: repeat(4, 1fr); width: 520px; max-width: 100%; gap: 4px; font-size: 0.75rem; color: var(--ink-3); text-align: center; margin-top: 4px; }

.seg { display: flex; flex-wrap: wrap; gap: 6px; }
.seg button { font: inherit; font-size: 0.82rem; background: var(--panel); color: var(--ink-2); border: 1px solid var(--rule); border-radius: 999px; padding: 3px 12px; cursor: pointer; }
.seg button[aria-pressed="true"] { background: var(--accent); border-color: var(--accent); color: #fff; }
.seg button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

#tip { position: fixed; pointer-events: none; z-index: 20; background: var(--panel); color: var(--ink); border: 1px solid var(--rule); border-radius: 4px; padding: 6px 9px; font-family: var(--font-mono); font-size: 0.74rem; line-height: 1.55; box-shadow: 0 4px 14px rgba(0,0,0,0.12); max-width: 18rem; }
pre.cmd { background: var(--panel); border: 1px solid var(--rule); border-radius: 6px; padding: 12px 14px; overflow-x: auto; font-family: var(--font-mono); font-size: 0.8rem; line-height: 1.7; margin: 0; }
details.full summary { cursor: pointer; color: var(--accent); font-size: 0.9rem; }
@media (max-width: 560px) {
  dl.terms { grid-template-columns: 1fr; gap: 2px 0; }
  dl.terms dd { margin-bottom: 10px; }
  .recon { grid-template-columns: 5.2rem 1fr; gap: 6px; }
  .recon .rows { font-size: 0.68rem; }
  .chart svg { min-width: 520px; }
}
</style>
</head>
<body>
<main>
<header class="hero">
  <div class="hero-top">
    <div class="eyebrow">mujou-exp · exp/saccade · DIV2K 720p · 2026-12-07</div>
    <button type="button" class="theme-btn" id="theme-toggle">テーマ切替</button>
  </div>
  <h1>中心窩だけの観測から、空間スロット記憶で静止画全体を復元できるか</h1>
  <p class="lead">1280×720 の静止画データセット DIV2K から 128×128 の中心窩観測だけを 32 歩見て、3 段・5 ノードのモデルで画面全体の復元と行動条件付き予測を検証しました。過学習を防ぐ評価手順（<code>eval.py</code>）と 4×4 空間スロット記憶 <code>SpatialSlotMinGRU</code> を導入した結果、全画面の復元誤差 <code>scene_val_rel</code> は 0.5066（線形読出し 0.5006）まで下がりました。また、5 ノードの局所 PC-ALM も BP と 0.0001 以内で一致しました。</p>
  <div class="meta">
    <span><b>学習則</b> BP / 5 ノード局所 PC-ALM</span>
    <span><b>mujou</b> <span id="m-sha">2590bc13</span></span>
    <span><b>snap</b> <span id="m-snap">594b0fbf6370</span></span>
    <span><b>データ</b> <span id="m-data">div2k-720p-10e7fd7e4048</span>（800 train / 100 valid）</span>
    <span><b>計算</b> <span id="m-fleet">std-00..03 (RTX 4090) / mini-00 (RTX 5070 Ti)</span></span>
  </div>
  <nav class="toc" aria-label="目次">
    <a href="#findings">分かったこと</a>
    <a href="#setup">実験の仕組み</a>
    <a href="#input">入力と前処理</a>
    <a href="#d1">Stage D1 構造比較</a>
    <a href="#d2">Stage D2 3-seed・PA 効果</a>
    <a href="#d3">Stage D3 5 ノード PC-ALM</a>
    <a href="#qualitative">定性評価</a>
    <a href="#verdict">仮説の判定</a>
    <a href="#next">次に持ち込むものと課題</a>
    <a href="#repro">再現</a>
  </nav>
</header>

<section id="findings" aria-labelledby="h-findings">
  <div class="sec-head"><div class="eyebrow">結論</div><h2 id="h-findings">分かったこと</h2></div>
  <div class="findings">
    <article class="finding">
      <div class="k">Goal A · Stage D1/D2 · H_D1 支持</div>
      <h3>全画面復元 <code>scene_val_rel = 0.5066</code> を達成</h3>
      <p>過学習を防ぐ評価手順と 4×4 空間スロット記憶 <code>SpatialSlotMinGRU</code> により、held-out <code>DIV2K_valid_HR</code> で <code>scene_val_rel = 0.5066 ± 0.0069</code>（<code>SceneRidge</code> 線形読出し <code>0.5006 ± 0.0022</code>、<code>r2</code> seed 1 は <code>0.4986</code> / <code>0.4983</code>）を達成しました。総パラメータ数が約 1/4 少ないにもかかわらず、<code>StatefulMinGRUStack</code>（0.6599）と <code>CausalWindowViT</code>（0.7179）を上回りました。</p>
    </article>
    <article class="finding">
      <div class="k">Goal B-1 · Stage D1 · H_D2 支持</div>
      <h3>32 歩を重ねると予測と復元の誤差が単調に減少</h3>
      <p>1 枚あたり 32 歩のサッカードを重ねると、<code>r2</code> の <code>val_rel</code> は 0.8609 → 0.7403（-0.1206）、<code>scene_val_rel</code> は 0.8786 → 0.5109（-0.3677）、<code>scene_lin_val_rel</code> は 0.8713 → 0.5007（-0.3706）まで単調に下がりました。一方で、窓長 W=16 の <code>CausalWindowViT</code> は t=32 で全指標が悪化しました。</p>
    </article>
    <article class="finding">
      <div class="k">Goal B-2 / B-3 · Stage D2 · H_D3 / H_D4 支持</div>
      <h3>4 ポリシーの順位は 3 seed で再現し、PA も有効</h3>
      <p>4 ポリシー × 3 seed（計 12 本）の順位は、すべての seed で <code>r2 &lt; uniform &lt; roomba &lt; fixation_saccade</code>（誤差の小さい順）に一致しました。また <code>use_pa=True</code> は <code>no_pa</code> を主な指標すべてで上回り、局所復元誤差 <code>glimpse_val_rel</code> を 0.1054 から 0.0531 へほぼ半減させました。</p>
    </article>
    <article class="finding">
      <div class="k">Goal C · Stage D3 · H_D5 支持</div>
      <h3>5 ノード PC-ALM は BP と差 0.0001 以内で一致</h3>
      <p>ノード間で誤差逆伝播を使わない 5 ノード局所 <code>PC-ALM</code>（<code>compile=False</code>）は、<code>uniform</code>（0.7515 vs 0.7516, 差 0.00011）でも <code>r2</code>（0.7404 vs 0.7403, 差 0.00004）でも BP と一致し、全段で表現崩壊を起こさずに完走しました。</p>
    </article>
  </div>
</section>

<section id="setup" aria-labelledby="h-setup">
  <div class="sec-head"><div class="eyebrow">構成</div><h2 id="h-setup">実験の仕組み</h2></div>
  <div class="prose">
    <p>モデルは 3 段・5 ノード（<code>VAENode → [PAEncoderNode ⇄ PAPredictorNode] → [WorldModelNode ⇄ ActionPredictorNode]</code>）から成ります。段 1→2（<code>y_t</code>）と段 2→3（<code>E_t</code>）は <code>.detach()</code> を使った一方向の接続で、段をまたいで誤差逆伝播を流しません。第 3 段の <code>SpatialSlotMinGRU</code> は、行動空間 <code>[-1, 1]²</code> を 4×4 = 16 個の空間スロットに分け、注視点 <code>a_t</code> に近いスロットだけを更新して離れたスロットの記憶を保ちます。</p>
  </div>
  <div class="diagram">
    <svg viewBox="0 0 880 395" role="img" aria-label="3 段 5 ノード構成と SpatialSlotMinGRU 空間スロット記憶の図">
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="var(--ink-2)"/></marker>
        <marker id="arr-rev" viewBox="0 0 10 10" refX="1" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M10,0 L0,5 L10,10 z" fill="var(--accent)"/></marker>
      </defs>
      <g class="nodes"></g>
    </svg>
  </div>
  <div class="prose"><h3>指標の読み方（held-out <code>DIV2K_valid_HR</code> 100 枚で評価）</h3></div>
  <dl class="terms">
    <dt><code>val_rel</code></dt>
    <dd>世界モデルの状態 <code>b_t</code> とクエリ <code>(a_q, Δt)</code> から、予測器 <code>ActionPredictor</code> が PA 特徴 <code>E_q</code> を予測します。その MSE をターゲット分散で割った相対誤差です。<b>小さいほど良く</b>、<code>1.0</code> 未満であれば定数の平均予測を上回ります。比較対象として <code>init</code>（未学習）・<code>no_action</code>（行動なしの予測）・<code>copy</code>（直前の値の複製）も計測します。</dd>
    <dt><code>ref_fixed_val_rel</code></dt>
    <dd>予測器の出力 <code>Ê_q</code> を、全設定で共通の固定参照 VAE（D1 <code>uniform</code> seed 0）の潜在変数 <code>y_q</code> へ線形 Ridge 回帰で写像したときの予測誤差比です。<b>小さいほど良く</b>、第 2 段の表現の違いを除いて世界モデルどうしを比べるために使います（<code>fixed_val_rel</code> は各設定自身の VAE を基準にした値です）。</dd>
    <dt><code>scene_val_rel</code></dt>
    <dd>学習を止めたモデルの状態 <code>b_t</code> だけから、128×128 に縮小した全体画像を復元する評価専用 CNN（<code>SceneDecoder</code>）の相対誤差です。過学習を防ぐため、学習画像 800 枚を 720 枚と 80 枚に分けて <code>StepAdamW</code>（<code>wd=1e-2</code>）と内部 val による早期終了で学習し、切り離した held-out 100 枚で測定します。<b>1.0 未満が目標で、小さいほど良い</b>指標です。</dd>
    <dt><code>scene_lin_val_rel</code></dt>
    <dd>標準化した <code>b_t</code> から縮小した全体画像（49,152 次元）へ、<code>float64</code> の閉形式で直接線形回帰（<code>SceneRidge</code>）したときの相対誤差です。非線形デコーダが過学習する余地をなくし、表現そのものに含まれる線形な情報量を測ります（<b>小さいほど良い</b>）。</dd>
    <dt><code>glimpse_val_rel</code></dt>
    <dd>第 2 段の表現 <code>E_t</code> から、元の 128×128 中心窩画像 <code>o_t</code> を復元する <code>GlimpseDecoder</code> の相対誤差です（<b>小さいほど良い</b>）。</dd>
    <dt><code>pa_val_rel</code></dt>
    <dd>第 2 段の PA が空間矩形マスク（面積 25〜75%）を予測したときの相対誤差です。<b>1.0 未満</b>であれば第 2 段の特徴学習が成り立っています。</dd>
    <dt><code>wm_rank</code> / <code>used</code></dt>
    <dd><code>wm_rank</code> は <code>b_t</code> 群の実効ランク（<b>1 より大きければ</b>崩壊していません）、<code>used</code> は第 1 段 VAE で使われている有効チャネル数（最大 8、<b>0 より大きければ</b>崩壊していません）です。</dd>
  </dl>
</section>

<section id="input" aria-labelledby="h-input">
  <div class="sec-head"><div class="eyebrow">Stage D0 · 入力と前処理</div><h2 id="h-input">DIV2K 720p 統一キャンバスと中心窩ジオメトリ</h2></div>
  <div class="prose">
    <p>高解像度の静止画データセット <code>DIV2K</code>（<code>DIV2K_train_HR</code> 800 枚と held-out <code>DIV2K_valid_HR</code> 100 枚）を、縦横比を保ったまま <code>LANCZOS</code> で縮小して黒背景の <code>1280×720</code> キャンバス中央に配置し、非圧縮 RGB <code>uint8</code> バイナリ（<code>frames.u8</code>, 計 2.32 GiB）へ変換しました。1 枚の画像を <code>K = 32</code> ステップ（チャンク長 <code>L = 16</code> × 2 チャンク）続けて見せたあと、次の画像へ移るときにモデルの状態を完全にリセットします。</p>
  </div>
  <div class="diagram">
    <svg viewBox="0 0 880 185" role="img" aria-label="1280x720 キャンバスと中心窩ワープ (r=32, R=720 -> 128x128) の模式図" id="svg-fovea"></svg>
  </div>
  <div class="tablewrap"><table id="t-io"></table></div>
  <div class="tiles" id="d0-tiles"></div>
</section>

<section id="d1" aria-labelledby="h-d1">
  <div class="sec-head"><div class="eyebrow">Stage D1 · seed 0 · 38,400 s（15 epochs）</div><h2 id="h-d1">アーキテクチャ比較と 32 歩の文脈統合</h2></div>
  <div class="prose">
    <p><b>問い</b>　<code>SpatialSlotMinGRU</code>（14.45M）は、同条件（<code>uniform</code>, 38,400 s）の単一ベクトル型 <code>StatefulMinGRUStack</code>（19.10M）や固定長窓型 <code>CausalWindowViT</code>（19.95M, W=16）より、全画面復元 <code>scene_val_rel</code> と線形読出し <code>scene_lin_val_rel</code> を改善できるか。また、サッカード回数 <code>t = 1..32</code> が増えるにつれて誤差は単調に下がるか。</p>
    <p><b>条件</b>　4 つの走査ポリシー（<code>r2</code>, <code>uniform</code>, <code>roomba</code>, <code>fixation_saccade</code>）と比較用の 2 構造を合わせた計 6 本を、BP・seed 0・38,400 s（24,000 チャンク）で学習し、held-out <code>DIV2K_valid_HR</code> 100 枚で評価しました。</p>
  </div>
  <figure>
    <div class="fig-title">Stage D1 文脈ステップ <code>t = 1..32</code> に応じた予測誤差と全画面復元誤差の推移</div>
    <div class="seg" id="d1-ctx-metric" role="group" aria-label="文脈曲線の指標選択">
      <button type="button" data-key="scene_val_rel" aria-pressed="true">scene_val_rel(t)（CNN 全画面復元）</button>
      <button type="button" data-key="scene_lin_val_rel" aria-pressed="false">scene_lin_val_rel(t)（線形 Ridge）</button>
      <button type="button" data-key="val_rel" aria-pressed="false">val_rel(t)（行動条件付き予測）</button>
    </div>
    <div class="chart" id="c-d1-ctx"></div>
    <figcaption>横軸は 1 枚の静止画を観察したステップ数 <i>t</i>（対数軸 1..32）、縦軸は相対誤差です（小さいほど良く、破線 1.0 が定数予測です）。<code>SpatialSlotMinGRU</code>（実線）は t=32 まで単調に下がる一方、<code>CausalWindowViT</code>（緑破線, W=16）は t=16 で最小になったあと t=32 で悪化します。</figcaption>
  </figure>
  <div class="tablewrap"><table id="t-d1"></table></div>
  <figure>
    <div class="fig-title">文脈ステップ <code>t = 1, 2, 4, 8, 16, 32</code> ごとの段階的な画面復元（<code>scene_ctx_recon.png</code>, 代表 4 枚 1:1 等倍）</div>
    <div class="seg" id="d1-ctx-img-ctrl" role="group" aria-label="Stage D1 文脈画像選択">
      <button type="button" data-key="d1_r2" aria-pressed="true">SpatialSlot · r2（BP）</button>
      <button type="button" data-key="d1_uniform" aria-pressed="false">SpatialSlot · uniform（BP）</button>
      <button type="button" data-key="d1_mingru" aria-pressed="false">StatefulMinGRUStack · uniform</button>
      <button type="button" data-key="d1_window_vit" aria-pressed="false">CausalWindowViT · uniform</button>
      <button type="button" data-key="d3_pc_r2" aria-pressed="false">5 ノード PC-ALM · r2</button>
    </div>
    <div class="recon" id="d1-ctx-recon"></div>
    <figcaption id="d1-ctx-cap"></figcaption>
  </figure>
  <div class="prose">
    <p><b>図と表から読めること</b></p>
    <ul>
      <li><b>全 6 本で <code>scene_val_rel &lt; 0.75</code> と <code>scene_lin_val_rel &lt; 0.69</code> を達成しました。</b>過学習を防ぐ <code>eval.py</code> を使うと <code>StatefulMinGRUStack</code>（0.6599 / 0.6013）も 1.0 未満になったことから、先行実験で 1.0 を超えていた一因は旧評価系の過学習にあったと分かります。</li>
      <li><b>同じ <code>uniform</code> 条件で <code>SpatialSlotMinGRU</code> が比較用の 2 構造を上回りました。</b><code>scene_val_rel</code>（0.6026 vs 0.6599 / 0.7179）、<code>scene_lin_val_rel</code>（0.5575 vs 0.6013 / 0.6716）、<code>ref_fixed_val_rel</code>（0.7610 vs 0.7813 / 0.7780）のすべてで上回り、総パラメータ数も約 24〜28% 少なく済みました。</li>
      <li><b><code>CausalWindowViT</code>（W=16）で固定長窓による忘却が直接確認できました。</b><code>t=16</code> で最小値（<code>scene_val_rel = 0.6976</code>）に達したあと、最初の観測が窓から抜ける <code>t=32</code> で <code>0.7179</code> へ悪化しました。</li>
    </ul>
  </div>
</section>

<section id="d2" aria-labelledby="h-d2">
  <div class="sec-head"><div class="eyebrow">Stage D2 · 4 ポリシー × 3 seed + no_pa アブレーション</div><h2 id="h-d2">3 seed 間の再現性と第 2 段 PA の効果</h2></div>
  <div class="prose">
    <p><b>問い</b>　4 つの走査ポリシーの順位は、3 つの乱数 seed（0, 1, 2）で安定して再現するか。また、720p 静止画上の <code>SpatialSlotMinGRU</code> でも第 2 段 PA（<code>use_pa=True</code> vs <code>no_pa</code>）は有効か。</p>
  </div>
  <figure>
    <div class="fig-title">Stage D2 全 12 本（4 ポリシー × 3 seed, 38,400 s）の指標分布</div>
    <div class="dots" id="c-d2-dots"></div>
    <figcaption>点 1 つが 1 本の run（seed 0, 1, 2）です。左にあるほど誤差が小さく良い結果です。すべての run が定数予測 1.0 を下回っており、点に触れると数値が出ます。</figcaption>
  </figure>
  <div class="tablewrap"><table id="t-d2-summary"></table></div>
  <details class="full">
    <summary>全 12 本の seed ごとの数値を開く</summary>
    <div class="tablewrap" style="margin-top:10px;"><table id="t-d2-all"></table></div>
  </details>
  <figure>
    <div class="fig-title">Stage D2 学習の推移（3,840〜38,400 s, 全 12 本を重ね描き）</div>
    <div class="chart" id="c-d2-traj"></div>
    <figcaption>各ポリシーの太線は 3 seed の平均、細い半透明の線は各 seed（0, 1, 2）の結果です。約 19,200 s 以降に誤差の低下が加速し、4 つのポリシーがはっきり分かれます。</figcaption>
  </figure>
  <div class="prose"><h3>第 2 段 PA アブレーション（<code>uniform</code>, seed 0, 38,400 s）</h3></div>
  <div class="tablewrap"><table id="t-d2-nopa"></table></div>
  <div class="prose">
    <p><b>図と表から読めること</b></p>
    <ul>
      <li><b>誤差の順位 <code>r2 &lt; uniform &lt; roomba &lt; fixation_saccade</code> が 3 seed すべてで再現しました。</b>最良の <code>r2</code> は <code>scene_val_rel = 0.5066 ± 0.0069</code>、<code>scene_lin_val_rel = 0.5006 ± 0.0022</code>、<code>ref_fixed_val_rel = 0.7513 ± 0.0046</code> となり、2 位の <code>uniform</code>（0.5835 / 0.5558 / 0.7615）と標準偏差の範囲が重ならずに差がつきました。</li>
      <li><b>第 2 段 PA は主な指標すべてを改善しました。</b><code>no_pa</code> と比べて、<code>use_pa=True</code> は <code>val_rel</code>（-0.0388）、<code>ref_fixed_val_rel</code>（-0.0127）、<code>scene_val_rel</code>（-0.0121）、<code>scene_lin_val_rel</code>（-0.0157）のすべてで上回り、<code>glimpse_val_rel</code> も 0.1054 から 0.0531 へとほぼ半減しました。</li>
    </ul>
  </div>
</section>

<section id="d3" aria-labelledby="h-d3">
  <div class="sec-head"><div class="eyebrow">Stage D3 · 5 ノード局所 PC-ALM</div><h2 id="h-d3">SpatialSlotMinGRU を含む 5 ノード PC-ALM と BP の等価性</h2></div>
  <div class="prose">
    <p><b>問い</b>　空間スロット記憶とスロット対応 <code>ActionPredictor</code> を組み込んだ 5 ノード局所 <code>PC-ALM</code>（<code>mujou.run_manually</code>, <code>compile_model=False</code>）は、GPU での学習（38,400 s, seed 0）でも BP（<code>compile_model=True</code>）と <code>|Δ val_rel| &lt; 0.05</code> で表現崩壊を起こさずに一致するか。</p>
  </div>
  <div class="duo">
    <figure>
      <div class="fig-title"><code>val_rel</code> の学習推移（実線: PC-ALM / 破線: BP）</div>
      <div class="chart" id="c-d3-val"></div>
      <figcaption>3,840〜38,400 s（seed 0）。<code>r2</code>・<code>uniform</code> とも実線と破線が重なっています。</figcaption>
    </figure>
    <figure>
      <div class="fig-title">第 2 段 <code>pa_val_rel</code> の推移（実線: PC-ALM / 破線: BP）</div>
      <div class="chart" id="c-d3-pa"></div>
      <figcaption>第 2 段も BP と同じ軌道（0.5981 / 0.6069）をたどり、表現は崩壊していません。</figcaption>
    </figure>
  </div>
  <div class="tablewrap"><table id="t-d3"></table></div>
  <div class="prose">
    <p><b>図と表から読めること</b></p>
    <p><code>uniform</code> の <code>val_rel</code> の差は <b>0.00011</b>（0.7515 vs 0.7516）、<code>r2</code> の差は <b>0.00004</b>（0.7404 vs 0.7403）であり、合格基準 <code>&lt; 0.05</code> の 1/450 以下で一致しました。共通クエリの <code>ref_fixed_val_rel</code> の差も 0.00002 と 0.00009 に収まり、<code>scene_val_rel</code>（0.6020 / 0.5165）と <code>scene_lin_val_rel</code>（0.5577 / 0.5005）も BP と一致しています。一方で、学習速度は <code>BP</code>（<code>compile_model=True</code>）の 18.28〜21.03 fps に対し、<code>PC-ALM</code>（<code>compile_model=False</code>）は 9.01〜11.84 fps と約 1.5〜2.3 倍の速度差があります。</p>
  </div>
</section>

<section id="qualitative" aria-labelledby="h-qual">
  <div class="sec-head"><div class="eyebrow">定性評価</div><h2 id="h-qual">復元画像の目視観察（等倍ロスレス PNG）</h2></div>
  <div class="prose">
    <p>代表 4 枚の held-out 画像（①左右に黒余白がある縦長のペンギン、④黒背景の白いバラ、⑤暗い林床のオレンジ色のキノコ、⑦緑ボケ背景の青黄インコ）を、1:1 等倍（128×128 タイル×4 列）で並べて見比べます。</p>
  </div>
  <figure>
    <div class="fig-title">全画面復元の比較（CNN <code>SceneDecoder</code> vs 線形 <code>SceneRidge</code>、38,400 s）</div>
    <div class="seg" id="qual-scene-arm" role="group" aria-label="腕選択">
      <button type="button" data-key="d1_r2" aria-pressed="true">r2 (BP)</button>
      <button type="button" data-key="d3_pc_r2" aria-pressed="false">r2 (PC-ALM)</button>
      <button type="button" data-key="d1_uniform" aria-pressed="false">uniform (BP)</button>
      <button type="button" data-key="d3_pc_uniform" aria-pressed="false">uniform (PC-ALM)</button>
      <button type="button" data-key="d1_roomba" aria-pressed="false">roomba</button>
      <button type="button" data-key="d1_fixation_saccade" aria-pressed="false">fixation_saccade</button>
      <button type="button" data-key="d1_mingru" aria-pressed="false">StatefulMinGRUStack</button>
      <button type="button" data-key="d1_window_vit" aria-pressed="false">CausalWindowViT</button>
      <button type="button" data-key="d2_no_pa" aria-pressed="false">no_pa (uniform)</button>
    </div>
    <div class="seg" id="qual-scene-kind" role="group" aria-label="デコーダ種別">
      <button type="button" data-key="scene_recon" aria-pressed="true">CNN SceneDecoder</button>
      <button type="button" data-key="scene_lin_recon" aria-pressed="false">線形 SceneRidge</button>
    </div>
    <div class="recon" id="qual-scene-box"></div>
    <figcaption id="qual-scene-cap"></figcaption>
  </figure>
  <figure>
    <div class="fig-title">中心窩の復元比較（<code>glimpse_recon.png</code>：本物 / Stage 1 VAE / Stage 2 PA 事後復元）</div>
    <div class="seg" id="qual-glimpse-arm" role="group" aria-label="中心窩比較腕">
      <button type="button" data-key="d1_r2" aria-pressed="true">r2 (BP)</button>
      <button type="button" data-key="d3_pc_r2" aria-pressed="false">r2 (PC-ALM)</button>
      <button type="button" data-key="d1_uniform" aria-pressed="false">uniform (use_pa=True)</button>
      <button type="button" data-key="d2_no_pa" aria-pressed="false">no_pa (use_pa=False)</button>
    </div>
    <div class="recon" id="qual-glimpse-box"></div>
    <figcaption id="qual-glimpse-cap"></figcaption>
  </figure>
  <div class="prose">
    <p><b>目視観察と限界（正直な確認）</b></p>
    <ul>
      <li><b>段階的な統合と構造の差が画像にも現れました。</b><code>scene_ctx_recon.png</code> では t=1 の一様な灰褐色から、t=4 で縦長ペンギンの左右黒枠やバラの暗い背景が現れ、t=16→32 で蝶・キノコ・インコの配置と色が分かれていきます。一方、<code>StatefulMinGRUStack</code> は全体がにじみやすく、<code>CausalWindowViT</code> は t=32 で前景と背景の対比が弱まります。</li>
      <li><b>PA により局所画像の細部と色再現が保たれます。</b><code>glimpse_recon.png</code> では、<code>use_pa=True</code>（0.0531）が列 5 のペンギンの足指や岩のひび割れを滑らかに保つのに対し、<code>no_pa</code>（0.1054）では輪郭がぼやけ、岩面などにマゼンタや緑の偽色ノイズが目立ちます。</li>
      <li><b><code>PC-ALM</code> と <code>BP</code> の復元画像は視覚的にほぼ見分けがつきません。</b><code>r2</code> と <code>uniform</code> のどちらでも、対象の位置や色域、境界の形まで一致しています。</li>
      <li><b>高精細なテクスチャの復元には限界が残っています。</b>最良の <code>scene_val_rel ~ 0.51</code> でも <code>SceneDecoder</code> の出力にはぼやけが残り、高コントラストな境界にアップサンプリング由来の細かい格子状の模様（アーティファクト）が見られます。<code>SceneRidge</code> の復元にも 4×4 スロットからの線形射影による淡い縦横のしま模様が残っており、現状では「主な配置・黒余白・大域的な色域」を再現する段階にとどまっています。</li>
    </ul>
  </div>
</section>

<section id="verdict" aria-labelledby="h-verdict">
  <div class="sec-head"><div class="eyebrow">判定</div><h2 id="h-verdict">事前登録仮説 H_D1〜H_D5 の最終判定</h2></div>
  <div class="prose">
    <p>判定基準は実験を始める前に <code>plans/div2k-static.md</code> へ登録しました。評価には、学習・早期終了・Ridge 正則化選択のすべてから切り離した held-out <code>DIV2K_valid_HR</code>（100 枚）を使っています。</p>
  </div>
  <div class="tablewrap">
    <table>
      <thead><tr><th>仮説</th><th>事前に立てた予想</th><th>判定</th><th>held-out DIV2K_valid_HR の根拠</th></tr></thead>
      <tbody id="t-verdict"></tbody>
    </table>
  </div>
</section>

<section id="next" aria-labelledby="h-next">
  <div class="sec-head"><div class="eyebrow">展望</div><h2 id="h-next">次に持ち込むものと、残る課題</h2></div>
  <div class="prose">
    <p><b>次に持ち込むもの</b>　空間記憶のバックボーンには <code>SpatialSlotMinGRU</code>、走査の基準には全指標で最良だった <code>r2</code> と <code>uniform</code> を使います。また、<code>720/80</code> 分割による内部 val 早期終了と閉形式 <code>SceneRidge</code> を備えた <code>eval.py</code>、および <code>BP</code> と等価な 5 ノード局所 <code>PC-ALM</code> を次の段階へ持ち込みます。</p>
    <p><b>残る課題</b></p>
    <ul>
      <li><b>全画面復元のぼやけ（約 0.50）と格子状の模様</b>　非線形な <code>SceneDecoder</code>（0.5066）と線形な <code>SceneRidge</code>（0.5006）がほぼ同じ値であるため、現在は 4×4（16 スロット×64 次元）の線形な表現容量が上限を決めている可能性が高いです。スロットを細かくする構成（例: 8×8 や複数解像度の記憶）と、評価デコーダのアップサンプリング改善が課題です。</li>
      <li><b><code>L = 1</code> オンライン学習則と能動制御（S4）</b>　本実験では <code>L = 16</code> のチャンク処理を固定しました。今後は、確立した空間スロット構成を土台に、<code>L = 1</code> の前向き感度の定式化と能動的なサッカード・ズーム制御（S4）へ進みます。</li>
      <li><b>局所緩和の高速化（<code>PC-ALM</code> の学習速度）</b>　精度は BP と一致したものの、<code>compile_model=False</code> で動かす <code>PC-ALM</code> は 9.01〜11.84 fps にとどまり、<code>BP</code>（<code>compile_model=True</code>、18.28〜21.03 fps）に対して約 1.5〜2.3 倍の速度差があります。局所緩和の計算を高速化し、学習スループットを高めることが実装上の課題です。</li>
    </ul>
  </div>
</section>

<section id="repro" aria-labelledby="h-repro">
  <div class="sec-head"><div class="eyebrow">付録</div><h2 id="h-repro">再現</h2></div>
  <div class="prose">
    <p>全 17 本の詳しい数値記録は <a href="results/div2k_static/README.md">results/div2k_static/README.md</a>、事前登録した実験計画は <a href="plans/div2k-static.md">plans/div2k-static.md</a>、先行する Walking Tours（480p）の結果は <a href="report.html">report.html</a> にまとめています。</p>
  </div>
<pre class="cmd"># Stage D1 / D2 / D3 Fleet 実行コマンド
just fleet submit --batch div2k-d1-v1 --entry exp.saccade.main +experiment=div2k_s1 --sweep data.policy=uniform,r2,roomba,fixation_saccade --seeds 0
just fleet submit --batch div2k-d1-v1 --entry exp.saccade.main +experiment=div2k_s1 name=saccade/div2k-d1-mingru model.backbone=mingru model.d_belief=512 data.policy=uniform --seeds 0
just fleet submit --batch div2k-d1-v1 --entry exp.saccade.main +experiment=div2k_s1 name=saccade/div2k-d1-window_vit model.backbone=window_vit model.d_belief=512 data.policy=uniform --seeds 0
just fleet submit --batch div2k-d2-v1 --entry exp.saccade.main +experiment=div2k_s1 --sweep data.policy=uniform,r2,roomba,fixation_saccade --seeds 1,2
just fleet submit --batch div2k-d2-v1 --entry exp.saccade.main +experiment=div2k_s1 name=saccade/div2k-d2-no_pa model.use_pa=false data.policy=uniform --seeds 0
just fleet submit --batch div2k-d3-v1 --entry exp.saccade.main +experiment=div2k_pc --sweep data.policy=uniform,r2 --seeds 0

# この HTML レポートの再生成
uv run python -m exp.saccade.report.build_div2k</pre>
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

if (D.meta) {
  if (D.meta.mujou_sha) document.getElementById('m-sha').textContent = D.meta.mujou_sha.slice(0, 12);
  if (D.meta.snap) document.getElementById('m-snap').textContent = D.meta.snap.slice(0, 12);
  if (D.meta.dataset) document.getElementById('m-data').textContent = D.meta.dataset;
  if (D.meta.fleet) document.getElementById('m-fleet').textContent = D.meta.fleet;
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
  r2: 'var(--s2)',
  uniform: 'var(--s1)',
  roomba: 'var(--s3)',
  fixation_saccade: 'var(--s4)',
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
    if (!d) continue;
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
      if (s.hideTip) continue;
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

function setRecon(box, key, rowLabels, colLabels) {
  const uri = (D.img || {})[key];
  box.innerHTML = '';
  if (!uri) {
    box.innerHTML = '<div class="muted small">（画像なし）</div>';
    return;
  }
  const labs = document.createElement('div'); labs.className = 'rows';
  labs.style.gridTemplateRows = `repeat(${rowLabels.length}, 1fr)`;
  for (const t of rowLabels) { const s = document.createElement('span'); s.textContent = t; labs.appendChild(s); }
  const frame = document.createElement('div'); frame.className = 'frame';
  const img = document.createElement('img'); img.src = uri; img.alt = key;
  frame.appendChild(img);
  if (colLabels && colLabels.length) {
    const cl = document.createElement('div'); cl.className = 'col-labels';
    for (const c of colLabels) { const sp = document.createElement('span'); sp.textContent = c; cl.appendChild(sp); }
    frame.appendChild(cl);
  }
  box.appendChild(labs); box.appendChild(frame);
}

// ---- Architecture + SpatialSlotMinGRU diagram ----
{
  const g = document.querySelector('#setup svg .nodes');
  const nodes = [
    ['観測 o_t', '128×128', 16, 'in', 96, 36],
    ['VAENode', 'p8c8 / β-ELBO', 136, 'vae', 124, 36],
    ['PAEncoder', 'ViT-384 / 6B', 292, 'pa', 126, 36],
    ['PAPredictor', '1B / mask', 292, 'pa', 126, 128],
    ['SpatialSlotWM', '4×4×64 = 1024d', 456, 'wm', 152, 36],
    ['ActionPred', '1B Cross-Attn', 646, 'pred', 146, 36],
  ];
  for (const [title, sub, x, kind, w, y] of nodes) {
    const bh = 52;
    el('rect', {x, y, width: w, height: bh, rx: 6, fill: `var(--n-${kind})`, stroke: 'var(--ink-3)', 'stroke-width': 1}, g);
    const t = el('text', {x: x + w / 2, y: y + 22, 'text-anchor': 'middle', 'font-weight': 700, 'font-size': 13}, g); t.textContent = title;
    const u = el('text', {x: x + w / 2, y: y + 40, 'text-anchor': 'middle', 'font-size': 11, class: 'm'}, g); u.textContent = sub;
  }
  for (const [x1, x2, lbl] of [[112, 136, ''], [260, 292, 'y_t (detach)'], [418, 456, 'E_t (detach)']]) {
    el('line', {x1, x2, y1: 62, y2: 62, stroke: 'var(--ink-2)', 'stroke-width': 1.5, 'marker-end': 'url(#arr)'}, g);
    if (lbl) { const t = el('text', {x: (x1 + x2) / 2, y: 22, 'text-anchor': 'middle', 'font-size': 10, class: 'm'}, g); t.textContent = lbl; }
  }
  el('line', {x1: 355, x2: 355, y1: 88, y2: 128, stroke: 'var(--accent)', 'stroke-width': 1.5, 'marker-end': 'url(#arr)', 'marker-start': 'url(#arr-rev)'}, g);
  const tpa = el('text', {x: 365, y: 112, 'font-size': 10, class: 'm'}, g); tpa.textContent = 'PC-ALM';
  el('line', {x1: 608, x2: 646, y1: 62, y2: 62, stroke: 'var(--accent)', 'stroke-width': 1.5, 'marker-end': 'url(#arr)', 'marker-start': 'url(#arr-rev)'}, g);
  const twm = el('text', {x: 627, y: 48, 'text-anchor': 'middle', 'font-size': 10, class: 'm'}, g); twm.textContent = 'PC-ALM';
  el('rect', {x: 456, y: 136, width: 336, height: 40, rx: 6, fill: 'var(--panel)', stroke: 'var(--ink-3)', 'stroke-width': 1, 'stroke-dasharray': '4 3'}, g);
  const tp = el('text', {x: 624, y: 160, 'text-anchor': 'middle', 'font-size': 11.5}, g); tp.textContent = '評価専用（重み固定）: GlimpseDecoder / SceneDecoder / SceneRidge';
  el('line', {x1: 532, x2: 532, y1: 88, y2: 136, stroke: 'var(--ink-3)', 'stroke-width': 1.2, 'stroke-dasharray': '4 3', 'marker-end': 'url(#arr)'}, g);

  // Lower panel: SpatialSlotMinGRU 4x4 slots
  el('rect', {x: 16, y: 204, width: 848, height: 176, rx: 8, fill: 'var(--panel)', stroke: 'var(--rule)', 'stroke-width': 1}, g);
  const st = el('text', {x: 34, y: 228, 'font-weight': 700, 'font-size': 13}, g);
  st.textContent = 'SpatialSlotMinGRU の仕組み（4×4 空間スロットとガウス書き込み重み w_m(a_t)）';
  // 4x4 grid at left
  const gx0 = 38, gy0 = 246, cs = 28;
  const focusR = 1, focusC = 2; // focus around p_m = (+0.25, -0.25)
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      const dist2 = ((r - focusR) * 0.5) ** 2 + ((c - focusC) * 0.5) ** 2;
      const w = Math.exp(-dist2 / (2 * 0.4 * 0.4));
      const fill = w > 0.7 ? 'var(--s2)' : w > 0.3 ? 'var(--n-wm)' : 'var(--bg)';
      el('rect', {x: gx0 + c * cs, y: gy0 + r * cs, width: cs - 3, height: cs - 3, rx: 4, fill, stroke: 'var(--ink-3)', 'stroke-width': 1, opacity: 0.4 + 0.6 * w}, g);
    }
  }
  el('circle', {cx: gx0 + focusC * cs + 12, cy: gy0 + focusR * cs + 12, r: 5, fill: 'var(--ink)', stroke: '#fff', 'stroke-width': 1.5}, g);
  const gl = el('text', {x: gx0 + 56, y: gy0 + 124, 'text-anchor': 'middle', 'font-size': 10.5, class: 'm'}, g);
  gl.textContent = 'a_t 付近だけ強く更新';

  // Middle text box: equation & gating
  const lines = [
    ['1. 相対位置ルーティング', 'Δp_m = a_t - p_m を共通圧縮 u_hid に連結し、スロット m の担当特徴 z_in,m を生成'],
    ['2. ガウス書き込み重み', 'w_m(a_t) = exp(-||a_t - p_m||² / 2σ²)  (σ=0.4: 隣接=0.458, 2セル先=0.044)'],
    ['3. 記憶保持ゲート', 'g_m = w_m ⊙ σ(gate(z_m)) → 離れたスロットは g_m ≈ 0 で記憶 s_{t-1,m} を保持'],
    ['4. 1対1予測接続', 'b_t (16×64) を mem_proj で 16 個のメモリトークンへ写像し Cross-Attention へ渡す'],
  ];
  lines.forEach(([h, d], i) => {
    const yy = 256 + i * 29;
    const th = el('text', {x: 190, y: yy, 'font-weight': 700, 'font-size': 11.5}, g); th.textContent = h;
    const td = el('text', {x: 345, y: yy, 'font-size': 11, class: 'm'}, g); td.textContent = d;
  });
}

// ---- Fovea diagram (Stage D0) ----
{
  const svg = document.getElementById('svg-fovea');
  // 1280x720 canvas (aspect 16:9) -> width 256, height 144
  el('rect', {x: 24, y: 20, width: 256, height: 144, rx: 4, fill: '#1b1f26', stroke: 'var(--ink-3)', 'stroke-width': 1.2}, svg);
  // Portrait example inside 1280x720 zero-padded
  el('rect', {x: 96, y: 21, width: 112, height: 142, fill: 'var(--n-vae)', opacity: 0.7}, svg);
  const pt = el('text', {x: 152, y: 40, 'text-anchor': 'middle', 'font-size': 10.5, class: 'm'}, svg); pt.textContent = '1280×720 zero-pad';
  // Cutoff circle R=720px scaled (radius = 720 * (256/1280) = 144px clipped)
  el('circle', {cx: 175, cy: 96, r: 58, fill: 'none', stroke: 'var(--s2)', 'stroke-width': 1.5, 'stroke-dasharray': '4 3'}, svg);
  // Retention circle r=32px scaled (32 * 0.2 = 6.4 -> show clear circle r=14)
  el('circle', {cx: 175, cy: 96, r: 12, fill: 'var(--s2)', opacity: 0.28, stroke: 'var(--s2)', 'stroke-width': 1.8}, svg);
  el('circle', {cx: 175, cy: 96, r: 2.5, fill: 'var(--s2)'}, svg);
  const fl = el('text', {x: 24, y: 178, 'font-size': 10.5, class: 'm'}, svg);
  fl.textContent = 'r = 32 px (1:1 保持) / R = 720 px (周辺指数圧縮, β = 0.01730)';

  // Arrow to 128x128 glimpse
  el('line', {x1: 294, x2: 344, y1: 92, y2: 92, stroke: 'var(--ink-2)', 'stroke-width': 1.5, 'marker-end': 'url(#arr)'}, svg);
  el('rect', {x: 356, y: 42, width: 100, height: 100, rx: 4, fill: 'var(--n-pa)', stroke: 'var(--ink-3)', 'stroke-width': 1.2}, svg);
  const gt = el('text', {x: 406, y: 88, 'text-anchor': 'middle', 'font-weight': 700, 'font-size': 12}, svg); gt.textContent = 'o_t (128×128)';
  const gu = el('text', {x: 406, y: 106, 'text-anchor': 'middle', 'font-size': 10.5, class: 'm'}, svg); gu.textContent = '1 step = 0.1 s';

  // Episode budget box
  el('rect', {x: 486, y: 24, width: 370, height: 138, rx: 6, fill: 'var(--panel)', stroke: 'var(--rule)', 'stroke-width': 1}, svg);
  const info = [
    ['静止画エピソード', '1 枚あたり K = 32 歩（チャンク L = 16 × 2）'],
    ['画像間のリセット', 'ステップ 0 で状態・FIFO・方策を初期化'],
    ['1 epoch', '800 枚 × 32 歩 = 25,600 歩（2,560 s）'],
    ['標準の学習時間', '15 epochs = 38,400 s（384,000 歩）'],
  ];
  info.forEach(([k, v], i) => {
    const yy = 50 + i * 28;
    const tk = el('text', {x: 504, y: yy, 'font-weight': 700, 'font-size': 11.5}, svg); tk.textContent = k;
    const tv = el('text', {x: 626, y: yy, 'font-size': 11, class: 'm'}, svg); tv.textContent = v;
  });
}

// ---- Stage D0 I/O & Canary ----
{
  const io = (D.d0 || {}).io || [];
  document.getElementById('t-io').innerHTML =
    '<thead><tr><th>方式（std-00 コンテナ内で計測）</th><th class="num">1 worker (fps)</th><th class="num">6 workers (fps)</th><th>zero_copy</th><th>GIL 無効</th><th>備考</th></tr></thead><tbody>' +
    io.map(r => `<tr><td>${r.mode}</td><td class="num">${(+r.workers_1_fps).toLocaleString('en-US', {maximumFractionDigits: 1})}</td><td class="num">${(+r.workers_6_fps).toLocaleString('en-US', {maximumFractionDigits: 1})}</td><td>${r.zero_copy ? '<span class="chip ok">True</span>' : '<span class="chip mid">False</span>'}</td><td>${r.gil_disabled ? '<span class="chip ok">○</span>' : '<span class="chip ng">×</span>'}</td><td class="small">${r.note}</td></tr>`).join('') +
    '</tbody>';

  const tiles = [
    `<div class="tile"><div class="eyebrow">データ容量 (uint8 mmap)</div><div class="big">2.32 GiB</div><div class="sub">train 800 枚 (2.06 GiB) + valid 100 枚 (0.26 GiB)</div></div>`,
    `<div class="tile"><div class="eyebrow">5 ホスト sha256</div><div class="big">完全一致</div><div class="sub">std-00..03 / mini-00 ローカル NVMe</div></div>`,
  ];
  const can = (D.d0 || {}).canary;
  if (can && can.posthoc) {
    tiles.push(`<div class="tile"><div class="eyebrow">Canary (320 s / 200 steps)</div><div class="big">used=${fmt(can.posthoc.used, 0)} · ${can.status}</div><div class="sub">pa=${fmt(can.posthoc.pa_val_rel)} / scene=${fmt(can.posthoc.scene_val_rel)} / lin=${fmt(can.posthoc.scene_lin_val_rel)}</div></div>`);
  }
  document.getElementById('d0-tiles').innerHTML = tiles.join('');
}

// ---- Stage D1 ----
{
  const runs = D.d1 || [];
  const ks = [1, 2, 4, 8, 16, 32];
  const cfgMap = {
    r2: ['SpatialSlot · r2', POL_COLOR.r2, null],
    uniform: ['SpatialSlot · uniform', POL_COLOR.uniform, null],
    roomba: ['SpatialSlot · roomba', POL_COLOR.roomba, null],
    fixation_saccade: ['SpatialSlot · fixation_saccade', POL_COLOR.fixation_saccade, null],
    mingru: ['StatefulMinGRUStack · uniform', 'var(--neutral)', '6 4'],
    window_vit: ['CausalWindowViT (W=16) · uniform', '#1baf7a', '3 3'],
  };
  const order = ['r2', 'uniform', 'roomba', 'fixation_saccade', 'mingru', 'window_vit'];
  const sorted = [...runs].sort((a, b) => order.indexOf(a.arm) - order.indexOf(b.arm));

  const drawD1Chart = (metric) => {
    const prefix = metric === 'val_rel' ? 'val_rel_t' : (metric === 'scene_val_rel' ? 'scene_val_rel_t' : 'scene_lin_val_rel_t');
    const series = sorted.map(r => {
      const [label, color, dash] = cfgMap[r.arm] || [r.arm, 'var(--neutral)', null];
      const src = metric === 'val_rel' ? (r.last || {}) : (r.posthoc || {});
      return {label, color, dash, xs: ks, ys: ks.map(k => src[prefix + k]), marker: true};
    });
    const isVal = metric === 'val_rel';
    lineChart(document.getElementById('c-d1-ctx'), {
      series, xmin: 1, xmax: 32, logx: true,
      ymin: isVal ? 0.70 : 0.45, ymax: isVal ? 1.02 : 1.05,
      xticks: ks, xfmt: x => 't=' + x,
      yticks: isVal ? [0.70, 0.80, 0.90, 1.00] : [0.50, 0.65, 0.80, 0.95, 1.00],
      refs: [{y: 1.0, label: '定数予測 (1.0)'}],
      xlabel: '文脈ステップ数 t', ylabel: metric,
      legend: series.map(s => ({label: s.label, color: s.color, dash: s.dash})),
      aria: `Stage D1 ${metric} 文脈曲線`,
    });
  };
  segment(document.getElementById('d1-ctx-metric'), drawD1Chart);
  drawD1Chart('scene_val_rel');

  document.getElementById('t-d1').innerHTML =
    '<thead><tr><th>腕 (Backbone / Policy)</th><th class="num">パラメータ</th><th class="num">val_rel</th><th class="num">no_action</th><th class="num">copy</th><th class="num">pa_val_rel</th><th class="num">wm_rank</th><th class="num">ref_fixed</th><th class="num">glimpse</th><th class="num">scene_val_rel</th><th class="num">scene_lin</th><th class="num">fps</th></tr></thead><tbody>' +
    sorted.map(r => {
      const l = r.last || {}, p = r.posthoc || {};
      const paramsM = r.params && r.params.total ? (r.params.total / 1e6).toFixed(2) + 'M' : '—';
      return `<tr><td><code>${r.arm}</code></td><td class="num">${paramsM}</td><td class="num">${fmt(p.val_rel ?? l.val_rel)}</td><td class="num">${fmt(l.val_rel_no_action)}</td><td class="num">${fmt(l.val_rel_copy)}</td><td class="num">${fmt(p.pa_val_rel ?? l.pa_val_rel)}</td><td class="num">${fmt(p.wm_rank ?? l.wm_rank, 2)}</td><td class="num">${fmt(p.ref_fixed_val_rel)}</td><td class="num">${fmt(p.glimpse_val_rel)}</td><td class="num"><b>${fmt(p.scene_val_rel)}</b></td><td class="num"><b>${fmt(p.scene_lin_val_rel)}</b></td><td class="num">${fmt(r.fps, 2)}</td></tr>`;
    }).join('') + '</tbody>';

  const ctxBox = document.getElementById('d1-ctx-recon'), ctxCap = document.getElementById('d1-ctx-cap');
  const ctxRows = ['本物 (全体)', 't = 1', 't = 2', 't = 4', 't = 8', 't = 16', 't = 32'];
  const ctxCols = ['① ペンギン(縦)', '④ 白いバラ', '⑤ キノコ', '⑦ インコ'];
  const ctxCaps = {
    d1_r2: 'SpatialSlotMinGRU / r2（BP）：t=1 (0.8786) → t=32 (0.5109) にかけて、前景・背景・縦長の黒余白が段階的に鮮明になります。',
    d1_uniform: 'SpatialSlotMinGRU / uniform（BP）：t=1 (0.8850) → t=32 (0.6026)。主な配置と色合いを保っています。',
    d1_mingru: 'StatefulMinGRUStack / uniform（BP）：t=1 (0.9322) → t=32 (0.6599)。512 次元の単一ベクトルで記憶するため、全体がにじみやすい傾向があります。',
    d1_window_vit: 'CausalWindowViT / uniform（BP）：t=16 (0.6976) で最小になったあと、前半の観測が窓から抜ける t=32 (0.7179) で対比が弱まります。',
    d3_pc_r2: '5 ノード PC-ALM / r2（compile=False）：BP 版と各ステップの復元品質がほぼ見分けがつかない水準で一致しています。',
  };
  const showCtx = k => {
    setRecon(ctxBox, `${k}_scene_ctx_recon`, ctxRows, ctxCols);
    ctxCap.textContent = ctxCaps[k] || '';
  };
  segment(document.getElementById('d1-ctx-img-ctrl'), showCtx);
  showCtx('d1_r2');
}

// ---- Stage D2 3-seed + no_pa ----
{
  const pols = ['r2', 'uniform', 'roomba', 'fixation_saccade'];
  const all = D.d2_all || [];
  const groups = pols.map(p => [p, all.filter(r => r.policy === p).sort((a, b) => a.seed - b.seed).map(r => {
    const ph = r.posthoc || {}, l = r.last || {};
    return {
      name: `${p} · seed ${r.seed}`,
      color: POL_COLOR[p],
      vals: [
        ph.val_rel ?? l.val_rel,
        ph.ref_fixed_val_rel,
        ph.glimpse_val_rel,
        ph.scene_val_rel,
        ph.scene_lin_val_rel,
      ],
    };
  })]);
  dotPlot(document.getElementById('c-d2-dots'), groups, [
    {title: 'val_rel', min: 0.72, max: 0.92, ticks: [0.74, 0.80, 0.86, 0.92], digits: 4},
    {title: 'ref_fixed', min: 0.74, max: 0.85, ticks: [0.75, 0.79, 0.83], digits: 4},
    {title: 'glimpse', min: 0.045, max: 0.070, ticks: [0.05, 0.06, 0.07], digits: 4},
    {title: 'scene_val_rel', min: 0.48, max: 0.80, ticks: [0.50, 0.60, 0.70, 0.80], digits: 4},
    {title: 'scene_lin', min: 0.48, max: 0.72, ticks: [0.50, 0.60, 0.70], digits: 4},
  ]);

  const sum = D.d2_summary || [];
  const ms = (s, k, d = 4) => s[k] ? `${fmt(s[k].mean, d)} ± ${fmt(s[k].std, d)}` : '—';
  document.getElementById('t-d2-summary').innerHTML =
    '<thead><tr><th>ポリシー</th><th class="num">val_rel</th><th class="num">ref_fixed</th><th class="num">fixed</th><th class="num">glimpse</th><th class="num">scene_val_rel</th><th class="num">scene_lin</th><th class="num">pa_val_rel</th><th class="num">wm_rank</th></tr></thead><tbody>' +
    sum.map(r => `<tr><td><code>${r.policy}</code></td><td class="num">${ms(r.stats, 'val_rel')}</td><td class="num">${ms(r.stats, 'ref_fixed')}</td><td class="num">${ms(r.stats, 'fixed')}</td><td class="num">${ms(r.stats, 'glimpse')}</td><td class="num"><b>${ms(r.stats, 'scene_rel')}</b></td><td class="num"><b>${ms(r.stats, 'scene_lin')}</b></td><td class="num">${ms(r.stats, 'pa_val_rel')}</td><td class="num">${ms(r.stats, 'wm_rank', 2)}</td></tr>`).join('') + '</tbody>';

  document.getElementById('t-d2-all').innerHTML =
    '<thead><tr><th>ポリシー</th><th class="num">seed</th><th>batch</th><th>run</th><th class="num">val_rel</th><th class="num">ref_fixed</th><th class="num">glimpse</th><th class="num">scene_val_rel</th><th class="num">scene_lin</th><th class="num">pa_val_rel</th><th class="num">wm_rank</th><th class="num">fps</th></tr></thead><tbody>' +
    all.map(r => {
      const p = r.posthoc || {}, l = r.last || {};
      return `<tr><td><code>${r.policy}</code></td><td class="num">${r.seed}</td><td>${r.batch || ''}</td><td><code>${r.id}</code></td><td class="num">${fmt(p.val_rel ?? l.val_rel)}</td><td class="num">${fmt(p.ref_fixed_val_rel)}</td><td class="num">${fmt(p.glimpse_val_rel)}</td><td class="num">${fmt(p.scene_val_rel)}</td><td class="num">${fmt(p.scene_lin_val_rel)}</td><td class="num">${fmt(p.pa_val_rel ?? l.pa_val_rel)}</td><td class="num">${fmt(p.wm_rank ?? l.wm_rank, 2)}</td><td class="num">${fmt(r.fps, 2)}</td></tr>`;
    }).join('') + '</tbody>';

  // Stage D2 learning curves (mean solid + individual seeds faint)
  const d2Series = [];
  const d2Legend = [];
  for (const p of pols) {
    const sub = all.filter(r => r.policy === p && r.traj && r.traj.length);
    if (!sub.length) continue;
    d2Legend.push({label: p, color: POL_COLOR[p]});
    for (const r of sub) {
      d2Series.push({label: `${p} s${r.seed}`, color: POL_COLOR[p], width: 1.2, opacity: 0.35, hideTip: true, xs: r.traj.map(x => x.t), ys: r.traj.map(x => x.val_rel)});
    }
    const xs = sub[0].traj.map(x => x.t);
    const ys = xs.map((_, idx) => {
      const vs = sub.map(r => r.traj[idx] && r.traj[idx].val_rel).filter(v => v != null);
      return vs.length ? vs.reduce((a, b) => a + b, 0) / vs.length : null;
    });
    d2Series.push({label: `${p} (3-seed 平均)`, color: POL_COLOR[p], width: 2.6, xs, ys, marker: true});
  }
  lineChart(document.getElementById('c-d2-traj'), {
    series: d2Series, xmin: 0, xmax: 38400, ymin: 0.72, ymax: 1.02,
    xticks: [0, 9600, 19200, 28800, 38400], xfmt: t => (t / 1000).toFixed(1) + 'k s',
    yticks: [0.75, 0.80, 0.85, 0.90, 0.95, 1.00],
    refs: [{y: 1.0, label: '1.0'}], xlabel: 'ストリーム時刻', ylabel: 'val_rel',
    legend: d2Legend, aria: 'Stage D2 学習推移',
  });

  // no_pa comparison table
  const uS0 = all.find(r => r.policy === 'uniform' && r.seed === 0);
  const noPa = D.d2_no_pa;
  const rowsPa = [];
  if (uS0 && noPa) {
    const pu = uS0.posthoc || {}, pn = noPa.posthoc || {};
    const diff = (k) => (pu[k] != null && pn[k] != null) ? (pu[k] - pn[k]).toFixed(4) : '—';
    rowsPa.push(`<tr><td><code>use_pa=True</code> (<code>uniform</code>)</td><td class="num">${fmt(pu.val_rel)}</td><td class="num">${fmt(pu.ref_fixed_val_rel)}</td><td class="num">${fmt(pu.fixed_val_rel)}</td><td class="num">${fmt(pu.glimpse_val_rel)}</td><td class="num">${fmt(pu.scene_val_rel)}</td><td class="num">${fmt(pu.scene_lin_val_rel)}</td><td class="num">${fmt(pu.wm_rank, 2)}</td></tr>`);
    rowsPa.push(`<tr><td><code>use_pa=False</code> (<code>no_pa</code>)</td><td class="num">${fmt(pn.val_rel)}</td><td class="num">${fmt(pn.ref_fixed_val_rel)}</td><td class="num">${fmt(pn.fixed_val_rel)}</td><td class="num">${fmt(pn.glimpse_val_rel)}</td><td class="num">${fmt(pn.scene_val_rel)}</td><td class="num">${fmt(pn.scene_lin_val_rel)}</td><td class="num">${fmt(pn.wm_rank, 2)}</td></tr>`);
    rowsPa.push(`<tr><td><b>PA ありの改善幅 (True − False)</b></td><td class="num"><b>${diff('val_rel')}</b></td><td class="num"><b>${diff('ref_fixed_val_rel')}</b></td><td class="num"><b>${diff('fixed_val_rel')}</b></td><td class="num"><b>${diff('glimpse_val_rel')}</b></td><td class="num"><b>${diff('scene_val_rel')}</b></td><td class="num"><b>${diff('scene_lin_val_rel')}</b></td><td class="num">—</td></tr>`);
  }
  document.getElementById('t-d2-nopa').innerHTML =
    '<thead><tr><th>構成</th><th class="num">val_rel</th><th class="num">ref_fixed</th><th class="num">fixed</th><th class="num">glimpse</th><th class="num">scene_val_rel</th><th class="num">scene_lin</th><th class="num">wm_rank</th></tr></thead><tbody>' +
    rowsPa.join('') + '</tbody>';
}

// ---- Stage D3 PC-ALM vs BP ----
{
  const d3 = D.d3 || [];
  const d1 = D.d1 || [];
  const pols = ['uniform', 'r2'];
  const valSeries = [], paSeries = [], rows = [];
  for (const p of pols) {
    const pc = d3.find(r => r.policy === p);
    const bp = d1.find(r => r.arm === p && r.seed === 0);
    if (pc) {
      valSeries.push({label: `${p} PC-ALM`, color: POL_COLOR[p], dash: null, xs: pc.traj.map(x => x.t), ys: pc.traj.map(x => x.val_rel)});
      paSeries.push({label: `${p} PC-ALM`, color: POL_COLOR[p], dash: null, xs: pc.traj.map(x => x.t), ys: pc.traj.map(x => x.pa_val_rel)});
    }
    if (bp) {
      valSeries.push({label: `${p} BP`, color: POL_COLOR[p], dash: '5 4', xs: bp.traj.map(x => x.t), ys: bp.traj.map(x => x.val_rel)});
      paSeries.push({label: `${p} BP`, color: POL_COLOR[p], dash: '5 4', xs: bp.traj.map(x => x.t), ys: bp.traj.map(x => x.pa_val_rel)});
    }
    if (pc && bp) {
      const pp = pc.posthoc || {}, pb = bp.posthoc || {};
      const dv = Math.abs((pp.val_rel ?? pc.last.val_rel) - (pb.val_rel ?? bp.last.val_rel));
      const dr = (pp.ref_fixed_val_rel != null && pb.ref_fixed_val_rel != null) ? Math.abs(pp.ref_fixed_val_rel - pb.ref_fixed_val_rel) : null;
      rows.push({p, pc, bp, dv, dr});
    }
  }
  const lg = [
    {label: 'r2', color: POL_COLOR.r2},
    {label: 'uniform', color: POL_COLOR.uniform},
    {label: '実線: 5 ノード PC-ALM / 破線: BP', color: 'var(--ink-2)', dash: '5 4'},
  ];
  lineChart(document.getElementById('c-d3-val'), {
    series: valSeries, xmin: 0, xmax: 38400, ymin: 0.72, ymax: 1.02,
    xticks: [0, 9600, 19200, 28800, 38400], xfmt: t => (t / 1000).toFixed(1) + 'k s',
    yticks: [0.75, 0.80, 0.85, 0.90, 0.95, 1.00], refs: [{y: 1.0, label: '1.0'}],
    xlabel: 'ストリーム時刻', ylabel: 'val_rel', legend: lg, aria: 'Stage D3 val_rel 軌跡比較',
  });
  lineChart(document.getElementById('c-d3-pa'), {
    series: paSeries, xmin: 0, xmax: 38400, ymin: 0.25, ymax: 0.65,
    xticks: [0, 9600, 19200, 28800, 38400], xfmt: t => (t / 1000).toFixed(1) + 'k s',
    yticks: [0.30, 0.40, 0.50, 0.60],
    xlabel: 'ストリーム時刻', ylabel: 'pa_val_rel', legend: lg, aria: 'Stage D3 pa_val_rel 軌跡比較',
  });

  document.getElementById('t-d3').innerHTML =
    '<thead><tr><th>ポリシー</th><th>手法</th><th class="num">val_rel</th><th class="num">|Δ val_rel|</th><th class="num">ref_fixed</th><th class="num">|Δ ref_fixed|</th><th class="num">glimpse</th><th class="num">scene_val_rel</th><th class="num">scene_lin</th><th class="num">pa_val_rel</th><th class="num">wm_rank</th><th class="num">fps</th></tr></thead><tbody>' +
    rows.flatMap(({p, pc, bp, dv, dr}) => {
      const pb = bp.posthoc || {}, pp = pc.posthoc || {};
      return [
        `<tr><td><code>${p}</code></td><td>BP (compile=True)</td><td class="num">${fmt(pb.val_rel)}</td><td class="num">—</td><td class="num">${fmt(pb.ref_fixed_val_rel)}</td><td class="num">—</td><td class="num">${fmt(pb.glimpse_val_rel)}</td><td class="num">${fmt(pb.scene_val_rel)}</td><td class="num">${fmt(pb.scene_lin_val_rel)}</td><td class="num">${fmt(pb.pa_val_rel)}</td><td class="num">${fmt(pb.wm_rank, 2)}</td><td class="num">${fmt(bp.fps, 2)}</td></tr>`,
        `<tr><td><code>${p}</code></td><td><b>5-node PC-ALM</b> (compile=False)</td><td class="num"><b>${fmt(pp.val_rel)}</b></td><td class="num"><b>${dv.toFixed(5)}</b></td><td class="num"><b>${fmt(pp.ref_fixed_val_rel)}</b></td><td class="num"><b>${dr == null ? '—' : dr.toFixed(5)}</b></td><td class="num">${fmt(pp.glimpse_val_rel)}</td><td class="num">${fmt(pp.scene_val_rel)}</td><td class="num">${fmt(pp.scene_lin_val_rel)}</td><td class="num">${fmt(pp.pa_val_rel)}</td><td class="num">${fmt(pp.wm_rank, 2)}</td><td class="num">${fmt(pc.fps, 2)}</td></tr>`,
      ];
    }).join('') + '</tbody>';
}

// ---- Qualitative PNG comparisons ----
{
  const colsScene = ['① ペンギン(縦)', '④ 白いバラ', '⑤ キノコ', '⑦ インコ'];
  let sArm = 'd1_r2', sKind = 'scene_recon';
  const sBox = document.getElementById('qual-scene-box'), sCap = document.getElementById('qual-scene-cap');
  const findRun = k => {
    if (k === 'd2_no_pa') return D.d2_no_pa;
    if (k.startsWith('d3_')) return (D.d3 || []).find(r => r.arm === k.slice(3));
    return (D.d1 || []).find(r => r.arm === k.slice(3));
  };
  const drawScene = () => {
    const r = findRun(sArm);
    const ph = (r && r.posthoc) || {};
    const metricVal = sKind === 'scene_recon' ? `scene_val_rel = ${fmt(ph.scene_val_rel)}` : `scene_lin_val_rel = ${fmt(ph.scene_lin_val_rel)}`;
    const row2 = sKind === 'scene_recon' ? 'SceneDecoder' : 'SceneRidge (線形)';
    setRecon(sBox, `${sArm}_${sKind}`, ['本物 (全体)', row2], colsScene);
    sCap.textContent = `${sArm}（${metricVal}）。主な配置と縦長の黒余白、前景と背景の色分けを再現していますが、CNN 復元では境界付近に格子状アーティファクト、線形 Ridge では 4×4 スロット由来の淡いしま模様が見られます。`;
  };
  segment(document.getElementById('qual-scene-arm'), k => { sArm = k; drawScene(); });
  segment(document.getElementById('qual-scene-kind'), k => { sKind = k; drawScene(); });
  drawScene();

  let gArm = 'd1_r2';
  const gBox = document.getElementById('qual-glimpse-box'), gCap = document.getElementById('qual-glimpse-cap');
  const drawGlimpse = () => {
    const r = findRun(gArm);
    const ph = (r && r.posthoc) || {};
    const row3 = gArm === 'd2_no_pa' ? 'VAE 潜在直接 (no_pa)' : 'Stage 2 PA (事後)';
    setRecon(gBox, `${gArm}_glimpse_recon`, ['本物 o_t', 'Stage 1 VAE', row3], ['列 1', '列 4', '列 5 (ペンギンの足元)', '列 7']);
    gCap.textContent = `${gArm}（glimpse_val_rel = ${fmt(ph.glimpse_val_rel)}）。use_pa=True ではペンギンの足指（列 5）や岩のひび割れが滑らかに保たれる一方、no_pa（0.1054）では輪郭がぼやけ、岩面などに偽色ノイズが出ます。`;
  };
  segment(document.getElementById('qual-glimpse-arm'), k => { gArm = k; drawGlimpse(); });
  drawGlimpse();
}

// ---- H_D1 - H_D5 Verdicts ----
{
  const C = {ok: '<span class="chip ok">支持</span>', ng: '<span class="chip ng">棄却</span>'};
  const rows = [
    ['H_D1', '<code>SpatialSlotMinGRU</code> と過学習を防ぐ評価により <code>scene_val_rel &lt; 1.0</code> と <code>scene_lin_val_rel &lt; 1.0</code> を両方達成し、同条件（<code>uniform</code>）の <code>StatefulMinGRUStack</code> と <code>CausalWindowViT</code> を上回る', 'ok', '<code>uniform</code> seed 0 で <code>0.6026 / 0.5575</code>（最良 <code>r2</code> 3-seed 平均 <code>0.5066 / 0.5006</code>）を達成し、<code>StatefulMinGRUStack</code>（0.6599 / 0.6013）と <code>CausalWindowViT</code>（0.7179 / 0.6716）を上回りました。'],
    ['H_D2', '第 1 層の <code>val_rel</code> が 3 つの比較対象（<code>init</code>, <code>no_action</code>, <code>copy</code>）を下回り、<code>t = 1..32</code> で全指標が単調に改善する', 'ok', 'すべての設定で <code>val_rel</code>（0.7403–0.8505）が <code>init</code>（定数ゼロ予測 1.0、個別ログなし）、<code>no_action</code>（1.0792–1.1328）、<code>copy</code>（1.7505–1.8826）を下回りました。また <code>SpatialSlotMinGRU</code> は <code>t=1→32</code> で単調に減少しました（<code>r2</code>: <code>val_rel</code> -0.1206、<code>scene</code> -0.3677、<code>scene_lin</code> -0.3706）。'],
    ['H_D3', '広域を均等に走る <code>r2</code> と <code>uniform</code> が <code>roomba</code> と <code>fixation_saccade</code> を上回り、3 seed で順位が再現する', 'ok', '4 ポリシー × 3 seed の全 12 本で順位 <code>r2 &lt; uniform &lt; roomba &lt; fixation_saccade</code> が再現し、<code>scene_val_rel</code> は 0.5066 ± 0.0069 &lt; 0.5835 ± 0.0193 &lt; 0.7024 ± 0.0143 &lt; 0.7508 ± 0.0009 でした。'],
    ['H_D4', '720p 静止画上の <code>SpatialSlotMinGRU</code> でも <code>use_pa=True</code> が <code>no_pa</code> を上回る', 'ok', '<code>uniform</code> seed 0 で <code>val_rel</code>（0.7516 vs 0.7904）、<code>ref_fixed</code>（0.7610 vs 0.7737）、<code>glimpse</code>（0.0531 vs 0.1054）、<code>scene</code>（0.6026 vs 0.6147）、<code>scene_lin</code>（0.5575 vs 0.5732）のすべてで上回りました。'],
    ['H_D5', '<code>SpatialSlotMinGRU</code> を含む 5 ノード局所 <code>PC-ALM</code> が単体 float64 (&lt;1e-10) と GPU 学習（|Δ val_rel| &lt; 0.05, 非崩壊）の両方で BP と一致する', 'ok', 'GPU 38,400 s 学習で BP との差は <code>uniform</code> が 0.00011、<code>r2</code> が 0.00004（<code>|Δ ref_fixed| &lt;= 0.00009</code>）に収まり、全段で崩壊なく完走しました（<code>used = 8.0</code>, <code>pa ≈ 0.60</code>, <code>wm_rank = 7.01, 8.39</code>）。'],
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
    mujou_sha: str | None = None,
) -> Path:
    """Extract DIV2K metrics from ``runs_dir`` and write standalone HTML."""
    data = extract_report_data(runs_dir, mujou_sha=mujou_sha)
    html = render_report_html(data)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for building ``exp/saccade/report-div2k.html``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("runs"),
        help="Root runs directory containing div2k-* batches.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("exp/saccade/report-div2k.html"),
        help="Output HTML file path.",
    )
    args = parser.parse_args(argv)
    out = build_report(args.runs_dir, args.out)
    print(f"Wrote {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
