"""Build ``exp/vision/report-vae-pa-stream.html``, the standalone report of the
Causal Online Stream VAE -> PA experiments (Wave S1 sweep/B=1/PC-ALM calibration,
Wave S2 10-loop 480k-video-sec continuous stream + 87M + PC-ALM, intermediate
loop trajectory s2mid, and direct comparison against i.i.d. v2s6), from NAS run
logs and ``vae_pa_stream.html.in``.

Usage::

    # Extract JSON on NAS:
    python -m exp.vision.report.build_vae_pa_stream --runs /nas/geson/mujou-exp/runs \\
        --extract-only /tmp/vae_pa_stream_data.json
    # Render HTML locally:
    uv run python -m exp.vision.report.build_vae_pa_stream --data /tmp/vae_pa_stream_data.json
"""

import argparse
import json
from pathlib import Path
from typing import Any

from exp.vision.report.build_vae_pa import (
    _downsample_indices,
    _encode_png,
    _extract_v2_stage,
    _r,
    _train_curve,
    render,
)

HERE = Path(__file__).parent
ROOT = HERE.parents[2]

S1_RUNS = (
    "s1-adam-tv2400-t1e5-c10",
    "s1-adam-tv2400-t3e4-c10",
    "s1-adam-t3e4-c10",
    "s1-adam-t1e5-c10",
    "s1-adam-t3e5-c10",
    "s1-pc-adam-t1e5-c10",
    "s1-b1-adam-t1e5",
    "s1-rms-t3e4-c10",
    "s1-rms-t1e5-c10",
    "s1-rms-t3e5-c10",
    "s1-b1-rms-t1e5",
)

S2_RUNS = (
    "s2-bp-s512-c10-10loop",
    "s2-pc-s512-c10-10loop",
    "s2-bp-b87-c10-10loop",
    "s2-bp-s512-b1-2loop",
    "s2-bp-s512-c10-10loop-wd",
    "s2-bp-s512-c10-10loop-alt",
)

IID_CURVES = {
    "v2s6_bp_s512_60k": "vae-pa-v2-s6/runs/v2s6-bp-s512-60k",
    "v2s6_pc_s512_30k": "vae-pa-v2-s6/runs/v2s6-pc-s512-30k",
    "v2s6_bp_b87_60k": "vae-pa-v2-s6/runs/v2s6-bp-b87-60k",
    "v2s6_bp_l304_50k": "vae-pa-v2-s6/runs/v2s6-bp-l304-50k",
    "v2s6_bp_g1b_20k": "vae-pa-v2-s6/runs/v2s6-bp-g1b-20k",
}

RECON_SPECS = {
    "s1_win_6k": "vae-pa-stream/s1/runs/s1-adam-tv2400-t1e5-c10/recon/006000.png",
    "s1_collapse_6k": "vae-pa-stream/s1/runs/s1-adam-tv2400-t3e4-c10/recon/006000.png",
    "s1_pc_6k": "vae-pa-stream/s1/runs/s1-pc-adam-t1e5-c10/recon/006000.png",
    "s1_b1_60k": "vae-pa-stream/s1/runs/s1-b1-adam-t1e5/recon/060000.png",
    "s2_bp_6k": "vae-pa-stream/s2/runs/s2-bp-s512-c10-10loop/recon/006000.png",
    "s2_bp_12k": "vae-pa-stream/s2/runs/s2-bp-s512-c10-10loop/recon/012000.png",
    "s2_bp_30k": "vae-pa-stream/s2/runs/s2-bp-s512-c10-10loop/recon/030000.png",
    "s2_bp_60k": "vae-pa-stream/s2/runs/s2-bp-s512-c10-10loop/recon/060000.png",
    "s2_pc_60k": "vae-pa-stream/s2/runs/s2-pc-s512-c10-10loop/recon/060000.png",
    "s2_b87_60k": "vae-pa-stream/s2/runs/s2-bp-b87-c10-10loop/recon/060000.png",
    "s2_b1_120k": "vae-pa-stream/s2/runs/s2-bp-s512-b1-2loop/recon/120000.png",
    "s2_wd_60k": "vae-pa-stream/s2/runs/s2-bp-s512-c10-10loop-wd/recon/060000.png",
    "s2_alt_60k": "vae-pa-stream/s2/runs/s2-bp-s512-c10-10loop-alt/recon/060000.png",
    "iid_v2s6_60k": "vae-pa-v2-s6/runs/v2s6-bp-s512-60k/recon/060000.png",
}


def _stream_curve(run_dir: Path, max_points: int = 160) -> dict[str, Any]:
    """Extract prequential stream metrics and validation trajectory from a run."""
    rows = [
        json.loads(ln)
        for ln in (run_dir / "train.jsonl").read_text().splitlines()
        if ln.strip()
    ]
    sel = _downsample_indices(len(rows), max_points) if rows else []

    def _col(key: str, digits: int = 4) -> list[float | None]:
        out: list[float | None] = []
        for i in sel:
            v = rows[i].get(key)
            out.append(_r(float(v), digits) if v is not None else None)
        return out

    out: dict[str, Any] = {
        "step": [int(rows[i]["step"]) for i in sel],
        "stacks": [int(rows[i].get("stacks_seen", 0)) for i in sel],
        "video_sec": _col("video_sec", 6),
        "video_loops": _col("video_loops", 5),
        "elbo": _col("elbo", 4),
        "pa": _col("pa", 4),
        "pa_fut": _col("pa_fut", 4),
        "pa_past": _col("pa_past", 4),
        "pa_tube": _col("pa_tube", 4),
        "loss": _col("loss", 4),
        "grad_vae": _col("grad_vae", 4),
        "grad_pa": _col("grad_pa", 4),
        "log_sigma": _col("log_sigma", 4),
    }
    if rows:
        last = rows[-1]
        final_step = int(last["step"])
        sec = float(last["sec"]) if last.get("sec") is not None else None
        mem = float(last["max_mem"]) if last.get("max_mem") is not None else None
        out["perf"] = {
            "final_step": final_step,
            "stacks_seen": int(last.get("stacks_seen", 0)),
            "video_sec": _r(float(last.get("video_sec", 0.0)), 6),
            "video_loops": _r(float(last.get("video_loops", 0.0)), 4),
            "wall_sec": _r(sec, 5),
            "ms_per_step": (
                _r(sec * 1000.0 / final_step, 4)
                if sec is not None and final_step > 0
                else None
            ),
            "max_mem_gb": _r(mem, 4),
        }

    val_path = run_dir / "val.jsonl"
    if val_path.exists():
        vrows = [
            json.loads(ln) for ln in val_path.read_text().splitlines() if ln.strip()
        ]
        vsel = _downsample_indices(len(vrows), max_points) if vrows else []
        out["val_step"] = [int(vrows[i]["step"]) for i in vsel]
        out["val_loops"] = [
            _r(float(vrows[i].get("video_loops", 0.0)), 4) for i in vsel
        ]
        out["val_mse"] = [
            _r(float(vrows[i]["val_mse"]), 4)
            if vrows[i].get("val_mse") is not None
            else None
            for i in vsel
        ]
        out["val_rel"] = [
            _r(float(vrows[i]["val_rel"]), 4)
            if vrows[i].get("val_rel") is not None
            else None
            for i in vsel
        ]
        out["rank"] = [
            _r(float(vrows[i]["rank"]), 3) if vrows[i].get("rank") is not None else None
            for i in vsel
        ]
        out["used"] = [vrows[i].get("used") for i in vsel]
    return out


def _viz_highlight(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    raw = json.loads(path.read_text())
    pa_meta = raw["panel_a"]
    pick_a = [i for i in (3, 15, 20, 11) if i < len(pa_meta["scenes"])]
    return {
        "labels": pa_meta["labels"],
        "panel_a_metrics": pa_meta["metrics"],
        "panel_a_samples": [pa_meta["scenes"][i] for i in pick_a],
        "panel_b": {
            "model": raw["panel_b"]["model"],
            "summary": raw["panel_b"]["summary"],
            "extra_model": (raw.get("panel_b_extra") or {}).get("model"),
            "extra_summary": (raw.get("panel_b_extra") or {}).get("summary"),
        },
        "panel_d": {
            "model": raw["panel_d"]["model"],
            "summary": raw["panel_d"]["summary"],
            "sample": raw["panel_d"]["rows"][2]
            if len(raw["panel_d"]["rows"]) > 2
            else None,
            "extra_model": (raw.get("panel_d_extra") or {}).get("model"),
            "extra_summary": (raw.get("panel_d_extra") or {}).get("summary"),
            "extra_sample": (
                raw["panel_d_extra"]["rows"][2]
                if raw.get("panel_d_extra") and len(raw["panel_d_extra"]["rows"]) > 2
                else None
            ),
        },
    }


def extract(runs: Path) -> dict[str, Any]:
    """Extract all verified Stream VAE -> PA logs, judges, k=256 diags, and lossless PNGs."""
    s1_dir = runs / "vae-pa-stream" / "s1"
    s2_dir = runs / "vae-pa-stream" / "s2"
    mid_dir = runs / "vae-pa-stream" / "s2mid"
    iid_dir = runs / "vae-pa-v2-s6"

    ref_s1, s1_zur = _extract_v2_stage(s1_dir / "stream-s1-judge-zurich.json")
    _, s1_val = _extract_v2_stage(s1_dir / "stream-s1-judge-val.json")

    _, s2_zur = _extract_v2_stage(s2_dir / "stream-s2-judge-zurich.json")
    _, s2_val = _extract_v2_stage(s2_dir / "stream-s2-judge-val.json")

    _, mid_zur = _extract_v2_stage(mid_dir / "stream-s2mid-judge-zurich.json")
    _, mid_val = _extract_v2_stage(mid_dir / "stream-s2mid-judge-val.json")

    _, iid_zur = _extract_v2_stage(iid_dir / "v2-s6-judge-zurich.json")

    return {
        "ref": ref_s1,
        "s1": {
            "zurich": s1_zur,
            "val": s1_val,
            "diag": json.loads((s1_dir / "diag_k256" / "summary.json").read_text()),
            "curves": {
                r: _stream_curve(s1_dir / "runs" / r)
                for r in S1_RUNS
                if (s1_dir / "runs" / r / "train.jsonl").exists()
            },
        },
        "s2": {
            "zurich": s2_zur,
            "val": s2_val,
            "diag": json.loads((s2_dir / "diag_k256" / "summary.json").read_text()),
            "curves": {
                r: _stream_curve(s2_dir / "runs" / r)
                for r in S2_RUNS
                if (s2_dir / "runs" / r / "train.jsonl").exists()
            },
        },
        "s2mid": {
            "zurich": mid_zur,
            "val": mid_val,
            "diag": json.loads((mid_dir / "diag_k256" / "summary.json").read_text()),
        },
        "iid_v2s6": {
            "zurich": iid_zur,
            "diag": json.loads((iid_dir / "diag_k256" / "summary.json").read_text()),
            "curves": {
                k: _train_curve(runs / rel, max_points=140)
                for k, rel in IID_CURVES.items()
                if (runs / rel / "train.jsonl").exists()
            },
        },
        "recon": {
            k: _encode_png(runs / rel)
            for k, rel in RECON_SPECS.items()
            if (runs / rel).exists()
        },
        "viz_highlights": {
            "stream": _viz_highlight(
                runs / "vae-pa-stream" / "viz-stream" / "viz_summary.json"
            ),
            "vs_iid": _viz_highlight(
                runs / "vae-pa-stream" / "viz-vs-iid" / "viz_summary.json"
            ),
        },
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--runs", type=Path, default=Path("/nas/geson/mujou-exp/runs"))
    ap.add_argument("--data", type=Path, help="pre-extracted JSON instead of --runs")
    ap.add_argument("--extract-only", type=Path, help="write JSON and exit")
    ap.add_argument("--template", type=Path, default=HERE / "vae_pa_stream.html.in")
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "exp" / "vision" / "report-vae-pa-stream.html",
    )
    args = ap.parse_args(argv)
    data = (
        json.loads(args.data.read_text())
        if args.data is not None
        else extract(args.runs)
    )
    if args.extract_only is not None:
        args.extract_only.parent.mkdir(parents=True, exist_ok=True)
        args.extract_only.write_text(
            json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        )
        print(f"{args.extract_only}: {args.extract_only.stat().st_size} bytes")
        return
    render(data, args.template, args.out)


if __name__ == "__main__":
    main()
