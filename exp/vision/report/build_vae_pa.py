"""Build ``exp/vision/report-vae-pa.html``, the standalone report of the
two-level VAE -> PA experiments (v1 P1-P3, P3-t16, and v2 Stage 1a-3 with
HybridNorm, Arm G2, 512x8 scaling, and 512x8 PC-ALM), from NAS run logs and
the page template ``vae_pa.html.in`` next to this file.

Usage::

    # On a host with /nas/geson/mujou-exp/runs mounted (extract + render):
    uv run python -m exp.vision.report.build_vae_pa --runs /nas/geson/mujou-exp/runs

    # Or extract compact JSON on NAS, then render locally from --data:
    python -m exp.vision.report.build_vae_pa --runs /nas/geson/mujou-exp/runs \
        --extract-only /tmp/vae_pa_data.json
    uv run python -m exp.vision.report.build_vae_pa --data /tmp/vae_pa_data.json
"""

import argparse
import base64
import io
import json
import math
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from exp.lib.dynpred import mean_log
from exp.vision.results.foundation.judge_fnd import gru_summary, pair

HERE = Path(__file__).parent
ROOT = HERE.parents[2]
PLACEHOLDER = "/*__DATA__*/"

STAGE_JUDGES = (
    ("p1", "vae-pa/p1-judge.json"),
    ("p2", "vae-pa-p2/p2-judge.json"),
    ("p2b", "vae-pa-p2b/p2b-judge.json"),
    ("p2c", "vae-pa-p2c/p2c-judge.json"),
    ("p2d", "vae-pa-p2d/p2d-judge.json"),
    ("p3", "vae-pa-p3/p3-judge.json"),
    ("p3t16", "vae-pa-p3-t16/p3-t16-judge.json"),
)

V2_JUDGES = (
    ("v2s1a", "vae-pa-v2-s1a/v2-s1a-judge-zurich.json"),
    ("v2s1b", "vae-pa-v2-s1b/v2-s1b-judge-zurich.json"),
    ("v2s2", "vae-pa-v2-s2/v2-s2-judge-zurich.json"),
    ("v2s3", "vae-pa-v2-s3/v2-s3-judge-zurich.json"),
    ("v2s4", "vae-pa-v2-s4/v2-s4-judge-zurich.json"),
    ("v2s5", "vae-pa-v2-s5/v2-s5-judge-zurich.json"),
    ("v2s6", "vae-pa-v2-s6/v2-s6-judge-zurich.json"),
)

CURVE_RUNS = {
    "bp_ds8hi_s0": "vae-pa-p2c/runs/p2c-ds8-lin-hi",
    "pc_ds8hi_s0": "vae-pa-p3/runs/p3-pc-ds8-lin-hi-s0",
    "bp_ls8_s0": "vae-pa-p2d/runs/p2d-ls8-pa2e-4",
    "pc_ls8_s0": "vae-pa-p3/runs/p3-pc-ls8-s0",
    "v2g2_bp_256": "vae-pa-v2-s2/runs/v2g2-hyb-pb1",
    "v2g2_pc_256": "vae-pa-v2-s2/runs/v2g2-pc-hyb-pb1",
    "v2g2_bp_512": "vae-pa-v2-s2/runs/v2g2-hyb-pb1-s512",
    "v2g2_pc_512": "vae-pa-v2-s3/runs/v2g2-pc-hyb-pb1-s512",
    "v2g2_s512_s2": "vae-pa-v2-s3/runs/v2g2-hyb-pb1-s512-s2",
    "v2g2_s512_b2": "vae-pa-v2-s3/runs/v2g2-hyb-pb1-s512-b2",
    "v2g2_t16": "vae-pa-v2-s3/runs/v2g2-hyb-pb1-t16",
    "v2g2_pb": "vae-pa-v2-s3/runs/v2g2-hyb-pb1-pb",
    # v2s4: mask token & precision
    "v2s4_pc_mt_bf16": "vae-pa-v2-s4/runs/v2s4-pc-mt-bf16",
    "v2s4_pc_tf32": "vae-pa-v2-s4/runs/v2s4-pc-tf32",
    "v2s4_bp_mt_fp32": "vae-pa-v2-s4/runs/v2s4-bp-mt-fp32",
    "v2s4_bp_mt_bf16": "vae-pa-v2-s4/runs/v2s4-bp-mt-bf16",
    "v2s4_bp_tf32": "vae-pa-v2-s4/runs/v2s4-bp-tf32",
    # v2s5: lower batch + compile + max scale (87M -> 1.02B)
    "v2s5_bp_g1b": "vae-pa-v2-s5/runs/v2s5-bp-g1b-b32mb16",
    "v2s5_bp_h631": "vae-pa-v2-s5/runs/v2s5-bp-h631-b32",
    "v2s5_pc_l304": "vae-pa-v2-s5/runs/v2s5-pc-l304-b32",
    "v2s5_bp_l304": "vae-pa-v2-s5/runs/v2s5-bp-l304-b32",
    "v2s5_bp_b87": "vae-pa-v2-s5/runs/v2s5-bp-b87-b64",
    # v2s6: long-run horizon scaling (30k-60k steps)
    "v2s6_bp_h631_30k": "vae-pa-v2-s6/runs/v2s6-bp-h631-30k",
    "v2s6_bp_g1b_20k": "vae-pa-v2-s6/runs/v2s6-bp-g1b-20k",
    "v2s6_bp_l304_50k": "vae-pa-v2-s6/runs/v2s6-bp-l304-50k",
    "v2s6_bp_b87_60k": "vae-pa-v2-s6/runs/v2s6-bp-b87-60k",
    "v2s6_bp_s512_60k": "vae-pa-v2-s6/runs/v2s6-bp-s512-60k",
    "v2s6_pc_s512_30k": "vae-pa-v2-s6/runs/v2s6-pc-s512-30k",
}

RECON_IMAGES = {
    "p1_t8c8_1e4": "vae-pa/runs/t8c8-S1-lr1e-4/recon/006000.png",
    "p1_t8c8_1e3": "vae-pa/runs/t8c8-S1-lr1e-3/recon/006000.png",
    "p1_t16c32_1e3": "vae-pa/runs/t16c32-S1-lr1e-3/recon/006000.png",
    "p3_pc_ds8hi": "vae-pa-p3/runs/p3-pc-ds8-lin-hi-s0/recon/006000.png",
    "v2_pc_s512": "vae-pa-v2-s3/runs/v2g2-pc-hyb-pb1-s512/recon/006000.png",
    "v2_b2_s512": "vae-pa-v2-s3/runs/v2g2-hyb-pb1-s512-b2/recon/006000.png",
    "v2_t16": "vae-pa-v2-s3/runs/v2g2-hyb-pb1-t16/recon/006000.png",
    "v2_pb": "vae-pa-v2-s3/runs/v2g2-hyb-pb1-pb/recon/006000.png",
}


def _r(x: float | None, digits: int = 5) -> float | None:
    if x is None or not math.isfinite(x):
        return None
    return float(f"{x:.{digits}g}")


def _round_score(s: dict[str, Any] | None) -> dict[str, float | None] | None:
    if s is None:
        return None
    return {k: _r(float(v), 5) if v is not None else None for k, v in s.items()}


def _round_pillars(p: dict[str, Any] | None) -> dict[str, Any] | None:
    if p is None:
        return None
    return {k: _round_score(v) for k, v in p.items()}


def _encode_png(path: Path) -> str:
    """Return a native-resolution lossless PNG data URL without resizing."""
    if path.suffix.lower() == ".png":
        raw = path.read_bytes()
    else:
        with Image.open(path) as im:
            buf = io.BytesIO()
            im.convert("RGB").save(buf, format="PNG", optimize=True)
        raw = buf.getvalue()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _downsample_indices(n: int, max_points: int) -> list[int]:
    if n <= max_points:
        return list(range(n))
    idxs = sorted({round(i * (n - 1) / (max_points - 1)) for i in range(max_points)})
    if idxs[-1] != n - 1:
        idxs.append(n - 1)
    return idxs


def _train_curve(run_dir: Path, max_points: int = 120) -> dict[str, Any]:
    rows = [
        json.loads(ln)
        for ln in (run_dir / "train.jsonl").read_text().splitlines()
        if ln.strip()
    ]
    sel = _downsample_indices(len(rows), max_points) if rows else []
    steps = [int(rows[i]["step"]) for i in sel]
    elbo = [_r(float(rows[i]["elbo"]), 4) for i in sel]
    pa = [_r(float(rows[i]["pa"]), 4) for i in sel]
    loss = [
        _r(float(rows[i]["loss"]), 4) if rows[i].get("loss") is not None else None
        for i in sel
    ]

    out: dict[str, Any] = {"step": steps, "loss": loss, "elbo": elbo, "pa": pa}
    if rows:
        last = rows[-1]
        final_step = int(last["step"])
        sec = float(last["sec"]) if last.get("sec") is not None else None
        mem = float(last["max_mem"]) if last.get("max_mem") is not None else None
        out["perf"] = {
            "final_step": final_step,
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
    return out


def _load_gru(d: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for f in sorted(d.glob("*.json")):
        rows.extend(json.loads(f.read_text()))
    return rows


def _val_score(ev_dir: Path, code: str, pca_val_c: float) -> dict[str, float | None]:
    lin = json.loads((ev_dir / "lin" / f"{code}.json").read_text())
    cnt = json.loads((ev_dir / "content" / f"{code}.json").read_text())[0]
    out: dict[str, float | None] = {
        "c_pca": _r(min(float(x) for x in cnt["val_scales"]) / pca_val_c, 5)
    }
    for row in lin:
        v = row["sets"]["val"]
        n = len(v["num"])
        cp = sum(math.log(a / b) for a, b in zip(v["num"], v["copy"], strict=True)) / n
        cl = sum(math.log(a / b) for a, b in zip(v["num"], v["clim"], strict=True)) / n
        pref = "fut" if row["dir"] == "future" else "past"
        out[f"{pref}_copy"] = _r(cp, 5)
        out[f"{pref}_clim"] = _r(cl, 5)
    return out


def _zur_lin_cnt(
    ev_dir: Path, code: str, pca_z_den: float
) -> tuple[float | None, float | None, float | None]:
    lf = ev_dir / "lin" / f"{code}.json"
    cf = ev_dir / "content" / f"{code}.json"
    if not (lf.exists() and cf.exists()):
        return None, None, None
    lin = json.loads(lf.read_text())
    cnt = json.loads(cf.read_text())[0]
    row = next(r for r in lin if r["dir"] == "future")
    z = row["sets"]["zurich"]
    num = [sum(x) for x in z["num_b"]]
    cop = [sum(x) for x in z["copy_b"]]
    cli = [sum(x) for x in z["clim_b"]]
    lags = row["lags"]
    rc = torch.tensor(
        [a / b for a, b in zip(num, cop, strict=True)], dtype=torch.float64
    )
    rm = torch.tensor(
        [a / b for a, b in zip(num, cli, strict=True)], dtype=torch.float64
    )
    lc = _r(float(mean_log(lags, rc, min(lags), max(lags))), 5)
    lm = _r(float(mean_log(lags, rm, min(lags), max(lags))), 5)
    cz = _r((sum(cnt["err_b"]) / sum(cnt["den_b"])) / pca_z_den, 5)
    return lc, lm, cz


def _mean_curves(curves: list[list[float]]) -> list[float | None]:
    n = len(curves)
    m = len(curves[0])
    return [_r(sum(curves[i][j] for i in range(n)) / n, 5) for j in range(m)]


def _extract_v2_stage(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    raw = json.loads(path.read_text())
    ref = {
        "pca": {
            "lin": _round_score(raw["pca"]["lin"]) if raw.get("pca") else None,
            "pillars": (
                _round_pillars(raw["pca"]["pillars"]) if raw.get("pca") else None
            ),
        },
        "mean8": {
            "lin": _round_score(raw["mean8"]["lin"]) if raw.get("mean8") else None,
            "pillars": (
                _round_pillars(raw["mean8"]["pillars"]) if raw.get("mean8") else None
            ),
        },
    }
    runs_out: list[dict[str, Any]] = []
    for r in raw["runs"]:
        final_step = int(r.get("final_step", 6000))
        v_final = r.get("val_6000") or {}
        pls = r.get("pillars") or {}
        pa_dict = r.get("pa", {})
        vae_dict = r.get("vae", {})
        pa_final = pa_dict.get(str(final_step)) or pa_dict.get(final_step)
        vae_final = vae_dict.get(str(final_step)) or vae_dict.get(final_step)
        pa_6k = pa_dict.get("6000") or pa_dict.get(6000) or pa_final
        vae_6k = vae_dict.get("6000") or vae_dict.get(6000) or vae_final
        pa_by_step = {
            str(k): _round_score(v) for k, v in pa_dict.items() if v is not None
        }
        vae_by_step = {
            str(k): _round_score(v) for k, v in vae_dict.items() if v is not None
        }
        runs_out.append(
            {
                "name": r["name"],
                "shape": r["shape"],
                "arm": r["arm"],
                "lr": r["lr"],
                "final_step": final_step,
                "passed_screen": bool(r.get("passed_screen")),
                "passed_3pillar": bool(r.get("passed_3pillar")),
                "c_pca": _r(pa_final.get("c_pca"), 4) if pa_final else None,
                "pa6000": _round_score(pa_6k),
                "vae6000": _round_score(vae_6k),
                "pa_final": _round_score(pa_final),
                "vae_final": _round_score(vae_final),
                "pa_by_step": pa_by_step,
                "vae_by_step": vae_by_step,
                "ctrl": _round_score(r.get("init_h_at_vae")),
                "pillars": {
                    k: _round_pillars(pls.get(k))
                    for k in ("pa_final", "vae_final", "init_h", "init_h_at_vae")
                },
                "val_mse": _r(v_final.get("val_mse"), 4),
                "used": v_final.get("used"),
                "val_rel": _r(v_final.get("val_rel"), 4),
                "rank": _r(v_final.get("rank"), 3),
            }
        )
    return ref, {"runs": runs_out}


def extract(runs: Path) -> dict[str, Any]:
    """Extract all verified numbers and compressed recon images from ``runs``."""
    ref_ev = runs / "fnd-f0-eval"
    p2d_st = runs / "vae-pa-p2d" / "eval-state"
    p3_ev = runs / "vae-pa-p3" / "eval"

    pca_cnt_row = json.loads((ref_ev / "content" / "pca.json").read_text())[0]
    pca_val_c = min(float(x) for x in pca_cnt_row["val_scales"])
    pca_z_den = sum(pca_cnt_row["err_b"]) / sum(pca_cnt_row["den_b"])

    stages: dict[str, Any] = {}
    ref_val: dict[str, Any] = {}
    for key, rel in STAGE_JUDGES:
        p = runs / rel
        if not p.exists():
            continue
        raw = json.loads(p.read_text())
        if not ref_val:
            ref_val = {
                "pca": _round_score(raw["pca"]),
                "mean8": _round_score(raw["mean8"]),
            }
        rows_out = []
        for r in raw["runs"]:
            v6 = r.get("val_6000") or {}
            rows_out.append(
                {
                    "name": r["name"],
                    "shape": r["shape"],
                    "arm": r["arm"],
                    "lr": r["lr"],
                    "passed": bool(r["passed"]),
                    "reasons": r.get("reasons", []),
                    "pa": {
                        str(k): _round_score(v)
                        for k, v in r["pa"].items()
                        if v is not None and str(k) == "6000"
                    },
                    "vae": {
                        str(k): _round_score(v)
                        for k, v in r["vae"].items()
                        if v is not None and str(k) == "6000"
                    },
                    "ctrl": _round_score(r.get("init_h_at_vae")),
                    "val_mse": _r(v6.get("val_mse"), 4),
                    "used": v6.get("used"),
                    "val_rel": _r(v6.get("val_rel"), 4),
                    "rank": _r(v6.get("rank"), 3),
                }
            )
        stages[key] = {"passed": raw["passed_runs"], "runs": rows_out}

    # BP state_fn validation benchmarks from vae-pa-p2d/eval-state
    state_codes = (
        ("init_h_s0", "st-ds16-vis-0"),
        ("inith_at_vae", "st-ls16-bidir-inithvae"),
        ("st_ds16_vis_6k", "st-ds16-vis-6000"),
        ("st_ds8_lin_hi_6k", "st-ds8-lin-hi-6000"),
        ("st_ls8_pa2e4_6k", "st-ls8-pa2e-4-6000"),
    )
    state_val = {k: _val_score(p2d_st, code, pca_val_c) for k, code in state_codes}

    # v2 stages (3-pillar Zurich judgments)
    v2: dict[str, Any] = {}
    ref_v2: dict[str, Any] = {}
    for key, rel in V2_JUDGES:
        p = runs / rel
        if not p.exists():
            continue
        r_ref, stage_obj = _extract_v2_stage(p)
        if not ref_v2:
            ref_v2 = r_ref
        v2[key] = stage_obj

    # Fixed-target cross-prediction summary (v2s2 + v2s3, plus v2s4..v2s6)
    ft_path = runs / "vae-pa-v2-s3" / "diag_k256" / "summary.json"
    fixed_target = json.loads(ft_path.read_text()) if ft_path.exists() else {}
    ft_by_wave = {}
    for wkey, wdir in (
        ("v2s4", "vae-pa-v2-s4"),
        ("v2s5", "vae-pa-v2-s5"),
        ("v2s6", "vae-pa-v2-s6"),
    ):
        wp = runs / wdir / "diag_k256" / "summary.json"
        if wp.exists():
            ft_by_wave[wkey] = json.loads(wp.read_text())

    # Training curves for matched BP vs PC-ALM pairs (v1 and v2)
    curves = {
        k: _train_curve(runs / rel)
        for k, rel in CURVE_RUNS.items()
        if (runs / rel / "train.jsonl").exists()
    }

    # Held-out Zurich v1 minGRU + lin + content
    pca_g = _load_gru(ref_ev / "gru" / "pca")
    rot_g = _load_gru(ref_ev / "gru" / "rot")
    zur_specs = (
        ("pca", "pca（画素基準・参考）", "ref", ref_ev, "pca", pca_g),
        (
            "mean8",
            "mean8（時間平均・参考）",
            "ref",
            ref_ev,
            "mean8",
            _load_gru(ref_ev / "gru" / "mean8"),
        ),
        (
            "vae_pb",
            "VAE@6000（pullback）",
            "vae",
            p3_ev,
            "vae-p3-pc-ls8-s0-6000",
            _load_gru(p2d_st / "gru" / "vae-pb-6000"),
        ),
        (
            "inith_vae",
            "init-h@vae（skip 対照）",
            "ctrl",
            p3_ev,
            "inith-at-vae-p3-pc-ls8-s0",
            _load_gru(p2d_st / "gru" / "st-ls8-inithvae"),
        ),
        (
            "bp_ds8hi_s0",
            "BP Ds (s_max=8, high-lr)",
            "bp",
            p2d_st,
            "st-ds8-lin-hi-6000",
            _load_gru(p2d_st / "gru" / "st-ds8-lin-hi-6000"),
        ),
        (
            "pc_ds8hi_s0",
            "PC-ALM Ds (s_max=8, high-lr)",
            "pc",
            p3_ev,
            "pa-p3-pc-ds8-lin-hi-s0-6000",
            _load_gru(p3_ev / "gru" / "gru-p3-pc-ds8-lin-hi-s0"),
        ),
        (
            "bp_ls8_s0",
            "BP Ls (s_max=8, s0)",
            "bp",
            p2d_st,
            "st-ls8-pa2e-4-6000",
            _load_gru(p2d_st / "gru" / "st-ls8-pa2e-4-6000"),
        ),
        (
            "pc_ls8_s0",
            "PC-ALM Ls (s_max=8, s0)",
            "pc",
            p3_ev,
            "pa-p3-pc-ls8-s0-6000",
            _load_gru(p3_ev / "gru" / "gru-p3-pc-ls8-s0"),
        ),
        (
            "bp_ls8_s2",
            "BP Ls (s_max=8, s2)",
            "bp",
            p3_ev,
            "pa-p3-bp-ls8-s2-6000",
            _load_gru(p3_ev / "gru" / "gru-p3-bp-ls8-s2"),
        ),
        (
            "pc_ls8_s2",
            "PC-ALM Ls (s_max=8, s2)",
            "pc",
            p3_ev,
            "pa-p3-pc-ls8-s2-6000",
            _load_gru(p3_ev / "gru" / "gru-p3-pc-ls8-s2"),
        ),
    )

    gru_by_key: dict[str, list[dict[str, Any]]] = {}
    zurich_rows: list[dict[str, Any]] = []
    lags_sec: list[float] = []
    for key, label, kind, ev_dir, lcode, grows in zur_specs:
        gru_by_key[key] = grows
        lc, lm, cz = _zur_lin_cnt(ev_dir, lcode, pca_z_den)
        s = gru_summary(grows)
        mf = str(s["future"]["main"])
        mp = str(s["past"]["main"])
        f_lay = s["future"]["layers"][mf]
        p_lay = s["past"]["layers"][mp]
        if not lags_sec:
            lags_sec = [round(lag * 0.8, 1) for lag in f_lay["lags"]]
        zurich_rows.append(
            {
                "key": key,
                "label": label,
                "kind": kind,
                "lin_copy": lc,
                "lin_clim": lm,
                "c_pca": cz,
                "gru_fut_copy": _r(f_lay["mean_log"]["copy"], 5),
                "gru_fut_clim": _r(f_lay["mean_log"]["clim"], 5),
                "gru_past_copy": _r(p_lay["mean_log"]["copy"], 5),
                "gru_past_clim": _r(p_lay["mean_log"]["clim"], 5),
                "curve_fut_copy": _mean_curves(f_lay["curves"]["copy"]),
                "curve_fut_clim": _mean_curves(f_lay["curves"]["clim"]),
                "curve_past_copy": _mean_curves(p_lay["curves"]["copy"]),
                "curve_past_clim": _mean_curves(p_lay["curves"]["clim"]),
            }
        )

    pair_specs = (
        ("vs 対照", "PC-ALM Ds (high-lr) vs VAE@6000", "pc_ds8hi_s0", "vae_pb"),
        ("vs 対照", "PC-ALM Ds (high-lr) vs init-h@vae", "pc_ds8hi_s0", "inith_vae"),
        ("vs 対照", "PC-ALM Ds (high-lr) vs pca（参考）", "pc_ds8hi_s0", "pca"),
        ("vs 対照", "PC-ALM Ls (s0) vs VAE@6000", "pc_ls8_s0", "vae_pb"),
        ("vs 対照", "PC-ALM Ls (s0) vs init-h@vae", "pc_ls8_s0", "inith_vae"),
        ("vs 対照", "PC-ALM Ls (s2) vs VAE@6000", "pc_ls8_s2", "vae_pb"),
        ("PC-ALM vs BP", "PC-ALM Ds (high-lr) vs BP", "pc_ds8hi_s0", "bp_ds8hi_s0"),
        ("PC-ALM vs BP", "PC-ALM Ls (s0) vs BP", "pc_ls8_s0", "bp_ls8_s0"),
        ("PC-ALM vs BP", "PC-ALM Ls (s2) vs BP", "pc_ls8_s2", "bp_ls8_s2"),
    )
    pair_rows: list[dict[str, Any]] = []
    for group, label, ka, kb in pair_specs:
        res = pair(gru_by_key[ka], gru_by_key[kb], "future", 1, rot=rot_g, pca=pca_g)
        assert res is not None
        pair_rows.append(
            {
                "group": group,
                "label": label,
                "a": ka,
                "b": kb,
                "words": res["words"],
                "copy_lo": _r(res["copy"]["lo"], 5),
                "copy_mid": _r(res["copy"]["psi"], 5),
                "copy_hi": _r(res["copy"]["hi"], 5),
                "clim_lo": _r(res["clim"]["lo"], 5),
                "clim_mid": _r(res["clim"]["psi"], 5),
                "clim_hi": _r(res["clim"]["hi"], 5),
            }
        )

    images = {
        k: _encode_png(runs / rel)
        for k, rel in RECON_IMAGES.items()
        if (runs / rel).exists()
    }

    return {
        "ref": ref_val,
        "ref_v2": ref_v2,
        "stages": stages,
        "state_val": state_val,
        "v2": v2,
        "fixed_target": fixed_target,
        "fixed_target_waves": ft_by_wave,
        "curves": curves,
        "zurich": {"lags_sec": lags_sec, "rows": zurich_rows, "pairs": pair_rows},
        "img": images,
    }


def render(data: dict[str, Any], template: Path, out: Path) -> None:
    """Inject JSON ``data`` into ``template`` and write standalone HTML ``out``."""
    page = template.read_text()
    if page.count(PLACEHOLDER) != 1:
        raise ValueError(f"template must contain {PLACEHOLDER!r} exactly once")
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    out.write_text(page.replace(PLACEHOLDER, blob.replace("</", "<\\/")))
    print(f"{out}: {out.stat().st_size} bytes")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--runs", type=Path, default=Path("/nas/geson/mujou-exp/runs"))
    ap.add_argument("--data", type=Path, help="pre-extracted JSON instead of --runs")
    ap.add_argument("--extract-only", type=Path, help="write JSON and exit")
    ap.add_argument("--template", type=Path, default=HERE / "vae_pa.html.in")
    ap.add_argument(
        "--out", type=Path, default=ROOT / "exp" / "vision" / "report-vae-pa.html"
    )
    args = ap.parse_args(argv)
    if args.data is not None:
        data = json.loads(args.data.read_text())
    else:
        data = extract(args.runs)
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
