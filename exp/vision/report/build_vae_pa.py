"""Build ``exp/vision/report-vae-pa.html``, the standalone report of the
two-level VAE -> PA experiments (P1-P2d BP and P3 PC-ALM), from NAS run logs
and the page template ``vae_pa.html.in`` next to this file.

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
)

CURVE_RUNS = {
    "bp_ls8_s0": "vae-pa-p2d/runs/p2d-ls8-pa2e-4",
    "pc_ls8_s0": "vae-pa-p3/runs/p3-pc-ls8-s0",
    "bp_ds16_s0": "vae-pa-p2c/runs/p2c-ds16-lin-vis",
    "pc_ds16_s0": "vae-pa-p3/runs/p3-pc-ds16-vis-s0",
    "bp_ds8hi_s0": "vae-pa-p2c/runs/p2c-ds8-lin-hi",
    "pc_ds8hi_s0": "vae-pa-p3/runs/p3-pc-ds8-lin-hi-s0",
    "bp_ls8_s2": "vae-pa-p3/runs/p3-bp-ls8-s2",
    "pc_ls8_s2": "vae-pa-p3/runs/p3-pc-ls8-s2",
}

RECON_IMAGES = {
    "p1_t8c8_1e4": "vae-pa/runs/t8c8-S1-lr1e-4/recon/006000.png",
    "p1_t8c8_1e3": "vae-pa/runs/t8c8-S1-lr1e-3/recon/006000.png",
    "p1_t16c32_1e3": "vae-pa/runs/t16c32-S1-lr1e-3/recon/006000.png",
    "bp_ls8_s0": "vae-pa-p2d/runs/p2d-ls8-pa2e-4/recon/006000.png",
    "pc_ls8_s0": "vae-pa-p3/runs/p3-pc-ls8-s0/recon/006000.png",
    "pc_ds8hi_s0": "vae-pa-p3/runs/p3-pc-ds8-lin-hi-s0/recon/006000.png",
}


def _r(x: float | None, digits: int = 5) -> float | None:
    if x is None or not math.isfinite(x):
        return None
    return float(f"{x:.{digits}g}")


def _round_score(s: dict[str, Any] | None) -> dict[str, float | None] | None:
    if s is None:
        return None
    return {k: _r(float(v), 5) for k, v in s.items()}


def _encode_jpg(path: Path, size: int = 480, quality: int = 62) -> str:
    """Resize a recon PNG grid and return a base64 JPEG data URL."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        if max(im.size) > size:
            im.thumbnail((size, size), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _train_curve(run_dir: Path) -> dict[str, list[Any]]:
    steps: list[int] = []
    elbo: list[float | None] = []
    pa: list[float | None] = []
    for ln in (run_dir / "train.jsonl").read_text().splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        steps.append(int(row["step"]))
        elbo.append(_r(float(row["elbo"]), 5))
        pa.append(_r(float(row["pa"]), 5))
    return {"step": steps, "elbo": elbo, "pa": pa}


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
        raw = json.loads((runs / rel).read_text())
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
                        if v is not None
                    },
                    "vae": {
                        str(k): _round_score(v)
                        for k, v in r["vae"].items()
                        if v is not None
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
        ("st_ds16_vis_2k", "st-ds16-vis-2000"),
        ("st_ds16_vis_6k", "st-ds16-vis-6000"),
        ("st_ds8_lin_hi_6k", "st-ds8-lin-hi-6000"),
        ("st_ls16_bidir_2k", "st-ls16-bidir-2000"),
        ("st_ls16_bidir_6k", "st-ls16-bidir-6000"),
        ("st_ls16_pa2e4_6k", "st-ls16-pa2e-4-6000"),
        ("st_ls8_pa2e4_2k", "st-ls8-pa2e-4-2000"),
        ("st_ls8_pa2e4_6k", "st-ls8-pa2e-4-6000"),
        ("st_ls32_pa3e4_6k", "st-ls32-pa3e-4-6000"),
    )
    state_val = {k: _val_score(p2d_st, code, pca_val_c) for k, code in state_codes}

    # Training curves for matched BP vs PC-ALM pairs
    curves = {k: _train_curve(runs / rel) for k, rel in CURVE_RUNS.items()}

    # Held-out Zurich minGRU + lin + content
    pca_g = _load_gru(ref_ev / "gru" / "pca")
    rot_g = _load_gru(ref_ev / "gru" / "rot")
    zur_specs = (
        ("pca", "pca（画素基準）", "ref", ref_ev, "pca", pca_g),
        (
            "mean8",
            "mean8（時間平均）",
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
            "bp_ds16_s0",
            "BP Ds (s_max=16, vis)",
            "bp",
            p2d_st,
            "st-ds16-vis-6000",
            _load_gru(p2d_st / "gru" / "st-ds16-vis-6000"),
        ),
        (
            "pc_ds16_s0",
            "PC-ALM Ds (s_max=16, vis)",
            "pc",
            p3_ev,
            "pa-p3-pc-ds16-vis-s0-6000",
            _load_gru(p3_ev / "gru" / "gru-p3-pc-ds16-vis-s0"),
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
        ("vs 基準", "PC-ALM Ds (high-lr) vs pca", "pc_ds8hi_s0", "pca"),
        ("vs 基準", "PC-ALM Ds (high-lr) vs VAE@6000", "pc_ds8hi_s0", "vae_pb"),
        ("vs 基準", "PC-ALM Ds (high-lr) vs init-h@vae", "pc_ds8hi_s0", "inith_vae"),
        ("vs 基準", "PC-ALM Ls (s0) vs pca", "pc_ls8_s0", "pca"),
        ("vs 基準", "PC-ALM Ls (s0) vs VAE@6000", "pc_ls8_s0", "vae_pb"),
        ("vs 基準", "PC-ALM Ls (s0) vs init-h@vae", "pc_ls8_s0", "inith_vae"),
        ("vs 基準", "PC-ALM Ls (s2) vs pca", "pc_ls8_s2", "pca"),
        ("vs 基準", "PC-ALM Ls (s2) vs VAE@6000", "pc_ls8_s2", "vae_pb"),
        ("vs 基準", "PC-ALM Ls (s2) vs init-h@vae", "pc_ls8_s2", "inith_vae"),
        ("vs 基準", "PC-ALM Ds (vis) vs pca", "pc_ds16_s0", "pca"),
        ("vs 基準", "PC-ALM Ds (vis) vs VAE@6000", "pc_ds16_s0", "vae_pb"),
        ("PC-ALM vs BP", "PC-ALM Ds (high-lr) vs BP", "pc_ds8hi_s0", "bp_ds8hi_s0"),
        ("PC-ALM vs BP", "PC-ALM Ls (s0) vs BP", "pc_ls8_s0", "bp_ls8_s0"),
        ("PC-ALM vs BP", "PC-ALM Ds (vis) vs BP", "pc_ds16_s0", "bp_ds16_s0"),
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

    images = {k: _encode_jpg(runs / rel) for k, rel in RECON_IMAGES.items()}

    return {
        "ref": ref_val,
        "stages": stages,
        "state_val": state_val,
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
