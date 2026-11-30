"""Pre-registered P1 judgment (``plans/vae-pa.md`` 9.3) for VAE -> PA.

Reads ``<root>/runs/<run>/val.jsonl``, ``<root>/eval/{lin,content}/*.json``
and reference eval dirs (``fnd-f0-eval`` for ``pca``/``mean8``), and outputs
both a human-readable Markdown table and a structured JSON summary.

A run passes P1 iff at step 6000 its PA code beats ``pca``, its own
``init-h`` (step 0), and its own step-6000 ``vae`` on ALL THREE screening
numbers (future copy, future clim, ``c/pca``; lower is better), AND none of
the three worsens by more than 0.01 from step 2000 to step 6000.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any

STEPS = (0, 1000, 2000, 4000, 6000)
TOL = 0.01


def _lin(path: Path) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    for row in json.loads(path.read_text()):
        v = row["sets"]["val"]
        n = len(v["num"])
        copy = (
            sum(math.log(a / b) for a, b in zip(v["num"], v["copy"], strict=True)) / n
        )
        clim = (
            sum(math.log(a / b) for a, b in zip(v["num"], v["clim"], strict=True)) / n
        )
        out[row["dir"]] = (copy, clim)
    return out


def _content(path: Path) -> float:
    rows = json.loads(path.read_text())
    return min(float(x) for x in rows[0]["val_scales"])


def _score(eval_dir: Path, name: str, pca_ref: float) -> dict[str, float] | None:
    lf = eval_dir / "lin" / f"{name}.json"
    cf = eval_dir / "content" / f"{name}.json"
    if not (lf.exists() and cf.exists()):
        return None
    lin = _lin(lf)
    fu = lin["future"]
    pa = lin["past"]
    return {
        "fut_copy": fu[0],
        "fut_clim": fu[1],
        "past_copy": pa[0],
        "past_clim": pa[1],
        "c_pca": _content(cf) / pca_ref,
    }


def _fmt(s: dict[str, float] | None) -> str:
    if s is None:
        return "—"
    return f"{s['fut_copy']:.3f} / {s['fut_clim']:.3f} / {s['c_pca']:.3f}"


def judge(root: Path, ref_dir: Path) -> dict[str, Any]:
    eval_dir = root / "eval"
    pca_ref = _content(ref_dir / "content" / "pca.json")
    pca_s = _score(ref_dir, "pca", pca_ref)
    mean8_s = _score(ref_dir, "mean8", pca_ref)
    assert pca_s is not None

    specs = json.loads((root / "spec.json").read_text())
    rows: list[dict[str, Any]] = []
    for sp in specs:
        name = sp["name"]
        pa_steps = {k: _score(eval_dir, f"pa-{name}-{k}", pca_ref) for k in STEPS}
        vae_steps = {k: _score(eval_dir, f"vae-{name}-{k}", pca_ref) for k in STEPS}
        ctrl = _score(eval_dir, f"inith-at-vae-{name}", pca_ref)

        val_map: dict[int, dict[str, Any]] = {}
        vf = root / "runs" / name / "val.jsonl"
        if vf.exists():
            for ln in vf.read_text().splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    val_map[int(r["step"])] = r

        s0, s2000, s6000 = pa_steps[0], pa_steps[2000], pa_steps[6000]
        v6000 = vae_steps[6000]
        passed = False
        reasons: list[str] = []
        if s0 is None or s2000 is None or s6000 is None or v6000 is None:
            reasons.append("incomplete")
        else:
            for metric in ("fut_copy", "fut_clim", "c_pca"):
                if not (s6000[metric] < pca_s[metric]):
                    reasons.append(f"<=pca:{metric}")
                if not (s6000[metric] < s0[metric]):
                    reasons.append(f"<=init-h:{metric}")
                if not (s6000[metric] < v6000[metric]):
                    reasons.append(f"<=vae:{metric}")
                if s6000[metric] - s2000[metric] > TOL:
                    reasons.append(f"degraded:{metric}")
            passed = not reasons

        beats_ctrl = None
        if s6000 is not None and ctrl is not None:
            beats_ctrl = all(
                s6000[m] < ctrl[m] for m in ("fut_copy", "fut_clim", "c_pca")
            )

        rows.append(
            {
                "name": name,
                "shape": sp["shape"],
                "arm": sp["arm"],
                "lr": sp["lr"],
                "passed": passed,
                "reasons": reasons,
                "beats_init_h_at_vae": beats_ctrl,
                "pa": pa_steps,
                "vae": vae_steps,
                "init_h_at_vae": ctrl,
                "val_6000": val_map.get(6000),
            }
        )

    return {
        "pca": pca_s,
        "mean8": mean8_s,
        "runs": rows,
        "passed_runs": [r["name"] for r in rows if r["passed"]],
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="judge_p1")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument(
        "--ref", type=Path, default=Path("/nas/geson/mujou-exp/runs/fnd-f0-eval")
    )
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    res = judge(args.root, args.ref)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n")

    print(f"pca   : {_fmt(res['pca'])}")
    print(f"mean8 : {_fmt(res['mean8'])}")
    print()
    hdr = (
        f"| {'run':18s} | {'PA@0 (init-h)':22s} | {'PA@2000':22s} | {'PA@6000':22s} "
        f"| {'VAE@6000':22s} | {'init-h@vae':22s} | {'val_mse':7s} | {'used':4s} "
        f"| {'val_rel':7s} | {'rank':5s} | {'pass':6s} |"
    )
    print(hdr)
    print("|" + "|".join(["--"] * 11) + "|")
    for r in res["runs"]:
        v6 = r["val_6000"] or {}
        mse = f"{v6['val_mse']:.4f}" if "val_mse" in v6 else "—"
        used = str(v6.get("used", "—"))
        rel = f"{v6['val_rel']:.3f}" if "val_rel" in v6 else "—"
        rk = f"{v6['rank']:.1f}" if "rank" in v6 else "—"
        verdict = "PASS" if r["passed"] else ",".join(r["reasons"][:2])
        print(
            f"| {r['name']:18s} | {_fmt(r['pa'][0]):22s} | {_fmt(r['pa'][2000]):22s} "
            f"| {_fmt(r['pa'][6000]):22s} | {_fmt(r['vae'][6000]):22s} "
            f"| {_fmt(r['init_h_at_vae']):22s} | {mse:7s} | {used:4s} "
            f"| {rel:7s} | {rk:5s} | {verdict:6s} |"
        )
    print()
    print(f"Passed ({len(res['passed_runs'])}): {res['passed_runs']}")


if __name__ == "__main__":
    main()
