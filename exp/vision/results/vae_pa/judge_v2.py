r"""Non-PCA 3-pillar judgment (``plans/vae-pa-v2.md`` 3-4) for VAE -> PA v2.

Evaluates each run in ``<root>/spec.json`` without using ``pca`` as a pass/fail
gate (``pca`` and ``mean8`` are shown strictly as reference rows):

- **Screening** (``passed_screen``): at the final step (6000), ``PA@6000`` beats
  all three controls (``VAE@6000``, ``init-h`` = ``PA@0``, ``init-h@vae``) on
  all four two-point linear metrics (``fut_copy``, ``fut_clim``, ``past_copy``,
  ``past_clim``; lower is better), satisfies ``used > 0`` and ``rank > 1``, and
  degrades by at most ``0.01`` from step 2000 to step 6000.
- **3-Pillar** (``passed_3pillar``): all three pillars are present and
  ``PA@6000`` strictly beats ``VAE@6000``, ``init-h``, and ``init-h@vae`` on
  both ``copy`` and ``clim`` in:
  1. Pillar 1: future ``minGRU`` ``L{layers}`` (``eval/gru/<code>/L{layers}-future-s*.json``)
  2. Pillar 2: past ``minGRU`` ``L{layers}`` (``eval/gru/<code>/L{layers}-past-s*.json``)
  3. Pillar 3: 128 px spatial completion ``fnd_guard now``
     (``eval/now/<code>.json`` geometric mean $\overline{\log R}$ over the 4
     spatial pairs ``left->right``, ``right->left``, ``top->bottom``,
     ``bottom->top``; ``early<->late`` reported as reference).
"""

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from exp.vision.jepa_iid import ckpt_steps

STEPS = (0, 1000, 2000, 4000, 6000)
TOL = 0.01
SCREEN_METRICS = ("fut_copy", "fut_clim", "past_copy", "past_clim")
SPATIAL_PAIRS = (
    ("left", "right"),
    ("right", "left"),
    ("top", "bottom"),
    ("bottom", "top"),
)
TEMPORAL_PAIRS = (("early", "late"), ("late", "early"))
VALID_SETS = ("val", "test", "zurich", "rec")
REF_DEFAULT = Path("/nas/geson/mujou-exp/runs/fnd-f0-eval")

type ScoreDict = dict[str, float | None]
type PairScore = dict[str, float]


def _mean_log(lags: Sequence[int] | None, ratios: Sequence[float]) -> float:
    r"""Trapezoidal $\overline{\log R}$ over $\log \Delta$ (matches
    ``exp.lib.dynpred.mean_log``), falling back to simple mean without lags."""
    if not ratios or any(not math.isfinite(r) or r <= 0.0 for r in ratios):
        return math.nan
    ys = [math.log(r) for r in ratios]
    if lags is None or len(lags) != len(ratios) or len(ratios) == 1:
        return sum(ys) / len(ys)
    xs = [math.log(lag) for lag in lags]
    span = xs[-1] - xs[0]
    if span <= 0.0:
        return sum(ys) / len(ys)
    area = sum(
        0.5 * (ys[i + 1] + ys[i]) * (xs[i + 1] - xs[i]) for i in range(len(xs) - 1)
    )
    return area / span


def _pick_set(sets: Mapping[str, Any], eval_set: str) -> Mapping[str, Any] | None:
    """Resolve ``--set`` against ``fnd_dyn``'s ``sets`` mapping."""
    if eval_set == "test":
        if "zurich" in sets:
            return sets["zurich"]
        return sets.get("test")
    return sets.get(eval_set)


def _lag_ratios(set_row: Mapping[str, Any]) -> tuple[list[float], list[float]] | None:
    """Extract per-lag ``(r_copy, r_clim)`` from a ``val`` or blocked set row."""
    if "num" in set_row and "copy" in set_row and "clim" in set_row:
        nums = [float(x) for x in set_row["num"]]
        copies = [float(x) for x in set_row["copy"]]
        clims = [float(x) for x in set_row["clim"]]
    elif "num_b" in set_row and "copy_b" in set_row and "clim_b" in set_row:
        nums = [sum(float(v) for v in lag_b) for lag_b in set_row["num_b"]]
        copies = [sum(float(v) for v in lag_b) for lag_b in set_row["copy_b"]]
        clims = [sum(float(v) for v in lag_b) for lag_b in set_row["clim_b"]]
    else:
        return None
    if not nums or len(nums) != len(copies) or len(nums) != len(clims):
        return None
    r_copy = [a / b if b > 0.0 else math.nan for a, b in zip(nums, copies, strict=True)]
    r_clim = [a / b if b > 0.0 else math.nan for a, b in zip(nums, clims, strict=True)]
    return r_copy, r_clim


def _lin(path: Path, eval_set: str) -> dict[str, tuple[float, float]] | None:
    """Read ``fnd_dyn lin`` JSON and return ``dir -> (log_r_copy, log_r_clim)``."""
    rows = json.loads(path.read_text())
    if not rows or any(r.get("part") == "unmeasurable" for r in rows):
        return None
    out: dict[str, tuple[float, float]] = {}
    for row in rows:
        if "dir" not in row or "sets" not in row:
            continue
        chosen = _pick_set(row["sets"], eval_set)
        if chosen is None:
            return None
        ratios = _lag_ratios(chosen)
        if ratios is None:
            return None
        lags = row.get("lags")
        out[row["dir"]] = (
            _mean_log(lags, ratios[0]),
            _mean_log(lags, ratios[1]),
        )
    if "future" not in out or "past" not in out:
        return None
    return out


def _content(path: Path) -> float | None:
    """Read minimum validation scale error from ``fnd_guard content`` JSON."""
    if not path.exists():
        return None
    rows = json.loads(path.read_text())
    if not rows or rows[0].get("part") == "unmeasurable":
        return None
    scales = rows[0].get("val_scales")
    if not scales:
        return None
    return min(float(x) for x in scales)


def _screen_score(
    eval_dir: Path, name: str, eval_set: str, pca_ref: float | None
) -> ScoreDict | None:
    lf = eval_dir / "lin" / f"{name}.json"
    if not lf.exists():
        return None
    lin = _lin(lf, eval_set)
    if lin is None:
        return None
    fu = lin["future"]
    pa = lin["past"]
    c_val = _content(eval_dir / "content" / f"{name}.json")
    c_pca = (
        c_val / pca_ref
        if c_val is not None and pca_ref is not None and pca_ref > 0.0
        else None
    )
    return {
        "fut_copy": fu[0],
        "fut_clim": fu[1],
        "past_copy": pa[0],
        "past_clim": pa[1],
        "c_pca": c_pca,
    }


def _gru_score(
    eval_dir: Path, code: str, direction: str, layers: int, eval_set: str
) -> PairScore | None:
    """Read ``eval/gru/<code>/L{layers}-{direction}-s*.json`` and average seeds."""
    gdir = eval_dir / "gru" / code
    if not gdir.exists():
        return None
    files = sorted(gdir.glob(f"L{layers}-{direction}-s*.json"))
    if not files:
        return None
    copy_vals: list[float] = []
    clim_vals: list[float] = []
    for path in files:
        rows = json.loads(path.read_text())
        if not rows or any(r.get("part") == "unmeasurable" for r in rows):
            return None
        row = rows[0]
        chosen = _pick_set(row.get("sets", {}), eval_set)
        if chosen is None:
            return None
        ratios = _lag_ratios(chosen)
        if ratios is None:
            return None
        lags = row.get("lags")
        copy_vals.append(_mean_log(lags, ratios[0]))
        clim_vals.append(_mean_log(lags, ratios[1]))
    return {
        "copy": sum(copy_vals) / len(copy_vals),
        "clim": sum(clim_vals) / len(clim_vals),
    }


def _now_score(eval_dir: Path, code: str) -> dict[str, Any] | None:
    """Read ``eval/now/<code>.json`` (``fnd_guard now`` schema).

    Returns geometric mean $\\overline{\\log R}$ across the 4 spatial pairs
    (``spatial``) and the 2 temporal pairs (``temporal``, reference), plus
    per-pair log ratios (``pairs``).
    """
    path = eval_dir / "now" / f"{code}.json"
    if not path.exists():
        return None
    rows = json.loads(path.read_text())
    if not rows:
        return None
    by_pair: dict[tuple[str, str], PairScore] = {}
    for r in rows:
        if r.get("part") != "half":
            continue
        key = (str(r["src"]), str(r["dst"]))
        num = sum(float(v) for v in r["num_b"])
        c_den = sum(float(v) for v in r["copy_b"])
        m_den = sum(float(v) for v in r["clim_b"])
        rc = num / c_den if c_den > 0.0 else math.nan
        rm = num / m_den if m_den > 0.0 else math.nan
        by_pair[key] = {
            "copy": math.log(rc) if math.isfinite(rc) and rc > 0.0 else math.nan,
            "clim": math.log(rm) if math.isfinite(rm) and rm > 0.0 else math.nan,
        }

    def _agg(pairs: Sequence[tuple[str, str]]) -> PairScore | None:
        if any(p not in by_pair for p in pairs):
            return None
        copies = [by_pair[p]["copy"] for p in pairs]
        clims = [by_pair[p]["clim"] for p in pairs]
        if any(not math.isfinite(v) for v in (*copies, *clims)):
            return None
        return {
            "copy": sum(copies) / len(copies),
            "clim": sum(clims) / len(clims),
        }

    spatial = _agg(SPATIAL_PAIRS)
    temporal = _agg(TEMPORAL_PAIRS)
    if spatial is None and temporal is None:
        return None
    return {
        "spatial": spatial,
        "temporal": temporal,
        "pairs": {f"{a}->{b}": v for (a, b), v in by_pair.items()},
    }


def _pillars_of(
    eval_dir: Path, code: str, eval_set: str, gru_layers: int
) -> dict[str, Any]:
    now = _now_score(eval_dir, code)
    return {
        "p1_fut": _gru_score(eval_dir, code, "future", gru_layers, eval_set),
        "p2_past": _gru_score(eval_dir, code, "past", gru_layers, eval_set),
        "p3_now": now["spatial"] if now is not None else None,
        "now_temporal": now["temporal"] if now is not None else None,
    }


def _eval_screen(
    s0: ScoreDict | None,
    s2000: ScoreDict | None,
    s_final: ScoreDict | None,
    v_final: ScoreDict | None,
    ctrl: ScoreDict | None,
    val_final: Mapping[str, Any] | None,
) -> tuple[bool, list[str]]:
    """Non-PCA screening gate against ``VAE@6000``, ``init-h``, ``init-h@vae``."""
    reasons: list[str] = []
    if (
        s0 is None
        or s2000 is None
        or s_final is None
        or v_final is None
        or ctrl is None
        or val_final is None
    ):
        return False, ["incomplete"]

    for metric in SCREEN_METRICS:
        cur = s_final[metric]
        m0 = s0[metric]
        m2k = s2000[metric]
        mv = v_final[metric]
        mc = ctrl[metric]
        if (
            cur is None
            or m0 is None
            or m2k is None
            or mv is None
            or mc is None
            or not all(math.isfinite(x) for x in (cur, m0, m2k, mv, mc))
        ):
            reasons.append(f"nonfinite:{metric}")
            continue
        if not (cur < mv):
            reasons.append(f"<=vae:{metric}")
        if not (cur < m0):
            reasons.append(f"<=init-h:{metric}")
        if not (cur < mc):
            reasons.append(f"<=init-h@vae:{metric}")
        if cur - m2k > TOL:
            reasons.append(f"degraded:{metric}")

    used = val_final.get("used")
    if used is None or not math.isfinite(float(used)) or float(used) <= 0.0:
        reasons.append("used<=0")
    rank = val_final.get("rank")
    if rank is None or not math.isfinite(float(rank)) or float(rank) <= 1.0:
        reasons.append("rank<=1")

    return not reasons, reasons


def _eval_3pillar(
    pa_final: Mapping[str, Any],
    vae_final: Mapping[str, Any],
    init_h: Mapping[str, Any],
    init_h_at_vae: Mapping[str, Any],
) -> tuple[bool, list[str]]:
    """Non-PCA 3-pillar gate against ``VAE@6000``, ``init-h``, ``init-h@vae``."""
    reasons: list[str] = []
    pillars = ("p1_fut", "p2_past", "p3_now")
    for p in pillars:
        cur = pa_final.get(p)
        mv = vae_final.get(p)
        m0 = init_h.get(p)
        mc = init_h_at_vae.get(p)
        if cur is None or mv is None or m0 is None or mc is None:
            return False, ["incomplete"]
        for den in ("copy", "clim"):
            vals = (cur[den], mv[den], m0[den], mc[den])
            if not all(math.isfinite(v) for v in vals):
                reasons.append(f"nonfinite:{p}:{den}")
                continue
            if not (cur[den] < mv[den]):
                reasons.append(f"<=vae:{p}:{den}")
            if not (cur[den] < m0[den]):
                reasons.append(f"<=init-h:{p}:{den}")
            if not (cur[den] < mc[den]):
                reasons.append(f"<=init-h@vae:{p}:{den}")
    return not reasons, reasons


def judge(
    root: Path,
    ref_dir: Path | None = REF_DEFAULT,
    *,
    eval_set: str = "val",
    gru_layers: int = 2,
) -> dict[str, Any]:
    """Aggregate screening and 3-pillar metrics and judge runs without PCA."""
    if eval_set not in VALID_SETS:
        raise ValueError(f"eval_set must be one of {VALID_SETS}, got {eval_set!r}")

    eval_dir = root / "eval"
    pca_ref: float | None = None
    pca_entry: dict[str, Any] | None = None
    mean8_entry: dict[str, Any] | None = None
    if ref_dir is not None and ref_dir.exists():
        pca_ref = _content(ref_dir / "content" / "pca.json")
        pca_entry = {
            "lin": _screen_score(ref_dir, "pca", eval_set, pca_ref),
            "pillars": _pillars_of(ref_dir, "pca", eval_set, gru_layers),
        }
        mean8_entry = {
            "lin": _screen_score(ref_dir, "mean8", eval_set, pca_ref),
            "pillars": _pillars_of(ref_dir, "mean8", eval_set, gru_layers),
        }

    specs = json.loads((root / "spec.json").read_text())
    rows: list[dict[str, Any]] = []
    for sp in specs:
        name = sp["name"]
        final_step = int(sp.get("steps", 6000))
        steps = tuple(sorted({*STEPS, *ckpt_steps(final_step)}))

        pa_steps = {
            k: _screen_score(eval_dir, f"pa-{name}-{k}", eval_set, pca_ref)
            for k in steps
        }
        vae_steps = {
            k: _screen_score(eval_dir, f"vae-{name}-{k}", eval_set, pca_ref)
            for k in steps
        }
        ctrl_lin = _screen_score(eval_dir, f"inith-at-vae-{name}", eval_set, pca_ref)

        val_map: dict[int, dict[str, Any]] = {}
        vf = root / "runs" / name / "val.jsonl"
        if vf.exists():
            for ln in vf.read_text().splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    val_map[int(r["step"])] = r
        val_final = val_map.get(final_step)

        passed_screen, screen_reasons = _eval_screen(
            pa_steps.get(0),
            pa_steps.get(2000),
            pa_steps.get(final_step),
            vae_steps.get(final_step),
            ctrl_lin,
            val_final,
        )

        p_pa_final = _pillars_of(
            eval_dir, f"pa-{name}-{final_step}", eval_set, gru_layers
        )
        p_vae_final = _pillars_of(
            eval_dir, f"vae-{name}-{final_step}", eval_set, gru_layers
        )
        p_init_h = _pillars_of(eval_dir, f"pa-{name}-0", eval_set, gru_layers)
        p_init_h_at_vae = _pillars_of(
            eval_dir, f"inith-at-vae-{name}", eval_set, gru_layers
        )
        passed_3pillar, pillar_reasons = _eval_3pillar(
            p_pa_final, p_vae_final, p_init_h, p_init_h_at_vae
        )

        rows.append(
            {
                "name": name,
                "shape": sp["shape"],
                "arm": sp["arm"],
                "lr": sp["lr"],
                "final_step": final_step,
                "passed_screen": passed_screen,
                "screen_reasons": screen_reasons,
                "passed_3pillar": passed_3pillar,
                "pillar_reasons": pillar_reasons,
                "pa": pa_steps,
                "vae": vae_steps,
                "init_h_at_vae": ctrl_lin,
                "pillars": {
                    "pa_final": p_pa_final,
                    "vae_final": p_vae_final,
                    "init_h": p_init_h,
                    "init_h_at_vae": p_init_h_at_vae,
                },
                "val_6000": val_final,
            }
        )

    return {
        "set": eval_set,
        "gru_layers": gru_layers,
        "pca": pca_entry,
        "mean8": mean8_entry,
        "runs": rows,
        "passed_screen_runs": [r["name"] for r in rows if r["passed_screen"]],
        "passed_3pillar_runs": [r["name"] for r in rows if r["passed_3pillar"]],
    }


def _fmt_lin(s: ScoreDict | None) -> str:
    if s is None:
        return "—"
    fc = s["fut_copy"]
    fm = s["fut_clim"]
    pc = s["past_copy"]
    pm = s["past_clim"]
    if fc is None or fm is None or pc is None or pm is None:
        return "—"
    return f"{fc:.3f}/{fm:.3f} | {pc:.3f}/{pm:.3f}"


def _fmt_c_pca(s: ScoreDict | None) -> str:
    if s is None or s["c_pca"] is None:
        return "—"
    return f"{s['c_pca']:.3f}"


def _fmt_pair(p: PairScore | None) -> str:
    if p is None:
        return "—"
    return f"{p['copy']:.3f}/{p['clim']:.3f}"


def _print_report(res: Mapping[str, Any]) -> None:
    layers = res["gru_layers"]
    print(f"=== VAE -> PA v2 Judgment (set={res['set']}, gru_layers=L{layers}) ===")
    print("Note: pca and mean8 are reference only (NOT used in pass/fail gates).")
    for ref_name in ("pca", "mean8"):
        entry = res.get(ref_name)
        lin_s = entry["lin"] if entry else None
        print(
            f"  {ref_name:6s} (ref): lin(fut | past)={_fmt_lin(lin_s)}  "
            f"c/pca={_fmt_c_pca(lin_s)}"
        )

    print()
    print("## Screening (lin: fut_copy/fut_clim | past_copy/past_clim)")
    hdr = (
        f"| {'run':18s} | {'PA@0 (init-h)':27s} | {'PA@2000':27s} | {'PA@6000':27s} "
        f"| {'VAE@6000':27s} | {'init-h@vae':27s} | {'c/pca':6s} | {'val_mse':7s} "
        f"| {'used':4s} | {'val_rel':7s} | {'rank':5s} | {'screen':16s} |"
    )
    print(hdr)
    print("|" + "|".join(["--"] * 12) + "|")
    for r in res["runs"]:
        step = r["final_step"]
        pa_f = r["pa"].get(step)
        v6 = r["val_6000"] or {}
        mse = f"{v6['val_mse']:.4f}" if "val_mse" in v6 else "—"
        used = str(v6.get("used", "—"))
        rel = f"{v6['val_rel']:.3f}" if "val_rel" in v6 else "—"
        rk = f"{v6['rank']:.1f}" if "rank" in v6 else "—"
        verdict = "PASS" if r["passed_screen"] else ",".join(r["screen_reasons"][:2])
        print(
            f"| {r['name']:18s} | {_fmt_lin(r['pa'].get(0)):27s} "
            f"| {_fmt_lin(r['pa'].get(2000)):27s} | {_fmt_lin(pa_f):27s} "
            f"| {_fmt_lin(r['vae'].get(step)):27s} | {_fmt_lin(r['init_h_at_vae']):27s} "
            f"| {_fmt_c_pca(pa_f):6s} | {mse:7s} | {used:4s} | {rel:7s} "
            f"| {rk:5s} | {verdict:16s} |"
        )

    print()
    print(
        f"## 3-Pillar (copy/clim; P1=fut L{layers}, P2=past L{layers}, P3=now spatial)"
    )
    p_hdr = (
        f"| {'run / code':26s} | {'P1 fut':15s} | {'P2 past':15s} "
        f"| {'P3 now spatial':15s} | {'now e<->l (ref)':15s} | {'3pillar':16s} |"
    )
    print(p_hdr)
    print("|" + "|".join(["--"] * 6) + "|")
    for ref_name in ("pca", "mean8"):
        entry = res.get(ref_name)
        pl = entry["pillars"] if entry else {}
        print(
            f"| {f'{ref_name} (ref)':26s} | {_fmt_pair(pl.get('p1_fut')):15s} "
            f"| {_fmt_pair(pl.get('p2_past')):15s} | {_fmt_pair(pl.get('p3_now')):15s} "
            f"| {_fmt_pair(pl.get('now_temporal')):15s} | {'ref':16s} |"
        )
    for r in res["runs"]:
        pls = r["pillars"]
        verdict = "PASS" if r["passed_3pillar"] else ",".join(r["pillar_reasons"][:2])
        for label, key, vcol in (
            (f"{r['name']} PA@6000", "pa_final", verdict),
            ("  VAE@6000", "vae_final", ""),
            ("  init-h", "init_h", ""),
            ("  init-h@vae", "init_h_at_vae", ""),
        ):
            pl = pls[key]
            print(
                f"| {label:26s} | {_fmt_pair(pl.get('p1_fut')):15s} "
                f"| {_fmt_pair(pl.get('p2_past')):15s} | {_fmt_pair(pl.get('p3_now')):15s} "
                f"| {_fmt_pair(pl.get('now_temporal')):15s} | {vcol:16s} |"
            )

    print()
    print(
        f"Passed screen ({len(res['passed_screen_runs'])}): {res['passed_screen_runs']}"
    )
    print(
        f"Passed 3-pillar ({len(res['passed_3pillar_runs'])}): "
        f"{res['passed_3pillar_runs']}"
    )


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="judge_v2")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--ref", type=Path, default=REF_DEFAULT)
    ap.add_argument("--set", dest="eval_set", choices=VALID_SETS, default="val")
    ap.add_argument("--gru-layers", type=int, default=2)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    res = judge(
        args.root,
        args.ref,
        eval_set=args.eval_set,
        gru_layers=args.gru_layers,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n")
    _print_report(res)


if __name__ == "__main__":
    main()
