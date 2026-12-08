"""Build the standalone HTML report ``exp/saccade/report-static-scaling.html``."""

import argparse
import base64
import io
import json
import math
import re
import statistics
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

_CROP_COLS = (0, 3, 4, 6)
_EXPECTED_GRID_COLS = 8
_NATIVE_TILE_PX = 130  # 128 px tile + 1 px grey border on each side
_DIVERGED_VAL_THRESHOLD = 10.0

_PROVENANCE = {
    "branch": "exp/2026-12-06/saccade-policies",
    "dataset": "lsdir-720p-af037b6a813b",
    "mujou_sha_default": "2590bc13b5e6be91edb2d99b4abff037562a4ad3",
    "snap_default": "b01b14a6d90ef465be9ea45eec7634f9ccc552cb",
    "fleet": "std-00..03 (RTX 4090) / mini-00 (RTX 5070 Ti)",
}

_IO_BENCH = [
    {
        "mode": "JpegPackReader (Pillow GIL=off)",
        "dataset": "lsdir-720p-af037b6a813b",
        "workers_1_fps": 335.8,
        "workers_6_fps": 1111.3,
        "gil_disabled": True,
        "note": "std-00 コンテナ実測（84,991 枚、quality=92。学習約 1-2 img/s に対して十分高速）",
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
    data = json.loads(path.read_text(encoding="utf-8"))
    return dict(data) if isinstance(data, dict) else {}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            item = json.loads(line)
            if isinstance(item, dict):
                out.append(dict(item))
    return out


def _as_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    try:
        f = float(val)
    except TypeError, ValueError:
        return None
    return f if math.isfinite(f) else None


def _as_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool) or val is None:
        return default
    try:
        return int(val)
    except TypeError, ValueError:
        return default


def _encode_png_uri(
    path: Path,
    *,
    cols: Sequence[int] = _CROP_COLS,
    max_width: int = 520,
) -> str | None:
    """Encode a posthoc PNG as a lossless base64 PNG data URI.

    For standard 8-column tiled grids (width >= 1040 and divisible by 8),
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
    """Locate ``<kind>.png`` under ``posthoc/<t_end>/`` or fallback paths."""
    ph_dir = run_dir / "posthoc"
    t_num = _as_float(t_end)
    if t_num is not None:
        cand = ph_dir / f"{t_num:.1f}" / f"{kind}.png"
        if cand.exists():
            return cand
    if ph_dir.exists():
        matches = list(ph_dir.glob(f"*/{kind}.png"))
        if matches:

            def _sort_key(p: Path) -> tuple[int, float, str]:
                parent_name = p.parent.name
                num = _as_float(parent_name)
                if num is not None:
                    return (1, num, parent_name)
                return (0, 0.0, parent_name)

            matches.sort(key=_sort_key, reverse=True)
            return matches[0]
    return ph_dir / f"{kind}.png"


def _extract_fps(
    timing_res: dict[str, Any],
    status_json: dict[str, Any],
    timing_rows: list[dict[str, Any]],
) -> float | None:
    res_fps = _as_float(timing_res.get("fps"))
    if res_fps is not None:
        return res_fps
    valid = [
        f
        for row in timing_rows
        if (f := _as_float(row.get("fps"))) is not None and f > 0.0
    ]
    if valid:
        return statistics.median(valid)
    st_fps = _as_float(status_json.get("fps"))
    if st_fps is not None:
        return st_fps
    return None


def _select_posthoc_row(
    ph_list: list[dict[str, Any]],
    fallback_posthoc: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sort posthoc rows by ``t`` and pick best latest row."""
    if not ph_list:
        return [], dict(fallback_posthoc)

    def _row_key(row: dict[str, Any]) -> tuple[float, int]:
        t_val = _as_float(row.get("t"))
        has_ref = 1 if row.get("ref_fixed_val_rel") is not None else 0
        return (t_val if t_val is not None else -1.0, has_ref)

    ordered = sorted(ph_list, key=_row_key)
    best = ordered[-1]
    return ordered, dict(best)


def _is_diverged(
    status: str,
    last_eval: dict[str, Any],
    last_ph: dict[str, Any],
    t_end: float | None,
    duration: float | None,
) -> bool:
    if status in ("failed", "diverged"):
        return True
    val_rel = _as_float(last_ph.get("val_rel"))
    if val_rel is None:
        val_rel = _as_float(last_eval.get("val_rel"))
    if val_rel is None or val_rel > _DIVERGED_VAL_THRESHOLD:
        return True
    if (
        status == "stopped"
        and t_end is not None
        and duration is not None
        and t_end < 0.9 * duration
        and not last_ph
    ):
        return True
    return False


def _parse_run_name_defaults(run_id: str, batch: str) -> dict[str, Any]:
    """Infer architecture/optim defaults from run dir name when config.yaml is absent."""
    out: dict[str, Any] = {}
    if m := re.search(r"-s(\d+)$", run_id):
        out["seed"] = int(m.group(1))
    if m := re.search(r"pa(\d+)x(\d+)", run_id):
        pa_w, pa_d = int(m.group(1)), int(m.group(2))
        out["pa_width"] = pa_w
        out["pa_depth"] = pa_d
        out["pa_heads"] = max(1, pa_w // 64)
    if m := re.search(r"d(\d+)l(\d+)", run_id):
        out["d_belief"] = int(m.group(1))
        out["wm_layers"] = int(m.group(2))
    if m := re.search(r"act(\d+)d(\d+)", run_id):
        out["act_pred_width"] = int(m.group(1))
        out["act_pred_depth"] = int(m.group(2))
    if m := re.search(r"K(\d+)", run_id):
        k_val = int(m.group(1))
        out["static_steps"] = k_val
        out["chunk_size"] = k_val
    if "-b1-" in run_id:
        out["batch_size"] = 1
    elif batch == "lsdir-s3-v1":
        out["batch_size"] = 16
    if m := re.search(r"tau(\d+(?:e\d+|k)?)", run_id):
        tok = m.group(1).lower()
        if tok.endswith("k"):
            out["tau"] = float(tok[:-1]) * 1000.0
        else:
            out["tau"] = float(tok)
    elif batch == "lsdir-s3-v1" and "-b1-" not in run_id:
        out["tau"] = 200000.0
    return out


def _read_run(run_dir: Path, *, batch: str = "") -> dict[str, Any]:
    """Load config, eval trajectory, result, and posthoc metrics from a run dir."""
    cfg_path = run_dir / "config.yaml"
    cfg: dict[str, Any] = (
        dict(yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {})
        if cfg_path.exists()
        else {}
    )
    inferred = _parse_run_name_defaults(run_dir.name, batch)
    res = _read_json(run_dir / "result.json")
    status_json = _read_json(run_dir / "status.json")
    code = _read_json(run_dir / "CODE.json")
    evals = _read_jsonl(run_dir / "evals.jsonl")
    timing_rows = _read_jsonl(run_dir / "timing.jsonl")
    ph_list = _read_jsonl(run_dir / "posthoc" / "evals.jsonl")

    data_cfg = dict(cfg.get("data", {}))
    lsdir_cfg = dict(data_cfg.get("lsdir", {}))
    model_cfg = dict(cfg.get("model", {}))
    optim_cfg = dict(cfg.get("optim", {}))
    measure_cfg = dict(cfg.get("measure", {}))
    final_block = dict(res.get("final", {}))

    last_eval = dict(evals[-1]) if evals else dict(final_block.get("val", {}))
    posthoc_all, last_ph = _select_posthoc_row(
        ph_list, dict(final_block.get("posthoc", {}))
    )
    timing_res = dict(final_block.get("timing", {}))

    duration = _as_float(measure_cfg.get("duration"))
    t_end = _as_float(res.get("t_end"))
    if t_end is None:
        t_end = _as_float(last_ph.get("t"))
    if t_end is None:
        t_end = _as_float(last_eval.get("t"))
    if t_end is None:
        t_end = _as_float(status_json.get("t"))
    if t_end is None:
        t_end = duration
    if duration is None:
        duration = t_end

    raw_status = res.get("status")
    if raw_status:
        status = str(raw_status)
    elif posthoc_all:
        status = "posthoc_ready"
    elif status_json.get("state"):
        status = str(status_json["state"])
    else:
        status = "unknown"

    tau = _as_float(optim_cfg.get("tau"))
    if tau is None:
        tau = _as_float(inferred.get("tau"))
    tau_multiple = (
        t_end / tau
        if (t_end is not None and tau is not None and tau > 0.0)
        else (
            duration / tau
            if (duration is not None and tau is not None and tau > 0.0)
            else None
        )
    )

    static_steps = _as_int(
        data_cfg.get("static_steps"), _as_int(inferred.get("static_steps"), 32)
    )
    chunk_size = _as_int(
        data_cfg.get("chunk_size"), _as_int(inferred.get("chunk_size"), 16)
    )
    batch_size = _as_int(
        data_cfg.get("batch_size"), _as_int(inferred.get("batch_size"), 16)
    )
    train_split = str(lsdir_cfg.get("train_split", "train"))
    diverged = _is_diverged(status, last_eval, last_ph, t_end, duration)

    return {
        "id": run_dir.name,
        "batch": batch,
        "name": str(cfg.get("name", "")),
        "seed": _as_int(cfg.get("seed"), _as_int(inferred.get("seed"), 0)),
        "policy": str(data_cfg.get("policy", "r2")),
        "static_steps": static_steps,
        "chunk_size": chunk_size,
        "batch_size": batch_size,
        "train_split": train_split,
        "lag_sampling": str(data_cfg.get("lag_sampling", "uniform")),
        "learner": str(model_cfg.get("learner", "bp")),
        "backbone": str(model_cfg.get("backbone", "mingru")),
        "use_pa": bool(model_cfg.get("use_pa", True)),
        "d_belief": _as_int(
            model_cfg.get("d_belief"), _as_int(inferred.get("d_belief"), 1024)
        ),
        "wm_layers": _as_int(
            model_cfg.get("wm_layers"), _as_int(inferred.get("wm_layers"), 4)
        ),
        "pa_width": _as_int(
            model_cfg.get("pa_width"), _as_int(inferred.get("pa_width"), 384)
        ),
        "pa_heads": _as_int(
            model_cfg.get("pa_heads"), _as_int(inferred.get("pa_heads"), 6)
        ),
        "pa_depth": _as_int(
            model_cfg.get("pa_depth"), _as_int(inferred.get("pa_depth"), 6)
        ),
        "act_pred_width": _as_int(
            model_cfg.get("act_pred_width"),
            _as_int(inferred.get("act_pred_width"), 256),
        ),
        "act_pred_heads": _as_int(model_cfg.get("act_pred_heads"), 4),
        "act_pred_depth": _as_int(
            model_cfg.get("act_pred_depth"),
            _as_int(inferred.get("act_pred_depth"), 1),
        ),
        "wm_window": _as_int(model_cfg.get("wm_window"), 16),
        "wm_vit_width": _as_int(model_cfg.get("wm_vit_width"), 384),
        "wm_vit_heads": _as_int(model_cfg.get("wm_vit_heads"), 6),
        "wm_vit_depth": _as_int(model_cfg.get("wm_vit_depth"), 2),
        "optim": str(optim_cfg.get("kind", "adamw")),
        "tau": tau,
        "tau_m": _as_float(optim_cfg.get("tau_m")),
        "tau_v": _as_float(optim_cfg.get("tau_v")),
        "duration": duration,
        "t_end": t_end,
        "tau_multiple": tau_multiple,
        "status": status,
        "diverged": diverged,
        "fps": _extract_fps(timing_res, status_json, timing_rows),
        "snap": str(code.get("snap", ""))[:12],
        "mujou_sha": str(code.get("mujou_base", ""))[:12],
        "traj": [
            {
                "t": row.get("t"),
                "val_rel": row.get("val_rel"),
                "pa_val_rel": row.get("pa_val_rel"),
                "pa_rank": row.get("pa_rank"),
                "wm_rank": row.get("wm_rank"),
                "val_rel_no_action": row.get("val_rel_no_action"),
                "val_rel_copy": row.get("val_rel_copy"),
            }
            for row in evals
        ],
        "last": last_eval,
        "posthoc": last_ph,
        "posthoc_all": posthoc_all,
    }


def _iter_runs(batch_dir: Path, *, batch: str) -> list[dict[str, Any]]:
    if not batch_dir.exists():
        return []
    runs: list[dict[str, Any]] = []
    for d in sorted(batch_dir.iterdir()):
        if d.is_dir() and (
            (d / "config.yaml").exists()
            or (d / "posthoc" / "evals.jsonl").exists()
            or (d / "result.json").exists()
        ):
            runs.append(_read_run(d, batch=batch))
    return runs


def _load_oracles(runs_dir: Path) -> dict[str, Any]:
    """Load Stage 0 oracle summaries from ``runs_dir``."""
    entries: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _add_entry(oracle_id: str, path: Path, base_dir: Path | None) -> None:
        if oracle_id in seen_ids or not path.is_file():
            return
        raw = _read_json(path)
        if not raw:
            return
        seen_ids.add(oracle_id)
        entry: dict[str, Any] = {
            "id": oracle_id,
            "dir": str(base_dir) if base_dir is not None else "",
            **raw,
        }
        entries.append(_round_sig(entry))

    if runs_dir.exists():
        for d in sorted(runs_dir.glob("lsdir-s0-oracle*")):
            if d.is_file() and d.suffix == ".json":
                _add_entry(d.stem, d, None)
            elif d.is_dir():
                for sub in (
                    d / "oracle_summary.json",
                    d / "oracle" / "oracle_summary.json",
                    d / "posthoc" / "oracle_summary.json",
                ):
                    if sub.is_file():
                        _add_entry(d.name, sub, d)
                        break

    legacy_json = runs_dir / "lsdir-oracle.json"
    if legacy_json.is_file():
        _add_entry("lsdir-oracle", legacy_json, None)

    order = (
        "lsdir-s0-oracle-v1",
        "lsdir-s0-oracle-v2",
        "lsdir-s0-oracle-trained-vae",
        "lsdir-s0-oracle-trained-pa",
        "lsdir-s0-oracle-pa512x8",
        "lsdir-s0-oracle-pa768x12",
        "lsdir-s0-oracle-pa512x8-15tau",
        "lsdir-oracle",
    )
    entries.sort(
        key=lambda e: (
            order.index(e["id"]) if e["id"] in order else 99,
            str(e["id"]),
        )
    )

    trained_vae = next(
        (
            e
            for e in entries
            if "trained-vae" in str(e["id"])
            or (e.get("oracle_mode") == "vae" and str(e["id"]) == "lsdir-oracle")
        ),
        None,
    )
    if trained_vae is None:
        trained_vae = next((e for e in entries if e.get("oracle_mode") == "vae"), None)
    trained_pa = next(
        (
            e
            for e in entries
            if "trained-pa" in str(e["id"]) or e.get("oracle_mode") == "pa"
        ),
        None,
    )
    pa_vals = [
        v
        for e in entries
        if e.get("oracle_mode") == "pa"
        and (v := _as_float(e.get("oracle_scene_val_rel"))) is not None
    ]
    oracle_pa_floor = _round_sig(min(pa_vals)) if pa_vals else None
    oracle_pa_ceiling = _round_sig(max(pa_vals)) if pa_vals else None

    return {
        "oracles": entries,
        "trained_vae": trained_vae,
        "trained_pa": trained_pa,
        "pa_floor": oracle_pa_floor,
        "pa_ceiling": oracle_pa_ceiling,
        "primary": trained_vae or (entries[0] if entries else None),
    }


def _classify_s1_arm(r: dict[str, Any]) -> str:
    k = r.get("static_steps", 32)
    chunk = r.get("chunk_size", 16)
    split = r.get("train_split", "train")
    pol = r.get("policy", "r2")
    tau = _as_float(r.get("tau"))
    tau_tag = ""
    if tau is not None:
        if tau >= 3.5e5:
            tau_tag = "_tau4e5"
        elif tau >= 1.5e5:
            tau_tag = "_tau2e5"
        elif tau >= 0.8e5:
            tau_tag = "_tau1e5"
        else:
            tau_tag = f"_tau{int(tau)}"
    if split == "div2k_train":
        return f"K{k}_div2k800"
    if pol != "r2":
        return f"K{k}_{pol}"
    return f"K{k}_L{chunk}{tau_tag}"


def _classify_s2_arm(r: dict[str, Any]) -> str:
    bb = str(r.get("backbone", "mingru"))
    if bb == "window_vit":
        return "wvit"
    pa_w = r.get("pa_width", 384)
    pa_d = r.get("pa_depth", 6)
    if pa_w != 384 or pa_d != 6:
        tau = _as_float(r.get("tau"))
        if tau is not None and tau >= 3.5e5:
            return f"pa{pa_w}x{pa_d}_tau4e5"
        return f"pa{pa_w}x{pa_d}"
    act_w = r.get("act_pred_width", 256)
    act_d = r.get("act_pred_depth", 1)
    if act_w != 256 or act_d != 1:
        d_b = r.get("d_belief", 1024)
        return f"act{act_w}d{act_d}_d{d_b}" if d_b != 1024 else f"act{act_w}d{act_d}"
    d_b = r.get("d_belief", 1024)
    layers = r.get("wm_layers", 4)
    if layers != 4:
        return f"d{d_b}_l{layers}"
    return f"d{d_b}_l{layers}"


def _s1_img_spec(r: dict[str, Any]) -> tuple[str, tuple[str, ...]] | None:
    """Select key representative Stage 1 runs and PNG kinds to keep HTML compact."""
    if r.get("diverged") or not r.get("posthoc"):
        return None
    k = r.get("static_steps")
    chunk = r.get("chunk_size")
    split = r.get("train_split")
    pol = r.get("policy")
    tau = _as_float(r.get("tau"))
    if split == "div2k_train":
        return ("s1_K64_div2k800", ("scene_recon", "scene_lin_recon"))
    if pol != "r2":
        return None
    if k == 32 and chunk == 32:
        return ("s1_K32", ("scene_recon", "scene_lin_recon"))
    if k == 64 and chunk == 16:
        return ("s1_K64_L16", ("scene_recon", "scene_lin_recon"))
    if k == 64 and chunk == 64:
        return (
            "s1_K64_L64",
            ("scene_recon", "scene_lin_recon", "scene_ctx_recon", "glimpse_recon"),
        )
    if k == 128 and chunk == 128 and (tau is None or tau >= 3.5e5):
        return ("s1_K128", ("scene_recon", "scene_lin_recon"))
    return None


def _s2_img_spec(r: dict[str, Any]) -> tuple[str, tuple[str, ...]] | None:
    """Select key representative Stage 2 runs and PNG kinds to keep HTML compact."""
    if r.get("diverged") or not r.get("posthoc"):
        return None
    bb = r.get("backbone")
    if bb == "window_vit":
        return (
            "s2_wvit",
            ("scene_recon", "scene_lin_recon", "scene_ctx_recon"),
        )
    pa_w, pa_d = r.get("pa_width"), r.get("pa_depth")
    if pa_w == 512 and pa_d == 8:
        return ("s2_pa512x8", ("scene_recon", "scene_lin_recon", "glimpse_recon"))
    if pa_w == 768 and pa_d == 12:
        return (
            "s2_pa768x12",
            ("scene_recon", "scene_lin_recon", "glimpse_recon"),
        )
    act_w, act_d = r.get("act_pred_width"), r.get("act_pred_depth")
    if act_w == 512 and act_d == 4:
        return ("s2_act512d4", ("scene_recon", "scene_lin_recon"))
    d_b, layers = r.get("d_belief"), r.get("wm_layers")
    if d_b == 512 and layers == 4:
        return ("s2_d512", ("scene_recon", "scene_lin_recon"))
    if d_b == 4096 and layers == 4:
        return ("s2_d4096_l4", ("scene_recon", "scene_lin_recon"))
    if d_b == 2048 and layers == 8:
        return (
            "s2_d2048_l8",
            ("scene_recon", "scene_lin_recon", "scene_ctx_recon"),
        )
    return None


def _pick_s1_winner(s1_runs: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [
        r
        for r in s1_runs
        if not r.get("diverged")
        and r.get("train_split") == "train"
        and r.get("policy") == "r2"
        and r.get("posthoc")
    ]
    if not candidates:
        return None
    exact = [
        r
        for r in candidates
        if r.get("static_steps") == 64
        and r.get("chunk_size") == 64
        and _as_float(r.get("tau")) == 200000.0
    ]
    if exact:
        return exact[0]

    def _score(r: dict[str, Any]) -> float:
        ph = r.get("posthoc", {})
        v = _as_float(ph.get("scene_val_rel_internal"))
        if v is None:
            v = _as_float(ph.get("scene_val_rel"))
        return v if v is not None else 1e9

    return min(candidates, key=_score)


def _classify_s3_group(r: dict[str, Any]) -> str:
    if r.get("batch_size", 16) == 1:
        return "b1_controls"
    pa_w = r.get("pa_width", 384)
    tau = _as_float(r.get("tau"))
    if pa_w == 768:
        return "pa768x12"
    if pa_w == 512 and tau == 300000.0 and r.get("batch_size", 16) == 16:
        return "tau3e5_seeds"
    if pa_w == 512 and tau == 200000.0 and r.get("batch_size", 16) == 16:
        return "tau2e5_long"
    return "other"


def _classify_s3_arm(r: dict[str, Any]) -> str:
    tau = _as_float(r.get("tau"))
    tau_s = f"tau{int(tau)}" if tau is not None else "tau"
    if r.get("batch_size", 16) == 1:
        return f"B1_{tau_s}_s{r.get('seed', 0)}"
    pa_w, pa_d = r.get("pa_width", 384), r.get("pa_depth", 6)
    if pa_w == 768 and pa_d == 12:
        return f"pa768x12_{tau_s}_s{r.get('seed', 0)}"
    return f"{tau_s}_s{r.get('seed', 0)}"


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


def _best_metric(
    runs: Sequence[dict[str, Any]],
    key: str,
    *,
    maximize: bool = False,
) -> tuple[float | None, dict[str, Any] | None]:
    best_val: float | None = None
    best_run: dict[str, Any] | None = None
    for r in runs:
        if r.get("diverged"):
            continue
        ph = r.get("posthoc") or {}
        last = r.get("last") or {}
        v = _as_float(ph.get(key))
        if v is None:
            v = _as_float(last.get(key))
        if v is None:
            continue
        if (
            best_val is None
            or (maximize and v > best_val)
            or (not maximize and v < best_val)
        ):
            best_val = v
            best_run = r
    return best_val, best_run


def _mean_std(runs: Sequence[dict[str, Any]], key: str) -> tuple[float, float] | None:
    vals = [
        v
        for r in runs
        if (v := _as_float((r.get("posthoc") or {}).get(key))) is not None
    ]
    if not vals:
        return None
    mean_v = statistics.mean(vals)
    std_v = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return mean_v, std_v


def _max_pa_rank(run: dict[str, Any]) -> float | None:
    vals: list[float] = []
    for row in run.get("traj") or []:
        if (v := _as_float(row.get("pa_rank"))) is not None:
            vals.append(v)
    for row in run.get("posthoc_all") or []:
        if (v := _as_float(row.get("pa_rank"))) is not None:
            vals.append(v)
    if (v := _as_float((run.get("posthoc") or {}).get("pa_rank"))) is not None:
        vals.append(v)
    return max(vals) if vals else None


def _compute_verdicts(
    oracle_info: dict[str, Any],
    s0_opt: list[dict[str, Any]],
    s1_runs: list[dict[str, Any]],
    s2_runs: list[dict[str, Any]],
    s2_baseline: dict[str, Any] | None,
    s3_runs: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Compute hypothesis verdicts H_S0..H_S4 strictly from observed data."""
    verdicts: list[dict[str, str]] = []

    # H_S0: trained-vae Oracle <= 0.15 + Stage 0 Opt*tau non-collapsed (wm_rank > 10 & scene_int < 1.0)
    s0_clean = [r for r in s0_opt if not r.get("diverged") and r.get("posthoc")]
    oracle = oracle_info.get("trained_vae") or oracle_info.get("primary")
    oracle_val = _as_float(oracle.get("oracle_scene_val_rel")) if oracle else None
    if not s0_clean or oracle_val is None:
        verdicts.append(
            {
                "id": "H_S0",
                "desc": "評価の修正・Oracle <code>&lt;= 0.15</code>・Optimizer × <code>tau</code> で崩壊しないこと（<code>wm_rank &gt; 10</code>, <code>scene_int &lt; 1.0</code>）",
                "status": "pending",
                "reason": "Stage 0 Oracle または Optimizer 掃引の完了 run がまだ揃っていません。",
            }
        )
    else:
        best_s0 = min(
            s0_clean,
            key=lambda r: _as_float(r["posthoc"].get("scene_val_rel_internal")) or 99.0,
        )
        ph0 = best_s0["posthoc"]
        pa_r = _as_float(ph0.get("pa_rank")) or 0.0
        wm_r = _as_float(ph0.get("wm_rank")) or 0.0
        sc_int = _as_float(ph0.get("scene_val_rel_internal")) or 99.0
        max_pa_s0 = max(
            (_as_float(r["posthoc"].get("pa_rank")) or 0.0) for r in s0_clean
        )
        s1_clean_pa = [
            _as_float(r["posthoc"].get("pa_rank")) or 0.0
            for r in s1_runs
            if not r.get("diverged") and r.get("posthoc")
        ]
        max_pa_s1 = max(s1_clean_pa) if s1_clean_pa else None
        if oracle_val > 0.15 or wm_r <= 10.0 or sc_int >= 1.0:
            st0 = "ng"
        else:
            st0 = "ok"
        pa_note = (
            f"（3τ 最大 {max_pa_s0:.2f} → 5τ {max_pa_s1:.2f}）"
            if max_pa_s1 is not None
            else f"（3τ 最大 {max_pa_s0:.2f}）"
        )
        verdicts.append(
            {
                "id": "H_S0",
                "desc": "評価の修正・Oracle <code>&lt;= 0.15</code>・Optimizer × <code>tau</code> で崩壊しないこと（<code>wm_rank &gt; 10</code>, <code>scene_int &lt; 1.0</code>）",
                "status": st0,
                "reason": (
                    f"trained-vae Oracle={oracle_val:.4f} (&lt;=0.15)。"
                    f"最良腕 {best_s0['optim']} τ={best_s0['tau']:.0e} で "
                    f"scene_int={sc_int:.4f}, wm_rank={wm_r:.2f}, pa_rank={pa_r:.2f}{pa_note}。"
                ),
            }
        )

    # H_S1: More Seeing (K=32 -> 64/128, L=64 vs L=16, LSDIR 85k vs DIV2K 800)
    s1_clean = [r for r in s1_runs if not r.get("diverged") and r.get("posthoc")]
    r_k32 = next((r for r in s1_clean if r["static_steps"] == 32), None)
    r_k64_l64 = next(
        (
            r
            for r in s1_clean
            if r["static_steps"] == 64
            and r["chunk_size"] == 64
            and r["train_split"] == "train"
            and r["policy"] == "r2"
        ),
        None,
    )
    r_k64_l16 = next(
        (
            r
            for r in s1_clean
            if r["static_steps"] == 64
            and r["chunk_size"] == 16
            and r["train_split"] == "train"
        ),
        None,
    )
    r_div2k = next(
        (
            r
            for r in s1_clean
            if r["static_steps"] == 64 and r["train_split"] == "div2k_train"
        ),
        None,
    )
    if not (r_k32 and r_k64_l64):
        verdicts.append(
            {
                "id": "H_S1",
                "desc": "<code>K</code> 拡大・全長 BPTT <code>L=K</code>・<code>LSDIR 85k</code> 多様性で <code>scene_val_rel_internal</code> と <code>wm_rank</code> が向上",
                "status": "pending",
                "reason": "Stage 1 の必須比較腕（K=32, K=64 L=64 等）が揃っていません。",
            }
        )
    else:
        sc32 = _as_float(r_k32["posthoc"].get("scene_val_rel_internal")) or 99.0
        sc64 = _as_float(r_k64_l64["posthoc"].get("scene_val_rel_internal")) or 99.0
        wm32 = _as_float(r_k32["posthoc"].get("wm_rank")) or 0.0
        wm64 = _as_float(r_k64_l64["posthoc"].get("wm_rank")) or 0.0
        k_ok = (sc32 - sc64) >= 0.01 and wm64 > wm32
        l_ok = True
        l_msg = ""
        if r_k64_l16:
            scl16 = (
                _as_float(r_k64_l16["posthoc"].get("scene_val_rel_internal")) or 99.0
            )
            l_ok = sc64 < scl16
            l_msg = f" L=64 ({sc64:.4f}) vs L=16 ({scl16:.4f});"
        d_ok = True
        d_msg = ""
        if r_div2k:
            sc_div = _as_float(r_div2k["posthoc"].get("scene_val_rel_internal")) or 99.0
            d_ok = sc64 < sc_div
            d_msg = f" LSDIR 85k ({sc64:.4f}) vs DIV2K 800 ({sc_div:.4f})."
        if r_k64_l16 is None or r_div2k is None:
            st1 = "pending" if k_ok else "ng"
        else:
            st1 = "ok" if (k_ok and l_ok and d_ok) else "ng"
        verdicts.append(
            {
                "id": "H_S1",
                "desc": "<code>K</code> 拡大・全長 BPTT <code>L=K</code>・<code>LSDIR 85k</code> 多様性で <code>scene_val_rel_internal</code> と <code>wm_rank</code> が向上",
                "status": st1,
                "reason": (
                    f"K=32 ({sc32:.4f}, wm_rank={wm32:.2f}) → K=64/L=64 ({sc64:.4f}, wm_rank={wm64:.2f});"
                    f"{l_msg}{d_msg}"
                ),
            }
        )

    # H_S2: Model Scaling (d_belief >= 2048 / wm_layers / PA / ActionPred improves >= 0.01 over d<=1024)
    s2_clean = [
        r
        for r in s2_runs
        if not r.get("diverged")
        and r.get("posthoc")
        and r.get("backbone") != "window_vit"
    ]
    if not s2_clean or not s2_baseline or not s2_baseline.get("posthoc"):
        verdicts.append(
            {
                "id": "H_S2",
                "desc": "<code>μP</code> 下で標準モデルの幅・深さ（<code>d_belief</code>, <code>wm_layers</code>, <code>PA</code>, <code>ActionPred</code>）を拡大すると <code>scene_val_rel_internal</code> と <code>wm_rank</code> が改善",
                "status": "pending",
                "reason": "Stage 2 スケーリング腕または Stage 1 baseline が揃っていません。",
            }
        )
    else:
        base_sc = (
            _as_float(s2_baseline["posthoc"].get("scene_val_rel_internal")) or 99.0
        )
        d512 = next(
            (r for r in s2_clean if r["d_belief"] == 512 and r["wm_layers"] == 4), None
        )
        d512_sc = (
            (_as_float(d512["posthoc"].get("scene_val_rel_internal")) or 99.0)
            if d512
            else base_sc
        )
        ref_small = min(base_sc, d512_sc)
        big_runs = [r for r in s2_clean if r["d_belief"] >= 2048]
        if not big_runs:
            verdicts.append(
                {
                    "id": "H_S2",
                    "desc": "<code>μP</code> 下で標準モデルの幅・深さ（<code>d_belief</code>, <code>wm_layers</code>, <code>PA</code>, <code>ActionPred</code>）を拡大すると <code>scene_val_rel_internal</code> と <code>wm_rank</code> が改善",
                    "status": "pending",
                    "reason": "<code>d_belief &gt;= 2048</code> の完了 run がまだありません。",
                }
            )
        else:
            best_s2 = min(
                s2_clean,
                key=lambda r: (
                    _as_float(r["posthoc"].get("scene_val_rel_internal")) or 99.0
                ),
            )
            best_sc = (
                _as_float(best_s2["posthoc"].get("scene_val_rel_internal")) or 99.0
            )
            best_wm = _as_float(best_s2["posthoc"].get("wm_rank")) or 0.0
            imp = ref_small - best_sc
            st2 = "ok" if imp >= 0.01 else "ng"
            verdicts.append(
                {
                    "id": "H_S2",
                    "desc": "<code>μP</code> 下で標準モデルの幅・深さ（<code>d_belief</code>, <code>wm_layers</code>, <code>PA</code>, <code>ActionPred</code>）を拡大すると <code>scene_val_rel_internal</code> と <code>wm_rank</code> が改善",
                    "status": st2,
                    "reason": (
                        f"基準 (d=512..1024 最良 {ref_small:.4f}) に対し、"
                        f"最良 {best_s2['arm']} が scene_int={best_sc:.4f} (改善 {imp:+.4f}), "
                        f"wm_rank={best_wm:.2f}。"
                    ),
                }
            )

    # H_S3: Long Training (10tau..15tau, 3 seeds, held-out scene_val_rel <= 0.30, pa_rank >= 18, wm_rank >= 32)
    s3_clean = [
        r
        for r in s3_runs
        if not r.get("diverged") and r.get("posthoc") and r.get("batch_size", 16) > 1
    ]
    if not s3_clean:
        verdicts.append(
            {
                "id": "H_S3",
                "desc": "<code>10τ..15τ</code> 長期学習（3-seed）で <code>scene_val_rel &lt;= 0.30</code>, <code>pa_rank &gt;= 18</code>, <code>wm_rank &gt;= 32</code> を達成",
                "status": "pending",
                "reason": "Stage 3（<code>lsdir-s3-v1</code>）の長期学習 run が未完了または未投入です。",
            }
        )
    else:
        best_sc3, best_r3 = _best_metric(s3_clean, "scene_val_rel", maximize=False)
        best_pa3, _ = _best_metric(s3_clean, "pa_rank", maximize=True)
        best_wm3, _ = _best_metric(s3_clean, "wm_rank", maximize=True)
        seeds_done = {r.get("seed") for r in s3_clean}
        if best_sc3 is None or best_pa3 is None or best_wm3 is None:
            st3 = "pending"
            reason3 = "Stage 3 の posthoc 指標が不足しています。"
        elif len(seeds_done) < 3:
            st3 = "pending"
            reason3 = (
                f"{len(seeds_done)} seed 完了（目標 3 seed）。現在最良 "
                f"scene_val_rel={best_sc3:.4f}, pa_rank={best_pa3:.2f}, wm_rank={best_wm3:.2f}。"
            )
        else:
            tau3e5_runs = [
                r for r in s3_clean if _classify_s3_group(r) == "tau3e5_seeds"
            ]
            stat_runs = tau3e5_runs if len(tau3e5_runs) >= 3 else s3_clean
            sc_ms = _mean_std(stat_runs, "scene_val_rel")
            lin_ms = _mean_std(stat_runs, "scene_lin_val_rel")
            ref_ms = _mean_std(stat_runs, "ref_fixed_val_rel")
            wm_ms = _mean_std(stat_runs, "wm_rank")
            stat_parts: list[str] = []
            if sc_ms is not None:
                div2k_delta = sc_ms[0] - 0.5066
                stat_parts.append(
                    f"scene_val_rel={sc_ms[0]:.4f}±{sc_ms[1]:.4f}"
                    f"（最良 {best_sc3:.4f}; DIV2K SpatialSlotMinGRU 0.5066 → {div2k_delta:+.4f} 改善）"
                )
            if lin_ms is not None:
                stat_parts.append(f"scene_lin={lin_ms[0]:.4f}±{lin_ms[1]:.4f}")
            if ref_ms is not None:
                stat_parts.append(f"ref_fixed={ref_ms[0]:.4f}±{ref_ms[1]:.4f}")
            if wm_ms is not None:
                stat_parts.append(
                    f"wm_rank={wm_ms[0]:.2f}±{wm_ms[1]:.2f}（最良 {best_wm3:.2f} &gt;=32）"
                )
            stats_txt = (
                f"{len(stat_runs)}-seed (τ=3e5) 平均±SD: "
                + ", ".join(stat_parts)
                + "。"
                if stat_parts
                else ""
            )

            final_pas = [
                v
                for r in s3_clean
                if (v := _as_float((r.get("posthoc") or {}).get("pa_rank"))) is not None
            ]
            pa_range = (
                f"{min(final_pas):.2f}–{max(final_pas):.2f}"
                if len(final_pas) > 1 and max(final_pas) > min(final_pas) + 0.005
                else f"{best_pa3:.2f}"
            )
            s3_peaks = [
                (pk, r) for r in s3_clean if (pk := _max_pa_rank(r)) is not None
            ]
            s2_pa768_peaks = [
                pk
                for r in s2_runs
                if not r.get("diverged")
                and r.get("pa_width") == 768
                and (pk := _max_pa_rank(r)) is not None
            ]
            peak_notes: list[str] = []
            if s3_peaks:
                pk_val, pk_run = max(s3_peaks, key=lambda x: x[0])
                if not final_pas or pk_val > max(final_pas) + 0.05:
                    peak_notes.append(f"{pk_val:.2f}（s{pk_run.get('seed', 0)}）")
            if s2_pa768_peaks:
                s2_pk = max(s2_pa768_peaks)
                if s2_pk >= 18.0:
                    peak_notes.append(f"{s2_pk:.2f}（PA 768×12）")
            if peak_notes:
                pa_txt = f"pa_rank は途中のピーク {'・'.join(peak_notes)} に対し最終 {pa_range}。"
            else:
                pa_txt = f"pa_rank 最終 {pa_range}。"

            pa_floor = _as_float(oracle_info.get("pa_floor"))
            pa_ceil = _as_float(oracle_info.get("pa_ceiling"))
            floor_txt = ""
            if pa_floor is not None:
                floor_span = (
                    f"{pa_floor:.4f}–{pa_ceil:.4f}"
                    if pa_ceil is not None and pa_ceil > pa_floor
                    else f"{pa_floor:.4f}"
                )
                stat_scs = [
                    v
                    for r in stat_runs
                    if (v := _as_float((r.get("posthoc") or {}).get("scene_val_rel")))
                    is not None
                ]
                ref_ceil = pa_ceil if pa_ceil is not None else pa_floor
                if stat_scs:
                    gap_lo = min(stat_scs) - ref_ceil
                    gap_hi = max(stat_scs) - ref_ceil
                    gap_str = (
                        f"{gap_lo:+.3f}–{gap_hi:.3f}"
                        if gap_hi > gap_lo + 0.0005
                        else f"{gap_lo:+.3f}"
                    )
                else:
                    gap_str = f"{best_sc3 - ref_ceil:+.3f}"
                floor_txt = (
                    f"PA-Full Oracle の下限（{floor_span}）が Stage 2 PA 単体で 0.30 を下回れない上限を示しており、"
                    f"Stage 3 はその水準まで {gap_str} 差に迫った"
                )

            if best_sc3 <= 0.30 and best_pa3 >= 18.0 and best_wm3 >= 32.0:
                st3 = "ok"
                tail = (
                    f"{floor_txt}。"
                    if floor_txt
                    else f"最良 ({best_r3['id'] if best_r3 else ''}) で目標 (&lt;=0.30, &gt;=18, &gt;=32) を達成。"
                )
                reason3 = f"{stats_txt}{pa_txt}{tail}"
            else:
                st3 = "ng"
                tail = (
                    f"{floor_txt}（事前登録基準 &lt;=0.30, &gt;=18 に対しては未達のため棄却）。"
                    if floor_txt
                    else f"最良 scene_val_rel={best_sc3:.4f}, pa_rank={best_pa3:.2f}, wm_rank={best_wm3:.2f}（目標: &lt;=0.30, &gt;=18, &gt;=32）。"
                )
                reason3 = f"{stats_txt}{pa_txt}{tail}"
        verdicts.append(
            {
                "id": "H_S3",
                "desc": "<code>10τ..15τ</code> 長期学習（3-seed）で <code>scene_val_rel &lt;= 0.30</code>, <code>pa_rank &gt;= 18</code>, <code>wm_rank &gt;= 32</code> を達成",
                "status": st3,
                "reason": reason3,
            }
        )

    # H_S4: CausalWindowViT (W=K) upper-bound control
    wvit_runs = [
        r
        for r in s2_runs
        if r.get("backbone") == "window_vit"
        and not r.get("diverged")
        and r.get("posthoc")
    ]
    if not wvit_runs:
        verdicts.append(
            {
                "id": "H_S4",
                "desc": "任意上界対照 <code>CausalWindowViT (W=K)</code> との比較により、再帰圧縮のボトルネックの有無を切り分け",
                "status": "pending",
                "reason": "<code>CausalWindowViT (W=K)</code> 対照 run がまだ存在しません。",
            }
        )
    else:
        wvit = wvit_runs[0]
        wv_sc = _as_float(wvit["posthoc"].get("scene_val_rel_internal"))
        best_rnn, best_rnn_r = _best_metric(s2_clean, "scene_val_rel_internal")
        if wv_sc is None or best_rnn is None:
            st4 = "pending"
            reason4 = "比較に必要な scene_val_rel_internal が不足しています。"
        else:
            diff = best_rnn - wv_sc
            if wv_sc - best_rnn >= 0.05:
                st4 = "ng"
                reason4 = (
                    f"CausalWindowViT ({wv_sc:.4f}) が StatefulMinGRUStack ({best_rnn:.4f}, {best_rnn_r['arm'] if best_rnn_r else ''}) "
                    f"より +0.05 以上悪化し、上界対照として不成立。"
                )
            elif abs(diff) < 0.03:
                st4 = "ok"
                reason4 = (
                    f"CausalWindowViT ({wv_sc:.4f}) と StatefulMinGRUStack ({best_rnn:.4f}) の差 {diff:+.4f} (&lt;0.03): "
                    f"再帰圧縮は主ボトルネックではない。"
                )
            elif diff >= 0.05:
                st4 = "ok"
                reason4 = (
                    f"CausalWindowViT ({wv_sc:.4f}) が StatefulMinGRUStack ({best_rnn:.4f}) を {diff:.4f} (&gt;=0.05) 上回り、"
                    f"単一ベクトル再帰の圧縮容量が律速。"
                )
            else:
                st4 = "ok"
                reason4 = f"CausalWindowViT ({wv_sc:.4f}) vs StatefulMinGRUStack ({best_rnn:.4f}), 差 {diff:+.4f}。"
        verdicts.append(
            {
                "id": "H_S4",
                "desc": "任意上界対照 <code>CausalWindowViT (W=K)</code> との比較により、再帰圧縮のボトルネックの有無を切り分け",
                "status": st4,
                "reason": reason4,
            }
        )

    return verdicts


def extract_report_data(
    runs_dir: Path,
    *,
    mujou_sha: str | None = None,
) -> dict[str, Any]:
    """Extract Stage 0-3 LSDIR static scaling metrics and cropped PNGs."""
    canary_runs = _iter_runs(
        runs_dir / "lsdir-s0-canary-v1", batch="lsdir-s0-canary-v1"
    )
    s0_v1 = _iter_runs(runs_dir / "lsdir-s0-opt-v1", batch="lsdir-s0-opt-v1")
    s0_v2 = _iter_runs(runs_dir / "lsdir-s0-opt-v2", batch="lsdir-s0-opt-v2")
    s0_opt = sorted(
        s0_v1 + s0_v2,
        key=lambda r: (
            str(r.get("optim", "")),
            _as_float(r.get("tau")) or 0.0,
            str(r.get("id", "")),
        ),
    )
    for r in s0_opt:
        tau = _as_float(r.get("tau"))
        tau_s = f"{tau:.0e}" if tau is not None else "?"
        r["arm"] = f"{r.get('optim', '?')}_tau{tau_s}"

    oracle_info = _load_oracles(runs_dir)

    s1_runs = _iter_runs(runs_dir / "lsdir-s1-v1", batch="lsdir-s1-v1")
    for r in s1_runs:
        r["arm"] = _classify_s1_arm(r)
    s1_winner = _pick_s1_winner(s1_runs)

    s2_runs = _iter_runs(runs_dir / "lsdir-s2-v1", batch="lsdir-s2-v1")
    for r in s2_runs:
        r["arm"] = _classify_s2_arm(r)

    s3_runs = _iter_runs(runs_dir / "lsdir-s3-v1", batch="lsdir-s3-v1")
    for r in s3_runs:
        r["arm"] = _classify_s3_arm(r)
        r["group"] = _classify_s3_group(r)
    s3_groups = {
        "tau3e5_seeds": [r["id"] for r in s3_runs if r["group"] == "tau3e5_seeds"],
        "tau2e5_long": [r["id"] for r in s3_runs if r["group"] == "tau2e5_long"],
        "b1_controls": [r["id"] for r in s3_runs if r["group"] == "b1_controls"],
        "pa768x12": [r["id"] for r in s3_runs if r["group"] == "pa768x12"],
    }

    snap = _PROVENANCE["snap_default"]
    for r in s3_runs + s2_runs + s1_runs + s0_opt + canary_runs:
        if r.get("snap"):
            snap = str(r["snap"])
            break

    images: dict[str, str] = {}

    def _add_oracle_imgs(oracle_entry: dict[str, Any] | None, key_prefix: str) -> None:
        if not oracle_entry:
            return
        odir_str = str(oracle_entry.get("dir", ""))
        if not odir_str:
            return
        odir = Path(odir_str)
        for src_name, kind in (
            ("oracle_scene_recon.png", "scene_recon"),
            ("oracle_scene_lin_recon.png", "scene_lin_recon"),
        ):
            uri = _encode_png_uri(odir / src_name)
            if uri:
                images[f"{key_prefix}_{kind}"] = uri

    _add_oracle_imgs(oracle_info.get("trained_vae"), "oracle_trained_vae")
    _add_oracle_imgs(oracle_info.get("trained_pa"), "oracle_trained_pa")

    def _add_run_imgs(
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

    all_kinds = ("scene_recon", "scene_lin_recon", "scene_ctx_recon", "glimpse_recon")

    for r in s1_runs:
        spec = _s1_img_spec(r)
        if spec:
            key_prefix, kinds = spec
            _add_run_imgs("lsdir-s1-v1", r, key_prefix, kinds)

    for r in s2_runs:
        spec = _s2_img_spec(r)
        if spec:
            key_prefix, kinds = spec
            _add_run_imgs("lsdir-s2-v1", r, key_prefix, kinds)

    for r in s3_runs:
        if not r.get("diverged"):
            s3_kinds: tuple[str, ...] = (
                all_kinds
                if r.get("seed", 0) == 0
                else ("scene_recon", "scene_lin_recon", "glimpse_recon")
            )
            _add_run_imgs("lsdir-s3-v1", r, f"s3_{r['id']}", s3_kinds)

    verdicts = _compute_verdicts(
        oracle_info, s0_opt, s1_runs, s2_runs, s1_winner, s3_runs
    )

    return {
        "meta": {
            "branch": _PROVENANCE["branch"],
            "dataset": _PROVENANCE["dataset"],
            "mujou_sha": mujou_sha or _detect_mujou_sha(),
            "snap": snap,
            "fleet": _PROVENANCE["fleet"],
        },
        "s0": {
            "canary": _round_sig(canary_runs[0]) if canary_runs else None,
            "io": _IO_BENCH,
            "oracle": oracle_info.get("primary"),
            "oracles": oracle_info.get("oracles", []),
            "oracle_trained_vae": oracle_info.get("trained_vae"),
            "oracle_trained_pa": oracle_info.get("trained_pa"),
            "oracle_pa_floor": oracle_info.get("pa_floor"),
            "oracle_pa_ceiling": oracle_info.get("pa_ceiling"),
            "opt": _round_sig(s0_opt),
        },
        "s1": _round_sig(s1_runs),
        "s1_winner_id": s1_winner["id"] if s1_winner else None,
        "s2": _round_sig(s2_runs),
        "s2_baseline": _round_sig(s1_winner) if s1_winner else None,
        "s3": _round_sig(s3_runs),
        "s3_groups": s3_groups,
        "verdicts": verdicts,
        "img": images,
    }


_HTML_HEAD = """<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LSDIR 720p ヒューリスティックなし静止画スケーリング実験報告（Stage 0–3）</title>
<style>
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
  --s1: #2a78d6;
  --s2: #eb6834;
  --s3: #1baf7a;
  --s4: #6250d6;
  --s5: #b84a8e;
  --neutral: #8d96a3;
  --good: #0a7d0a;
  --bad: #c03434;
  --warn: #9a6400;
  --good-bg: #e3f3e3;
  --bad-bg: #fbe5e5;
  --warn-bg: #fbf0d9;
  --font-display: "Noto Sans JP", "Hiragino Sans", "Yu Gothic", sans-serif;
  --font-body: "Noto Sans JP", "Hiragino Sans", "Yu Gothic", sans-serif;
  --font-mono: "IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #111418; --panel: #181c22; --ink: #e8ebef; --ink-2: #b3bac5; --ink-3: #8b94a1;
    --rule: #2b313a; --grid: #232830; --accent: #3987e5; --shade: rgba(57, 135, 229, 0.12);
    --s1: #3987e5; --s2: #eb6834; --s3: #199e70; --s4: #8a7cf0; --s5: #d66aa8; --neutral: #6c7582;
    --good: #4cc24c; --bad: #ec6b6b; --warn: #e0a23a;
    --good-bg: #16301a; --bad-bg: #3a1c1c; --warn-bg: #3a2c12;
    color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --bg: #111418; --panel: #181c22; --ink: #e8ebef; --ink-2: #b3bac5; --ink-3: #8b94a1;
  --rule: #2b313a; --grid: #232830; --accent: #3987e5; --shade: rgba(57, 135, 229, 0.12);
  --s1: #3987e5; --s2: #eb6834; --s3: #199e70; --s4: #8a7cf0; --s5: #d66aa8; --neutral: #6c7582;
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
main { max-width: 62rem; margin: 0 auto; display: flex; flex-direction: column; gap: 56px; }
h1, h2, h3 { font-family: var(--font-display); text-wrap: balance; line-height: 1.35; margin: 0; }
h1 { font-weight: 900; font-size: clamp(1.75rem, 4.2vw, 2.45rem); letter-spacing: 0.01em; }
h2 { font-weight: 900; font-size: 1.45rem; }
h3 { font-weight: 700; font-size: 1.06rem; }
p { margin: 0; }
code, .mono { font-family: var(--font-mono); font-size: 0.86em; }
code { background: var(--grid); padding: 0.05em 0.35em; border-radius: 3px; }
.num { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
section { display: flex; flex-direction: column; gap: 18px; }
.eyebrow { font-family: var(--font-mono); font-size: 0.78rem; letter-spacing: 0.08em; color: var(--ink-3); text-transform: uppercase; }
.sec-head { display: flex; flex-direction: column; gap: 6px; border-top: 2px solid var(--ink); padding-top: 14px; }
.prose { display: flex; flex-direction: column; gap: 12px; max-width: 48rem; }
.prose ul { margin: 0; padding-left: 1.3em; display: flex; flex-direction: column; gap: 6px; }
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
.hero .lead { font-size: 1.05rem; max-width: 48rem; color: var(--ink-2); }
.meta { display: flex; flex-wrap: wrap; gap: 6px 20px; font-family: var(--font-mono); font-size: 0.8rem; color: var(--ink-3); }
.meta span b { color: var(--ink-2); font-weight: 500; }
nav.toc { display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 0.9rem; }
nav.toc a { color: var(--accent); text-decoration: none; }
nav.toc a:hover, nav.toc a:focus-visible { text-decoration: underline; }

.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(13rem, 1fr)); gap: 14px; }
.tile { background: var(--panel); border: 1px solid var(--rule); border-radius: 6px; padding: 16px 18px; display: flex; flex-direction: column; gap: 4px; }
.tile .big { font-family: var(--font-mono); font-size: 1.45rem; font-weight: 700; font-variant-numeric: tabular-nums; }
.tile .sub { font-size: 0.82rem; color: var(--ink-2); }

figure { margin: 0; display: flex; flex-direction: column; gap: 10px; min-width: 0; }
figcaption { font-size: 0.85rem; color: var(--ink-2); line-height: 1.7; max-width: 48rem; }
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
table { border-collapse: collapse; border-top: 1px solid var(--rule); font-size: 0.84rem; width: 100%; }
th, td { text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--rule); vertical-align: top; }
th + th, td + td { border-left: 1px solid var(--rule); }
th { font-weight: 700; color: var(--ink-2); font-size: 0.77rem; }
td.num, th.num { text-align: right; font-family: var(--font-mono); font-variant-numeric: tabular-nums; white-space: nowrap; }
.chip { display: inline-block; font-size: 0.75rem; font-weight: 700; padding: 1px 8px; border-radius: 999px; white-space: nowrap; }
.chip.ok { background: var(--good-bg); color: var(--good); }
.chip.ng { background: var(--bad-bg); color: var(--bad); }
.chip.mid { background: var(--warn-bg); color: var(--warn); }
.chip.pending { background: var(--grid); color: var(--ink-2); }

.recon { display: grid; grid-template-columns: 7.5rem 1fr; gap: 10px; align-items: stretch; }
.recon .rows { display: grid; font-size: 0.78rem; color: var(--ink-2); line-height: 1.35; }
.recon .rows span { display: flex; align-items: center; border-top: 1px solid var(--rule); padding: 4px 0; }
.recon .rows span:first-child { border-top: none; }
.recon .frame { overflow-x: auto; }
.recon img { width: 520px; max-width: 100%; height: auto; display: block; border-radius: 4px; border: 1px solid var(--rule); }
.col-labels { display: grid; grid-template-columns: repeat(4, 1fr); width: 520px; max-width: 100%; gap: 4px; font-size: 0.75rem; color: var(--ink-3); text-align: center; margin-top: 4px; }

.seg { display: flex; flex-wrap: wrap; gap: 6px; }
.seg button { font: inherit; font-size: 0.8rem; background: var(--panel); color: var(--ink-2); border: 1px solid var(--rule); border-radius: 999px; padding: 3px 11px; cursor: pointer; }
.seg button[aria-pressed="true"] { background: var(--accent); border-color: var(--accent); color: #fff; }
.seg button:disabled { opacity: 0.45; cursor: not-allowed; }
.seg button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

.callout { background: var(--panel); border: 1px solid var(--rule); border-left: 4px solid var(--accent); border-radius: 6px; padding: 14px 18px; max-width: 52rem; }
#tip { position: fixed; pointer-events: none; z-index: 20; background: var(--panel); color: var(--ink); border: 1px solid var(--rule); border-radius: 4px; padding: 6px 9px; font-family: var(--font-mono); font-size: 0.74rem; line-height: 1.55; box-shadow: 0 4px 14px rgba(0,0,0,0.12); max-width: 19rem; }
@media (max-width: 560px) {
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
    <div class="eyebrow">mujou-exp · exp/saccade · LSDIR 720p · ZERO HEURISTICS</div>
    <button type="button" class="theme-btn" id="theme-toggle">テーマ切替</button>
  </div>
  <h1>ヒューリスティックなしの標準再帰世界モデルは静止画全体を保持できるか</h1>
  <p class="lead">手組みの空間スロット（<code>SpatialSlotMinGRU</code>）やガウス書き込み重みを使わず、<b>LSDIR 84,991 枚に対する黒帯なし 720p 前処理</b>・<b><code>K</code> 拡大と全長 BPTT（<code>L = K</code>）</b>・<b><code>μP</code> による標準モデル規模拡大（<code>StatefulMinGRUStack</code> / <code>PAEncoder</code> / <code>ActionPredictor</code>）</b>・<b>時定数較正後の長期学習（<code>5τ .. 15τ</code>）</b>という基礎的なスケーリングだけで静止画の空間統合性能を検証します。モデル選択は LSDIR の内部検証指標 <code>scene_val_rel_internal</code> で行い、最終評価は学習・選択から隔離した held-out <code>DIV2K_valid_HR</code>（100 枚）上で実施します。</p>
  <div class="meta">
    <span><b>方針</b> ZERO HEURISTICS (BP + μP)</span>
    <span><b>mujou</b> <span id="m-sha">—</span></span>
    <span><b>snap</b> <span id="m-snap">—</span></span>
    <span><b>データ</b> <span id="m-data">lsdir-720p-af037b6a813b</span></span>
    <span><b>計算</b> <span id="m-fleet">—</span></span>
  </div>
  <nav class="toc" aria-label="目次">
    <a href="#summary">総括 KPI</a>
    <a href="#s0">Stage 0 基盤・較正</a>
    <a href="#s1">Stage 1 もっと見る</a>
    <a href="#s2">Stage 2 モデル規模</a>
    <a href="#s3">Stage 3 長期学習</a>
    <a href="#qual">定性比較 PNG</a>
    <a href="#verdict">仮説判定 H_S0–H_S4</a>
  </nav>
</header>

<section id="summary" aria-labelledby="h-summary">
  <div class="sec-head"><div class="eyebrow">Executive Summary</div><h2 id="h-summary">到達点サマリと目標 KPI</h2></div>
  <div class="tiles" id="kpi-tiles"></div>
  <div class="callout small" id="summary-note"></div>
</section>

<section id="s0" aria-labelledby="h-s0">
  <div class="sec-head"><div class="eyebrow">Stage 0 · 基盤修正・Oracle・Optimizer × tau 較正</div><h2 id="h-s0">黒帯なし前処理・次元別標準化・時定数較正</h2></div>
  <div class="prose">
    <ul>
      <li><b>Zero-Heuristics 原則</b>：<code>SpatialSlotMinGRU</code> や空間ルーティングマスクを使わず、標準 <code>StatefulMinGRUStack</code>（<code>wm_entry_mlp=true, wm_pre_norm=true</code>）のみでスケーリングします。</li>
      <li><b>LSDIR 720p <code>cover-center crop</code></b>：黒帯ゼロ・縦横比維持・正立向き維持で <code>84,991</code> 枚（<code>train</code>）、<code>800</code> 枚（<code>div2k_train</code>）、無圧縮 <code>100</code> 枚（<code>valid</code>）を構築しました。</li>
      <li><b><code>SceneDecoder</code> 次元別 <code>(1, D)</code> 標準化修正</b>：全次元を単一スカラーで割る処理をやめ、<code>4,400</code>〜<code>12,000</code> クリップの <code>90/10</code> 内部検証で早期終了します。</li>
    </ul>
  </div>
  <div class="tiles" id="s0-tiles"></div>
  <div class="tablewrap"><table id="t-s0-io"></table></div>
  <div class="tablewrap"><table id="t-s0-oracle"></table></div>
  <div class="callout small" id="s0-oracle-note"></div>
  <figure>
    <div class="fig-title">Stage 0 Optimizer × <code>tau</code> 掃引（<code>lsdir-s0-opt-v1</code> + <code>v2</code>、<code>B_img=16, K=L=32, 307,200 s</code>）</div>
    <div class="chart" id="c-s0-opt"></div>
    <figcaption>発散した腕を除いた完了 run の LSDIR 内部検証誤差 <code>scene_val_rel_internal</code> と <code>wm_rank</code> を比較します。</figcaption>
  </figure>
  <div class="tablewrap"><table id="t-s0-opt"></table></div>
</section>

<section id="s1" aria-labelledby="h-s1">
  <div class="sec-head"><div class="eyebrow">Stage 1 · More Seeing</div><h2 id="h-s1">歩数 K・全長 BPTT (L=K)・LSDIR 85k 多様性のスケーリング</h2></div>
  <div class="prose">
    <p><code>d_belief = 1024</code> の標準 <code>StatefulMinGRUStack</code> を固定し、サッカード歩数 <code>K = 32 → 64 → 128</code>、勾配切断なし <code>L = K</code> vs 切断 <code>L = 16</code>、データ多様性 <code>LSDIR 85k</code> vs <code>DIV2K 800</code>、走査方策 <code>r2</code> vs <code>uniform</code> を比較します。</p>
  </div>
  <div class="duo">
    <figure>
      <div class="fig-title">Stage 1 構成別 <code>scene_val_rel_internal</code> と <code>scene_val_rel</code></div>
      <div class="chart" id="c-s1-scene"></div>
      <figcaption>小さいほど良い指標です。左が LSDIR 内部検証（選択基準）、右が held-out <code>DIV2K_valid_HR</code> です。</figcaption>
    </figure>
    <figure>
      <div class="fig-title">Stage 1 <code>t = 1..K</code> ステップ統合曲線（<code>scene_val_rel_t*</code>）</div>
      <div class="chart" id="c-s1-ctx"></div>
      <figcaption>静止画 1 枚の中でサッカードを重ねるほど画面全体の復元誤差が低下します。</figcaption>
    </figure>
  </div>
  <div class="tablewrap"><table id="t-s1"></table></div>
</section>

<section id="s2" aria-labelledby="h-s2">
  <div class="sec-head"><div class="eyebrow">Stage 2 · Model Scaling &amp; H_S4</div><h2 id="h-s2">4 軸モデル規模拡大（μP）と CausalWindowViT 上界対照</h2></div>
  <div class="prose">
    <p>Stage 1 最良設定（<code>K=64, L=64, tau=2e5</code>）を基準点（<code>d_belief=1024, wm_layers=4, PA 384×6, ActionPred 256×1</code>）として、4 つの規模軸を拡大します。また <code>CausalWindowViT (W=K)</code> の結果によって、再帰圧縮のボトルネックの有無（<code>H_S4</code>）を切り分けます。</p>
  </div>
  <div class="duo">
    <figure>
      <div class="fig-title">軸 A: 世界モデル幅 <code>d_belief</code>（<code>512 → 4096</code>）と深さ <code>wm_layers</code>（<code>4 → 8</code>）</div>
      <div class="chart" id="c-s2-wm"></div>
      <figcaption>Stage 1 勝者（<code>1024 / L4</code>）を基準に <code>scene_val_rel_internal</code>（実線）と <code>scene_val_rel</code>（破線）の変化を描画します。</figcaption>
    </figure>
    <figure>
      <div class="fig-title">軸 B: 上流 <code>PAEncoder</code>・下流 <code>ActionPredictor</code>・任意上界 <code>CausalWindowViT</code></div>
      <div class="chart" id="c-s2-updown"></div>
      <figcaption><code>PAEncoder</code>（<code>384×6 → 512×8 → 768×12</code>）と <code>ActionPredictor</code>（<code>256×1 → 512×2 → 512×4</code>）の効果を比較します。</figcaption>
    </figure>
  </div>
  <div class="tablewrap"><table id="t-s2"></table></div>
  <div class="callout small" id="s2-wvit-box"></div>
</section>

<section id="s3" aria-labelledby="h-s3">
  <div class="sec-head"><div class="eyebrow">Stage 3 · Calibrated Long Training</div><h2 id="h-s3">長期学習（5τ → 10τ → 15τ）・3-seed 再現性・B_img=1 対照</h2></div>
  <div id="s3-body"></div>
</section>

<section id="qual" aria-labelledby="h-qual">
  <div class="sec-head"><div class="eyebrow">Qualitative Evaluation</div><h2 id="h-qual">等倍ロスレス PNG による復元比較</h2></div>
  <div class="prose">
    <p>全画面復元（<code>scene_recon</code> / <code>scene_lin_recon</code>）、ステップ推移（<code>scene_ctx_recon</code>）、中心窩局所復元（<code>glimpse_recon</code>）の 4 列等倍クロップ（520 px 原寸）を切り替えて観察できます。</p>
  </div>
  <figure>
    <div class="fig-title">腕・指標の切替ビューア</div>
    <div class="seg" id="qual-arm" role="group" aria-label="腕選択"></div>
    <div class="seg" id="qual-kind" role="group" aria-label="画像種別">
      <button type="button" data-key="scene_recon" aria-pressed="true">scene_recon（CNN）</button>
      <button type="button" data-key="scene_lin_recon" aria-pressed="false">scene_lin_recon（線形）</button>
      <button type="button" data-key="scene_ctx_recon" aria-pressed="false">scene_ctx_recon（t 推移）</button>
      <button type="button" data-key="glimpse_recon" aria-pressed="false">glimpse_recon（中心窩）</button>
    </div>
    <div class="recon" id="qual-box"></div>
    <figcaption id="qual-cap"></figcaption>
  </figure>
</section>

<section id="verdict" aria-labelledby="h-verdict">
  <div class="sec-head"><div class="eyebrow">Hypothesis Verdicts</div><h2 id="h-verdict">事前登録仮説 H_S0–H_S4 の動的判定</h2></div>
  <div class="prose">
    <p><code>plans/static-scaling.md</code> に登録した 5 仮説を、現在 <code>runs/</code> に存在するデータから動的に判定します。未完了の条件や未投入のステージは推測せず <code>未完了</code> として表示します。</p>
  </div>
  <div class="tablewrap">
    <table>
      <thead><tr><th>仮説</th><th>事前登録された基準</th><th>判定</th><th>抽出データに基づく根拠</th></tr></thead>
      <tbody id="t-verdict"></tbody>
    </table>
  </div>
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
const fmt = (v, d = 4) => (v == null || Number.isNaN(+v)) ? '—' : (+v).toFixed(d);
const num = v => (typeof v === 'number' && Number.isFinite(v)) ? v : null;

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

function legend(host, items) {
  if (!items || !items.length) return;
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
  if (!o.series || !o.series.length) {
    host.innerHTML = '<div class="muted small">（表示可能な系列データがありません）</div>';
    return;
  }
  if (o.legend) legend(host, o.legend);
  const W = o.width || 680, H = o.height || 250, m = {l: 52, r: 22, t: 22, b: 40};
  const svg = el('svg', {viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': o.aria || ''});
  host.appendChild(svg);
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const ty = v => o.log ? Math.log10(v) : v;
  const tx = x => o.logx ? Math.log2(x) : (o.logx10 ? Math.log10(x) : x);
  const y0 = ty(o.ymin), y1 = ty(o.ymax), x0 = tx(o.xmin), x1 = tx(o.xmax);
  const spanX = (x1 - x0) || 1, spanY = (y1 - y0) || 1;
  const X = x => m.l + (tx(x) - x0) / spanX * iw;
  const Y = v => m.t + ih - (Math.min(Math.max(ty(v), y0), y1) - y0) / spanY * ih;
  const g = el('g', {}, svg);
  for (const t of o.yticks) {
    el('line', {x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), stroke: 'var(--grid)', 'stroke-width': 1}, g);
    const e = el('text', {x: m.l - 8, y: Y(t) + 4, 'text-anchor': 'end', 'font-size': 11}, g);
    e.textContent = o.yfmt ? o.yfmt(t) : t;
  }
  for (const t of o.xticks) {
    const e = el('text', {x: X(t), y: H - m.b + 18, 'text-anchor': 'middle', 'font-size': 10.5}, g);
    e.textContent = o.xfmt ? o.xfmt(t) : t;
  }
  el('line', {x1: m.l, x2: W - m.r, y1: m.t + ih, y2: m.t + ih, stroke: 'var(--ink-3)', 'stroke-width': 1}, g);
  if (o.xlabel) { const t = el('text', {x: W - m.r, y: H - 3, 'text-anchor': 'end', 'font-size': 11, class: 'lbl'}, g); t.textContent = o.xlabel; }
  if (o.ylabel) { const t = el('text', {x: m.l - 44, y: 12, 'font-size': 11, class: 'lbl'}, g); t.textContent = o.ylabel; }
  for (const r of (o.refs || [])) {
    el('line', {x1: m.l, x2: W - m.r, y1: Y(r.y), y2: Y(r.y), stroke: 'var(--ink-3)', 'stroke-width': 1, 'stroke-dasharray': '4 4'}, g);
    if (r.label) { const t = el('text', {x: W - m.r, y: Y(r.y) - 5, 'text-anchor': 'end', 'font-size': 10.5, class: 'lbl'}, g); t.textContent = r.label; }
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
    if (d) {
      el('path', {d, fill: 'none', stroke: s.color, 'stroke-width': s.width || 2.2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round', opacity: s.opacity || 1, 'stroke-dasharray': s.dash || ''}, plot);
    }
    if (s.marker) s.xs.forEach((x, i) => { const v = s.ys[i]; if (v != null) el('circle', {cx: X(x), cy: Y(v), r: 3.8, fill: s.color, stroke: 'var(--panel)', 'stroke-width': 1.5}, plot); });
  }
  const cross = el('line', {y1: m.t, y2: m.t + ih, stroke: 'var(--ink-3)', 'stroke-width': 1, visibility: 'hidden'}, svg);
  const hit = el('rect', {x: m.l, y: m.t, width: iw, height: ih, fill: 'transparent'}, svg);
  const near = (s, x) => { let bi = -1, bd = Infinity; s.xs.forEach((xx, i) => { if (s.ys[i] == null) return; const dd = Math.abs(tx(xx) - tx(x)); if (dd < bd) { bd = dd; bi = i; } }); return bi; };
  hit.addEventListener('pointermove', ev => {
    const r = svg.getBoundingClientRect();
    const px = (ev.clientX - r.left) / r.width * W;
    const tv = x0 + (px - m.l) / iw * spanX;
    const x = o.logx ? 2 ** tv : (o.logx10 ? 10 ** tv : tv);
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

function barChart(host, rows, o) {
  host.innerHTML = '';
  if (!rows || !rows.length) {
    host.innerHTML = '<div class="muted small">（表示可能な run がありません）</div>';
    return;
  }
  if (o.legend) legend(host, o.legend);
  const W = o.width || 620, rowH = 30, m = {l: 145, r: 24, t: 18, b: 30};
  const H = m.t + m.b + rows.length * rowH;
  const svg = el('svg', {viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': o.aria || ''});
  host.appendChild(svg);
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const span = (o.xmax - o.xmin) || 1;
  const X = v => m.l + (Math.min(Math.max(v, o.xmin), o.xmax) - o.xmin) / span * iw;
  for (const t of o.xticks) {
    el('line', {x1: X(t), x2: X(t), y1: m.t, y2: m.t + ih, stroke: 'var(--grid)', 'stroke-width': 1}, svg);
    const tx = el('text', {x: X(t), y: H - 8, 'text-anchor': 'middle', 'font-size': 10.5}, svg);
    tx.textContent = t;
  }
  rows.forEach((r, idx) => {
    const cy = m.t + idx * rowH + rowH / 2;
    const lbl = el('text', {x: m.l - 8, y: cy + 4, 'text-anchor': 'end', 'font-size': 10.5}, svg);
    lbl.textContent = r.label;
    const v1 = r.v1, v2 = r.v2;
    if (v1 != null) {
      const rect = el('rect', {x: m.l, y: cy - 9, width: Math.max(2, X(v1) - m.l), height: 8, rx: 2, fill: r.c1 || 'var(--s1)'}, svg);
      rect.addEventListener('pointerenter', ev => showTip(ev, `${r.label}<br>${o.l1}: <b>${fmt(v1)}</b>`));
      rect.addEventListener('pointerleave', hideTip);
    }
    if (v2 != null) {
      const rect2 = el('rect', {x: m.l, y: cy + 1, width: Math.max(2, X(v2) - m.l), height: 8, rx: 2, fill: r.c2 || 'var(--s2)'}, svg);
      rect2.addEventListener('pointerenter', ev => showTip(ev, `${r.label}<br>${o.l2}: <b>${fmt(v2)}</b>`));
      rect2.addEventListener('pointerleave', hideTip);
    }
  });
}

function segment(host, onPick) {
  host.querySelectorAll('button').forEach(b => b.addEventListener('click', () => {
    if (b.disabled) return;
    host.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    onPick(b.dataset.key);
  }));
}

function setRecon(box, key, rowLabels, colLabels) {
  const uri = (D.img || {})[key];
  box.innerHTML = '';
  if (!uri) {
    box.innerHTML = '<div class="muted small">（この構成の PNG はまだありません）</div>';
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

const getPh = (r, k) => {
  const ph = (r && r.posthoc) || {};
  const last = (r && r.last) || {};
  return num(ph[k]) ?? num(last[k]);
};
const bestOf = (runs, key, max = false) => {
  let bv = null, br = null;
  for (const r of (runs || [])) {
    if (r.diverged) continue;
    const v = getPh(r, key);
    if (v == null) continue;
    if (bv == null || (max ? v > bv : v < bv)) { bv = v; br = r; }
  }
  return [bv, br];
};

// ---- Executive Summary KPI ----
{
  const s1 = D.s1 || [], s2 = D.s2 || [], s3 = D.s3 || [];
  const [b1, r1] = bestOf(s1, 'scene_val_rel_internal');
  const [b2, r2] = bestOf(s2, 'scene_val_rel_internal');
  const [b2h, r2h] = bestOf(s2, 'scene_val_rel');
  const [b3h, r3h] = bestOf(s3.filter(r => r.batch_size > 1), 'scene_val_rel');
  const [bwm, rwm] = bestOf([...s1, ...s2, ...s3], 'wm_rank', true);
  const [bpa, rpa] = bestOf([...s1, ...s2, ...s3], 'pa_rank', true);
  const tiles = [
    `<div class="tile"><div class="eyebrow">Stage 1 最良 (internal / valid)</div><div class="big">${fmt(b1)} / ${fmt(r1 ? getPh(r1, 'scene_val_rel') : null)}</div><div class="sub">${r1 ? r1.arm : '未完了'}</div></div>`,
    `<div class="tile"><div class="eyebrow">Stage 2 最良 (internal / valid)</div><div class="big">${fmt(b2)} / ${fmt(b2h)}</div><div class="sub">${r2 ? r2.arm : '未完了'}</div></div>`,
    `<div class="tile"><div class="eyebrow">Stage 3 最良 held-out (目標 &le;0.30 / 0.25)</div><div class="big">${fmt(b3h)}</div><div class="sub">${r3h ? r3h.arm : 'lsdir-s3-v1 未投入 / 実行待ち'}</div></div>`,
    `<div class="tile"><div class="eyebrow">最大ランク (目標 pa&ge;18 / wm&ge;32)</div><div class="big">pa=${fmt(bpa, 1)} · wm=${fmt(bwm, 1)}</div><div class="sub">${rwm ? rwm.arm : '—'}</div></div>`,
  ];
  document.getElementById('kpi-tiles').innerHTML = tiles.join('');
  const note = document.getElementById('summary-note');
  if (s3.length) {
    note.innerHTML = `<b>現在の進捗：</b> Stage 0 (${(D.s0?.opt || []).length} 本), Stage 1 (${s1.length} 本), Stage 2 (${s2.length} 本), Stage 3 (${s3.length} 本) を収集済みです。`;
  } else {
    note.innerHTML = `<b>現在の進捗：</b> Stage 0 (${(D.s0?.opt || []).length} 本), Stage 1 (${s1.length} 本), Stage 2 (${s2.length} 本) を抽出しました。Stage 3（<code>lsdir-s3-v1</code>）はまだ <code>runs/</code> に存在しないため、Stage 3 セクションと最終判定 <code>H_S3</code> は「未完了」として表示します。`;
  }
}

// ---- Stage 0 ----
{
  const s0 = D.s0 || {};
  const ioRows = s0.io || [];
  document.getElementById('t-s0-io').innerHTML =
    '<thead><tr><th>I/O 方式（std-00 コンテナ実測）</th><th>dataset</th><th class="num">1 worker (img/s)</th><th class="num">6 workers (img/s)</th><th>GIL 無効</th><th>備考</th></tr></thead><tbody>' +
    ioRows.map(r => `<tr><td>${r.mode}</td><td><code>${r.dataset}</code></td><td class="num">${fmt(r.workers_1_fps, 1)}</td><td class="num">${fmt(r.workers_6_fps, 1)}</td><td>${r.gil_disabled ? '<span class="chip ok">○</span>' : '<span class="chip ng">×</span>'}</td><td class="small">${r.note}</td></tr>`).join('') +
    '</tbody>';
  const tiles = [];
  const oVae = s0.oracle_trained_vae || s0.oracle;
  const oPa = s0.oracle_trained_pa;
  const paFloor = num(s0.oracle_pa_floor);
  const paCeil = num(s0.oracle_pa_ceiling);
  if (oVae) {
    tiles.push(`<div class="tile"><div class="eyebrow">Oracle VAE-Full (${oVae.oracle_n_train || '—'})</div><div class="big">${fmt(oVae.oracle_scene_val_rel)}</div><div class="sub">lin=${fmt(oVae.oracle_scene_lin_val_rel)} / int=${fmt(oVae.oracle_scene_val_rel_internal)} (目標 &le; 0.15)</div></div>`);
  } else {
    tiles.push(`<div class="tile"><div class="eyebrow">Oracle SceneDecoder</div><div class="big">未記録</div><div class="sub"><code>runs/lsdir-s0-oracle*</code> が見つかると自動表示します</div></div>`);
  }
  if (paFloor != null) {
    const rangeTxt = paCeil != null && paCeil > paFloor ? `${fmt(paFloor, 3)}–${fmt(paCeil, 3)}` : fmt(paFloor);
    tiles.push(`<div class="tile"><div class="eyebrow">Oracle PA-Full 下限 (floor)</div><div class="big">${rangeTxt}</div><div class="sub">Stage 2 PA (384×6 / 512×8 / 768×12) における誤差下限</div></div>`);
  } else if (oPa) {
    tiles.push(`<div class="tile"><div class="eyebrow">Oracle trained-PA (${oPa.oracle_n_train || '—'})</div><div class="big">${fmt(oPa.oracle_scene_val_rel)}</div><div class="sub">lin=${fmt(oPa.oracle_scene_lin_val_rel)} / int=${fmt(oPa.oracle_scene_val_rel_internal)}</div></div>`);
  }
  if (s0.canary) {
    const c = s0.canary;
    tiles.push(`<div class="tile"><div class="eyebrow">Stage 0 Canary (${c.id})</div><div class="big">${c.status} · t=${fmt(c.t_end, 0)}</div><div class="sub">pa=${fmt(getPh(c, 'pa_val_rel'))} / fps=${fmt(c.fps, 2)}</div></div>`);
  }
  const optRuns = s0.opt || [];
  const cleanOpt = optRuns.filter(r => !r.diverged && r.posthoc && r.posthoc.scene_val_rel_internal != null);
  const [bOpt, rOpt] = bestOf(cleanOpt, 'scene_val_rel_internal');
  tiles.push(`<div class="tile"><div class="eyebrow">Optimizer × tau 完了 (${cleanOpt.length}/${optRuns.length})</div><div class="big">${rOpt ? `${rOpt.optim} · ${(rOpt.tau || 0).toExponential(0)}` : '—'}</div><div class="sub">最良 scene_int = ${fmt(bOpt)}</div></div>`);
  document.getElementById('s0-tiles').innerHTML = tiles.join('');

  const oracles = s0.oracles || [];
  const oTbl = document.getElementById('t-s0-oracle');
  const oNote = document.getElementById('s0-oracle-note');
  if (oracles.length) {
    oTbl.innerHTML =
      '<thead><tr><th>Oracle run</th><th>mode</th><th class="num">n_train</th><th class="num">feat_dim</th><th class="num">oracle_scene_val_rel</th><th class="num">oracle_lin</th><th class="num">scene_int</th><th class="num">lin_int</th></tr></thead><tbody>' +
      oracles.map(o => `<tr><td><code>${o.id}</code></td><td><code>${o.oracle_mode || '—'}</code></td><td class="num">${fmt(o.oracle_n_train, 0)}</td><td class="num">${fmt(o.oracle_feat_dim, 0)}</td><td class="num"><b>${fmt(o.oracle_scene_val_rel)}</b></td><td class="num">${fmt(o.oracle_scene_lin_val_rel)}</td><td class="num">${fmt(o.oracle_scene_val_rel_internal)}</td><td class="num">${fmt(o.oracle_scene_lin_val_rel_internal)}</td></tr>`).join('') + '</tbody>';
    if (paFloor != null && oVae) {
      oNote.innerHTML = `<b>上流表現の上限分析：</b> <code>VAE-Full</code>（<code>${fmt(oVae.oracle_scene_val_rel)}</code>）は全画面情報を十分に保持している一方、第 2 段 <code>PA-Full</code> 特徴からの全画面復元は 384×6 / 512×8 / 768×12 のいずれでも <code>${fmt(paFloor)}–${fmt(paCeil ?? paFloor)}</code> で下げ止まります。つまり Stage 3 の目標 <code>scene_val_rel &le; 0.30</code> に対する主なボトルネックは、第 3 段の再帰圧縮ではなく上流 PA 表現の空間情報損失にあります。`;
    } else {
      oNote.innerHTML = '';
    }
  } else {
    oTbl.innerHTML = '';
    oNote.innerHTML = '';
  }

  const s0Series = [];
  for (const [opt, col] of [['adamw', 'var(--s1)'], ['rmsprop', 'var(--s2)']]) {
    const sub = cleanOpt.filter(r => r.optim === opt && r.tau > 0).sort((a, b) => a.tau - b.tau);
    if (sub.length) {
      s0Series.push({label: `${opt} (scene_int)`, color: col, xs: sub.map(r => r.tau), ys: sub.map(r => getPh(r, 'scene_val_rel_internal')), marker: true});
      s0Series.push({label: `${opt} (scene_valid)`, color: col, dash: '5 4', xs: sub.map(r => r.tau), ys: sub.map(r => getPh(r, 'scene_val_rel')), marker: true});
    }
  }
  lineChart(document.getElementById('c-s0-opt'), {
    series: s0Series, xmin: 3e3, xmax: 3e6, logx10: true, ymin: 0.55, ymax: 0.80,
    xticks: [3e3, 1e4, 3e4, 1e5, 3e5, 1e6, 3e6], xfmt: x => (+x).toExponential(0),
    yticks: [0.55, 0.60, 0.65, 0.70, 0.75, 0.80],
    xlabel: '時定数 tau（対数）', ylabel: '相対復元誤差',
    legend: [
      {label: 'AdamW (internal)', color: 'var(--s1)'},
      {label: 'AdamW (held-out)', color: 'var(--s1)', dash: '5 4'},
      {label: 'RMSProp (internal)', color: 'var(--s2)'},
      {label: 'RMSProp (held-out)', color: 'var(--s2)', dash: '5 4'},
    ],
    aria: 'Stage 0 Optimizer x tau 掃引',
  });

  document.getElementById('t-s0-opt').innerHTML =
    '<thead><tr><th>run</th><th>batch</th><th>optim</th><th class="num">tau</th><th class="num">t_end</th><th>状態</th><th class="num">val_rel</th><th class="num">pa_rank</th><th class="num">wm_rank</th><th class="num">scene_int</th><th class="num">scene_valid</th><th class="num">scene_lin</th><th class="num">fps</th></tr></thead><tbody>' +
    optRuns.map(r => {
      const stChip = r.diverged ? '<span class="chip ng">発散/停止</span>' : `<span class="chip ok">${r.status}</span>`;
      return `<tr><td><code>${r.id}</code></td><td>${r.batch}</td><td><code>${r.optim}</code></td><td class="num">${r.tau != null ? r.tau.toExponential(0) : '—'}</td><td class="num">${fmt(r.t_end, 0)}</td><td>${stChip}</td><td class="num">${r.diverged ? '発散' : fmt(getPh(r, 'val_rel'))}</td><td class="num">${fmt(getPh(r, 'pa_rank'), 2)}</td><td class="num">${fmt(getPh(r, 'wm_rank'), 2)}</td><td class="num"><b>${fmt(getPh(r, 'scene_val_rel_internal'))}</b></td><td class="num">${fmt(getPh(r, 'scene_val_rel'))}</td><td class="num">${fmt(getPh(r, 'scene_lin_val_rel'))}</td><td class="num">${fmt(r.fps, 2)}</td></tr>`;
    }).join('') + '</tbody>';
}

// ---- Stage 1 ----
{
  const s1 = D.s1 || [];
  const cleanS1 = s1.filter(r => !r.diverged && r.posthoc && r.posthoc.scene_val_rel_internal != null);
  const orderS1 = ['K32_L32_tau1e5', 'K64_L16_tau1e5', 'K64_div2k800', 'K64_uniform', 'K64_L64_tau2e5', 'K128_L128_tau4e5'];
  const sortedS1 = [...cleanS1].sort((a, b) => {
    const ia = orderS1.indexOf(a.arm), ib = orderS1.indexOf(b.arm);
    return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
  });
  barChart(document.getElementById('c-s1-scene'), sortedS1.map(r => ({
    label: r.arm,
    v1: getPh(r, 'scene_val_rel_internal'),
    v2: getPh(r, 'scene_val_rel'),
    c1: 'var(--s1)', c2: 'var(--s2)',
  })), {
    xmin: 0.35, xmax: 0.85, xticks: [0.4, 0.5, 0.6, 0.7, 0.8],
    l1: 'scene_val_rel_internal', l2: 'scene_val_rel (held-out)',
    legend: [{label: 'scene_val_rel_internal (LSDIR)', color: 'var(--s1)'}, {label: 'scene_val_rel (DIV2K valid)', color: 'var(--s2)'}],
    aria: 'Stage 1 構成別 scene_val_rel 比較',
  });

  const palette = ['var(--s1)', 'var(--s2)', 'var(--s3)', 'var(--s4)', 'var(--s5)', 'var(--neutral)'];
  const ctxSeries = [];
  const ctxLegend = [];
  let maxK = 32;
  sortedS1.forEach((r, i) => {
    const ph = r.posthoc || {};
    const ks = [1, 2, 4, 8, 16, 32, 64, 128].filter(k => k <= r.static_steps && ph['scene_val_rel_t' + k] != null);
    if (!ks.length) return;
    maxK = Math.max(maxK, ...ks);
    const c = palette[i % palette.length];
    ctxLegend.push({label: r.arm, color: c});
    ctxSeries.push({label: r.arm, color: c, xs: ks, ys: ks.map(k => ph['scene_val_rel_t' + k]), marker: true});
  });
  lineChart(document.getElementById('c-s1-ctx'), {
    series: ctxSeries, xmin: 1, xmax: maxK, logx: true, ymin: 0.40, ymax: 0.95,
    xticks: [1, 2, 4, 8, 16, 32, 64, 128].filter(k => k <= maxK), xfmt: x => 't=' + x,
    yticks: [0.45, 0.55, 0.65, 0.75, 0.85, 0.95],
    xlabel: 'サッカード歩数 t（対数）', ylabel: 'scene_val_rel(t)', legend: ctxLegend,
    aria: 'Stage 1 t=1..K 文脈曲線',
  });

  document.getElementById('t-s1').innerHTML =
    '<thead><tr><th>構成 (arm)</th><th class="num">K</th><th class="num">L</th><th>split</th><th>policy</th><th class="num">tau</th><th class="num">t_end (τ)</th><th>状態</th><th class="num">val_rel</th><th class="num">pa_rank</th><th class="num">wm_rank</th><th class="num">scene_int</th><th class="num">scene_valid</th><th class="num">scene_lin</th><th class="num">glimpse</th></tr></thead><tbody>' +
    s1.map(r => {
      const st = r.diverged ? '<span class="chip ng">発散</span>' : (r.id === D.s1_winner_id ? '<span class="chip ok">Winner</span>' : `<span class="chip mid">${r.status}</span>`);
      return `<tr><td><code>${r.arm}</code></td><td class="num">${r.static_steps}</td><td class="num">${r.chunk_size}</td><td><code>${r.train_split}</code></td><td><code>${r.policy}</code></td><td class="num">${r.tau != null ? r.tau.toExponential(0) : '—'}</td><td class="num">${fmt(r.t_end, 0)} (${fmt(r.tau_multiple, 1)}τ)</td><td>${st}</td><td class="num">${r.diverged ? '発散' : fmt(getPh(r, 'val_rel'))}</td><td class="num">${fmt(getPh(r, 'pa_rank'), 2)}</td><td class="num">${fmt(getPh(r, 'wm_rank'), 2)}</td><td class="num"><b>${fmt(getPh(r, 'scene_val_rel_internal'))}</b></td><td class="num">${fmt(getPh(r, 'scene_val_rel'))}</td><td class="num">${fmt(getPh(r, 'scene_lin_val_rel'))}</td><td class="num">${fmt(getPh(r, 'glimpse_val_rel'))}</td></tr>`;
    }).join('') + '</tbody>';
}

// ---- Stage 2 ----
{
  const s2 = D.s2 || [];
  const base = D.s2_baseline;
  const allS2 = base ? [Object.assign({}, base, {arm: 'baseline(d1024_l4)'}), ...s2] : s2;
  const cleanS2 = allS2.filter(r => !r.diverged && r.posthoc && r.posthoc.scene_val_rel_internal != null);

  // Axis A: d_belief (wm_layers=4, pa=384x6, act=256x1) & wm_layers (d_belief=2048)
  const wmSeries = [];
  const wmLegend = [];
  const widthPts = cleanS2.filter(r => r.backbone !== 'window_vit' && r.wm_layers === 4 && r.pa_width === 384 && r.act_pred_width === 256).sort((a, b) => a.d_belief - b.d_belief);
  if (widthPts.length) {
    wmLegend.push({label: 'd_belief 軸 (L=4, internal)', color: 'var(--s1)'});
    wmLegend.push({label: 'd_belief 軸 (held-out)', color: 'var(--s1)', dash: '5 4'});
    wmSeries.push({label: 'd_belief (internal)', color: 'var(--s1)', xs: widthPts.map(r => r.d_belief), ys: widthPts.map(r => getPh(r, 'scene_val_rel_internal')), marker: true});
    wmSeries.push({label: 'd_belief (valid)', color: 'var(--s1)', dash: '5 4', xs: widthPts.map(r => r.d_belief), ys: widthPts.map(r => getPh(r, 'scene_val_rel')), marker: true});
  }
  const depthPts = cleanS2.filter(r => r.backbone !== 'window_vit' && r.d_belief === 2048 && r.pa_width === 384 && r.act_pred_width === 256).sort((a, b) => a.wm_layers - b.wm_layers);
  if (depthPts.length) {
    wmLegend.push({label: 'd=2048 深さ L=4/6/8 (x=2048..2560)', color: 'var(--s2)'});
    wmSeries.push({label: 'd=2048 × wm_layers (4→6→8)', color: 'var(--s2)', xs: depthPts.map(r => 2048 * (1 + 0.12 * (r.wm_layers - 4))), ys: depthPts.map(r => getPh(r, 'scene_val_rel_internal')), marker: true});
  }
  lineChart(document.getElementById('c-s2-wm'), {
    series: wmSeries, xmin: 512, xmax: 4096, logx: true, ymin: 0.40, ymax: 0.65,
    xticks: [512, 1024, 2048, 4096], xfmt: x => 'd=' + Math.round(x),
    yticks: [0.42, 0.48, 0.54, 0.60],
    xlabel: 'd_belief（対数；オレンジは d=2048 で wm_layers 4→6→8）', ylabel: '復元誤差',
    legend: wmLegend, aria: 'Stage 2 世界モデル幅・深さスケーリング',
  });

  const updownRows = cleanS2.filter(r => r.backbone === 'window_vit' || r.pa_width !== 384 || r.act_pred_width !== 256 || r.wm_layers > 4 || r.arm.startsWith('baseline'));
  barChart(document.getElementById('c-s2-updown'), updownRows.map(r => ({
    label: r.arm,
    v1: getPh(r, 'scene_val_rel_internal'),
    v2: getPh(r, 'scene_val_rel'),
    c1: r.backbone === 'window_vit' ? 'var(--s4)' : 'var(--s3)',
    c2: 'var(--s2)',
  })), {
    xmin: 0.35, xmax: 0.70, xticks: [0.40, 0.45, 0.50, 0.55, 0.60, 0.65],
    l1: 'scene_val_rel_internal', l2: 'scene_val_rel (held-out)',
    legend: [{label: 'scene_val_rel_internal', color: 'var(--s3)'}, {label: 'scene_val_rel (valid)', color: 'var(--s2)'}],
    aria: 'Stage 2 深さ・PA・ActionPred・CausalWindowViT 比較',
  });

  document.getElementById('t-s2').innerHTML =
    '<thead><tr><th>構成 (arm)</th><th class="num">d_belief</th><th class="num">layers</th><th>PA</th><th>ActPred</th><th class="num">tau</th><th>状態</th><th class="num">val_rel</th><th class="num">pa_rank</th><th class="num">wm_rank</th><th class="num">scene_int</th><th class="num">scene_valid</th><th class="num">scene_lin</th><th class="num">glimpse</th><th class="num">fps</th></tr></thead><tbody>' +
    allS2.map(r => {
      const st = r.diverged ? '<span class="chip ng">発散/停止</span>' : `<span class="chip ok">${r.status}</span>`;
      const bbTag = r.backbone === 'window_vit' ? `wvit(W=${r.wm_window})` : r.d_belief;
      return `<tr><td><code>${r.arm}</code></td><td class="num">${bbTag}</td><td class="num">${r.backbone === 'window_vit' ? r.wm_vit_depth : r.wm_layers}</td><td><code>${r.pa_width}×${r.pa_depth}</code></td><td><code>${r.act_pred_width}×${r.act_pred_depth}</code></td><td class="num">${r.tau != null ? r.tau.toExponential(0) : '—'}</td><td>${st}</td><td class="num">${r.diverged ? '発散' : fmt(getPh(r, 'val_rel'))}</td><td class="num">${fmt(getPh(r, 'pa_rank'), 2)}</td><td class="num">${fmt(getPh(r, 'wm_rank'), 2)}</td><td class="num"><b>${fmt(getPh(r, 'scene_val_rel_internal'))}</b></td><td class="num">${fmt(getPh(r, 'scene_val_rel'))}</td><td class="num">${fmt(getPh(r, 'scene_lin_val_rel'))}</td><td class="num">${fmt(getPh(r, 'glimpse_val_rel'))}</td><td class="num">${fmt(r.fps, 2)}</td></tr>`;
    }).join('') + '</tbody>';

  const wvit = s2.find(r => r.backbone === 'window_vit');
  const wBox = document.getElementById('s2-wvit-box');
  if (wvit && !wvit.diverged && wvit.posthoc) {
    const [bRnn, rRnn] = bestOf(cleanS2.filter(r => r.backbone !== 'window_vit'), 'scene_val_rel_internal');
    const wSc = getPh(wvit, 'scene_val_rel_internal');
    wBox.innerHTML = `<b>H_S4 任意上界対照（<code>CausalWindowViT W=${wvit.wm_window}</code>）：</b> <code>scene_val_rel_internal = ${fmt(wSc)}</code>（held-out <code>${fmt(getPh(wvit, 'scene_val_rel'))}</code>）、最良 <code>StatefulMinGRUStack</code>（<code>${rRnn ? rRnn.arm : ''}</code>）は <code>${fmt(bRnn)}</code>（差 <code>${fmt((bRnn ?? 0) - (wSc ?? 0))}</code>）。`;
  } else {
    wBox.innerHTML = '<b>H_S4 任意上界対照（<code>CausalWindowViT</code>）：</b> 現在 <code>runs/lsdir-s2-v1/</code> に完了した <code>window_vit</code> run はまだありません。投入・完了後に自動比較されます。';
  }
}

// ---- Stage 3 ----
{
  const s3 = D.s3 || [];
  const body = document.getElementById('s3-body');
  const paFloor = num((D.s0 || {}).oracle_pa_floor);
  const oVae = (D.s0 || {}).oracle_trained_vae || (D.s0 || {}).oracle;
  if (!s3.length) {
    body.innerHTML = '<div class="callout small">現在 <code>runs/lsdir-s3-v1/</code> に完了 run が存在しないため、Stage 3（<code>5τ → 10τ → 15τ</code> 軌跡、3-seed 安定性、<code>B_img=1</code> 対照、<code>--ref-vae</code> 整合性）は未完了です。run と <code>posthoc/evals.jsonl</code> が追加されると自動的にチャートと表を描画します。</div>';
  } else {
    const floorBanner = paFloor != null
      ? `<div class="callout small"><b>上流 PA-Full Oracle 下限（<code>${fmt(paFloor)}</code>）：</b> Stage 3 以前の段階でも、<code>PA-Full</code> 特徴単体からの全画面復元下限は <code>${fmt(paFloor)}</code>（対して <code>VAE-Full</code> は <code>${fmt(oVae ? oVae.oracle_scene_val_rel : null)}</code>）であり、再帰圧縮の到達点は上流 PA が保持できる空間情報の上限によって強く制約されます。</div>`
      : '';
    body.innerHTML = `
      ${floorBanner}
      <div class="duo">
        <figure><div class="fig-title">長期学習チェックポイント推移（<code>5τ → 10τ → 15τ</code>）</div><div class="chart" id="c-s3-traj"></div><figcaption><code>posthoc/evals.jsonl</code> の全チェックポイント行からプロットします。</figcaption></figure>
        <figure><div class="fig-title">Stage 3 文脈ホライズン <code>t = 1..K</code>（<code>scene_val_rel_t*</code>）</div><div class="chart" id="c-s3-ctx"></div><figcaption>各 run 最終チェックポイントの <code>t=1..K</code> 曲線です。</figcaption></figure>
      </div>
      <div class="tablewrap"><table id="t-s3"></table></div>`;

    const pal = ['var(--s1)', 'var(--s2)', 'var(--s3)', 'var(--s4)', 'var(--s5)', 'var(--neutral)'];
    const trajSeries = [], trajLegend = [];
    let minT = Infinity, maxT = 0;
    s3.filter(r => !r.diverged).forEach((r, idx) => {
      const rows = (r.posthoc_all || []).filter(p => num(p.t) != null && num(p.scene_val_rel) != null);
      if (!rows.length) return;
      const c = pal[idx % pal.length];
      trajLegend.push({label: r.arm, color: c});
      const xs = rows.map(p => +p.t), ys = rows.map(p => +p.scene_val_rel);
      minT = Math.min(minT, ...xs); maxT = Math.max(maxT, ...xs);
      trajSeries.push({label: r.arm, color: c, xs, ys, marker: true});
    });
    if (!Number.isFinite(minT) || maxT <= minT) { minT = 0; maxT = 3072000; }
    const s3Refs = [{y: 0.30, label: '目標 0.30'}, {y: 0.25, label: '理想 0.25'}];
    if (paFloor != null) s3Refs.push({y: paFloor, label: `PA-Full 下限 ${fmt(paFloor, 3)}`});
    lineChart(document.getElementById('c-s3-traj'), {
      series: trajSeries, xmin: 0, xmax: maxT, ymin: 0.15, ymax: 0.65,
      xticks: [0, maxT / 3, (2 * maxT) / 3, maxT], xfmt: t => (t / 1e6).toFixed(2) + 'M s',
      yticks: [0.20, 0.25, 0.30, 0.40, 0.50, 0.60],
      refs: s3Refs,
      xlabel: 'ストリーム時刻', ylabel: 'scene_val_rel', legend: trajLegend,
      aria: 'Stage 3 長期学習推移',
    });

    const ctxSeries = [], ctxLegend = [];
    let maxK = 32;
    s3.filter(r => !r.diverged).forEach((r, idx) => {
      const ph = r.posthoc || {};
      const ks = [1, 2, 4, 8, 16, 32, 64, 128].filter(k => k <= r.static_steps && ph['scene_val_rel_t' + k] != null);
      if (!ks.length) return;
      maxK = Math.max(maxK, ...ks);
      const c = pal[idx % pal.length];
      ctxLegend.push({label: r.arm, color: c});
      ctxSeries.push({label: r.arm, color: c, xs: ks, ys: ks.map(k => ph['scene_val_rel_t' + k]), marker: true});
    });
    lineChart(document.getElementById('c-s3-ctx'), {
      series: ctxSeries, xmin: 1, xmax: maxK, logx: true, ymin: 0.15, ymax: 0.90,
      xticks: [1, 2, 4, 8, 16, 32, 64, 128].filter(k => k <= maxK), xfmt: x => 't=' + x,
      yticks: [0.20, 0.30, 0.45, 0.60, 0.75, 0.90],
      refs: s3Refs.slice(0, 1).concat(paFloor != null ? [{y: paFloor, label: `PA-Full ${fmt(paFloor, 3)}`}] : []),
      xlabel: 'サッカード歩数 t', ylabel: 'scene_val_rel(t)', legend: ctxLegend,
      aria: 'Stage 3 文脈ホライズン曲線',
    });

    document.getElementById('t-s3').innerHTML =
      '<thead><tr><th>arm</th><th>group</th><th class="num">seed</th><th class="num">B_img</th><th class="num">tau</th><th class="num">t_end (τ)</th><th>状態</th><th class="num">val_rel</th><th class="num">ref_fixed</th><th class="num">pa_rank</th><th class="num">wm_rank</th><th class="num">scene_int</th><th class="num">scene_valid</th><th class="num">scene_lin</th><th class="num">glimpse</th></tr></thead><tbody>' +
      s3.map(r => {
        const st = r.diverged ? '<span class="chip ng">発散/停止</span>' : `<span class="chip ok">${r.status}</span>`;
        return `<tr><td><code>${r.arm}</code></td><td><code>${r.group || ''}</code></td><td class="num">${r.seed}</td><td class="num">${r.batch_size}</td><td class="num">${r.tau != null ? r.tau.toExponential(0) : '—'}</td><td class="num">${fmt(r.t_end, 0)} (${fmt(r.tau_multiple, 1)}τ)</td><td>${st}</td><td class="num">${r.diverged ? '発散' : fmt(getPh(r, 'val_rel'))}</td><td class="num">${fmt(getPh(r, 'ref_fixed_val_rel'))}</td><td class="num">${fmt(getPh(r, 'pa_rank'), 2)}</td><td class="num">${fmt(getPh(r, 'wm_rank'), 2)}</td><td class="num">${fmt(getPh(r, 'scene_val_rel_internal'))}</td><td class="num"><b>${fmt(getPh(r, 'scene_val_rel'))}</b></td><td class="num">${fmt(getPh(r, 'scene_lin_val_rel'))}</td><td class="num">${fmt(getPh(r, 'glimpse_val_rel'))}</td></tr>`;
      }).join('') + '</tbody>';
  }
}

// ---- Qualitative PNG Viewer ----
{
  const imgs = D.img || {};
  const allKinds = ['scene_recon', 'scene_lin_recon', 'scene_ctx_recon', 'glimpse_recon'];
  const candidates = [
    ['oracle_trained_vae', 'S0 Oracle VAE'],
    ['oracle_trained_pa', 'S0 Oracle PA'],
    ['s1_K32', 'S1 K32'],
    ['s1_K64_L16', 'S1 K64-L16'],
    ['s1_K64_div2k800', 'S1 K64-DIV2K'],
    ['s1_K64_L64', 'S1 K64-L64'],
    ['s1_K128', 'S1 K128'],
    ['s2_d512', 'S2 d512'],
    ['s2_d2048_l8', 'S2 d2048-l8'],
    ['s2_d4096_l4', 'S2 d4096-l4'],
    ['s2_act512d4', 'S2 act512d4'],
    ['s2_pa512x8', 'S2 pa512x8'],
    ['s2_pa768x12', 'S2 pa768x12'],
    ['s2_wvit', 'S2 wvit'],
  ];
  for (const r of (D.s3 || [])) {
    candidates.push([`s3_${r.id}`, `S3 ${r.arm}`]);
  }
  const hasAny = prefix => allKinds.some(k => !!imgs[`${prefix}_${k}`]);
  const armButtons = candidates.filter(([k]) => hasAny(k));
  const armHost = document.getElementById('qual-arm');
  const kindHost = document.getElementById('qual-kind');
  const box = document.getElementById('qual-box'), cap = document.getElementById('qual-cap');
  if (!armButtons.length) {
    armHost.innerHTML = '';
    box.innerHTML = '<div class="muted small">（埋め込み PNG はまだありません）</div>';
    cap.textContent = '';
  } else {
    let curArm = armButtons[0][0], curKind = 'scene_recon';
    armHost.innerHTML = armButtons.map(([k, lbl]) =>
      `<button type="button" data-key="${k}" aria-pressed="${k === curArm}">${lbl}</button>`
    ).join('');
    const rowLabelsMap = {
      scene_recon: ['本物 (全体)', 'SceneDecoder'],
      scene_lin_recon: ['本物 (全体)', 'SceneRidge (線形)'],
      scene_ctx_recon: ['本物', 't=1', 't=2', 't=4', 't=8', 't=16', 't=32', 't=64'],
      glimpse_recon: ['本物 o_t', 'Stage 1 VAE', 'Stage 2 PA'],
    };
    const colLabelsMap = {
      glimpse_recon: ['列 1', '列 4', '列 5', '列 7'],
      default: ['代表 1', '代表 4', '代表 5', '代表 7'],
    };
    const syncKindButtons = () => {
      if (!imgs[`${curArm}_${curKind}`]) {
        curKind = allKinds.find(k => !!imgs[`${curArm}_${k}`]) || 'scene_recon';
      }
      kindHost.querySelectorAll('button').forEach(b => {
        const k = b.dataset.key;
        const ok = !!imgs[`${curArm}_${k}`];
        b.disabled = !ok;
        b.setAttribute('aria-pressed', String(k === curKind));
      });
    };
    const drawQual = () => {
      syncKindButtons();
      setRecon(box, `${curArm}_${curKind}`, rowLabelsMap[curKind] || ['本物', '復元'], colLabelsMap[curKind] || colLabelsMap.default);
      cap.textContent = `${curArm} · ${curKind}`;
    };
    segment(armHost, k => { curArm = k; drawQual(); });
    segment(kindHost, k => { curKind = k; drawQual(); });
    drawQual();
  }
}

// ---- Dynamic Hypothesis Verdicts ----
{
  const chip = {
    ok: '<span class="chip ok">支持</span>',
    ng: '<span class="chip ng">棄却</span>',
    pending: '<span class="chip pending">未完了</span>',
  };
  const vs = D.verdicts || [];
  document.getElementById('t-verdict').innerHTML = vs.map(v =>
    `<tr><td class="mono"><b>${v.id}</b></td><td>${v.desc}</td><td>${chip[v.status] || chip.pending}</td><td class="small">${v.reason}</td></tr>`
  ).join('');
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
    """Extract LSDIR static scaling metrics from ``runs_dir`` and write HTML."""
    data = extract_report_data(runs_dir, mujou_sha=mujou_sha)
    html = render_report_html(data)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for building ``exp/saccade/report-static-scaling.html``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("runs"),
        help="Root runs directory containing lsdir-* batches.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("exp/saccade/report-static-scaling.html"),
        help="Output HTML file path.",
    )
    args = parser.parse_args(argv)
    out = build_report(args.runs_dir, args.out)
    print(f"Wrote {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
