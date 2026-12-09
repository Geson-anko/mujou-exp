"""Build the standalone HTML report ``exp/saccade/report-vae-pa-pretrain.html``."""

import argparse
import base64
import io
import json
import math
import re
import statistics
import subprocess
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

# JSON/YAML/metric records use heterogeneous nested schemas loaded from runs/.
type JsonDict = dict[str, Any]

_CROP_COLS = (0, 3, 4, 6)
_EXPECTED_GRID_COLS = 8
_NATIVE_TILE_PX = 130  # 128 px tile + 1 px border on each side
_DIVERGED_VAL_THRESHOLD = 10.0
_DEFAULT_EVAL_SCALES: tuple[tuple[int, int], ...] = (
    (64, 200),
    (32, 720),
    (12, 1200),
)
_MILESTONES: tuple[tuple[str, int], ...] = (
    ("50k", 50_000),
    ("100k", 100_000),
    ("150k", 150_000),
    ("200k", 200_000),
)

_S3_BASELINE: JsonDict = {
    "label": "Stage 3 同時学習 (PA 512×8 + d2048 l8)",
    "scene_val_rel": 0.3698,
    "scene_val_rel_std": 0.0030,
    "scene_val_rel_best": 0.3674,
    "scene_lin_val_rel": 0.3764,
    "scene_lin_val_rel_std": 0.0016,
    "wm_rank": 60.61,
    "wm_rank_std": 1.66,
}

_PROVENANCE: dict[str, str] = {
    "branch": "exp/2026-12-08/saccade-vae-pa-pretrain",
    "dataset": "lsdir-720p-af037b6a813b (internal_val=div2k_train, valid 隔離)",
    "mujou_sha_default": "2590bc13b5e6be91edb2d99b4abff037562a4ad3",
    "snap_default": "—",
    "fleet": "std-00..03 (RTX 4090) / mini-00 (RTX 5070 Ti)",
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


def _read_json_any(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None


def _read_json(path: Path) -> JsonDict:
    data = _read_json_any(path)
    return dict(data) if isinstance(data, dict) else {}


def _read_jsonl(path: Path) -> list[JsonDict]:
    if not path.exists():
        return []
    out: list[JsonDict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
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


def _as_bool(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
    return default


def _parse_iso_dt(val: Any) -> datetime | None:
    if not isinstance(val, str) or not val.strip():
        return None
    try:
        return datetime.fromisoformat(val.strip())
    except ValueError:
        return None


def _scale_tag(r_val: int, big_r_val: int) -> str:
    return f"r{r_val}_R{big_r_val}"


def _encode_png_uri(
    path: Path,
    *,
    cols: Sequence[int] = _CROP_COLS,
    max_width: int = 520,
) -> str | None:
    """Encode a PNG as a lossless base64 PNG data URI.

    For 8-column tiled grids (width >= 1040 and divisible by 8), crops cleanly
    to ``cols`` at native 1:1 pixel resolution (520 px for 4 cols).
    """
    if not path.is_file():
        return None
    try:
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
    except OSError:
        return None
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _resolve_timed_png(
    base_dir: Path, t_end: Any, filename: str, *, fallback_flat: bool = True
) -> Path:
    """Locate ``base_dir/<t_end>/<filename>`` or highest numeric subdir."""
    t_num = _as_float(t_end)
    if t_num is not None:
        cand = base_dir / f"{t_num:.1f}" / filename
        if cand.is_file():
            return cand
    if base_dir.is_dir():
        matches = list(base_dir.glob(f"*/{filename}"))
        if matches:

            def _sort_key(p: Path) -> tuple[int, float, str]:
                parent_name = p.parent.name
                num = _as_float(parent_name)
                return (
                    (1, num, parent_name) if num is not None else (0, 0.0, parent_name)
                )

            matches.sort(key=_sort_key, reverse=True)
            return matches[0]
    return base_dir / filename if fallback_flat else base_dir / "__missing__.png"


def _resolve_posthoc_png(run_dir: Path, t_end: Any, kind: str) -> Path:
    """Locate ``<kind>.png`` under ``posthoc/<t_end>/`` or fallback paths."""
    return _resolve_timed_png(run_dir / "posthoc", t_end, f"{kind}.png")


def _resolve_recon_png(run_dir: Path, t_end: Any) -> Path:
    """Locate ``recon.png`` under ``viz/<t_end>/`` or run root."""
    cand = _resolve_timed_png(run_dir / "viz", t_end, "recon.png")
    if cand.is_file():
        return cand
    root_cand = run_dir / "recon.png"
    return root_cand if root_cand.is_file() else cand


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


def _extract_fps(
    timing_res: JsonDict,
    status_json: JsonDict,
    timing_rows: list[JsonDict],
) -> float | None:
    res_fps = _as_float(timing_res.get("fps"))
    if res_fps is not None and res_fps > 0.0:
        return res_fps
    valid = [
        f
        for row in timing_rows
        if (f := _as_float(row.get("fps"))) is not None and f > 0.0
    ]
    if valid:
        return statistics.median(valid)
    st_fps = _as_float(status_json.get("fps"))
    if st_fps is not None and st_fps > 0.0:
        return st_fps
    return None


def _extract_wall_s(
    timing_res: JsonDict,
    status_json: JsonDict,
    provenance: JsonDict,
    timing_rows: list[JsonDict],
    steps: int,
    fps: float | None,
) -> float | None:
    for key in ("wall_s", "wall_clock_s", "elapsed_s"):
        v = _as_float(timing_res.get(key))
        if v is not None and v > 0.0:
            return v
    dt_start = _parse_iso_dt(provenance.get("started"))
    dt_end = _parse_iso_dt(status_json.get("wall"))
    if dt_end is None and timing_rows:
        dt_end = _parse_iso_dt(timing_rows[-1].get("wall"))
    if dt_start is not None and dt_end is not None:
        sec = (dt_end - dt_start).total_seconds()
        if sec > 0.0:
            return sec
    if len(timing_rows) >= 2:
        t0 = _parse_iso_dt(timing_rows[0].get("wall"))
        t1 = _parse_iso_dt(timing_rows[-1].get("wall"))
        if t0 is not None and t1 is not None and (sec := (t1 - t0).total_seconds()) > 0:
            return sec
    if steps > 0 and fps is not None and fps > 0.0:
        return steps / fps
    return None


def _latest_provenance(run_dir: Path) -> JsonDict:
    prov_dir = run_dir / "provenance"
    if not prov_dir.is_dir():
        return {}
    files = sorted(prov_dir.glob("attempt-*.json"))
    return _read_json(files[-1]) if files else {}


def _is_run_dir(d: Path) -> bool:
    if not d.is_dir():
        return False
    return any(
        (d / marker).exists()
        for marker in (
            "config.yaml",
            "result.json",
            "status.json",
            "evals.jsonl",
            "posthoc",
        )
    )


def _downsample_rows(rows: list[JsonDict], *, max_points: int = 80) -> list[JsonDict]:
    if len(rows) <= max_points:
        return rows
    keep_idx = {0, len(rows) - 1}
    milestone_steps = {m for _, m in _MILESTONES}
    for idx, row in enumerate(rows):
        step = _as_int(row.get("step"), -1)
        if step in milestone_steps:
            keep_idx.add(idx)
    stride = max(1, len(rows) // max_points)
    for idx in range(0, len(rows), stride):
        keep_idx.add(idx)
    return [rows[i] for i in sorted(keep_idx)]


def _normalize_oracle_entry(
    oracle_id: str,
    raw: JsonDict,
    base_dir: Path | None,
) -> JsonDict:
    mode = str(raw.get("oracle_mode") or raw.get("mode") or "")
    if not mode:
        low = oracle_id.lower()
        if "pa_raw" in low or "pa-raw" in low:
            mode = "pa_raw"
        elif "pa" in low:
            mode = "pa"
        else:
            mode = "vae"
    n_eval = _as_int(raw.get("oracle_n_eval"))
    raw_split = raw.get("valid_split")
    if isinstance(raw_split, str) and raw_split.strip():
        valid_split = raw_split.strip()
    elif n_eval == 100:
        valid_split = "valid"
    else:
        valid_split = "div2k_train"
    return {
        "id": oracle_id,
        "dir": str(base_dir) if base_dir is not None else "",
        "oracle_mode": mode,
        "oracle_feat_dim": _as_int(raw.get("oracle_feat_dim")),
        "oracle_n_train": _as_int(raw.get("oracle_n_train")),
        "oracle_n_eval": n_eval,
        "oracle_scene_val_rel": _as_float(raw.get("oracle_scene_val_rel")),
        "oracle_scene_lin_val_rel": _as_float(raw.get("oracle_scene_lin_val_rel")),
        "oracle_scene_val_rel_internal": _as_float(
            raw.get("oracle_scene_val_rel_internal")
        ),
        "oracle_scene_lin_val_rel_internal": _as_float(
            raw.get("oracle_scene_lin_val_rel_internal")
        ),
        "valid_split": valid_split,
    }


def _load_p0_oracles(runs_dir: Path) -> JsonDict:
    """Load Stage P0 2-way PA-Full (``pa`` / ``pa_raw``) and ``vae`` oracles."""
    entries: list[JsonDict] = []
    seen_ids: set[str] = set()

    def _add_single(oracle_id: str, raw: JsonDict, base_dir: Path | None) -> None:
        if oracle_id in seen_ids or not raw:
            return
        seen_ids.add(oracle_id)
        entries.append(_round_sig(_normalize_oracle_entry(oracle_id, raw, base_dir)))

    def _ingest_json(stem_id: str, data: Any, base_dir: Path | None) -> None:
        if isinstance(data, list):
            for idx, item in enumerate(data):
                if isinstance(item, dict):
                    oid = str(item.get("id") or f"{stem_id}_{idx}")
                    _add_single(oid, item, base_dir)
            return
        if not isinstance(data, dict):
            return
        if "oracle_mode" in data or "oracle_scene_val_rel" in data:
            _add_single(str(data.get("id") or stem_id), data, base_dir)
            return
        if isinstance(data.get("oracles"), list):
            for idx, item in enumerate(data["oracles"]):
                if isinstance(item, dict):
                    oid = str(item.get("id") or f"{stem_id}_{idx}")
                    _add_single(oid, item, base_dir)
            return
        for mode_key in ("vae", "pa", "pa_raw"):
            sub = data.get(mode_key)
            if isinstance(sub, dict):
                merged = {"oracle_mode": mode_key, **sub}
                _add_single(
                    str(sub.get("id") or f"{stem_id}-{mode_key}"), merged, base_dir
                )

    if runs_dir.is_dir():
        for cand in sorted(runs_dir.glob("pretrain-p0-oracle*")):
            if cand.is_file() and cand.suffix == ".json":
                _ingest_json(cand.stem, _read_json_any(cand), None)
            elif cand.is_dir():
                matched_root = False
                for fname in ("oracle_summary.json", "summary.json"):
                    fpath = cand / fname
                    if fpath.is_file():
                        _ingest_json(cand.name, _read_json_any(fpath), cand)
                        matched_root = True
                        break
                for sub in sorted(cand.iterdir()):
                    if sub.is_dir():
                        for sub_f in (
                            sub / "oracle_summary.json",
                            sub / "summary.json",
                            sub / "oracle" / "oracle_summary.json",
                            sub / "posthoc" / "oracle_summary.json",
                        ):
                            if sub_f.is_file():
                                oid = (
                                    f"{cand.name}/{sub.name}"
                                    if matched_root
                                    else sub.name
                                )
                                _ingest_json(oid, _read_json_any(sub_f), sub)
                                break
                    elif (
                        sub.is_file()
                        and sub.suffix == ".json"
                        and sub.name
                        not in (
                            "oracle_summary.json",
                            "summary.json",
                        )
                    ):
                        _ingest_json(sub.stem, _read_json_any(sub), cand)

    mode_order = {"vae": 0, "pa_raw": 1, "pa": 2}
    entries.sort(
        key=lambda e: (mode_order.get(str(e.get("oracle_mode")), 9), str(e["id"]))
    )

    oracle_vae = next((e for e in entries if e.get("oracle_mode") == "vae"), None)
    oracle_pa_raw = next((e for e in entries if e.get("oracle_mode") == "pa_raw"), None)
    oracle_pa = next((e for e in entries if e.get("oracle_mode") == "pa"), None)

    gap_internal: float | None = None
    gap_valid: float | None = None
    if oracle_pa and oracle_pa_raw:
        pa_i = _as_float(oracle_pa.get("oracle_scene_val_rel_internal"))
        raw_i = _as_float(oracle_pa_raw.get("oracle_scene_val_rel_internal"))
        if pa_i is not None and raw_i is not None:
            gap_internal = _round_sig(pa_i - raw_i)
        pa_v = _as_float(oracle_pa.get("oracle_scene_val_rel"))
        raw_v = _as_float(oracle_pa_raw.get("oracle_scene_val_rel"))
        if pa_v is not None and raw_v is not None:
            gap_valid = _round_sig(pa_v - raw_v)

    return {
        "oracles": entries,
        "vae": oracle_vae,
        "pa_raw": oracle_pa_raw,
        "pa": oracle_pa,
        "gap_internal": gap_internal,
        "gap_valid": gap_valid,
    }


def _normalize_gpu_bench_item(
    bench_id: str, raw: JsonDict, *, source: str = "bench"
) -> JsonDict:
    batch_size = _as_int(raw.get("batch_size"), 0)
    k_gaze = _as_int(raw.get("k_gaze", raw.get("pretrain_k_gaze")), 0)
    steps_per_s = _as_float(raw.get("steps_per_s", raw.get("fps")))
    glimpses = _as_float(raw.get("glimpses_per_s", raw.get("glimpses_s")))
    if glimpses is None and steps_per_s is not None and batch_size > 0 and k_gaze > 0:
        glimpses = steps_per_s * batch_size * k_gaze
    util = _as_float(
        raw.get(
            "gpu_util_pct",
            raw.get("gpu_util", raw.get("gpu_utilization", raw.get("util_pct"))),
        )
    )
    vram_gb = _as_float(raw.get("vram_gb"))
    if vram_gb is None and (mb := _as_float(raw.get("gpu_mem_mb"))) is not None:
        vram_gb = mb / 1024.0
    gil_dis = raw.get("gil_disabled")
    if gil_dis is None and "gil_enabled" in raw:
        gil_dis = not _as_bool(raw.get("gil_enabled"), False)
    return {
        "id": str(raw.get("id") or bench_id),
        "gpu_name": str(raw.get("gpu_name", raw.get("gpu", "RTX 4090"))),
        "gpu_util_pct": _round_sig(util, 4),
        "glimpses_per_s": _round_sig(glimpses, 5),
        "steps_per_s": _round_sig(steps_per_s, 4),
        "batch_size": batch_size or None,
        "k_gaze": k_gaze or None,
        "vram_gb": _round_sig(vram_gb, 4),
        "gil_disabled": None if gil_dis is None else bool(gil_dis),
        "note": str(raw.get("note", "")),
        "source": source,
    }


def _load_p0_gpu_bench(runs_dir: Path) -> list[JsonDict]:
    """Load RTX 4090 GPU benchmark summaries from JSON files or subdirs."""
    items: list[JsonDict] = []
    seen: set[str] = set()

    def _ingest(stem_id: str, data: Any) -> None:
        if isinstance(data, list):
            for idx, row in enumerate(data):
                if isinstance(row, dict):
                    item = _normalize_gpu_bench_item(f"{stem_id}_{idx}", row)
                    if item["id"] not in seen:
                        seen.add(item["id"])
                        items.append(item)
            return
        if not isinstance(data, dict):
            return
        for list_key in ("results", "benchmarks", "benches"):
            sub = data.get(list_key)
            if isinstance(sub, list):
                _ingest(stem_id, sub)
                return
        if any(
            k in data
            for k in (
                "gpu_util_pct",
                "gpu_util",
                "gpu_utilization",
                "glimpses_per_s",
                "glimpses_s",
            )
        ):
            item = _normalize_gpu_bench_item(stem_id, data)
            if item["id"] not in seen:
                seen.add(item["id"])
                items.append(item)

    if not runs_dir.is_dir():
        return items

    patterns = (
        "pretrain-p0-bench*",
        "pretrain-p0-gpu*",
        "gpu_bench*.json",
        "pretrain_gpu_bench*.json",
    )
    for pat in patterns:
        for cand in sorted(runs_dir.glob(pat)):
            if cand.is_file() and cand.suffix == ".json":
                _ingest(cand.stem, _read_json_any(cand))
            elif cand.is_dir():
                for fname in (
                    "gpu_bench.json",
                    "bench.json",
                    "summary.json",
                    "result.json",
                ):
                    if (cand / fname).is_file():
                        _ingest(cand.name, _read_json_any(cand / fname))
                for sub_json in sorted(cand.glob("*.json")):
                    _ingest(sub_json.stem, _read_json_any(sub_json))

    canary_root = runs_dir / "pretrain-p0-canary"
    if canary_root.is_dir():
        for fname in ("gpu_bench.json", "bench.json"):
            if (canary_root / fname).is_file():
                _ingest("canary_bench", _read_json_any(canary_root / fname))
    return items


def _discover_bundles_in_dir(
    search_dir: Path, *, default_run_id: str = ""
) -> list[JsonDict]:
    """Scan ``search_dir`` for ``*.meta.json`` pretrained bundle metadata."""
    if not search_dir.is_dir():
        return []
    out: list[JsonDict] = []
    meta_files = sorted(search_dir.glob("*.meta.json"))
    ckpt_dir = search_dir / "ckpt"
    if ckpt_dir.is_dir():
        meta_files.extend(sorted(ckpt_dir.glob("*/*.meta.json")))
    for mpath in meta_files:
        raw = _read_json(mpath)
        if not raw:
            continue
        stem = mpath.name.removesuffix(".meta.json")
        pt_path = mpath.parent / f"{stem}.pt"
        pa_dim = _as_int(raw.get("pa_dim"), 0)
        pa_depth = _as_int(raw.get("pa_depth"), 0)
        fmt_ver = _as_int(raw.get("format_version"), 0)
        is_nas_meta = search_dir.name == "pretrained_meta"
        valid = bool(
            fmt_ver == 1
            and pa_dim > 0
            and pa_depth > 0
            and (pt_path.is_file() or is_nas_meta)
        )
        out.append(
            _round_sig(
                {
                    "id": f"{default_run_id}:{stem}" if default_run_id else stem,
                    "run_id": default_run_id or str(raw.get("group", "")),
                    "stem": stem,
                    "path": str(mpath),
                    "pa_dim": pa_dim,
                    "pa_depth": pa_depth,
                    "pa_arch": f"{pa_dim}×{pa_depth}" if pa_dim else "—",
                    "foveation_mode": str(raw.get("foveation_mode", "—")),
                    "r_bounds": raw.get("r_bounds"),
                    "R_bounds": raw.get("R_bounds"),
                    "step": _as_int(raw.get("frame", raw.get("step")), 0),
                    "t": _as_float(raw.get("t")),
                    "seed": _as_int(raw.get("seed"), 0),
                    "pa_val_rel": _as_float(raw.get("pa_val_rel")),
                    "mujou_sha": str(raw.get("mujou_sha", ""))[:12],
                    "git_sha": str(raw.get("git_sha", ""))[:12],
                    "pt_exists": pt_path.is_file(),
                    "format_version": fmt_ver,
                    "valid": valid,
                }
            )
        )
    return out


def _format_tau(val: float | None) -> str:
    if val is None:
        return "—"
    if val >= 1000.0 and val % 1000.0 == 0.0:
        return f"{int(val // 1000)}k"
    return f"{val:g}"


def _classify_pretrain_arm(r: JsonDict) -> str:
    arch = f"{r['pa_width']}×{r['pa_depth']}"
    opt = str(r.get("pretrain_optim", "adamw"))
    opt_short = "cos" if opt == "step_adamw_cosine" else opt
    fov = "rand" if r.get("variable_fovea") else "fixed"
    mask = "mb" if r.get("pa_mask_mode") == "multi_block" else "1blk"
    beta = _as_float(r.get("beta"))
    beta_s = f"β{beta:g}" if beta is not None else ""
    v_tau = _format_tau(_as_float(r.get("vae_tau")))
    p_tau = _format_tau(_as_float(r.get("pa_tau")))
    return f"{arch} {opt_short} ({v_tau}/{p_tau}) {beta_s} {mask} {fov}".strip()


def _pretrain_multiscale_mean(metrics: JsonDict) -> float | None:
    vals = [
        v
        for r_v, big_r_v in _DEFAULT_EVAL_SCALES
        if (v := _as_float(metrics.get(f"pa_val_rel_{_scale_tag(r_v, big_r_v)}")))
        is not None
    ]
    return statistics.mean(vals) if len(vals) == len(_DEFAULT_EVAL_SCALES) else None


def _read_pretrain_run(run_dir: Path, *, batch: str) -> JsonDict:
    """Read a ``pretrain_vae_pa`` run directory into a normalized dict."""
    cfg_path = run_dir / "config.yaml"
    cfg: JsonDict = (
        dict(yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {})
        if cfg_path.is_file()
        else {}
    )
    res = _read_json(run_dir / "result.json")
    status_json = _read_json(run_dir / "status.json")
    code = _read_json(run_dir / "CODE.json")
    prov = _latest_provenance(run_dir)
    evals = _read_jsonl(run_dir / "evals.jsonl")
    timing_rows = _read_jsonl(run_dir / "timing.jsonl")

    data_cfg = dict(cfg.get("data", {}))
    lsdir_cfg = dict(data_cfg.get("lsdir", {}))
    model_cfg = dict(cfg.get("model", {}))
    optim_cfg = dict(cfg.get("optim", {}))
    measure_cfg = dict(cfg.get("measure", {}))
    time_cfg = dict(cfg.get("time", {}))
    final_block = dict(res.get("final", {}))

    batch_size = _as_int(data_cfg.get("batch_size"), 64)
    k_gaze = _as_int(data_cfg.get("pretrain_k_gaze"), 8)
    frame_dt = _as_float(time_cfg.get("frame")) or 0.1
    advance_dt = max(1e-6, batch_size * k_gaze * frame_dt)

    last_eval = dict(evals[-1]) if evals else {}
    final_val = dict(final_block.get("val", {}))
    pretrain_eval = dict(final_block.get("pretrain_eval", {}))
    merged_last: JsonDict = {**last_eval, **final_val, **pretrain_eval}

    duration = _as_float(measure_cfg.get("duration"))
    t_end = _as_float(res.get("t_end"))
    if t_end is None:
        t_end = _as_float(merged_last.get("t"))
    if t_end is None:
        t_end = _as_float(status_json.get("t"))
    if t_end is None:
        t_end = duration

    steps = _as_int(res.get("steps"), 0)
    if steps <= 0:
        steps = _as_int(merged_last.get("step"), 0)
    if steps <= 0:
        steps = _as_int(status_json.get("frame"), 0)
    if steps <= 0 and t_end is not None:
        steps = round(t_end / advance_dt)

    raw_status = res.get("status") or status_json.get("state")
    status = str(raw_status) if raw_status else ("completed" if evals else "unknown")

    timing_res = dict(final_block.get("timing", {}))
    fps = _extract_fps(timing_res, status_json, timing_rows)
    glimpses_per_s = fps * batch_size * k_gaze if fps is not None else None
    wall_s = _extract_wall_s(timing_res, status_json, prov, timing_rows, steps, fps)

    pa_val_rel = _as_float(merged_last.get("pa_val_rel"))
    diverged = status in ("failed", "diverged") or (
        bool(merged_last)
        and (pa_val_rel is None or pa_val_rel > _DIVERGED_VAL_THRESHOLD)
    )
    if (
        status == "stopped"
        and duration is not None
        and t_end is not None
        and t_end < 0.9 * duration
        and not evals
    ):
        diverged = True

    bundles = _discover_bundles_in_dir(run_dir, default_run_id=run_dir.name)
    bundle_ok = any(bool(b.get("valid")) for b in bundles) or (
        (run_dir / "pretrained_vae_pa.meta.json").is_file()
    )
    bundle_meta = _read_json(run_dir / "pretrained_vae_pa.meta.json")
    if not bundle_meta:
        bundle_meta = _read_json(run_dir / "pretrained_vae_pa_best.meta.json")

    gil_disabled: bool | None = None
    if "gil_enabled" in prov:
        gil_disabled = not _as_bool(prov.get("gil_enabled"), False)

    traj_all: list[JsonDict] = []
    for row in evals:
        row_t = _as_float(row.get("t"))
        row_step = _as_int(row.get("step"), 0)
        if row_step <= 0 and row_t is not None:
            row_step = round(row_t / advance_dt)
        traj_row: JsonDict = {
            "step": row_step,
            "t": row_t,
            "pa_val_rel": _as_float(row.get("pa_val_rel")),
            "vae_val_rel": _as_float(row.get("vae_val_rel")),
            "pa_rank": _as_float(row.get("pa_rank")),
            "used": _as_float(row.get("used")),
            "hemi_pa_rel": _as_float(row.get("hemi_pa_rel")),
            "hemi_vae_rel": _as_float(row.get("hemi_vae_rel")),
            "hemi_inith_vae_rel": _as_float(row.get("hemi_inith_vae_rel")),
        }
        for r_v, big_r_v in _DEFAULT_EVAL_SCALES:
            tag = _scale_tag(r_v, big_r_v)
            for prefix in ("pa_val_rel", "vae_val_rel", "pa_rank"):
                k = f"{prefix}_{tag}"
                if k in row:
                    traj_row[k] = _as_float(row.get(k))
        traj_all.append(traj_row)

    pa_width = _as_int(model_cfg.get("pa_width"), 512)
    pa_depth = _as_int(model_cfg.get("pa_depth"), 8)
    variable_fovea = _as_bool(data_cfg.get("pretrain_variable_fovea"), True)

    ms_mean = _pretrain_multiscale_mean(merged_last)
    if ms_mean is not None:
        merged_last["pa_multiscale_mean"] = ms_mean

    milestones: dict[str, JsonDict] = {}
    for label, m_step in _MILESTONES:
        best_row: JsonDict | None = None
        best_dist = math.inf
        for row in traj_all:
            st = _as_int(row.get("step"), 0)
            dist = abs(st - m_step)
            if dist <= 0.15 * m_step and dist < best_dist:
                best_dist = dist
                best_row = row
        if best_row is not None:
            milestones[label] = best_row

    best_row_pa: JsonDict | None = None
    best_pa_val = math.inf
    for row in traj_all:
        pv = _as_float(row.get("pa_val_rel"))
        if pv is not None and pv < best_pa_val:
            best_pa_val = pv
            best_row_pa = row

    run: JsonDict = {
        "id": run_dir.name,
        "dir": str(run_dir),
        "batch": batch,
        "seed": _as_int(cfg.get("seed"), 0),
        "pa_width": pa_width,
        "pa_depth": pa_depth,
        "pa_arch": f"{pa_width}×{pa_depth}",
        "beta": _as_float(model_cfg.get("beta"))
        if model_cfg.get("beta") is not None
        else 1.0,
        "pa_mask_mode": str(data_cfg.get("pa_mask_mode", "single")),
        "variable_fovea": variable_fovea,
        "foveation_mode": "random (r, R)" if variable_fovea else "fixed (32, 720)",
        "valid_split": str(lsdir_cfg.get("valid_split", "div2k_train")),
        "pretrain_optim": str(
            optim_cfg.get("pretrain_optim", optim_cfg.get("kind", "adamw"))
        ),
        "tau": _as_float(optim_cfg.get("tau")),
        "vae_tau": _as_float(optim_cfg.get("vae_tau")),
        "pa_tau": _as_float(optim_cfg.get("pa_tau")),
        "vae_warmup_s": _as_float(optim_cfg.get("vae_warmup_s")) or 0.0,
        "pa_warmup_s": _as_float(optim_cfg.get("pa_warmup_s")) or 0.0,
        "batch_size": batch_size,
        "k_gaze": k_gaze,
        "duration": duration,
        "t_end": t_end,
        "steps": steps,
        "status": status,
        "diverged": diverged,
        "fps": fps,
        "glimpses_per_s": glimpses_per_s,
        "wall_s": wall_s,
        "gpu_name": str(prov.get("gpu", "")),
        "gil_disabled": gil_disabled,
        "bundle_ok": bundle_ok,
        "bundle_meta": bundle_meta,
        "bundles": bundles,
        "snap": str(code.get("snap", ""))[:12],
        "mujou_sha": str(code.get("mujou_base", ""))[:12],
        "last": merged_last,
        "best": best_row_pa,
        "traj": _downsample_rows(traj_all),
        "milestones": milestones,
    }
    run["arm"] = _classify_pretrain_arm(run)
    return run


def _normalize_pretrain_summary(
    raw: JsonDict, *, batch: str, default_id: str
) -> JsonDict:
    """Normalize a compact JSON summary record into a pretrain run dict."""
    pa_w = _as_int(raw.get("pa_width"), 512)
    pa_d = _as_int(raw.get("pa_depth"), 8)
    variable_fovea = _as_bool(
        raw.get("variable_fovea", raw.get("pretrain_variable_fovea")), True
    )
    last = dict(raw.get("last", raw.get("metrics", {})))
    for k in (
        "pa_val_rel",
        "vae_val_rel",
        "pa_rank",
        "used",
        "log_sigma",
        "hemi_pa_rel",
        "hemi_lr_rel",
        "hemi_tb_rel",
        "hemi_vae_rel",
        "hemi_inith_vae_rel",
        "pa_hemi_pred_rel",
    ):
        if k in raw and k not in last:
            last[k] = raw[k]
    for r_v, big_r_v in _DEFAULT_EVAL_SCALES:
        tag = _scale_tag(r_v, big_r_v)
        for prefix in ("pa_val_rel", "vae_val_rel", "pa_rank"):
            k = f"{prefix}_{tag}"
            if k in raw and k not in last:
                last[k] = raw[k]
    ms_mean = _pretrain_multiscale_mean(last)
    if ms_mean is not None:
        last["pa_multiscale_mean"] = ms_mean

    status = str(raw.get("status", "completed"))
    pa_val_rel = _as_float(last.get("pa_val_rel"))
    diverged = _as_bool(raw.get("diverged"), False) or (
        status in ("failed", "diverged")
        or (bool(last) and (pa_val_rel is None or pa_val_rel > _DIVERGED_VAL_THRESHOLD))
    )
    batch_size = _as_int(raw.get("batch_size"), 64)
    k_gaze = _as_int(raw.get("k_gaze", raw.get("pretrain_k_gaze")), 8)
    fps = _as_float(raw.get("fps"))
    glimpses = _as_float(raw.get("glimpses_per_s"))
    if glimpses is None and fps is not None:
        glimpses = fps * batch_size * k_gaze

    run: JsonDict = {
        "id": str(raw.get("id") or default_id),
        "dir": str(raw.get("dir", "")),
        "batch": str(raw.get("batch") or batch),
        "seed": _as_int(raw.get("seed"), 0),
        "pa_width": pa_w,
        "pa_depth": pa_d,
        "pa_arch": f"{pa_w}×{pa_d}",
        "beta": _as_float(raw.get("beta")) if raw.get("beta") is not None else 1.0,
        "pa_mask_mode": str(raw.get("pa_mask_mode", "single")),
        "variable_fovea": variable_fovea,
        "foveation_mode": "random (r, R)" if variable_fovea else "fixed (32, 720)",
        "valid_split": str(raw.get("valid_split", "div2k_train")),
        "pretrain_optim": str(raw.get("pretrain_optim", raw.get("optim", "adamw"))),
        "tau": _as_float(raw.get("tau")),
        "vae_tau": _as_float(raw.get("vae_tau")),
        "pa_tau": _as_float(raw.get("pa_tau")),
        "vae_warmup_s": _as_float(raw.get("vae_warmup_s")) or 0.0,
        "pa_warmup_s": _as_float(raw.get("pa_warmup_s")) or 0.0,
        "batch_size": batch_size,
        "k_gaze": k_gaze,
        "duration": _as_float(raw.get("duration")),
        "t_end": _as_float(raw.get("t_end")),
        "steps": _as_int(raw.get("steps"), 0),
        "status": status,
        "diverged": diverged,
        "fps": fps,
        "glimpses_per_s": glimpses,
        "wall_s": _as_float(raw.get("wall_s")),
        "gpu_name": str(raw.get("gpu_name", "")),
        "gil_disabled": raw.get("gil_disabled"),
        "bundle_ok": _as_bool(raw.get("bundle_ok"), False),
        "bundle_meta": dict(raw.get("bundle_meta", {})),
        "bundles": list(raw.get("bundles", [])),
        "snap": str(raw.get("snap", ""))[:12],
        "mujou_sha": str(raw.get("mujou_sha", ""))[:12],
        "last": last,
        "traj": list(raw.get("traj", [])),
        "milestones": dict(raw.get("milestones", {})),
    }
    run["arm"] = str(raw.get("arm") or _classify_pretrain_arm(run))
    return run


def _read_downstream_run(run_dir: Path, *, batch: str) -> JsonDict:
    """Read a Stage P3 downstream ``saccade`` (or ``pc-alm``) run directory."""
    cfg_path = run_dir / "config.yaml"
    cfg: JsonDict = (
        dict(yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {})
        if cfg_path.is_file()
        else {}
    )
    res = _read_json(run_dir / "result.json")
    status_json = _read_json(run_dir / "status.json")
    code = _read_json(run_dir / "CODE.json")
    prov = _latest_provenance(run_dir)
    evals = _read_jsonl(run_dir / "evals.jsonl")
    timing_rows = _read_jsonl(run_dir / "timing.jsonl")
    ph_list = _read_jsonl(run_dir / "posthoc" / "evals.jsonl")

    data_cfg = dict(cfg.get("data", {}))
    lsdir_cfg = dict(data_cfg.get("lsdir", {}))
    model_cfg = dict(cfg.get("model", {}))
    optim_cfg = dict(cfg.get("optim", {}))
    measure_cfg = dict(cfg.get("measure", {}))
    time_cfg = dict(cfg.get("time", {}))
    final_block = dict(res.get("final", {}))

    last_eval = dict(evals[-1]) if evals else dict(final_block.get("val", {}))
    if ph_list:
        ordered_ph = sorted(ph_list, key=lambda r: _as_float(r.get("t")) or -1.0)
        last_ph = dict(ordered_ph[-1])
    else:
        ordered_ph = []
        last_ph = dict(final_block.get("posthoc", {}))

    batch_size = _as_int(data_cfg.get("batch_size"), 16)
    chunk_size = _as_int(data_cfg.get("chunk_size"), 64)
    static_steps = _as_int(data_cfg.get("static_steps"), 64)
    frame_dt = _as_float(time_cfg.get("frame")) or 0.1
    advance_dt = max(1e-6, batch_size * chunk_size * frame_dt)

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

    steps = _as_int(res.get("chunks", res.get("steps")), 0)
    if steps <= 0:
        steps = _as_int(status_json.get("frame"), 0)
    if steps <= 0 and t_end is not None:
        steps = round(t_end / advance_dt)

    raw_status = res.get("status")
    if raw_status:
        status = str(raw_status)
    elif ordered_ph:
        status = "posthoc_ready"
    elif status_json.get("state"):
        status = str(status_json["state"])
    else:
        status = "unknown"

    timing_res = dict(final_block.get("timing", {}))
    fps = _extract_fps(timing_res, status_json, timing_rows)
    wall_s = _extract_wall_s(timing_res, status_json, prov, timing_rows, steps, fps)

    val_rel = _as_float(last_ph.get("val_rel"))
    if val_rel is None:
        val_rel = _as_float(last_eval.get("val_rel"))
    diverged = status in ("failed", "diverged") or (
        val_rel is None or val_rel > _DIVERGED_VAL_THRESHOLD
    )
    if (
        status == "stopped"
        and t_end is not None
        and duration is not None
        and t_end < 0.9 * duration
        and not last_ph
    ):
        diverged = True

    learner = str(model_cfg.get("learner", "bp"))
    if "pcalm" in batch.lower() or "pcalm" in run_dir.name.lower():
        learner = "pc-alm" if "learner" not in model_cfg else learner
    freeze_vae_pa = _as_bool(model_cfg.get("freeze_vae_pa"), True)
    pa_width = _as_int(model_cfg.get("pa_width"), 512)
    pa_depth = _as_int(model_cfg.get("pa_depth"), 8)
    seed = _as_int(cfg.get("seed"), 0)
    if m := re.search(r"-s(\d+)$", run_dir.name):
        seed = _as_int(cfg.get("seed"), int(m.group(1)))

    if learner == "pc-alm" or "pcalm" in batch.lower():
        group = "pcalm_smoke"
    elif not freeze_vae_pa:
        group = "finetune"
    elif "w2" in batch.lower() or "seed" in batch.lower():
        group = "w2_seeds"
    elif "w1" in batch.lower():
        group = "w1"
    else:
        group = "other"

    gil_disabled: bool | None = None
    if "gil_enabled" in prov:
        gil_disabled = not _as_bool(prov.get("gil_enabled"), False)

    init_from = model_cfg.get("init_vae_pa_from")
    beta_tag = ""
    if isinstance(init_from, str):
        if "beta05" in init_from:
            beta_tag = "_b05"
        elif "beta10" in init_from:
            beta_tag = "_b10"
    frz_tag = "frozen" if freeze_vae_pa else "finetune"
    arm = (
        f"pc-alm_{pa_width}x{pa_depth}{beta_tag}_{frz_tag}_s{seed}"
        if group == "pcalm_smoke"
        else f"{pa_width}x{pa_depth}{beta_tag}_{frz_tag}_s{seed}"
    )

    return {
        "id": run_dir.name,
        "dir": str(run_dir),
        "batch": batch,
        "arm": arm,
        "group": group,
        "seed": seed,
        "learner": learner,
        "backbone": str(model_cfg.get("backbone", "mingru")),
        "batch_size": batch_size,
        "chunk_size": chunk_size,
        "static_steps": static_steps,
        "pa_width": pa_width,
        "pa_depth": pa_depth,
        "pa_arch": f"{pa_width}×{pa_depth}",
        "d_belief": _as_int(model_cfg.get("d_belief"), 2048),
        "wm_layers": _as_int(model_cfg.get("wm_layers"), 8),
        "freeze_vae_pa": freeze_vae_pa,
        "init_vae_pa_from": model_cfg.get("init_vae_pa_from"),
        "valid_split": str(lsdir_cfg.get("valid_split", "div2k_train")),
        "tau": _as_float(optim_cfg.get("tau")),
        "duration": duration,
        "t_end": t_end,
        "steps": steps,
        "status": status,
        "diverged": diverged,
        "fps": fps,
        "wall_s": wall_s,
        "gil_disabled": gil_disabled,
        "snap": str(code.get("snap", ""))[:12],
        "mujou_sha": str(code.get("mujou_base", ""))[:12],
        "last": last_eval,
        "posthoc": last_ph,
        "posthoc_all": ordered_ph,
        "traj": _downsample_rows(evals),
    }


def _normalize_downstream_summary(
    raw: JsonDict, *, batch: str, default_id: str
) -> JsonDict:
    """Normalize a compact JSON summary record into a Stage P3 run dict."""
    pa_w = _as_int(raw.get("pa_width"), 512)
    pa_d = _as_int(raw.get("pa_depth"), 8)
    seed = _as_int(raw.get("seed"), 0)
    learner = str(raw.get("learner", "bp"))
    freeze_vae_pa = _as_bool(raw.get("freeze_vae_pa"), True)
    group = str(raw.get("group") or "")
    if not group:
        if learner == "pc-alm" or "pcalm" in batch.lower():
            group = "pcalm_smoke"
        elif not freeze_vae_pa:
            group = "finetune"
        elif "w2" in batch.lower():
            group = "w2_seeds"
        elif "w1" in batch.lower():
            group = "w1"
        else:
            group = "other"

    posthoc = dict(raw.get("posthoc", {}))
    last = dict(raw.get("last", {}))
    for k in (
        "val_rel",
        "pa_val_rel",
        "fixed_val_rel",
        "ref_fixed_val_rel",
        "scene_val_rel",
        "scene_lin_val_rel",
        "scene_val_rel_internal",
        "scene_lin_val_rel_internal",
        "pa_rank",
        "wm_rank",
        "glimpse_val_rel",
    ):
        if k in raw and k not in posthoc:
            posthoc[k] = raw[k]
    for r_v, big_r_v in _DEFAULT_EVAL_SCALES:
        tag = _scale_tag(r_v, big_r_v)
        for prefix in (
            "val_rel",
            "fixed_val_rel",
            "pa_val_rel",
            "scene_val_rel",
            "scene_lin_val_rel",
        ):
            k = f"{prefix}_{tag}"
            if k in raw and k not in posthoc:
                posthoc[k] = raw[k]
    if not last:
        last = dict(posthoc)
    status = str(raw.get("status", "completed"))
    val_rel = _as_float(posthoc.get("val_rel", last.get("val_rel")))
    diverged = _as_bool(raw.get("diverged"), False) or (
        status in ("failed", "diverged")
        or val_rel is None
        or val_rel > _DIVERGED_VAL_THRESHOLD
    )
    frz_tag = "frozen" if freeze_vae_pa else "finetune"
    arm = str(
        raw.get("arm")
        or (
            f"pc-alm_{pa_w}x{pa_d}_{frz_tag}_s{seed}"
            if group == "pcalm_smoke"
            else f"{pa_w}x{pa_d}_{frz_tag}_s{seed}"
        )
    )
    return {
        "id": str(raw.get("id") or default_id),
        "dir": str(raw.get("dir", "")),
        "batch": str(raw.get("batch") or batch),
        "arm": arm,
        "group": group,
        "seed": seed,
        "learner": learner,
        "backbone": str(raw.get("backbone", "mingru")),
        "batch_size": _as_int(raw.get("batch_size"), 1 if learner == "pc-alm" else 16),
        "chunk_size": _as_int(raw.get("chunk_size"), 64),
        "static_steps": _as_int(raw.get("static_steps"), 64),
        "pa_width": pa_w,
        "pa_depth": pa_d,
        "pa_arch": f"{pa_w}×{pa_d}",
        "d_belief": _as_int(raw.get("d_belief"), 2048),
        "wm_layers": _as_int(raw.get("wm_layers"), 8),
        "freeze_vae_pa": freeze_vae_pa,
        "init_vae_pa_from": raw.get("init_vae_pa_from"),
        "valid_split": str(raw.get("valid_split", "valid")),
        "tau": _as_float(raw.get("tau")),
        "duration": _as_float(raw.get("duration")),
        "t_end": _as_float(raw.get("t_end")),
        "steps": _as_int(raw.get("steps"), 0),
        "status": status,
        "diverged": diverged,
        "fps": _as_float(raw.get("fps")),
        "wall_s": _as_float(raw.get("wall_s")),
        "gil_disabled": raw.get("gil_disabled"),
        "snap": str(raw.get("snap", ""))[:12],
        "mujou_sha": str(raw.get("mujou_sha", ""))[:12],
        "last": last,
        "posthoc": posthoc,
        "posthoc_all": list(raw.get("posthoc_all", [])),
        "traj": list(raw.get("traj", [])),
    }


def _collect_stage_runs(
    runs_dir: Path,
    prefixes: Sequence[str],
    *,
    kind: str,
) -> tuple[list[JsonDict], list[JsonDict]]:
    """Discover run subdirs and JSON summaries matching ``prefixes``.

    Returns ``(runs, extra_bundles)``.
    """
    if not runs_dir.is_dir():
        return [], []

    matched_paths: list[Path] = []
    seen_paths: set[Path] = set()
    for p in sorted(runs_dir.iterdir()):
        name = p.name
        if any(name == pref or name.startswith(pref) for pref in prefixes):
            if p not in seen_paths:
                seen_paths.add(p)
                matched_paths.append(p)

    runs: list[JsonDict] = []
    seen_run_keys: set[tuple[str, str]] = set()
    extra_bundles: list[JsonDict] = []

    def _append_run(r: JsonDict) -> None:
        key = (str(r.get("batch", "")), str(r.get("id", "")))
        if key not in seen_run_keys:
            seen_run_keys.add(key)
            runs.append(r)

    def _ingest_summary_payload(payload: Any, batch_name: str, stem: str) -> None:
        if isinstance(payload, list):
            for idx, item in enumerate(payload):
                if isinstance(item, dict):
                    norm = (
                        _normalize_pretrain_summary(
                            item, batch=batch_name, default_id=f"{stem}_{idx}"
                        )
                        if kind == "pretrain"
                        else _normalize_downstream_summary(
                            item, batch=batch_name, default_id=f"{stem}_{idx}"
                        )
                    )
                    _append_run(norm)
            return
        if not isinstance(payload, dict):
            return
        if isinstance(payload.get("bundles"), list):
            for b in payload["bundles"]:
                if isinstance(b, dict):
                    extra_bundles.append(dict(b))
        if isinstance(payload.get("runs"), list):
            _ingest_summary_payload(payload["runs"], batch_name, stem)
            return
        norm = (
            _normalize_pretrain_summary(payload, batch=batch_name, default_id=stem)
            if kind == "pretrain"
            else _normalize_downstream_summary(
                payload, batch=batch_name, default_id=stem
            )
        )
        _append_run(norm)

    for cand in matched_paths:
        if cand.is_file() and cand.suffix == ".json":
            _ingest_summary_payload(_read_json_any(cand), cand.stem, cand.stem)
            continue
        if not cand.is_dir():
            continue
        batch_name = cand.name
        if _is_run_dir(cand):
            r = (
                _read_pretrain_run(cand, batch=batch_name)
                if kind == "pretrain"
                else _read_downstream_run(cand, batch=batch_name)
            )
            _append_run(r)
            continue
        for sub in sorted(cand.iterdir()):
            if _is_run_dir(sub):
                r = (
                    _read_pretrain_run(sub, batch=batch_name)
                    if kind == "pretrain"
                    else _read_downstream_run(sub, batch=batch_name)
                )
                _append_run(r)
            elif sub.is_file() and sub.suffix == ".json":
                _ingest_summary_payload(_read_json_any(sub), batch_name, sub.stem)

    return runs, extra_bundles


def _load_extra_bundles(runs_dir: Path, p2_runs: Sequence[JsonDict]) -> list[JsonDict]:
    bundles: list[JsonDict] = []
    seen_ids: set[str] = set()

    def _add_b(b: JsonDict) -> None:
        bid = str(b.get("id") or b.get("path") or len(bundles))
        if bid not in seen_ids:
            seen_ids.add(bid)
            bundles.append(_round_sig(b))

    if runs_dir.is_dir():
        meta_dir = runs_dir / "pretrained_meta"
        if meta_dir.is_dir():
            for b in _discover_bundles_in_dir(meta_dir, default_run_id="nas"):
                _add_b(b)
            if bundles:
                return bundles

    for r in p2_runs:
        for b in r.get("bundles", []):
            if isinstance(b, dict):
                _add_b(b)

    if not runs_dir.is_dir():
        return bundles

    for dname in ("bundles", "pretrained", "pretrained_vae_pa"):
        bdir = runs_dir / dname
        if bdir.is_dir():
            for b in _discover_bundles_in_dir(bdir, default_run_id=dname):
                _add_b(b)
            for sub in sorted(bdir.iterdir()):
                if sub.is_dir():
                    for b in _discover_bundles_in_dir(sub, default_run_id=sub.name):
                        _add_b(b)

    for jname in ("nas_bundles.json", "pretrain-p2-bundles.json"):
        payload = _read_json_any(runs_dir / jname)
        items = (
            payload
            if isinstance(payload, list)
            else (payload.get("bundles", []) if isinstance(payload, dict) else [])
        )
        for item in items:
            if isinstance(item, dict):
                _add_b(item)
    return bundles


def _best_metric(
    runs: Sequence[JsonDict],
    key: str,
    *,
    maximize: bool = False,
    section: str = "last",
) -> tuple[float | None, JsonDict | None]:
    best_val: float | None = None
    best_run: JsonDict | None = None
    for r in runs:
        if r.get("diverged"):
            continue
        sec = r.get(section) or {}
        fallback = r.get("last") or {}
        v = _as_float(sec.get(key))
        if v is None:
            v = _as_float(fallback.get(key))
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


def _mean_std(vals: Sequence[float]) -> tuple[float, float] | None:
    if not vals:
        return None
    mean_v = statistics.mean(vals)
    std_v = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return mean_v, std_v


def _p3_bundle_variant(run: JsonDict) -> str:
    init_from = run.get("init_vae_pa_from")
    if isinstance(init_from, str) and init_from.strip():
        return Path(init_from).stem
    return f"{run.get('pa_width', 512)}x{run.get('pa_depth', 8)}"


def _dedup_by_seed(runs: Sequence[JsonDict]) -> list[JsonDict]:
    """Keep one run per seed, preferring ``w2_seeds`` over ``w1``."""
    by_seed: dict[int, JsonDict] = {}
    for r in runs:
        s = int(r.get("seed", 0))
        prev = by_seed.get(s)
        if prev is None or (
            r.get("group") == "w2_seeds" and prev.get("group") != "w2_seeds"
        ):
            by_seed[s] = r
    return [by_seed[s] for s in sorted(by_seed)]


def _summarize_p3(
    p3_runs: Sequence[JsonDict], s3_baseline_wall_s: float | None
) -> JsonDict:
    bp_clean = [
        r
        for r in p3_runs
        if not r.get("diverged")
        and r.get("group") != "pcalm_smoke"
        and r.get("posthoc")
    ]
    frozen_all = [r for r in bp_clean if r.get("freeze_vae_pa")]
    by_variant: dict[str, list[JsonDict]] = {}
    for r in frozen_all:
        by_variant.setdefault(_p3_bundle_variant(r), []).append(r)

    variant_groups: dict[str, list[JsonDict]] = {
        k: _dedup_by_seed(v) for k, v in by_variant.items()
    }

    frozen_512_cands = [
        v for v in variant_groups.values() if v and v[0].get("pa_width") == 512
    ]
    frozen_512_cands.sort(
        key=lambda v: (
            -len(v),
            statistics.mean(
                _as_float((r.get("posthoc") or {}).get("scene_val_rel")) or 99.0
                for r in v
            ),
        )
    )
    frozen_512 = frozen_512_cands[0] if frozen_512_cands else []
    frozen_512_alt = frozen_512_cands[1] if len(frozen_512_cands) > 1 else []

    frozen_768_cands = [
        v for v in variant_groups.values() if v and v[0].get("pa_width") == 768
    ]
    frozen_768_cands.sort(
        key=lambda v: (
            -len(v),
            statistics.mean(
                _as_float((r.get("posthoc") or {}).get("scene_val_rel")) or 99.0
                for r in v
            ),
        )
    )
    frozen_768 = frozen_768_cands[0] if frozen_768_cands else []
    finetune = [r for r in bp_clean if not r.get("freeze_vae_pa")]
    pcalm_smoke = [r for r in p3_runs if r.get("group") == "pcalm_smoke"]

    def _group_stats(sub: Sequence[JsonDict]) -> JsonDict | None:
        if not sub:
            return None
        sc_vals = [
            v
            for r in sub
            if (v := _as_float((r.get("posthoc") or {}).get("scene_val_rel")))
            is not None
        ]
        lin_vals = [
            v
            for r in sub
            if (v := _as_float((r.get("posthoc") or {}).get("scene_lin_val_rel")))
            is not None
        ]
        int_vals = [
            v
            for r in sub
            if (v := _as_float((r.get("posthoc") or {}).get("scene_val_rel_internal")))
            is not None
        ]
        wm_vals = [
            v
            for r in sub
            if (v := _as_float((r.get("posthoc") or {}).get("wm_rank"))) is not None
        ]
        wall_vals = [v for r in sub if (v := _as_float(r.get("wall_s"))) is not None]
        fps_vals = [v for r in sub if (v := _as_float(r.get("fps"))) is not None]
        sc_ms = _mean_std(sc_vals)
        lin_ms = _mean_std(lin_vals)
        int_ms = _mean_std(int_vals)
        wm_ms = _mean_std(wm_vals)
        wall_ms = _mean_std(wall_vals)
        fps_ms = _mean_std(fps_vals)
        arch_set = sorted({str(r.get("pa_arch", "")) for r in sub})
        return _round_sig(
            {
                "count": len(sub),
                "seeds": sorted({int(r.get("seed", 0)) for r in sub}),
                "pa_arch": arch_set[0] if len(arch_set) == 1 else ", ".join(arch_set),
                "variant": _p3_bundle_variant(sub[0]),
                "scene_val_rel_mean": sc_ms[0] if sc_ms else None,
                "scene_val_rel_std": sc_ms[1] if sc_ms else None,
                "scene_val_rel_best": min(sc_vals) if sc_vals else None,
                "scene_lin_mean": lin_ms[0] if lin_ms else None,
                "scene_lin_std": lin_ms[1] if lin_ms else None,
                "scene_int_mean": int_ms[0] if int_ms else None,
                "scene_int_std": int_ms[1] if int_ms else None,
                "wm_rank_mean": wm_ms[0] if wm_ms else None,
                "wm_rank_std": wm_ms[1] if wm_ms else None,
                "wall_s_mean": wall_ms[0] if wall_ms else None,
                "wall_s_std": wall_ms[1] if wall_ms else None,
                "fps_mean": fps_ms[0] if fps_ms else None,
            }
        )

    # Pick the best single-architecture/bundle group with >= 3 seeds (fallback to largest).
    multi_seed_groups = [v for v in variant_groups.values() if len(v) >= 3]
    if multi_seed_groups:
        winner_group = min(
            multi_seed_groups,
            key=lambda v: statistics.mean(
                _as_float((r.get("posthoc") or {}).get("scene_val_rel")) or 99.0
                for r in v
            ),
        )
    else:
        winner_group = (
            frozen_768
            if len(frozen_768) >= len(frozen_512) and frozen_768
            else (frozen_512 or frozen_all)
        )

    seeds_summary = _group_stats(winner_group)
    ft_summary = _group_stats(finetune)
    if seeds_summary is not None:
        w_m = _as_float(seeds_summary.get("wall_s_mean"))
        ft_w = _as_float((ft_summary or {}).get("wall_s_mean"))
        if w_m and s3_baseline_wall_s:
            seeds_summary["speedup_vs_s3"] = _round_sig(s3_baseline_wall_s / w_m, 3)
        if w_m and ft_w:
            seeds_summary["speedup_vs_finetune"] = _round_sig(ft_w / w_m, 3)

    return {
        "frozen_512": _group_stats(frozen_512),
        "frozen_512_alt": _group_stats(frozen_512_alt),
        "frozen_768": _group_stats(frozen_768),
        "finetune": ft_summary,
        "seeds_3": seeds_summary,
        "pcalm_smoke": pcalm_smoke,
    }


def _compute_verdicts(
    p0_oracles: JsonDict,
    p0_bench: Sequence[JsonDict],
    p0_canary: Sequence[JsonDict],
    p1_runs: Sequence[JsonDict],
    p2_runs: Sequence[JsonDict],
    p2_bundles: Sequence[JsonDict],
    p3_runs: Sequence[JsonDict],
    p3_summary: JsonDict,
) -> list[JsonDict]:
    """Compute hypothesis verdicts H_P0..H_P3 strictly from observed data."""
    verdicts: list[JsonDict] = []

    # ---- H_P0: 2-way PA-Full Oracle (pa vs pa_raw) + RTX 4090 GPU >=85% + Canary ----
    o_pa = p0_oracles.get("pa")
    o_raw = p0_oracles.get("pa_raw")
    o_vae = p0_oracles.get("vae")
    util_vals = [
        u for b in p0_bench if (u := _as_float(b.get("gpu_util_pct"))) is not None
    ]
    max_util = max(util_vals) if util_vals else None
    max_glimpses = max(
        (g for b in p0_bench if (g := _as_float(b.get("glimpses_per_s"))) is not None),
        default=None,
    )
    can_ok = [
        c for c in p0_canary if not c.get("diverged") and c.get("status") == "completed"
    ]
    can_bad = [c for c in p0_canary if c.get("diverged")]
    can_gil_bad = any(c.get("gil_disabled") is False for c in p0_canary)

    if can_bad or can_gil_bad or (max_util is not None and max_util < 85.0):
        reasons_ng: list[str] = []
        if can_bad:
            reasons_ng.append("Canary が発散または失敗しました")
        if can_gil_bad:
            reasons_ng.append("Canary で GIL が再有効化されました")
        if max_util is not None and max_util < 85.0:
            reasons_ng.append(
                f"RTX 4090 GPU 使用率が {max_util:.1f}% (&lt; 85%) にとどまりました"
            )
        st0 = "ng"
        reason0 = "。".join(reasons_ng) + "。"
    elif not (o_pa and o_raw and util_vals and can_ok):
        missing: list[str] = []
        if not (o_pa and o_raw):
            missing.append("2 系統 Oracle (pa / pa_raw)")
        if not util_vals:
            missing.append("RTX 4090 GPU 使用率ベンチ")
        if not can_ok:
            missing.append("Canary 完了 run")
        st0 = "pending"
        reason0 = "未計測: " + "・".join(missing) + "。"
    else:
        pa_s = _as_float(o_pa.get("oracle_scene_val_rel_internal")) or _as_float(
            o_pa.get("oracle_scene_val_rel")
        )
        raw_s = _as_float(o_raw.get("oracle_scene_val_rel_internal")) or _as_float(
            o_raw.get("oracle_scene_val_rel")
        )
        vae_s = (
            _as_float(o_vae.get("oracle_scene_val_rel_internal"))
            or _as_float(o_vae.get("oracle_scene_val_rel"))
            if o_vae
            else None
        )
        bundle_ok = any(bool(c.get("bundle_ok")) for c in can_ok)
        if pa_s is None or raw_s is None:
            st0 = "pending"
            reason0 = "Oracle 指標の計測が未完了です。"
        elif not bundle_ok:
            st0 = "ng"
            reason0 = "Canary バンドルの保存を確認できませんでした。"
        else:
            st0 = "ok"
            diff = pa_s - raw_s
            bottleneck = (
                "entry_conv による圧縮が主ボトルネック"
                if diff >= 0.05
                else "PAEncoder 自体が高周波を落としています"
            )
            vae_txt = f"vae={vae_s:.4f}, " if vae_s is not None else ""
            gl_txt = (
                f", {max_glimpses:.0f} glimpses/s" if max_glimpses is not None else ""
            )
            reason0 = (
                f"{vae_txt}pa_raw={raw_s:.4f} vs pa={pa_s:.4f} (差 {diff:+.4f}: {bottleneck})。"
                f"GPU 使用率 {max_util:.1f}%{gl_txt} で Canary も完走しました。"
            )
    verdicts.append(
        {
            "id": "H_P0",
            "title": "天井切り分け & GPU フル性能",
            "desc": "<code>pa</code> vs <code>pa_raw</code> で天井原因を切り分け、GPU 使用率 <code>85–100%</code> と Canary 完走を達成",
            "status": st0,
            "reason": reason0,
        }
    )

    # ---- H_P1: Stable 512x8 & 768x12, used==8, hemifield beats VAE & init-h, random (r,R) ----
    p1_512 = [r for r in p1_runs if r.get("pa_width") == 512]
    p1_768 = [r for r in p1_runs if r.get("pa_width") == 768]
    c512 = [r for r in p1_512 if not r.get("diverged") and r.get("last")]
    c768 = [r for r in p1_768 if not r.get("diverged") and r.get("last")]

    if not p1_runs or not p1_512 or not p1_768:
        st1 = "pending"
        reason1 = "Stage P1 の 512×8 と 768×12 の較正 run が揃っていません。"
    elif not c512 or not c768:
        st1 = "ng"
        reason1 = "512×8 または 768×12 で発散せずに完了した run がありません。"
    else:
        u512 = [r for r in c512 if (_as_float(r["last"].get("used")) or 0.0) >= 7.99]
        u768 = [r for r in c768 if (_as_float(r["last"].get("used")) or 0.0) >= 7.99]
        if not u512 or not u768:
            st1 = "ng"
            reason1 = "VAE 潜次元が used == 8 を維持できませんでした（事後崩壊）。"
        else:
            b512_val, b512_r = _best_metric(u512, "hemi_pa_rel")
            b768_val, b768_r = _best_metric(u768, "hemi_pa_rel")

            def _beats_controls(run: JsonDict | None) -> bool:
                if run is None:
                    return False
                m = run["last"]
                hp = _as_float(m.get("hemi_pa_rel"))
                hv = _as_float(m.get("hemi_vae_rel"))
                hi = _as_float(m.get("hemi_inith_vae_rel"))
                return (
                    hp is not None
                    and hv is not None
                    and hi is not None
                    and hp < hv
                    and hp < hi
                )

            hemi_512_ok = _beats_controls(b512_r)
            hemi_768_ok = _beats_controls(b768_r)

            rand_512 = [r for r in u512 if r.get("variable_fovea")]
            fix_512 = [r for r in u512 if not r.get("variable_fovea")]
            fov_ok = True
            fov_note = ""
            if rand_512 and fix_512:
                best_fix = min(
                    fix_512,
                    key=lambda r: _as_float(r["last"].get("pa_val_rel")) or 99.0,
                )
                matched_rand = [
                    r
                    for r in rand_512
                    if r.get("pa_mask_mode") == best_fix.get("pa_mask_mode")
                    and r.get("beta") == best_fix.get("beta")
                    and r.get("pretrain_optim") == best_fix.get("pretrain_optim")
                ]
                best_rand = min(
                    matched_rand or rand_512,
                    key=lambda r: _as_float(r["last"].get("pa_val_rel")) or 99.0,
                )
                r_std = _as_float(best_rand["last"].get("pa_val_rel"))
                f_std = _as_float(best_fix["last"].get("pa_val_rel"))
                r_ms = _as_float(best_rand["last"].get("pa_multiscale_mean"))
                f_ms = _as_float(best_fix["last"].get("pa_multiscale_mean"))
                if r_std is not None and f_std is not None:
                    std_delta = r_std - f_std
                    ms_ok = True if (r_ms is None or f_ms is None) else (r_ms <= f_ms)
                    fov_ok = std_delta < 0.02 and ms_ok
                    ms_txt = (
                        f", 多尺度平均 {r_ms:.4f} vs {f_ms:.4f}"
                        if (r_ms is not None and f_ms is not None)
                        else ""
                    )
                    fov_note = f" random と fixed の標準条件での差は {std_delta:+.4f}{ms_txt} です。"

            if hemi_512_ok and hemi_768_ok and fov_ok:
                st1 = "ok"
                assert b512_r is not None and b768_r is not None
                reason1 = (
                    f"used=8 を維持し、512×8 の最良 hemi_pa={b512_val:.4f} (&lt; VAE {_as_float(b512_r['last'].get('hemi_vae_rel')):.4f} / init {_as_float(b512_r['last'].get('hemi_inith_vae_rel')):.4f})、"
                    f"768×12 の最良 hemi_pa={b768_val:.4f} を達成しました。{fov_note}"
                )
            else:
                st1 = "ng"
                reason1 = f"半視野補完または (r,R) の条件を満たしていません (512_ok={hemi_512_ok}, 768_ok={hemi_768_ok}, fov_ok={fov_ok})。{fov_note}"
    verdicts.append(
        {
            "id": "H_P1",
            "title": "大型 PA 安定化 & 半視野補完・多尺度",
            "desc": "<code>512×8</code>・<code>768×12</code> が <code>used==8</code> で安定し、半視野補完で <code>VAE@t</code> と <code>init-h@vae</code> を超え、<code>random (r,R)</code> が汎化",
            "status": st1,
            "reason": reason1,
        }
    )

    # ---- H_P2: LSDIR 85k long pretraining 50k -> 100k -> 200k ----
    p2_clean = [r for r in p2_runs if not r.get("diverged") and r.get("last")]
    p2_bad = [r for r in p2_runs if r.get("diverged")]
    if not p2_runs:
        st2 = "pending"
        reason2 = (
            "Stage P2（<code>pretrain-p2</code>）の長期事前学習 run がまだありません。"
        )
    elif p2_bad and not p2_clean:
        st2 = "ng"
        reason2 = "Stage P2 の全 run が発散または停止しました。"
    else:
        long_runs = [r for r in p2_clean if _as_int(r.get("steps"), 0) >= 180_000]
        if not long_runs:
            max_st = max((_as_int(r.get("steps"), 0) for r in p2_clean), default=0)
            st2 = "pending"
            reason2 = f"現在 {len(p2_clean)} 本が進行中です（最大 {max_st:,} steps、目標 200,000 steps）。"
        else:
            collapsed = [
                r for r in long_runs if (_as_float(r["last"].get("used")) or 0.0) < 7.99
            ]
            progressed = []
            for r in long_runs:
                ms = r.get("milestones", {})
                m50 = ms.get("50k")
                pa50 = _as_float(m50.get("pa_val_rel")) if m50 else None
                post_50k = [
                    row
                    for row in r.get("traj", [])
                    if _as_int(row.get("step"), 0) > 50_000
                    and _as_float(row.get("pa_val_rel")) is not None
                ]
                if post_50k:
                    best_post = min(
                        post_50k,
                        key=lambda row: _as_float(row.get("pa_val_rel")) or 99.0,
                    )
                    pa_best_post = _as_float(best_post.get("pa_val_rel"))
                else:
                    best_post = ms.get("200k") or r["last"]
                    pa_best_post = _as_float(best_post.get("pa_val_rel"))
                ms_ok = _pretrain_multiscale_mean(r["last"]) is not None
                ok_pa = (
                    True
                    if (pa50 is None or pa_best_post is None)
                    else (pa_best_post <= pa50 + 1e-4)
                )
                # As joint VAE sharpens, raw hemi_pa_rel tracks hemi_vae_rel;
                # check that PA beats both VAE@t and init-h@vae controls.
                hp = _as_float(best_post.get("hemi_pa_rel"))
                hv = _as_float(best_post.get("hemi_vae_rel"))
                hi = _as_float(best_post.get("hemi_inith_vae_rel"))
                ok_h = (
                    True
                    if (hp is None or hv is None or hi is None)
                    else (hp < hv and hp < hi)
                )
                progressed.append(ok_pa and ok_h and ms_ok)

            has_valid_bundle = any(bool(b.get("valid")) for b in p2_bundles) or any(
                bool(r.get("bundle_ok")) for r in long_runs
            )
            if collapsed or not all(progressed):
                st2 = "ng"
                reason2 = "長期学習中に事後崩壊（used &lt; 8）が発生したか、50k 以降での改善または半視野対照の上回りが未達でした。"
            elif not has_valid_bundle:
                st2 = "pending"
                reason2 = "200k 学習は完了しましたが、有効なバンドルのメタデータを確認できていません。"
            else:
                st2 = "ok"
                best_run_p2 = min(
                    long_runs,
                    key=lambda r: (
                        _as_float((r.get("best") or r["last"]).get("pa_val_rel"))
                        or 99.0
                    ),
                )
                b_row = best_run_p2.get("best") or best_run_p2["last"]
                b_pa = _as_float(b_row.get("pa_val_rel"))
                b_st = _as_int(b_row.get("step"), best_run_p2.get("steps", 0))
                b_hm = _as_float(b_row.get("hemi_pa_rel"))
                b_hv = _as_float(b_row.get("hemi_vae_rel"))
                hv_txt = f" &lt; VAE {b_hv:.4f}" if b_hv is not None else ""
                reason2 = (
                    f"{len(long_runs)} 本が 200k に到達し、有効バンドルを {len(p2_bundles)} 件保存しました"
                    f"（最良 {best_run_p2['pa_arch']} @ {b_st // 1000}k: "
                    f"pa_val_rel={b_pa:.4f}, hemi_pa={b_hm:.4f}{hv_txt}, used=8）。"
                    "150k→200k では軽微なドリフトが見られたため、最良のチェックポイントを保存しています。"
                )
    verdicts.append(
        {
            "id": "H_P2",
            "title": "LSDIR 85k 長期事前学習 (50k→200k)",
            "desc": "<code>50k → 100k → 200k</code> で <code>pa_val_rel</code>・半視野補完・多尺度性能が向上し、有効バンドルを保存",
            "status": st2,
            "reason": reason2,
        }
    )

    # ---- H_P3: Frozen VAE+PA downstream beats S3 0.3698 + faster wall-clock + PC-ALM smoke ----
    seeds_3 = p3_summary.get("seeds_3")
    pcalm_list = p3_summary.get("pcalm_smoke", [])
    pcalm_ok = [
        r
        for r in pcalm_list
        if not r.get("diverged") and r.get("status") in ("completed", "posthoc_ready")
    ]
    pcalm_bad = [r for r in pcalm_list if r.get("diverged")]

    if not p3_runs:
        st3 = "pending"
        reason3 = (
            "Stage P3（<code>pretrain-p3-*</code>）の下流転移 run がまだありません。"
        )
    elif pcalm_bad:
        st3 = "ng"
        reason3 = "5 ノード PC-ALM 互換スモークが発散または失敗しました。"
    elif (
        not seeds_3
        or _as_int(seeds_3.get("count"), 0) < 3
        or _as_float(seeds_3.get("scene_val_rel_mean")) is None
    ):
        done_n = _as_int((seeds_3 or {}).get("count"), 0)
        st3 = "pending"
        reason3 = f"3-seed 検証が未完了です（現在 {done_n}/3 seed）。"
    else:
        sc_m = _as_float(seeds_3.get("scene_val_rel_mean")) or 99.0
        sc_s = _as_float(seeds_3.get("scene_val_rel_std")) or 0.0
        lin_m = _as_float(seeds_3.get("scene_lin_mean"))
        s3_base = float(_S3_BASELINE["scene_val_rel"])
        has_ms = any(
            _as_float((r.get("posthoc") or {}).get("scene_val_rel_r64_R200"))
            is not None
            for r in p3_runs
            if not r.get("diverged")
        )
        if sc_m >= s3_base:
            st3 = "ng"
            reason3 = (
                f"凍結 {seeds_3.get('pa_arch', '')} の 3-seed 平均 scene_val_rel={sc_m:.4f}±{sc_s:.4f} "
                f"が Stage 3 同時学習 ({s3_base:.4f}) を下回れませんでした。"
            )
        elif not pcalm_ok or not has_ms:
            st3 = "pending"
            missing3: list[str] = []
            if not pcalm_ok:
                missing3.append("5 ノード PC-ALM スモーク")
            if not has_ms:
                missing3.append("マルチスケール (r, R) 評価")
            reason3 = (
                f"3-seed 平均は scene_val_rel={sc_m:.4f}±{sc_s:.4f} (&lt; {s3_base:.4f}) ですが、"
                f"{'・'.join(missing3)} が未完了です。"
            )
        else:
            st3 = "ok"
            lin_txt = f", scene_lin={lin_m:.4f}" if lin_m is not None else ""
            spd = _as_float(seeds_3.get("speedup_vs_s3")) or _as_float(
                seeds_3.get("speedup_vs_finetune")
            )
            spd_txt = (
                f"、速度を {spd:.2f}× に高速化しました" if spd is not None else "ました"
            )
            reason3 = (
                f"凍結 {seeds_3.get('pa_arch', '')} の 3-seed 平均は scene_val_rel={sc_m:.4f}±{sc_s:.4f} "
                f"（S3 {s3_base:.4f} 比 {sc_m - s3_base:+.4f}{lin_txt}）となり{spd_txt}。"
                "PC-ALM スモークも通過しています。"
            )
    verdicts.append(
        {
            "id": "H_P3",
            "title": "凍結転移の精度・速度・PC-ALM 互換",
            "desc": "凍結 <code>VAE+PA</code> 3-seed 平均が <code>0.3698</code> を下回り、wall-clock 短縮・多尺度頑健性・<code>PC-ALM</code> 互換を実証",
            "status": st3,
            "reason": reason3,
        }
    )

    return verdicts


def _collect_images(
    runs_dir: Path,
    p0_oracles: JsonDict,
    p0_canary: Sequence[JsonDict],
    p1_runs: Sequence[JsonDict],
    p2_runs: Sequence[JsonDict],
    p3_runs: Sequence[JsonDict],
    p1_w512_id: str | None,
    p1_w768_id: str | None,
) -> dict[str, str]:
    """Collect and base64-encode representative lossless PNGs across P0-P3."""
    images: dict[str, str] = {}

    for o in p0_oracles.get("oracles", []):
        odir_str = str(o.get("dir", ""))
        if not odir_str:
            continue
        odir = Path(odir_str)
        for src_name, kind in (
            ("oracle_scene_recon.png", "scene_recon"),
            ("oracle_scene_lin_recon.png", "scene_lin_recon"),
        ):
            uri = _encode_png_uri(odir / src_name)
            if uri:
                images[f"oracle_{o['id']}_{kind}"] = uri

    def _add_pretrain_imgs(run: JsonDict, prefix: str) -> None:
        rdir_str = str(run.get("dir", ""))
        if not rdir_str:
            return
        rdir = Path(rdir_str)
        for rel, kind in (
            (rdir / "pretrain_eval" / "pretrain_multiscale.png", "pretrain_multiscale"),
            (rdir / "pretrain_eval" / "pretrain_hemifield.png", "pretrain_hemifield"),
            (_resolve_recon_png(rdir, run.get("t_end")), "recon"),
        ):
            uri = _encode_png_uri(rel)
            if uri:
                images[f"{prefix}_{kind}"] = uri

    for c in p0_canary[:1]:
        _add_pretrain_imgs(c, f"canary_{c['id']}")

    # Stage P1: embed representative arms (best 512, best 768, fixed, multi_block)
    p1_reps: list[JsonDict] = []
    seen_p1: set[str] = set()
    for target_id in (p1_w512_id, p1_w768_id):
        if target_id:
            match = next((r for r in p1_runs if r["id"] == target_id), None)
            if match and match["id"] not in seen_p1:
                seen_p1.add(match["id"])
                p1_reps.append(match)
    for pred in (
        lambda r: not r.get("diverged") and not r.get("variable_fovea"),
        lambda r: not r.get("diverged") and r.get("pa_mask_mode") == "multi_block",
    ):
        match = next((r for r in p1_runs if pred(r) and r["id"] not in seen_p1), None)
        if match:
            seen_p1.add(match["id"])
            p1_reps.append(match)
    for r in p1_reps:
        _add_pretrain_imgs(r, f"p1_{r['id']}")

    # Stage P2: embed representative runs (best per architecture, up to 3)
    p2_clean = [r for r in p2_runs if not r.get("diverged")]
    if len(p2_clean) <= 3:
        p2_reps = p2_clean
    else:
        p2_reps = sorted(
            p2_clean,
            key=lambda r: (
                _as_float((r.get("best") or r["last"]).get("pa_val_rel")) or 99.0
            ),
        )[:3]
    for r in p2_reps:
        _add_pretrain_imgs(r, f"p2_{r['id']}")

    for r in p3_runs:
        if r.get("diverged") or int(r.get("seed", 0)) != 0:
            continue
        rdir_str = str(r.get("dir", ""))
        if not rdir_str:
            continue
        rdir = Path(rdir_str)
        for kind in (
            "scene_recon",
            "scene_lin_recon",
            "scene_ctx_recon",
            "glimpse_recon",
        ):
            uri = _encode_png_uri(_resolve_posthoc_png(rdir, r.get("t_end"), kind))
            if uri:
                images[f"p3_{r['id']}_{kind}"] = uri
        recon_uri = _encode_png_uri(_resolve_recon_png(rdir, r.get("t_end")))
        if recon_uri:
            images[f"p3_{r['id']}_recon"] = recon_uri

    return images


def _pick_p1_winner(runs: Sequence[JsonDict], *, pa_width: int) -> str | None:
    candidates = [
        r
        for r in runs
        if not r.get("diverged")
        and r.get("pa_width") == pa_width
        and r.get("last")
        and (_as_float(r["last"].get("used")) or 0.0) >= 7.99
    ]
    if not candidates:
        return None
    best = min(
        candidates,
        key=lambda r: (
            _as_float(r["last"].get("hemi_pa_rel")) or 99.0,
            _as_float(r["last"].get("pa_val_rel")) or 99.0,
        ),
    )
    return str(best["id"])


def _detect_s3_baseline_wall_s(runs_dir: Path) -> float | None:
    s3_dir = runs_dir / "lsdir-s3-v1"
    if not s3_dir.is_dir():
        return None
    walls: list[float] = []
    for d in sorted(s3_dir.iterdir()):
        if not _is_run_dir(d) or "b1" in d.name or "768" in d.name:
            continue
        cfg_p = d / "config.yaml"
        if cfg_p.is_file():
            cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) or {}
            tau_v = _as_float((cfg.get("optim") or {}).get("tau"))
            if tau_v is not None and abs(tau_v - 300_000.0) > 1.0:
                continue
        res = _read_json(d / "result.json")
        if res.get("status") != "completed":
            continue
        status_json = _read_json(d / "status.json")
        prov = _latest_provenance(d)
        timing_rows = _read_jsonl(d / "timing.jsonl")
        timing_res = dict((res.get("final") or {}).get("timing", {}))
        fps = _extract_fps(timing_res, status_json, timing_rows)
        steps = _as_int(res.get("chunks", res.get("steps")), 0)
        w = _extract_wall_s(timing_res, status_json, prov, timing_rows, steps, fps)
        if w is not None and w > 0.0:
            walls.append(w)
    return _round_sig(statistics.mean(walls)) if walls else None


def extract_report_data(
    runs_dir: Path,
    *,
    mujou_sha: str | None = None,
) -> JsonDict:
    """Extract Stage P0-P3 VAE+PA pretraining & transfer metrics from ``runs_dir``."""
    p0_oracles = _load_p0_oracles(runs_dir)
    p0_bench = _load_p0_gpu_bench(runs_dir)
    p0_canary, _ = _collect_stage_runs(
        runs_dir, ("pretrain-p0-canary",), kind="pretrain"
    )
    p1_runs, _ = _collect_stage_runs(
        runs_dir,
        ("pretrain-p1-opt", "pretrain-p1-ablation", "pretrain-p1-768", "pretrain-p1"),
        kind="pretrain",
    )
    p2_runs, p2_extra_bundles = _collect_stage_runs(
        runs_dir, ("pretrain-p2",), kind="pretrain"
    )
    p3_runs, _ = _collect_stage_runs(
        runs_dir,
        (
            "pretrain-p3-w1",
            "pretrain-p3-w1b",
            "pretrain-p3-w2",
            "pretrain-p3-pcalm-smoke",
            "pretrain-p3",
        ),
        kind="downstream",
    )

    p1_runs.sort(
        key=lambda r: (
            int(r.get("pa_width", 0)),
            str(r.get("batch", "")),
            str(r.get("pretrain_optim", "")),
            str(r.get("id", "")),
        )
    )
    p2_runs.sort(
        key=lambda r: (
            int(r.get("pa_width", 0)),
            -int(r.get("steps", 0)),
            str(r.get("id", "")),
        )
    )
    # Drop superseded 0-step pre-bugfix startup failures when a matching run succeeded.
    succeeded_p3_keys = {
        (
            r.get("pa_width"),
            r.get("pa_depth"),
            r.get("freeze_vae_pa"),
            r.get("init_vae_pa_from"),
            r.get("seed"),
        )
        for r in p3_runs
        if not r.get("diverged")
    }
    p3_runs = [
        r
        for r in p3_runs
        if not (
            r.get("status") == "failed"
            and _as_int(r.get("steps"), 0) == 0
            and (
                r.get("pa_width"),
                r.get("pa_depth"),
                r.get("freeze_vae_pa"),
                r.get("init_vae_pa_from"),
                r.get("seed"),
            )
            in succeeded_p3_keys
        )
    ]

    p3_runs.sort(
        key=lambda r: (
            str(r.get("group", "")),
            int(r.get("pa_width", 0)),
            int(r.get("seed", 0)),
            str(r.get("id", "")),
        )
    )

    p1_w512_id = _pick_p1_winner(p1_runs, pa_width=512)
    p1_w768_id = _pick_p1_winner(p1_runs, pa_width=768)

    p2_bundles = _load_extra_bundles(runs_dir, p2_runs)
    for b in p2_extra_bundles:
        if b not in p2_bundles:
            p2_bundles.append(_round_sig(b))

    s3_wall_s = _detect_s3_baseline_wall_s(runs_dir)
    baseline = {**_S3_BASELINE, "wall_s": s3_wall_s}
    p3_summary = _summarize_p3(p3_runs, s3_wall_s)

    verdicts = _compute_verdicts(
        p0_oracles,
        p0_bench,
        p0_canary,
        p1_runs,
        p2_runs,
        p2_bundles,
        p3_runs,
        p3_summary,
    )

    images = _collect_images(
        runs_dir,
        p0_oracles,
        p0_canary,
        p1_runs,
        p2_runs,
        p3_runs,
        p1_w512_id,
        p1_w768_id,
    )

    snaps: list[str] = []
    for r in [
        *(r for r in p3_runs if r.get("group") == "w2_seeds"),
        *p3_runs,
        *p2_runs,
        *p1_runs,
        *p0_canary,
    ]:
        s = str(r.get("snap", "")).strip()
        if s and s not in snaps:
            snaps.append(s)
    snap = snaps[0] if snaps else _PROVENANCE["snap_default"]

    throughput_runs = [
        {
            "id": r["id"],
            "batch": r["batch"],
            "pa_arch": r["pa_arch"],
            "batch_size": r["batch_size"],
            "k_gaze": r["k_gaze"],
            "steps_per_s": _round_sig(r.get("fps"), 4),
            "glimpses_per_s": _round_sig(r.get("glimpses_per_s"), 5),
            "gpu_name": r.get("gpu_name", ""),
        }
        for r in [*p0_canary, *p1_runs, *p2_runs]
        if r.get("glimpses_per_s") is not None
    ]

    return {
        "meta": {
            "branch": _PROVENANCE["branch"],
            "dataset": _PROVENANCE["dataset"],
            "mujou_sha": mujou_sha or _detect_mujou_sha(),
            "snap": snap,
            "fleet": _PROVENANCE["fleet"],
        },
        "p0": {
            "oracles": p0_oracles["oracles"],
            "oracle_vae": p0_oracles["vae"],
            "oracle_pa_raw": p0_oracles["pa_raw"],
            "oracle_pa": p0_oracles["pa"],
            "oracle_gap_internal": p0_oracles["gap_internal"],
            "oracle_gap_valid": p0_oracles["gap_valid"],
            "gpu_bench": _round_sig(p0_bench),
            "throughput_runs": _round_sig(throughput_runs),
            "canary": _round_sig(p0_canary),
        },
        "p1": {
            "runs": _round_sig(p1_runs),
            "winner_512_id": p1_w512_id,
            "winner_768_id": p1_w768_id,
        },
        "p2": {
            "runs": _round_sig(p2_runs),
            "bundles": _round_sig(p2_bundles),
        },
        "p3": {
            "baseline": baseline,
            "runs": _round_sig(p3_runs),
            "summary": p3_summary,
        },
        "verdicts": verdicts,
        "img": images,
    }


_HTML_HEAD = """<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VAE + PA 専用事前学習と下流世界モデル転移実験報告（Stage P0–P3）</title>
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
    --rule: #2b313a; --grid: #232830; --accent: #3987e5;
    --s1: #3987e5; --s2: #eb6834; --s3: #199e70; --s4: #8a7cf0; --s5: #d66aa8; --neutral: #6c7582;
    --good: #4cc24c; --bad: #ec6b6b; --warn: #e0a23a;
    --good-bg: #16301a; --bad-bg: #3a1c1c; --warn-bg: #3a2c12;
    color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --bg: #111418; --panel: #181c22; --ink: #e8ebef; --ink-2: #b3bac5; --ink-3: #8b94a1;
  --rule: #2b313a; --grid: #232830; --accent: #3987e5;
  --s1: #3987e5; --s2: #eb6834; --s3: #199e70; --s4: #8a7cf0; --s5: #d66aa8; --neutral: #6c7582;
  --good: #4cc24c; --bad: #ec6b6b; --warn: #e0a23a;
  --good-bg: #16301a; --bad-bg: #3a1c1c; --warn-bg: #3a2c12;
  color-scheme: dark;
}
* { box-sizing: border-box; }
body {
  background: var(--bg); color: var(--ink);
  font-family: var(--font-body); font-size: 16px; line-height: 1.8;
  padding-left: max(16px, env(safe-area-inset-left, 0px));
  padding-right: max(16px, env(safe-area-inset-right, 0px));
  padding-block: 0 72px; margin: 0;
  -webkit-font-smoothing: antialiased;
}
main { max-width: 64rem; margin: 0 auto; display: flex; flex-direction: column; gap: 52px; }
h1, h2, h3 { font-family: var(--font-display); text-wrap: balance; line-height: 1.35; margin: 0; }
h1 { font-weight: 900; font-size: clamp(1.7rem, 4vw, 2.35rem); letter-spacing: 0.01em; }
h2 { font-weight: 900; font-size: 1.4rem; }
h3 { font-weight: 700; font-size: 1.04rem; }
p { margin: 0; }
code, .mono { font-family: var(--font-mono); font-size: 0.86em; }
code { background: var(--grid); padding: 0.05em 0.35em; border-radius: 3px; }
.num { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
section { display: flex; flex-direction: column; gap: 16px; }
.eyebrow { font-family: var(--font-mono); font-size: 0.76rem; letter-spacing: 0.08em; color: var(--ink-3); text-transform: uppercase; }
.sec-head { display: flex; flex-direction: column; gap: 5px; border-top: 2px solid var(--ink); padding-top: 14px; }
.prose { display: flex; flex-direction: column; gap: 10px; max-width: 50rem; }
.prose ul { margin: 0; padding-left: 1.3em; display: flex; flex-direction: column; gap: 5px; }
.muted { color: var(--ink-2); }
.small { font-size: 0.88rem; }

header.hero { padding-top: 40px; display: flex; flex-direction: column; gap: 14px; }
.hero-top { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }
.theme-btn {
  font: inherit; font-family: var(--font-mono); font-size: 0.78rem;
  background: var(--panel); color: var(--ink-2); border: 1px solid var(--rule);
  border-radius: 999px; padding: 4px 12px; cursor: pointer;
}
.theme-btn:hover { border-color: var(--accent); color: var(--ink); }
.hero .lead { font-size: 1.02rem; max-width: 50rem; color: var(--ink-2); }
.meta { display: flex; flex-wrap: wrap; gap: 6px 20px; font-family: var(--font-mono); font-size: 0.8rem; color: var(--ink-3); }
.meta span b { color: var(--ink-2); font-weight: 500; }
nav.toc { display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 0.9rem; }
nav.toc a { color: var(--accent); text-decoration: none; }
nav.toc a:hover, nav.toc a:focus-visible { text-decoration: underline; }

.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(13rem, 1fr)); gap: 14px; }
.tile { background: var(--panel); border: 1px solid var(--rule); border-radius: 6px; padding: 15px 17px; display: flex; flex-direction: column; gap: 4px; }
.tile .big { font-family: var(--font-mono); font-size: 1.35rem; font-weight: 700; font-variant-numeric: tabular-nums; }
.tile .sub { font-size: 0.82rem; color: var(--ink-2); }

.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(18rem, 1fr)); gap: 14px; }
.card { background: var(--panel); border: 1px solid var(--rule); border-radius: 6px; padding: 14px 16px; display: flex; flex-direction: column; gap: 8px; }
.card-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.card-title { font-weight: 700; font-size: 0.96rem; }

figure { margin: 0; display: flex; flex-direction: column; gap: 10px; min-width: 0; }
figcaption { font-size: 0.85rem; color: var(--ink-2); line-height: 1.65; max-width: 48rem; }
.fig-title { font-weight: 700; font-size: 0.96rem; }
.chart { width: 100%; overflow-x: auto; }
.chart svg { display: block; width: 100%; height: auto; overflow: visible; }
.chart text { font-family: var(--font-mono); fill: var(--ink-2); }
.chart text.lbl { fill: var(--ink-3); font-family: var(--font-body); }
.legend { display: flex; flex-wrap: wrap; gap: 4px 16px; font-size: 0.82rem; color: var(--ink-2); margin-bottom: 4px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.legend svg { width: 22px; height: 10px; flex: none; overflow: visible; }
.duo { display: grid; grid-template-columns: repeat(auto-fit, minmax(19rem, 1fr)); gap: 22px; }
.duo > * { min-width: 0; }

.tablewrap { overflow-x: auto; }
table { border-collapse: collapse; border-top: 1px solid var(--rule); font-size: 0.83rem; width: 100%; }
th, td { text-align: left; padding: 7px 9px; border-bottom: 1px solid var(--rule); vertical-align: top; }
th + th, td + td { border-left: 1px solid var(--rule); }
th { font-weight: 700; color: var(--ink-2); font-size: 0.76rem; }
td.num, th.num { text-align: right; font-family: var(--font-mono); font-variant-numeric: tabular-nums; white-space: nowrap; }
.chip { display: inline-block; font-size: 0.74rem; font-weight: 700; padding: 1px 8px; border-radius: 999px; white-space: nowrap; }
.chip.ok { background: var(--good-bg); color: var(--good); }
.chip.ng { background: var(--bad-bg); color: var(--bad); }
.chip.mid { background: var(--warn-bg); color: var(--warn); }
.chip.pending { background: var(--grid); color: var(--ink-2); }

.recon { display: grid; grid-template-columns: 8.5rem 1fr; gap: 10px; align-items: stretch; }
.recon .rows { display: grid; font-size: 0.78rem; color: var(--ink-2); line-height: 1.35; }
.recon .rows span { display: flex; align-items: center; border-top: 1px solid var(--rule); padding: 4px 0; }
.recon .rows span:first-child { border-top: none; }
.recon .frame { overflow-x: auto; }
.recon img { width: 520px; max-width: 100%; height: auto; display: block; border-radius: 4px; border: 1px solid var(--rule); }
.col-labels { display: grid; grid-template-columns: repeat(4, 1fr); width: 520px; max-width: 100%; gap: 4px; font-size: 0.75rem; color: var(--ink-3); text-align: center; margin-top: 4px; }

.seg { display: flex; flex-wrap: wrap; gap: 6px; }
.seg button { font: inherit; font-size: 0.8rem; background: var(--panel); color: var(--ink-2); border: 1px solid var(--rule); border-radius: 999px; padding: 3px 11px; cursor: pointer; }
.seg button[aria-pressed="true"] { background: var(--accent); border-color: var(--accent); color: #fff; }
.seg button:disabled { opacity: 0.42; cursor: not-allowed; }
.seg button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

.callout { background: var(--panel); border: 1px solid var(--rule); border-left: 4px solid var(--accent); border-radius: 6px; padding: 13px 16px; max-width: 54rem; }
#tip { position: fixed; pointer-events: none; z-index: 20; background: var(--panel); color: var(--ink); border: 1px solid var(--rule); border-radius: 4px; padding: 6px 9px; font-family: var(--font-mono); font-size: 0.74rem; line-height: 1.55; box-shadow: 0 4px 14px rgba(0,0,0,0.12); max-width: 19rem; }
@media (max-width: 560px) {
  .recon { grid-template-columns: 5.5rem 1fr; gap: 6px; }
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
  <h1>VAE + PA 専用事前学習と凍結転移による世界モデル構築（Stage P0–P3）</h1>
  <p class="lead"><code>PatchVAE + PA</code> を世界モデルから切り離し、GPU フル性能化パイプラインと可変中心窩 <code>(r, R)</code> により専用に事前学習します。モデル選択と較正は <code>div2k_train</code>（<code>internal_val</code>）のみで行います。最終的な転移判定にのみ、held-out の <code>DIV2K_valid_HR</code>（100 枚）を使用します。</p>
  <div class="meta">
    <span><b>方針</b> ZERO HEURISTICS + 凍結転移</span>
    <span><b>mujou</b> <span id="m-sha">—</span></span>
    <span><b>snap</b> <span id="m-snap">—</span></span>
    <span><b>データ</b> <span id="m-data">—</span></span>
    <span><b>計算</b> <span id="m-fleet">—</span></span>
  </div>
  <nav class="toc" aria-label="目次">
    <a href="#summary">要約・仮説判定</a>
    <a href="#p0">Stage P0 Oracle・ベンチ</a>
    <a href="#p1">Stage P1 事前学習較正</a>
    <a href="#p2">Stage P2 長期学習・バンドル</a>
    <a href="#p3">Stage P3 下流転移・PC-ALM</a>
    <a href="#qual">PNG ギャラリー</a>
  </nav>
</header>

<section id="summary" aria-labelledby="h-summary">
  <div class="sec-head"><div class="eyebrow">Executive Summary &amp; Hypotheses</div><h2 id="h-summary">全体要約と仮説判定カード（H_P0–H_P3）</h2></div>
  <div class="tiles" id="kpi-tiles"></div>
  <div class="cards" id="verdict-cards"></div>
  <div class="callout small" id="summary-note"></div>
</section>

<section id="p0" aria-labelledby="h-p0">
  <div class="sec-head"><div class="eyebrow">Stage P0 · 2-Way PA-Full Oracle · GPU Bench · Canary</div><h2 id="h-p0">PA-Full 天井の切り分けと RTX 4090 フル性能確認</h2></div>
  <div class="prose">
    <ul>
      <li><b>2 系統 PA-Full Oracle</b>：<code>entry_conv</code> 圧縮後の <code>pa</code> と、圧縮前の生特徴 <code>pa_raw</code>（Dual Ridge を含む）を <code>div2k_train</code> 上で比較します。</li>
      <li><b>GPU フル性能化</b>：Pinned HWC プリフェッチ、<code>K_gaze</code> 一括ワープ、<code>channels_last</code> + <code>torch.compile</code>、<code>fill_uninitialized_memory=False</code> により、RTX 4090 の使用率と <code>glimpses/s</code> を最大限に引き上げます。</li>
      <li><b>Canary 検証</b>：<code>pretrain_vae_pa</code> の完走、全指標の有限性、<code>GIL=off</code> の維持、およびバンドル保存を確認します。</li>
    </ul>
  </div>
  <div class="duo">
    <figure>
      <div class="fig-title">Stage P0 2 系統 Oracle 比較（<code>vae</code> vs <code>pa_raw</code> vs <code>pa</code>）</div>
      <div class="chart" id="c-p0-oracle"></div>
      <figcaption><code>pa</code> と <code>pa_raw</code> の差が <code>entry_conv</code> による空間圧縮での損失を示します。</figcaption>
    </figure>
    <div class="tablewrap"><table id="t-p0-oracle"></table></div>
  </div>
  <div class="callout small" id="p0-oracle-note"></div>
  <div class="tablewrap"><table id="t-p0-bench"></table></div>
  <div class="tablewrap"><table id="t-p0-canary"></table></div>
</section>

<section id="p1" aria-labelledby="h-p1">
  <div class="sec-head"><div class="eyebrow">Stage P1 · Calibration on div2k_train</div><h2 id="h-p1">Optimizer・beta・マスク・中心窩 (r, R) の較正</h2></div>
  <div class="prose">
    <ul>
      <li><b>独立較正</b>：<code>vae_tau</code> / <code>pa_tau</code> とウォームアップを分離し、<code>512×8</code> と <code>768×12</code> の安定性を <code>div2k_train</code> で検証します。</li>
      <li><b>空間半視野補完</b>：可視半視野から対向半視野の <code>VAE@t</code> を予測し、<code>hemi_pa_rel</code> が <code>hemi_vae_rel</code> と <code>hemi_inith_vae_rel</code> を下回るか確認します。</li>
      <li><b>多尺度 (r, R) 汎化</b>：ランダム <code>(r, R)</code> による学習が、固定 <code>(32, 720)</code> での性能を損なわずに 3 尺度へ汎化するかを比較します。</li>
    </ul>
  </div>
  <div class="duo">
    <figure>
      <div class="fig-title">Stage P1 構成別の <code>pa_val_rel</code> と半視野補完 <code>hemi_pa_rel</code></div>
      <div class="chart" id="c-p1-hemi"></div>
      <figcaption>青が <code>pa_val_rel</code>、橙が <code>hemi_pa_rel</code> です（低いほど良好）。</figcaption>
    </figure>
    <figure>
      <div class="fig-title">Stage P1 マルチスケール <code>(r, R)</code> 比較（<code>(64,200) / (32,720) / (12,1200)</code>）</div>
      <div class="chart" id="c-p1-ms"></div>
      <figcaption>ランダム <code>(r, R)</code> と固定 <code>(32, 720)</code> の 3 尺度別 <code>pa_val_rel</code> を示します。</figcaption>
    </figure>
  </div>
  <div class="tablewrap"><table id="t-p1"></table></div>
</section>

<section id="p2" aria-labelledby="h-p2">
  <div class="sec-head"><div class="eyebrow">Stage P2 · Long Pretraining (50k → 100k → 200k)</div><h2 id="h-p2">LSDIR 85k 長期事前学習と NAS バンドル一覧</h2></div>
  <div class="prose">
    <ul>
      <li><b>段階評価</b>：<code>50k → 100k → 200k steps</code> にかけて <code>pa_val_rel</code>、<code>hemi_pa_rel</code>、<code>pa_rank</code> が継続して改善するかを追跡します。</li>
      <li><b>容量比較</b>：<code>512×8</code> と <code>768×12</code> の 3 尺度性能と、保存された NAS バンドルの整合性を確認します。</li>
    </ul>
  </div>
  <div id="p2-body"></div>
</section>

<section id="p3" aria-labelledby="h-p3">
  <div class="sec-head"><div class="eyebrow">Stage P3 · Frozen Downstream Transfer &amp; PC-ALM Smoke</div><h2 id="h-p3">凍結 VAE+PA 下流世界モデル転移と 3-seed・PC-ALM 検証</h2></div>
  <div class="prose">
    <ul>
      <li><b>転移精度</b>：凍結 <code>512×8</code>・凍結 <code>768×12</code>・微調整対照（<code>freeze=False</code>）を Stage 3 同時学習（<code>0.3698</code>）と比較します。</li>
      <li><b>計算効率・互換性</b>：3-seed 平均±SD、wall-clock 時間短縮、マルチスケール <code>(r, R)</code> 評価、5 ノード <code>PC-ALM</code> スモークをまとめて示します。</li>
    </ul>
  </div>
  <div id="p3-body"></div>
</section>

<section id="qual" aria-labelledby="h-qual">
  <div class="sec-head"><div class="eyebrow">Lossless PNG Gallery</div><h2 id="h-qual">等倍ロスレス PNG 画像ギャラリー</h2></div>
  <div class="prose">
    <p>マルチスケール <code>(r, R)</code> グリンプス再構成、半視野補完、<code>recon.png</code> / <code>glimpse_recon.png</code>、下流 <code>scene_recon.png</code> / <code>scene_ctx_recon.png</code> を等倍クロップ（520 px 原寸）で比較します。</p>
  </div>
  <figure>
    <div class="fig-title">腕・画像種別の切替ビューア</div>
    <div class="seg" id="qual-arm" role="group" aria-label="腕選択"></div>
    <div class="seg" id="qual-kind" role="group" aria-label="画像種別">
      <button type="button" data-key="pretrain_multiscale" aria-pressed="true">pretrain_multiscale（多尺度）</button>
      <button type="button" data-key="pretrain_hemifield" aria-pressed="false">pretrain_hemifield（半視野）</button>
      <button type="button" data-key="recon" aria-pressed="false">recon（VAE）</button>
      <button type="button" data-key="glimpse_recon" aria-pressed="false">glimpse_recon（下流中心窩）</button>
      <button type="button" data-key="scene_recon" aria-pressed="false">scene_recon（下流全画面）</button>
      <button type="button" data-key="scene_lin_recon" aria-pressed="false">scene_lin_recon（線形）</button>
      <button type="button" data-key="scene_ctx_recon" aria-pressed="false">scene_ctx_recon（t 推移）</button>
    </div>
    <div class="recon" id="qual-box"></div>
    <figcaption id="qual-cap"></figcaption>
  </figure>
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
const fmtTime = sec => {
  const s = num(sec);
  if (s == null) return '—';
  if (s >= 3600) return (s / 3600).toFixed(2) + ' h';
  if (s >= 60) return (s / 60).toFixed(1) + ' m';
  return s.toFixed(1) + ' s';
};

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
    host.innerHTML = '<div class="muted small">（未計測 / 待機中：系列データが揃うと自動描画します）</div>';
    return;
  }
  if (o.legend) legend(host, o.legend);
  const W = o.width || 660, H = o.height || 245, m = {l: 54, r: 22, t: 22, b: 40};
  const svg = el('svg', {viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': o.aria || ''});
  host.appendChild(svg);
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const ty = v => o.log ? Math.log10(v) : v;
  const tx = x => o.logx ? Math.log2(x) : x;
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
  if (o.ylabel) { const t = el('text', {x: m.l - 46, y: 12, 'font-size': 11, class: 'lbl'}, g); t.textContent = o.ylabel; }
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
    if (s.marker) s.xs.forEach((x, i) => { const v = s.ys[i]; if (v != null) el('circle', {cx: X(x), cy: Y(v), r: 3.5, fill: s.color, stroke: 'var(--panel)', 'stroke-width': 1.4}, plot); });
  }
  const cross = el('line', {y1: m.t, y2: m.t + ih, stroke: 'var(--ink-3)', 'stroke-width': 1, visibility: 'hidden'}, svg);
  const hit = el('rect', {x: m.l, y: m.t, width: iw, height: ih, fill: 'transparent'}, svg);
  const near = (s, x) => { let bi = -1, bd = Infinity; s.xs.forEach((xx, i) => { if (s.ys[i] == null) return; const dd = Math.abs(tx(xx) - tx(x)); if (dd < bd) { bd = dd; bi = i; } }); return bi; };
  hit.addEventListener('pointermove', ev => {
    const r = svg.getBoundingClientRect();
    const px = (ev.clientX - r.left) / r.width * W;
    const tv = x0 + (px - m.l) / iw * spanX;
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

function barChart(host, rows, o) {
  host.innerHTML = '';
  if (!rows || !rows.length) {
    host.innerHTML = '<div class="muted small">（未計測 / 待機中：対象データが揃うと自動描画します）</div>';
    return;
  }
  if (o.legend) legend(host, o.legend);
  const W = o.width || 640, rowH = 32, m = {l: o.left || 165, r: 26, t: 18, b: 30};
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
  for (const rf of (o.refs || [])) {
    el('line', {x1: X(rf.x), x2: X(rf.x), y1: m.t, y2: m.t + ih, stroke: 'var(--ink-3)', 'stroke-width': 1.2, 'stroke-dasharray': '4 3'}, svg);
    if (rf.label) {
      const lt = el('text', {x: X(rf.x) + 4, y: m.t + 10, 'font-size': 10, class: 'lbl'}, svg);
      lt.textContent = rf.label;
    }
  }
  rows.forEach((r, idx) => {
    const cy = m.t + idx * rowH + rowH / 2;
    const lbl = el('text', {x: m.l - 8, y: cy + 4, 'text-anchor': 'end', 'font-size': 10}, svg);
    lbl.textContent = r.label;
    const bars = [
      {val: r.v1, col: r.c1 || 'var(--s1)', name: o.l1, dy: r.v3 != null ? -11 : -9, h: r.v3 != null ? 6.5 : 8},
      {val: r.v2, col: r.c2 || 'var(--s2)', name: o.l2, dy: r.v3 != null ? -3.2 : 1, h: r.v3 != null ? 6.5 : 8},
      {val: r.v3, col: r.c3 || 'var(--s3)', name: o.l3, dy: 4.5, h: 6.5},
    ];
    for (const b of bars) {
      if (b.val == null) continue;
      const rect = el('rect', {x: m.l, y: cy + b.dy, width: Math.max(2, X(b.val) - m.l), height: b.h, rx: 2, fill: b.col}, svg);
      rect.addEventListener('pointerenter', ev => showTip(ev, `${r.label}<br>${b.name}: <b>${fmt(b.val)}</b>`));
      rect.addEventListener('pointerleave', hideTip);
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

// ---- Summary KPI & Hypothesis Verdict Cards ----
{
  const p0 = D.p0 || {}, p1 = D.p1 || {}, p2 = D.p2 || {}, p3 = D.p3 || {};
  const oPa = p0.oracle_pa, oRaw = p0.oracle_pa_raw;
  const maxUtil = (p0.gpu_bench || []).reduce((m, b) => (num(b.gpu_util_pct) != null ? Math.max(m ?? 0, b.gpu_util_pct) : m), null);
  const maxGl = [...(p0.gpu_bench || []), ...(p0.throughput_runs || [])].reduce((m, b) => (num(b.glimpses_per_s) != null ? Math.max(m ?? 0, b.glimpses_per_s) : m), null);
  const p1Clean = (p1.runs || []).filter(r => !r.diverged && r.last);
  const bestP1 = p1Clean.reduce((best, r) => {
    const v = num(r.last.hemi_pa_rel);
    if (v == null) return best;
    return (!best || v < num(best.last.hemi_pa_rel)) ? r : best;
  }, null);
  const p2Long = (p2.runs || []).filter(r => !r.diverged && r.last);
  const bestP2 = p2Long.reduce((best, r) => {
    const v = num((r.best || r.last).pa_val_rel);
    if (v == null) return best;
    return (!best || v < num((best.best || best.last).pa_val_rel)) ? r : best;
  }, null);
  const bestP2Row = bestP2 ? (bestP2.best || bestP2.last) : null;
  const s3Sum = (p3.summary || {}).seeds_3;
  const s3Base = (p3.baseline || {}).scene_val_rel || 0.3698;

  const tiles = [
    `<div class="tile"><div class="eyebrow">Stage P0 · PA-Full / GPU</div><div class="big">${oRaw ? fmt(oRaw.oracle_scene_val_rel_internal ?? oRaw.oracle_scene_val_rel) : '未計測'} / ${oPa ? fmt(oPa.oracle_scene_val_rel_internal ?? oPa.oracle_scene_val_rel) : '未計測'}</div><div class="sub">pa_raw / pa · GPU=${maxUtil != null ? fmt(maxUtil, 1) + '%' : '未計測'} · ${maxGl != null ? fmt(maxGl, 0) + ' gl/s' : '—'}</div></div>`,
    `<div class="tile"><div class="eyebrow">Stage P1 最良 (div2k_train)</div><div class="big">${bestP1 ? fmt(bestP1.last.hemi_pa_rel) : '未計測'}</div><div class="sub">${bestP1 ? `${bestP1.pa_arch} · pa=${fmt(bestP1.last.pa_val_rel)}` : '待機中'}</div></div>`,
    `<div class="tile"><div class="eyebrow">Stage P2 長期事前学習</div><div class="big">${bestP2Row ? fmt(bestP2Row.pa_val_rel) : '待機中'}</div><div class="sub">${bestP2 ? `${bestP2.pa_arch} · best @ ${((bestP2Row.step || bestP2.steps || 0) / 1000).toFixed(0)}k · バンドル ${(p2.bundles || []).length} 件` : 'pretrain-p2 待機中'}</div></div>`,
    `<div class="tile"><div class="eyebrow">Stage P3 転移 3-seed (S3 ${fmt(s3Base)})</div><div class="big">${s3Sum && num(s3Sum.scene_val_rel_mean) != null ? `${fmt(s3Sum.scene_val_rel_mean)}±${fmt(s3Sum.scene_val_rel_std)}` : '待機中'}</div><div class="sub">${s3Sum && s3Sum.speedup_vs_s3 ? `${s3Sum.pa_arch} · ${fmt(s3Sum.speedup_vs_s3, 2)}× 高速` : 'pretrain-p3 待機中'}</div></div>`,
  ];
  document.getElementById('kpi-tiles').innerHTML = tiles.join('');

  const chip = {
    ok: '<span class="chip ok">支持</span>',
    ng: '<span class="chip ng">棄却</span>',
    pending: '<span class="chip pending">待機中 / 未計測</span>',
  };
  document.getElementById('verdict-cards').innerHTML = (D.verdicts || []).map(v =>
    `<div class="card"><div class="card-head"><span class="card-title"><span class="mono">${v.id}</span> · ${v.title}</span>${chip[v.status] || chip.pending}</div><div class="small muted">${v.desc}</div><div class="small">${v.reason}</div></div>`
  ).join('');

  document.getElementById('summary-note').innerHTML =
    `<b>収集状況：</b> P0 Oracle (${(p0.oracles || []).length} 件), GPU ベンチ (${(p0.gpu_bench || []).length} 件), Canary (${(p0.canary || []).length} 本), P1 (${(p1.runs || []).length} 本), P2 (${(p2.runs || []).length} 本), P3 (${(p3.runs || []).length} 本) を読み込みました。`;
}

// ---- Stage P0 ----
{
  const p0 = D.p0 || {};
  const oracles = p0.oracles || [];
  const oTbl = document.getElementById('t-p0-oracle');
  const oNote = document.getElementById('p0-oracle-note');
  if (oracles.length) {
    barChart(document.getElementById('c-p0-oracle'), oracles.map(o => ({
      label: `${o.oracle_mode} (${o.id})`,
      v1: num(o.oracle_scene_val_rel_internal) ?? num(o.oracle_scene_val_rel),
      v2: num(o.oracle_scene_lin_val_rel_internal) ?? num(o.oracle_scene_lin_val_rel),
      c1: o.oracle_mode === 'pa_raw' ? 'var(--s3)' : (o.oracle_mode === 'pa' ? 'var(--s2)' : 'var(--s1)'),
      c2: 'var(--neutral)',
    })), {
      xmin: 0, xmax: 0.50, xticks: [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
      l1: 'SceneDecoder (internal)', l2: 'SceneRidge (線形)',
      legend: [{label: 'SceneDecoder', color: 'var(--s1)'}, {label: 'SceneRidge (線形)', color: 'var(--neutral)'}],
      aria: 'Stage P0 2 系統 Oracle 比較',
    });
    oTbl.innerHTML =
      '<thead><tr><th>Oracle</th><th>mode</th><th>split</th><th class="num">feat_dim</th><th class="num">CNN int</th><th class="num">Lin int</th><th class="num">CNN val</th></tr></thead><tbody>' +
      oracles.map(o => `<tr><td><code>${o.id}</code></td><td><code>${o.oracle_mode}</code></td><td><code>${o.valid_split || 'div2k_train'}</code></td><td class="num">${o.oracle_feat_dim || '—'}</td><td class="num"><b>${fmt(o.oracle_scene_val_rel_internal)}</b></td><td class="num">${fmt(o.oracle_scene_lin_val_rel_internal)}</td><td class="num">${fmt(o.oracle_scene_val_rel)}</td></tr>`).join('') + '</tbody>';
    if (p0.gap_internal != null || p0.gap_valid != null) {
      const gap = p0.gap_internal ?? p0.gap_valid;
      oNote.innerHTML = `<b>2 系統切り分け（<code>pa</code> vs <code>pa_raw</code>）：</b> <code>entry_conv</code> の有無による差分は <code>${gap >= 0 ? '+' : ''}${fmt(gap)}</code> です。`;
    } else {
      oNote.innerHTML = '<b>2 系統切り分け：</b> <code>pa</code> と <code>pa_raw</code> の両方が揃うと <code>entry_conv</code> 差分を自動計算します。';
    }
  } else {
    document.getElementById('c-p0-oracle').innerHTML = '<div class="muted small">（未計測 / 待機中：<code>pretrain-p0-oracle*</code> が揃うと描画します）</div>';
    oTbl.innerHTML = '<thead><tr><th>Oracle (P0)</th><th>状態</th></tr></thead><tbody><tr><td><code>pretrain-p0-oracle</code></td><td><span class="chip pending">未計測 / 待機中</span></td></tr></tbody>';
    oNote.innerHTML = '<b>2 系統 Oracle：</b> <code>pretrain-p0-oracle</code> の結果を待機中です。';
  }

  const benches = p0.gpu_bench || [];
  const tpRuns = p0.throughput_runs || [];
  const bTbl = document.getElementById('t-p0-bench');
  if (benches.length) {
    bTbl.innerHTML =
      '<thead><tr><th>GPU ベンチ</th><th>GPU</th><th class="num">使用率 (%)</th><th class="num">glimpses/s</th><th class="num">steps/s</th><th class="num">B×K</th><th>GIL=off</th><th>備考</th></tr></thead><tbody>' +
      benches.map(b => `<tr><td><code>${b.id}</code></td><td>${b.gpu_name}</td><td class="num"><b>${fmt(b.gpu_util_pct, 1)}</b></td><td class="num">${fmt(b.glimpses_per_s, 1)}</td><td class="num">${fmt(b.steps_per_s, 2)}</td><td class="num">${b.batch_size || '—'}×${b.k_gaze || '—'}</td><td>${b.gil_disabled == null ? '—' : (b.gil_disabled ? '<span class="chip ok">○</span>' : '<span class="chip ng">×</span>')}</td><td class="small">${b.note || ''}</td></tr>`).join('') + '</tbody>';
  } else if (tpRuns.length) {
    bTbl.innerHTML =
      '<thead><tr><th>GPU 実測スループット（ベンチ JSON 未計測）</th><th>GPU</th><th>PA</th><th class="num">glimpses/s</th><th class="num">steps/s</th><th class="num">B×K</th><th>GPU 使用率</th></tr></thead><tbody>' +
      tpRuns.slice(0, 6).map(r => `<tr><td><code>${r.id}</code></td><td>${r.gpu_name || '—'}</td><td><code>${r.pa_arch}</code></td><td class="num"><b>${fmt(r.glimpses_per_s, 1)}</b></td><td class="num">${fmt(r.steps_per_s, 2)}</td><td class="num">${r.batch_size}×${r.k_gaze}</td><td><span class="chip pending">未計測</span></td></tr>`).join('') + '</tbody>';
  } else {
    bTbl.innerHTML = '<thead><tr><th>RTX 4090 GPU ベンチ</th><th>状態</th></tr></thead><tbody><tr><td><code>gpu_bench</code></td><td><span class="chip pending">未計測 / 待機中</span></td></tr></tbody>';
  }

  const canary = p0.canary || [];
  const cTbl = document.getElementById('t-p0-canary');
  if (canary.length) {
    cTbl.innerHTML =
      '<thead><tr><th>Canary run</th><th>状態</th><th class="num">steps</th><th class="num">glimpses/s</th><th class="num">used</th><th class="num">vae_val_rel</th><th class="num">pa_val_rel</th><th class="num">hemi_pa</th><th>バンドル</th><th>GIL=off</th></tr></thead><tbody>' +
      canary.map(c => {
        const m = c.last || {};
        return `<tr><td><code>${c.id}</code></td><td>${c.diverged ? '<span class="chip ng">発散</span>' : `<span class="chip ok">${c.status}</span>`}</td><td class="num">${c.steps || '—'}</td><td class="num">${fmt(c.glimpses_per_s, 1)}</td><td class="num">${fmt(m.used, 1)}</td><td class="num">${fmt(m.vae_val_rel)}</td><td class="num">${fmt(m.pa_val_rel)}</td><td class="num">${fmt(m.hemi_pa_rel)}</td><td>${c.bundle_ok ? '<span class="chip ok">保存済</span>' : '<span class="chip pending">なし</span>'}</td><td>${c.gil_disabled == null ? '—' : (c.gil_disabled ? '<span class="chip ok">○</span>' : '<span class="chip ng">×</span>')}</td></tr>`;
      }).join('') + '</tbody>';
  } else {
    cTbl.innerHTML = '<thead><tr><th>Stage P0 Canary</th><th>状態</th></tr></thead><tbody><tr><td><code>pretrain-p0-canary</code></td><td><span class="chip pending">未計測 / 待機中</span></td></tr></tbody>';
  }
}

// ---- Stage P1 ----
{
  const p1 = D.p1 || {};
  const runs = p1.runs || [];
  const clean = runs.filter(r => !r.diverged && r.last && num(r.last.pa_val_rel) != null);

  if (clean.length) {
    const hemiRows = clean.map(r => ({
      label: r.arm,
      v1: num(r.last.pa_val_rel),
      v2: num(r.last.hemi_pa_rel),
      v3: num(r.last.hemi_vae_rel),
      c1: 'var(--s1)', c2: 'var(--s2)', c3: 'var(--neutral)',
    }));
    barChart(document.getElementById('c-p1-hemi'), hemiRows, {
      xmin: 0.30, xmax: 1.05, xticks: [0.3, 0.45, 0.6, 0.75, 0.9, 1.05], left: 210,
      l1: 'pa_val_rel', l2: 'hemi_pa_rel', l3: 'hemi_vae_rel (対照)',
      legend: [
        {label: 'pa_val_rel', color: 'var(--s1)'},
        {label: 'hemi_pa_rel', color: 'var(--s2)'},
        {label: 'hemi_vae_rel', color: 'var(--neutral)'},
      ],
      aria: 'Stage P1 pa_val_rel と半視野補完比較',
    });

    const msRuns = clean.filter(r => num(r.last.pa_val_rel_r64_R200) != null);
    barChart(document.getElementById('c-p1-ms'), msRuns.map(r => ({
      label: r.arm,
      v1: num(r.last.pa_val_rel_r64_R200),
      v2: num(r.last.pa_val_rel_r32_R720),
      v3: num(r.last.pa_val_rel_r12_R1200),
      c1: 'var(--s3)', c2: 'var(--s1)', c3: 'var(--s4)',
    })), {
      xmin: 0.35, xmax: 1.05, xticks: [0.4, 0.55, 0.7, 0.85, 1.0], left: 210,
      l1: '(64, 200)', l2: '(32, 720)', l3: '(12, 1200)',
      legend: [
        {label: '(64, 200)', color: 'var(--s3)'},
        {label: '(32, 720)', color: 'var(--s1)'},
        {label: '(12, 1200)', color: 'var(--s4)'},
      ],
      aria: 'Stage P1 マルチスケール比較',
    });
  } else {
    document.getElementById('c-p1-hemi').innerHTML = '<div class="muted small">（未計測 / 待機中）</div>';
    document.getElementById('c-p1-ms').innerHTML = '<div class="muted small">（未計測 / 待機中）</div>';
  }

  const tbl = document.getElementById('t-p1');
  if (runs.length) {
    tbl.innerHTML =
      '<thead><tr><th>構成</th><th>PA</th><th>optim</th><th class="num">β</th><th>mask</th><th>(r, R)</th><th class="num">used</th><th class="num">pa_val</th><th class="num">hemi_pa</th><th class="num">hemi_vae</th><th class="num">init-h</th><th class="num">(64,200)</th><th class="num">(32,720)</th><th class="num">(12,1200)</th><th class="num">gl/s</th><th>状態</th></tr></thead><tbody>' +
      runs.map(r => {
        const m = r.last || {};
        const isWin = r.id === p1.winner_512_id || r.id === p1.winner_768_id;
        const st = r.diverged ? '<span class="chip ng">発散</span>' : (isWin ? '<span class="chip ok">勝者</span>' : `<span class="chip mid">${r.status}</span>`);
        const beat = num(m.hemi_pa_rel) != null && num(m.hemi_vae_rel) != null && num(m.hemi_inith_vae_rel) != null && m.hemi_pa_rel < m.hemi_vae_rel && m.hemi_pa_rel < m.hemi_inith_vae_rel;
        return `<tr><td><code>${r.arm}</code></td><td><code>${r.pa_arch}</code></td><td><code>${r.pretrain_optim}</code></td><td class="num">${fmt(r.beta, 1)}</td><td><code>${r.pa_mask_mode}</code></td><td>${r.variable_fovea ? 'random' : 'fixed'}</td><td class="num">${fmt(m.used, 1)}</td><td class="num"><b>${fmt(m.pa_val_rel)}</b></td><td class="num">${beat ? '<b>' : ''}${fmt(m.hemi_pa_rel)}${beat ? '</b>' : ''}</td><td class="num">${fmt(m.hemi_vae_rel)}</td><td class="num">${fmt(m.hemi_inith_vae_rel)}</td><td class="num">${fmt(m.pa_val_rel_r64_R200)}</td><td class="num">${fmt(m.pa_val_rel_r32_R720)}</td><td class="num">${fmt(m.pa_val_rel_r12_R1200)}</td><td class="num">${fmt(r.glimpses_per_s, 0)}</td><td>${st}</td></tr>`;
      }).join('') + '</tbody>';
  } else {
    tbl.innerHTML = '<thead><tr><th>Stage P1</th><th>状態</th></tr></thead><tbody><tr><td><code>pretrain-p1-*</code></td><td><span class="chip pending">未計測 / 待機中</span></td></tr></tbody>';
  }
}

// ---- Stage P2 ----
{
  const p2 = D.p2 || {};
  const runs = p2.runs || [];
  const bundles = p2.bundles || [];
  const host = document.getElementById('p2-body');
  if (!runs.length && !bundles.length) {
    host.innerHTML = '<div class="callout small">現在 <code>pretrain-p2</code> が存在しないため、Stage P2（<code>50k → 100k → 200k</code> 学習曲線、<code>512×8</code> vs <code>768×12</code>、マルチスケール表・NAS バンドル一覧）は待機中です。</div>';
  } else {
    host.innerHTML = `
      <div class="duo">
        <figure><div class="fig-title">Stage P2 学習曲線（<code>pa_val_rel</code> / <code>hemi_pa_rel</code>）</div><div class="chart" id="c-p2-loss"></div><figcaption>実線が <code>pa_val_rel</code>、破線が半視野補完 <code>hemi_pa_rel</code> です。</figcaption></figure>
        <figure><div class="fig-title">Stage P2 表現ランク推移（<code>pa_rank</code>）</div><div class="chart" id="c-p2-rank"></div><figcaption><code>50k → 100k → 200k</code> にかけて有効ランクが維持・上昇するか確認します。</figcaption></figure>
      </div>
      <div class="tablewrap"><table id="t-p2-ms"></table></div>
      <div class="tablewrap"><table id="t-p2-bundles"></table></div>`;

    const pal = ['var(--s1)', 'var(--s2)', 'var(--s3)', 'var(--s4)'];
    const lossSeries = [], lossLegend = [], rankSeries = [], rankLegend = [];
    let maxStep = 200000;
    runs.filter(r => !r.diverged).forEach((r, idx) => {
      const traj = (r.traj || []).filter(pt => num(pt.step) != null);
      if (!traj.length) return;
      const c = pal[idx % pal.length];
      maxStep = Math.max(maxStep, ...traj.map(pt => pt.step));
      lossLegend.push({label: `${r.pa_arch} pa_val`, color: c});
      lossLegend.push({label: `${r.pa_arch} hemi_pa`, color: c, dash: '5 4'});
      lossSeries.push({label: `${r.pa_arch} pa_val`, color: c, xs: traj.map(pt => pt.step), ys: traj.map(pt => pt.pa_val_rel), marker: true});
      lossSeries.push({label: `${r.pa_arch} hemi_pa`, color: c, dash: '5 4', xs: traj.map(pt => pt.step), ys: traj.map(pt => pt.hemi_pa_rel), marker: true});
      rankLegend.push({label: `${r.pa_arch} pa_rank`, color: c});
      rankSeries.push({label: `${r.pa_arch} pa_rank`, color: c, xs: traj.map(pt => pt.step), ys: traj.map(pt => pt.pa_rank), marker: true});
    });
    const xticks = [0, 50000, 100000, 150000, 200000].filter(x => x <= maxStep);
    lineChart(document.getElementById('c-p2-loss'), {
      series: lossSeries, xmin: 0, xmax: maxStep, ymin: 0.25, ymax: 0.85,
      xticks, xfmt: x => x === 0 ? '0' : (x / 1000) + 'k',
      yticks: [0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
      xlabel: '事前学習ステップ数', ylabel: '相対誤差 (div2k_train)',
      legend: lossLegend, aria: 'Stage P2 学習曲線',
    });
    lineChart(document.getElementById('c-p2-rank'), {
      series: rankSeries, xmin: 0, xmax: maxStep, ymin: 0, ymax: 25,
      xticks, xfmt: x => x === 0 ? '0' : (x / 1000) + 'k',
      yticks: [5, 10, 15, 20, 25],
      xlabel: '事前学習ステップ数', ylabel: 'pa_rank',
      legend: rankLegend, aria: 'Stage P2 pa_rank 推移',
    });

    document.getElementById('t-p2-ms').innerHTML =
      '<thead><tr><th>run</th><th>PA / 条件</th><th class="num">used</th><th class="num">50k pa</th><th class="num">100k pa</th><th class="num">best pa (@step)</th><th class="num">200k pa</th><th class="num">hemi_pa (best)</th><th class="num">pa_rank</th><th class="num">(64,200)</th><th class="num">(32,720)</th><th class="num">(12,1200)</th><th>状態</th></tr></thead><tbody>' +
      runs.map(r => {
        const m = r.last || {}, b = r.best || m, ms = r.milestones || {};
        const st = r.diverged ? '<span class="chip ng">発散</span>' : `<span class="chip ok">${r.status}</span>`;
        const bStepTxt = b.step ? `@${Math.round(b.step / 1000)}k` : '';
        return `<tr><td><code>${r.id}</code></td><td><code>${r.pa_arch} ${r.pretrain_optim === 'step_adamw_cosine' ? 'cos' : r.pretrain_optim} β${fmt(r.beta, 1)}</code></td><td class="num">${fmt(m.used, 1)}</td><td class="num">${fmt(ms['50k']?.pa_val_rel)}</td><td class="num">${fmt(ms['100k']?.pa_val_rel)}</td><td class="num"><b>${fmt(b.pa_val_rel)}</b> <span class="muted small">${bStepTxt}</span></td><td class="num">${fmt(ms['200k']?.pa_val_rel ?? m.pa_val_rel)}</td><td class="num">${fmt(b.hemi_pa_rel ?? m.hemi_pa_rel)}</td><td class="num">${fmt(b.pa_rank ?? m.pa_rank, 2)}</td><td class="num">${fmt(b.pa_val_rel_r64_R200 ?? m.pa_val_rel_r64_R200)}</td><td class="num">${fmt(b.pa_val_rel_r32_R720 ?? m.pa_val_rel_r32_R720)}</td><td class="num">${fmt(b.pa_val_rel_r12_R1200 ?? m.pa_val_rel_r12_R1200)}</td><td>${st}</td></tr>`;
      }).join('') + '</tbody>';

    document.getElementById('t-p2-bundles').innerHTML = bundles.length
      ? '<thead><tr><th>NAS バンドル</th><th>PA</th><th>foveation</th><th class="num">step</th><th class="num">pa_val_rel</th><th class="num">seed</th><th>mujou / git</th><th>整合</th></tr></thead><tbody>' +
        bundles.map(b => `<tr><td><code>${b.stem || b.id}</code></td><td><code>${b.pa_arch || '—'}</code></td><td><code>${b.foveation_mode || '—'}</code></td><td class="num">${(b.step || 0).toLocaleString()}</td><td class="num">${fmt(b.pa_val_rel)}</td><td class="num">${b.seed ?? 0}</td><td class="mono small">${b.mujou_sha || '—'} / ${b.git_sha || '—'}</td><td>${b.valid ? '<span class="chip ok">OK</span>' : '<span class="chip pending">要確認</span>'}</td></tr>`).join('') + '</tbody>'
      : '<thead><tr><th>NAS バンドル一覧</th><th>状態</th></tr></thead><tbody><tr><td><code>pretrained_vae_pa.pt</code></td><td><span class="chip pending">未検出</span></td></tr></tbody>';
  }
}

// ---- Stage P3 ----
{
  const p3 = D.p3 || {};
  const runs = p3.runs || [];
  const base = p3.baseline || {};
  const sum = p3.summary || {};
  const host = document.getElementById('p3-body');

  if (!runs.length) {
    host.innerHTML = `<div class="callout small">現在 <code>pretrain-p3-*</code> が存在しないため、Stage P3（凍結 <code>512×8</code> vs <code>768×12</code> vs <code>freeze=False</code> vs Stage 3 同時学習 <code>${fmt(base.scene_val_rel)}</code>、3-seed 統計、wall-clock 比較、5 ノード <code>PC-ALM</code> スモーク）は待機中です。</div>`;
  } else {
    host.innerHTML = `
      <div class="duo">
        <figure><div class="fig-title">下流転移 <code>scene_val_rel</code> 比較（対 S3 同時学習 <code>${fmt(base.scene_val_rel)}</code>）</div><div class="chart" id="c-p3-scene"></div><figcaption>破線は Stage 3 同時学習 3-seed 平均 <code>${fmt(base.scene_val_rel)}</code> を示します。</figcaption></figure>
        <figure><div class="fig-title">下流マルチスケール <code>(r, R)</code> <code>scene_val_rel</code></div><div class="chart" id="c-p3-ms"></div><figcaption>標準 <code>(32, 720)</code> とズーム <code>(64, 200)</code>・広角 <code>(12, 1200)</code> の評価です。</figcaption></figure>
      </div>
      <div class="tablewrap"><table id="t-p3-summary"></table></div>
      <div class="tablewrap"><table id="t-p3-runs"></table></div>
      <div class="tablewrap"><table id="t-p3-ms"></table></div>
      <div class="tablewrap"><table id="t-p3-pcalm"></table></div>`;

    const bpClean = runs.filter(r => !r.diverged && r.group !== 'pcalm_smoke' && r.posthoc);
    barChart(document.getElementById('c-p3-scene'), bpClean.map(r => ({
      label: r.arm,
      v1: num(r.posthoc.scene_val_rel),
      v2: num(r.posthoc.scene_lin_val_rel),
      c1: r.freeze_vae_pa ? 'var(--s3)' : 'var(--s2)',
      c2: 'var(--neutral)',
    })), {
      xmin: 0.15, xmax: 0.55, xticks: [0.2, 0.25, 0.3, 0.37, 0.45, 0.55], left: 175,
      l1: 'scene_val_rel (CNN)', l2: 'scene_lin_val_rel (線形)',
      refs: [{x: base.scene_val_rel || 0.3698, label: 'S3 0.3698'}],
      legend: [
        {label: '凍結 (freeze=True)', color: 'var(--s3)'},
        {label: '微調整 (freeze=False)', color: 'var(--s2)'},
        {label: '線形 Ridge', color: 'var(--neutral)'},
      ],
      aria: 'Stage P3 下流転移比較',
    });

    const msP3 = bpClean.filter(r => num(r.posthoc.scene_val_rel_r64_R200) != null);
    barChart(document.getElementById('c-p3-ms'), msP3.map(r => ({
      label: r.arm,
      v1: num(r.posthoc.scene_val_rel_r64_R200),
      v2: num(r.posthoc.scene_val_rel_r32_R720),
      v3: num(r.posthoc.scene_val_rel_r12_R1200),
      c1: 'var(--s3)', c2: 'var(--s1)', c3: 'var(--s4)',
    })), {
      xmin: 0.15, xmax: 0.60, xticks: [0.2, 0.3, 0.4, 0.5, 0.6], left: 175,
      l1: '(64, 200)', l2: '(32, 720)', l3: '(12, 1200)',
      legend: [{label: '(64, 200)', color: 'var(--s3)'}, {label: '(32, 720)', color: 'var(--s1)'}, {label: '(12, 1200)', color: 'var(--s4)'}],
      aria: 'Stage P3 下流マルチスケール評価',
    });

    const sumRows = [
      {label: base.label || 'Stage 3 同時学習', n: 3, sc: base.scene_val_rel, sd: base.scene_val_rel_std, lin: base.scene_lin_val_rel, wm: base.wm_rank, wall: base.wall_s},
    ];
    for (const [key, lbl] of [
      ['frozen_768', '凍結 768×12 β=1.0（3-seed 最良）'],
      ['frozen_512', '凍結 512×8 β=0.5'],
      ['frozen_512_alt', '凍結 512×8 β=1.0'],
      ['finetune', '微調整 (freeze=False)'],
    ]) {
      const g = sum[key];
      if (!g) continue;
      sumRows.push({label: lbl, n: g.count, sc: g.scene_val_rel_mean, sd: g.scene_val_rel_std, lin: g.scene_lin_mean, wm: g.wm_rank_mean, wall: g.wall_s_mean});
    }
    document.getElementById('t-p3-summary').innerHTML =
      '<thead><tr><th>比較グループ</th><th class="num">N</th><th class="num">scene_val_rel (平均±SD)</th><th class="num">scene_lin</th><th class="num">wm_rank</th><th class="num">wall-clock</th></tr></thead><tbody>' +
      sumRows.map(r => `<tr><td><b>${r.label}</b></td><td class="num">${r.n}</td><td class="num"><b>${fmt(r.sc)}</b>${r.sd != null ? ` ± ${fmt(r.sd)}` : ''}</td><td class="num">${fmt(r.lin)}</td><td class="num">${fmt(r.wm, 2)}</td><td class="num">${fmtTime(r.wall)}</td></tr>`).join('') + '</tbody>';

    document.getElementById('t-p3-runs').innerHTML =
      '<thead><tr><th>arm</th><th>group</th><th>PA</th><th>freeze</th><th class="num">seed</th><th class="num">val_rel</th><th class="num">scene_val</th><th class="num">scene_lin</th><th class="num">scene_int</th><th class="num">wm_rank</th><th class="num">wall</th><th class="num">fps</th><th>状態</th></tr></thead><tbody>' +
      runs.filter(r => r.group !== 'pcalm_smoke').map(r => {
        const ph = r.posthoc || {};
        const st = r.diverged ? '<span class="chip ng">発散</span>' : `<span class="chip ok">${r.status}</span>`;
        return `<tr><td><code>${r.arm}</code></td><td><code>${r.group}</code></td><td><code>${r.pa_arch}</code></td><td>${r.freeze_vae_pa ? 'true' : 'false'}</td><td class="num">${r.seed}</td><td class="num">${fmt(ph.val_rel)}</td><td class="num"><b>${fmt(ph.scene_val_rel)}</b></td><td class="num">${fmt(ph.scene_lin_val_rel)}</td><td class="num">${fmt(ph.scene_val_rel_internal)}</td><td class="num">${fmt(ph.wm_rank, 2)}</td><td class="num">${fmtTime(r.wall_s)}</td><td class="num">${fmt(r.fps, 2)}</td><td>${st}</td></tr>`;
      }).join('') + '</tbody>';

    document.getElementById('t-p3-ms').innerHTML = msP3.length
      ? '<thead><tr><th>arm (多尺度評価)</th><th class="num">(64,200) val</th><th class="num">(64,200) scene</th><th class="num">(32,720) val</th><th class="num">(32,720) scene</th><th class="num">(12,1200) val</th><th class="num">(12,1200) scene</th></tr></thead><tbody>' +
        msP3.map(r => {
          const ph = r.posthoc || {};
          return `<tr><td><code>${r.arm}</code></td><td class="num">${fmt(ph.val_rel_r64_R200)}</td><td class="num"><b>${fmt(ph.scene_val_rel_r64_R200)}</b></td><td class="num">${fmt(ph.val_rel_r32_R720)}</td><td class="num"><b>${fmt(ph.scene_val_rel_r32_R720)}</b></td><td class="num">${fmt(ph.val_rel_r12_R1200)}</td><td class="num"><b>${fmt(ph.scene_val_rel_r12_R1200)}</b></td></tr>`;
        }).join('') + '</tbody>'
      : '<thead><tr><th>マルチスケール (r, R) 下流評価</th><th>状態</th></tr></thead><tbody><tr><td><code>(64,200)/(32,720)/(12,1200)</code></td><td><span class="chip pending">未計測 / 待機中</span></td></tr></tbody>';

    const pcRuns = sum.pcalm_smoke || [];
    document.getElementById('t-p3-pcalm').innerHTML = pcRuns.length
      ? '<thead><tr><th>5 ノード PC-ALM スモーク</th><th>learner</th><th>freeze</th><th class="num">steps</th><th class="num">t_end</th><th class="num">val_rel</th><th class="num">wm_rank</th><th>GIL=off</th><th>状態</th></tr></thead><tbody>' +
        pcRuns.map(r => {
          const ph = (r.posthoc && Object.keys(r.posthoc).length) ? r.posthoc : (r.last || {});
          const st = r.diverged ? '<span class="chip ng">発散/失敗</span>' : `<span class="chip ok">${r.status}</span>`;
          return `<tr><td><code>${r.id}</code></td><td><code>${r.learner}</code></td><td>${r.freeze_vae_pa ? 'true' : 'false'}</td><td class="num">${r.steps || '—'}</td><td class="num">${fmt(r.t_end, 1)}</td><td class="num">${fmt(ph.val_rel)}</td><td class="num">${fmt(ph.wm_rank, 2)}</td><td>${r.gil_disabled == null ? '—' : (r.gil_disabled ? '<span class="chip ok">○</span>' : '<span class="chip ng">×</span>')}</td><td>${st}</td></tr>`;
        }).join('') + '</tbody>'
      : '<thead><tr><th>5 ノード PC-ALM 互換スモーク</th><th>状態</th></tr></thead><tbody><tr><td><code>pretrain-p3-pcalm-smoke</code></td><td><span class="chip pending">未計測 / 待機中</span></td></tr></tbody>';
  }
}

// ---- Qualitative Lossless PNG Gallery ----
{
  const imgs = D.img || {};
  const allKinds = ['pretrain_multiscale', 'pretrain_hemifield', 'recon', 'glimpse_recon', 'scene_recon', 'scene_lin_recon', 'scene_ctx_recon'];
  const candidates = [];
  for (const o of ((D.p0 || {}).oracles || [])) candidates.push([`oracle_${o.id}`, `P0 ${o.id}`]);
  for (const c of ((D.p0 || {}).canary || [])) candidates.push([`canary_${c.id}`, `P0 Canary`]);
  for (const r of ((D.p1 || {}).runs || [])) candidates.push([`p1_${r.id}`, `P1 ${r.arm}`]);
  for (const r of ((D.p2 || {}).runs || [])) candidates.push([`p2_${r.id}`, `P2 ${r.pa_arch} (${(r.steps || 0) / 1000}k)`]);
  for (const r of ((D.p3 || {}).runs || [])) candidates.push([`p3_${r.id}`, `P3 ${r.arm}`]);

  const hasAny = prefix => allKinds.some(k => !!imgs[`${prefix}_${k}`]);
  const armButtons = candidates.filter(([k]) => hasAny(k));
  const armHost = document.getElementById('qual-arm');
  const kindHost = document.getElementById('qual-kind');
  const box = document.getElementById('qual-box'), cap = document.getElementById('qual-cap');

  if (!armButtons.length) {
    armHost.innerHTML = '';
    box.innerHTML = '<div class="muted small">（埋め込み可能な PNG はまだありません）</div>';
    cap.textContent = '';
  } else {
    let curArm = armButtons[0][0], curKind = 'pretrain_multiscale';
    armHost.innerHTML = armButtons.map(([k, lbl]) =>
      `<button type="button" data-key="${k}" aria-pressed="${k === curArm}">${lbl}</button>`
    ).join('');
    const rowLabelsMap = {
      pretrain_multiscale: ['(64,200) 本物', '(64,200) VAE', '(32,720) 本物', '(32,720) VAE', '(12,1200) 本物', '(12,1200) VAE'],
      pretrain_hemifield: ['本物 o_t', 'VAE@t', '左半視野マスク', 'PA 補完'],
      recon: ['本物 o_t', 'VAE 再構成'],
      glimpse_recon: ['本物 o_t', 'Stage 1 VAE', 'Stage 2 PA'],
      scene_recon: ['本物 (全体)', 'SceneDecoder'],
      scene_lin_recon: ['本物 (全体)', 'SceneRidge (線形)'],
      scene_ctx_recon: ['本物', 't=1', 't=2', 't=4', 't=8', 't=16', 't=32', 't=64'],
    };
    const syncKindButtons = () => {
      if (!imgs[`${curArm}_${curKind}`]) {
        curKind = allKinds.find(k => !!imgs[`${curArm}_${k}`]) || allKinds[0];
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
      setRecon(box, `${curArm}_${curKind}`, rowLabelsMap[curKind] || ['本物', '復元'], ['列 1', '列 4', '列 5', '列 7']);
      cap.textContent = `${curArm} · ${curKind}`;
    };
    segment(armHost, k => { curArm = k; drawQual(); });
    segment(kindHost, k => { curKind = k; drawQual(); });
    drawQual();
  }
}
})();
</script>
</body>
</html>
"""


def render_report_html(data: JsonDict) -> str:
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
    """Extract Stage P0-P3 metrics from ``runs_dir`` and write standalone HTML."""
    data = extract_report_data(runs_dir, mujou_sha=mujou_sha)
    html = render_report_html(data)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for building ``exp/saccade/report-vae-pa-pretrain.html``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("runs"),
        help="Root runs directory containing pretrain-p* batches or JSON summaries.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("exp/saccade/report-vae-pa-pretrain.html"),
        help="Output HTML file path.",
    )
    args = parser.parse_args(argv)
    out = build_report(args.runs_dir, args.out)
    print(f"Wrote {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
