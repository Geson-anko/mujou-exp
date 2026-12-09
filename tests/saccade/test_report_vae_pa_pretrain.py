"""Tests for ``exp.saccade.report.build_vae_pa_pretrain`` using synthetic runs."""

import ast
import base64
import io
import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml
from PIL import Image

from exp.saccade.report.build_vae_pa_pretrain import (
    build_report,
    extract_report_data,
    main,
    render_report_html,
)


def _write_png(
    path: Path, *, width: int, height: int, color: tuple[int, int, int]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (width, height), color).save(path)


def _write_fake_pretrain_run(
    run_dir: Path,
    *,
    pa_width: int = 512,
    pa_depth: int = 8,
    pretrain_optim: str = "adamw",
    vae_tau: float = 38400.0,
    pa_tau: float = 76800.0,
    beta: float = 1.0,
    pa_mask_mode: str = "single",
    variable_fovea: bool = True,
    steps_list: list[int] | None = None,
    pa_vals: list[float] | None = None,
    hemi_pa_vals: list[float] | None = None,
    hemi_vae: float = 0.75,
    hemi_inith: float = 0.76,
    used: float = 8.0,
    pa_rank: float = 12.5,
    fps: float = 5.0,
    diverged: bool = False,
    gil_enabled: bool = False,
    with_bundle: bool = True,
    with_pngs: bool = False,
    wide_png: bool = False,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    s_list = steps_list or [1000]
    p_vals = pa_vals or [0.50]
    h_vals = hemi_pa_vals or [0.71]
    batch_size = 64
    k_gaze = 8
    advance_dt = batch_size * k_gaze * 0.1
    t_end = s_list[-1] * advance_dt

    cfg: dict[str, Any] = {
        "name": "saccade/pretrain_vae_pa",
        "program": "pretrain_vae_pa",
        "seed": 0,
        "time": {"frame": 0.1},
        "data": {
            "source": "lsdir",
            "lsdir": {"train_split": "train", "valid_split": "div2k_train"},
            "batch_size": batch_size,
            "pretrain_k_gaze": k_gaze,
            "pretrain_variable_fovea": variable_fovea,
            "pa_mask_mode": pa_mask_mode,
        },
        "model": {
            "learner": "bp",
            "beta": beta,
            "pa_width": pa_width,
            "pa_heads": max(1, pa_width // 64),
            "pa_depth": pa_depth,
            "vae_channels": 8,
        },
        "optim": {
            "kind": "adamw",
            "pretrain_optim": pretrain_optim,
            "vae_tau": vae_tau,
            "pa_tau": pa_tau,
            "vae_warmup_s": 51200.0,
            "pa_warmup_s": 76800.0,
        },
        "measure": {"duration": t_end},
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (run_dir / "CODE.json").write_text(
        json.dumps({"snap": "abcdef123456", "mujou_base": "2590bc13b5e6"}),
        encoding="utf-8",
    )
    prov_dir = run_dir / "provenance"
    prov_dir.mkdir(exist_ok=True)
    (prov_dir / "attempt-1.json").write_text(
        json.dumps(
            {
                "started": "2026-12-08T10:00:00+00:00",
                "gpu": "NVIDIA GeForce RTX 4090",
                "gil_enabled": gil_enabled,
            }
        ),
        encoding="utf-8",
    )

    eval_rows: list[dict[str, Any]] = []
    for idx, (st, pv, hv) in enumerate(zip(s_list, p_vals, h_vals, strict=True)):
        ms_bias = 0.01 if variable_fovea else 0.06
        row = {
            "t": st * advance_dt,
            "step": st,
            "split": "val",
            "pa_val_rel": 999.0 if diverged else pv,
            "vae_val_rel": 0.05,
            "pa_rank": pa_rank + idx * 0.5,
            "used": used,
            "log_sigma": -1.8,
            "hemi_pa_rel": 999.0 if diverged else hv,
            "hemi_vae_rel": hemi_vae,
            "hemi_inith_vae_rel": hemi_inith,
            "vae_val_rel_r64_R200": 0.04,
            "pa_val_rel_r64_R200": pv - 0.02 + ms_bias,
            "pa_rank_r64_R200": pa_rank + idx * 0.4,
            "vae_val_rel_r32_R720": 0.05,
            "pa_val_rel_r32_R720": pv,
            "pa_rank_r32_R720": pa_rank + idx * 0.5,
            "vae_val_rel_r12_R1200": 0.06,
            "pa_val_rel_r12_R1200": pv + 0.01 + ms_bias,
            "pa_rank_r12_R1200": pa_rank + idx * 0.45,
        }
        eval_rows.append(row)

    (run_dir / "evals.jsonl").write_text(
        "\n".join(json.dumps(r) for r in eval_rows) + "\n",
        encoding="utf-8",
    )
    (run_dir / "timing.jsonl").write_text(
        json.dumps(
            {"wall": "2026-12-08T10:05:00+00:00", "unit": s_list[-1], "fps": fps}
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "status.json").write_text(
        json.dumps(
            {
                "state": "diverged" if diverged else "completed",
                "frame": s_list[-1],
                "t": t_end,
                "fps": fps,
                "wall": "2026-12-08T10:10:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "result.json").write_text(
        json.dumps(
            {
                "status": "diverged" if diverged else "completed",
                "t_end": t_end,
                "steps": s_list[-1],
                "final": {
                    "val": eval_rows[-1],
                    "pretrain_eval": eval_rows[-1],
                    "timing": {"fps": fps},
                },
            }
        ),
        encoding="utf-8",
    )
    if with_bundle and not diverged:
        meta = {
            "format_version": 1,
            "pa_dim": pa_width,
            "pa_depth": pa_depth,
            "pa_heads": max(1, pa_width // 64),
            "foveation_mode": "random_r_R" if variable_fovea else "fixed",
            "r_bounds": [8.0, 64.0] if variable_fovea else [32.0, 32.0],
            "R_bounds": [160.0, 1440.0] if variable_fovea else [720.0, 720.0],
            "frame": s_list[-1],
            "t": t_end,
            "seed": 0,
            "pa_val_rel": p_vals[-1],
            "mujou_sha": "2590bc13b5e6",
            "git_sha": "abcdef123456",
        }
        (run_dir / "pretrained_vae_pa.pt").write_bytes(b"pt")
        (run_dir / "pretrained_vae_pa.meta.json").write_text(
            json.dumps(meta), encoding="utf-8"
        )
    if with_pngs and not diverged:
        w = 1040 if wide_png else 32
        _write_png(
            run_dir / "pretrain_eval" / "pretrain_multiscale.png",
            width=w,
            height=780 if wide_png else 24,
            color=(20, 90, 160),
        )
        _write_png(
            run_dir / "pretrain_eval" / "pretrain_hemifield.png",
            width=w,
            height=520 if wide_png else 16,
            color=(40, 140, 90),
        )
        _write_png(
            run_dir / "viz" / f"{t_end:.1f}" / "recon.png",
            width=w,
            height=260 if wide_png else 12,
            color=(140, 80, 40),
        )


def _write_fake_downstream_run(
    run_dir: Path,
    *,
    learner: str = "bp",
    pa_width: int = 512,
    pa_depth: int = 8,
    freeze_vae_pa: bool = True,
    seed: int = 0,
    batch_size: int = 16,
    scene_val_rel: float = 0.29,
    scene_lin_val_rel: float = 0.31,
    scene_val_rel_internal: float = 0.32,
    val_rel: float = 0.48,
    wm_rank: float = 64.0,
    fps: float = 12.0,
    wall_s: float = 1200.0,
    diverged: bool = False,
    with_multiscale: bool = True,
    with_pngs: bool = False,
    wide_png: bool = False,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    duration = 19200.0 if learner == "pc-alm" else 3072000.0
    chunks = 300 if learner == "pc-alm" else 30000
    cfg: dict[str, Any] = {
        "name": f"saccade/p3-{pa_width}x{pa_depth}-s{seed}",
        "program": "saccade",
        "seed": seed,
        "time": {"frame": 0.1},
        "data": {
            "source": "lsdir",
            "lsdir": {"train_split": "train", "valid_split": "valid"},
            "policy": "r2",
            "static_steps": 64,
            "chunk_size": 64,
            "batch_size": batch_size,
        },
        "model": {
            "learner": learner,
            "backbone": "mingru",
            "use_pa": True,
            "freeze_vae_pa": freeze_vae_pa,
            "pa_width": pa_width,
            "pa_depth": pa_depth,
            "d_belief": 2048,
            "wm_layers": 8,
        },
        "optim": {"kind": "adamw", "tau": 300000.0},
        "measure": {"duration": duration},
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (run_dir / "CODE.json").write_text(
        json.dumps({"snap": "abcdef123456", "mujou_base": "2590bc13b5e6"}),
        encoding="utf-8",
    )
    prov_dir = run_dir / "provenance"
    prov_dir.mkdir(exist_ok=True)
    (prov_dir / "attempt-1.json").write_text(
        json.dumps({"started": "2026-12-08T12:00:00+00:00", "gil_enabled": False}),
        encoding="utf-8",
    )

    ph_row: dict[str, Any] = {
        "t": duration,
        "val_rel": 999.0 if diverged else val_rel,
        "ref_fixed_val_rel": val_rel + 0.04,
        "pa_rank": 18.0,
        "wm_rank": 1.0 if diverged else wm_rank,
        "scene_val_rel": 999.0 if diverged else scene_val_rel,
        "scene_lin_val_rel": 999.0 if diverged else scene_lin_val_rel,
        "scene_val_rel_internal": 999.0 if diverged else scene_val_rel_internal,
        "glimpse_val_rel": 0.05,
    }
    if with_multiscale:
        ph_row.update(
            {
                "val_rel_r64_R200": val_rel - 0.02,
                "scene_val_rel_r64_R200": scene_val_rel - 0.01,
                "scene_lin_val_rel_r64_R200": scene_lin_val_rel - 0.01,
                "val_rel_r32_R720": val_rel,
                "scene_val_rel_r32_R720": scene_val_rel,
                "scene_lin_val_rel_r32_R720": scene_lin_val_rel,
                "val_rel_r12_R1200": val_rel + 0.02,
                "scene_val_rel_r12_R1200": scene_val_rel + 0.015,
                "scene_lin_val_rel_r12_R1200": scene_lin_val_rel + 0.015,
            }
        )
    (run_dir / "evals.jsonl").write_text(json.dumps(ph_row) + "\n", encoding="utf-8")
    if learner != "pc-alm":
        (run_dir / "posthoc").mkdir(exist_ok=True)
        (run_dir / "posthoc" / "evals.jsonl").write_text(
            json.dumps(ph_row) + "\n", encoding="utf-8"
        )
    (run_dir / "result.json").write_text(
        json.dumps(
            {
                "status": "failed" if diverged else "completed",
                "t_end": duration,
                "chunks": chunks,
                "final": {
                    "val": ph_row,
                    "timing": {"fps": fps, "wall_s": wall_s},
                },
            }
        ),
        encoding="utf-8",
    )
    if with_pngs and not diverged:
        w = 1040 if wide_png else 32
        ph_t = run_dir / "posthoc" / f"{duration:.1f}"
        _write_png(
            ph_t / "scene_recon.png",
            width=w,
            height=260 if wide_png else 16,
            color=(30, 80, 120),
        )
        _write_png(
            ph_t / "scene_lin_recon.png",
            width=w,
            height=260 if wide_png else 16,
            color=(80, 120, 30),
        )
        _write_png(
            ph_t / "scene_ctx_recon.png",
            width=w,
            height=1040 if wide_png else 24,
            color=(120, 40, 100),
        )
        _write_png(
            ph_t / "glimpse_recon.png",
            width=w,
            height=390 if wide_png else 20,
            color=(120, 90, 40),
        )


def _make_synthetic_runs(
    root: Path,
    *,
    include_p2: bool = True,
    include_p3: bool = True,
    gpu_util: float = 92.5,
) -> Path:
    runs = root / "runs"
    runs.mkdir(parents=True)

    # Stage P0: 2-way Oracle + VAE
    o_root = runs / "pretrain-p0-oracle"
    for mode, dim, sc_int, sc_lin_int in (
        ("vae", 2048, 0.128, 0.109),
        ("pa_raw", 32768, 0.215, 0.192),
        ("pa", 2048, 0.312, 0.258),
    ):
        odir = o_root / mode
        odir.mkdir(parents=True)
        (odir / "oracle_summary.json").write_text(
            json.dumps(
                {
                    "oracle_mode": mode,
                    "oracle_feat_dim": dim,
                    "oracle_n_train": 12000,
                    "oracle_n_eval": 100,
                    "oracle_scene_val_rel": sc_int + 0.01,
                    "oracle_scene_lin_val_rel": sc_lin_int + 0.01,
                    "oracle_scene_val_rel_internal": sc_int,
                    "oracle_scene_lin_val_rel_internal": sc_lin_int,
                    "valid_split": "div2k_train",
                }
            ),
            encoding="utf-8",
        )
        _write_png(
            odir / "oracle_scene_recon.png", width=32, height=16, color=(30, 50, 80)
        )

    # Stage P0: RTX 4090 GPU bench
    (runs / "pretrain-p0-bench.json").write_text(
        json.dumps(
            {
                "id": "rtx4090_b64_k8",
                "gpu_name": "NVIDIA GeForce RTX 4090",
                "gpu_util_pct": gpu_util,
                "steps_per_s": 8.05,
                "glimpses_per_s": 4121.6,
                "batch_size": 64,
                "k_gaze": 8,
                "vram_gb": 11.4,
                "gil_disabled": True,
            }
        ),
        encoding="utf-8",
    )

    # Stage P0: Canary
    _write_fake_pretrain_run(
        runs / "pretrain-p0-canary" / "canary-s0",
        steps_list=[1000],
        pa_vals=[0.59],
        hemi_pa_vals=[0.64],
        hemi_vae=0.654,
        hemi_inith=0.656,
        fps=7.5,
        with_pngs=True,
        wide_png=True,
    )

    # Stage P1: opt, ablation, 768
    _write_fake_pretrain_run(
        runs / "pretrain-p1-opt" / "p1-512-adamw",
        pa_width=512,
        pa_depth=8,
        pretrain_optim="adamw",
        pa_vals=[0.49],
        hemi_pa_vals=[0.71],
        hemi_vae=0.75,
        hemi_inith=0.76,
    )
    _write_fake_pretrain_run(
        runs / "pretrain-p1-opt" / "p1-512-cos",
        pa_width=512,
        pa_depth=8,
        pretrain_optim="step_adamw_cosine",
        pa_vals=[0.50],
        hemi_pa_vals=[0.72],
        hemi_vae=0.75,
        hemi_inith=0.76,
    )
    _write_fake_pretrain_run(
        runs / "pretrain-p1-ablation" / "p1-512-fixed",
        pa_width=512,
        pa_depth=8,
        variable_fovea=False,
        pa_vals=[0.485],
        hemi_pa_vals=[0.725],
        hemi_vae=0.75,
        hemi_inith=0.76,
        with_pngs=True,
    )
    _write_fake_pretrain_run(
        runs / "pretrain-p1-ablation" / "p1-512-mb",
        pa_width=512,
        pa_depth=8,
        beta=0.5,
        pa_mask_mode="multi_block",
        variable_fovea=True,
        pa_vals=[0.43],
        hemi_pa_vals=[0.70],
        hemi_vae=0.745,
        hemi_inith=0.755,
        with_pngs=True,
    )
    _write_fake_pretrain_run(
        runs / "pretrain-p1-768" / "p1-768-adamw",
        pa_width=768,
        pa_depth=12,
        pretrain_optim="adamw",
        pa_vals=[0.48],
        hemi_pa_vals=[0.695],
        hemi_vae=0.75,
        hemi_inith=0.76,
        with_pngs=True,
    )

    if include_p2:
        _write_fake_pretrain_run(
            runs / "pretrain-p2" / "p2-512x8-200k",
            pa_width=512,
            pa_depth=8,
            steps_list=[50000, 100000, 200000],
            pa_vals=[0.44, 0.40, 0.37],
            hemi_pa_vals=[0.69, 0.65, 0.61],
            pa_rank=14.0,
            with_pngs=True,
            wide_png=True,
        )
        _write_fake_pretrain_run(
            runs / "pretrain-p2" / "p2-768x12-200k",
            pa_width=768,
            pa_depth=12,
            steps_list=[50000, 100000, 200000],
            pa_vals=[0.43, 0.38, 0.34],
            hemi_pa_vals=[0.68, 0.63, 0.58],
            pa_rank=16.5,
            with_pngs=True,
        )

    if include_p3:
        _write_fake_downstream_run(
            runs / "lsdir-s3-v1" / "s3-base-s0",
            pa_width=512,
            pa_depth=8,
            freeze_vae_pa=False,
            scene_val_rel=0.3698,
            wall_s=3600.0,
            fps=8.33,
        )
        _write_fake_downstream_run(
            runs / "pretrain-p3-w1" / "p3-w1-512-frozen",
            pa_width=512,
            pa_depth=8,
            freeze_vae_pa=True,
            scene_val_rel=0.312,
            wall_s=1800.0,
            with_pngs=True,
        )
        _write_fake_downstream_run(
            runs / "pretrain-p3-w1" / "p3-w1-768-frozen",
            pa_width=768,
            pa_depth=12,
            freeze_vae_pa=True,
            scene_val_rel=0.295,
            wall_s=2000.0,
            with_pngs=True,
        )
        _write_fake_downstream_run(
            runs / "pretrain-p3-w1" / "p3-w1-768-finetune",
            pa_width=768,
            pa_depth=12,
            freeze_vae_pa=False,
            scene_val_rel=0.320,
            wall_s=3500.0,
        )
        for seed in (0, 1, 2):
            _write_fake_downstream_run(
                runs / "pretrain-p3-w2" / f"p3-w2-768-s{seed}",
                pa_width=768,
                pa_depth=12,
                freeze_vae_pa=True,
                seed=seed,
                scene_val_rel=0.291 + 0.003 * seed,
                scene_lin_val_rel=0.312 + 0.002 * seed,
                wall_s=1950.0 + 10.0 * seed,
                with_pngs=(seed == 0),
                wide_png=(seed == 0),
            )
        _write_fake_downstream_run(
            runs / "pretrain-p3-pcalm-smoke" / "p3-pcalm-s0",
            learner="pc-alm",
            pa_width=768,
            pa_depth=12,
            freeze_vae_pa=True,
            batch_size=1,
            scene_val_rel=0.52,
            wm_rank=18.0,
            wall_s=120.0,
            with_multiscale=False,
        )
    return runs


class TestReportVaePaPretrain:
    def test_full_synthetic_roundtrip_and_png_crop(self, tmp_path: Path) -> None:
        runs = _make_synthetic_runs(tmp_path)
        out = tmp_path / "report-vae-pa-pretrain.html"

        data = extract_report_data(runs, mujou_sha="2590bc13b5e6")
        assert len(data["p0"]["oracles"]) == 3
        assert data["p0"]["oracle_gap_internal"] == pytest.approx(0.097)
        assert data["p0"]["gpu_bench"][0]["gpu_util_pct"] == pytest.approx(92.5)
        assert data["p0"]["gpu_bench"][0]["glimpses_per_s"] == pytest.approx(4121.6)
        assert data["p0"]["canary"][0]["bundle_ok"] is True

        assert len(data["p1"]["runs"]) == 5
        assert data["p1"]["winner_512_id"] == "p1-512-mb"
        assert data["p1"]["winner_768_id"] == "p1-768-adamw"

        assert len(data["p2"]["runs"]) == 2
        assert len(data["p2"]["bundles"]) >= 2
        p2_768 = next(r for r in data["p2"]["runs"] if r["id"] == "p2-768x12-200k")
        assert p2_768["milestones"]["50k"]["pa_val_rel"] == pytest.approx(0.43)
        assert p2_768["milestones"]["200k"]["pa_val_rel"] == pytest.approx(0.34)

        assert len(data["p3"]["runs"]) == 7
        seeds3 = data["p3"]["summary"]["seeds_3"]
        assert seeds3["count"] == 3
        assert seeds3["scene_val_rel_mean"] == pytest.approx(0.294)
        assert seeds3["speedup_vs_s3"] > 1.5
        assert len(data["p3"]["summary"]["pcalm_smoke"]) == 1

        verdicts = {v["id"]: v["status"] for v in data["verdicts"]}
        assert verdicts == {
            "H_P0": "ok",
            "H_P1": "ok",
            "H_P2": "ok",
            "H_P3": "ok",
        }

        # Wide 1040 px PNGs crop to native 520 px without downscale blur
        for key in (
            "canary_canary-s0_pretrain_multiscale",
            "p2_p2-512x8-200k_recon",
            "p3_p3-w2-768-s0_scene_recon",
        ):
            uri = data["img"][key]
            assert uri.startswith("data:image/png;base64,")
            raw = base64.b64decode(uri.split(",", 1)[1])
            with Image.open(io.BytesIO(raw)) as im:
                assert im.width == 520

        # HTML rendering, XSS </script> escaping, and no external CDN
        tagged = {
            **data,
            "meta": {**data["meta"], "note": "</script><script>alert(1)</script>"},
        }
        html = render_report_html(tagged)
        assert "<!doctype html>" in html
        assert "<\\/script>" in html
        assert "https://" not in html
        assert '<script src="' not in html
        assert "<link " not in html
        m = re.search(r'<script type="application/json" id="data">(.*?)</script>', html)
        assert m is not None
        parsed = json.loads(m.group(1).replace("<\\/", "</"))
        assert parsed["meta"]["mujou_sha"] == "2590bc13b5e6"

        written = build_report(runs, out, mujou_sha="2590bc13b5e6")
        assert written == out
        assert out.exists() and out.stat().st_size > 10_000

    def test_pending_and_ng_verdicts(self, tmp_path: Path) -> None:
        # Pending when P2 & P3 are absent
        runs_pend = _make_synthetic_runs(
            tmp_path / "pend", include_p2=False, include_p3=False
        )
        v_pend = {
            v["id"]: v["status"] for v in extract_report_data(runs_pend)["verdicts"]
        }
        assert v_pend == {
            "H_P0": "ok",
            "H_P1": "ok",
            "H_P2": "pending",
            "H_P3": "pending",
        }

        # NG when GPU util < 85%, P1 fails hemifield, P2 regresses, P3 >= 0.3698
        runs_ng = _make_synthetic_runs(tmp_path / "ng", gpu_util=72.0)
        # Make P1 hemifield fail
        for rdir in (runs_ng / "pretrain-p1-768").iterdir():
            ev_p = rdir / "evals.jsonl"
            row = json.loads(ev_p.read_text(encoding="utf-8").splitlines()[-1])
            row["hemi_pa_rel"] = 0.85
            ev_p.write_text(json.dumps(row) + "\n", encoding="utf-8")
            res = json.loads((rdir / "result.json").read_text(encoding="utf-8"))
            res["final"]["val"]["hemi_pa_rel"] = 0.85
            res["final"]["pretrain_eval"]["hemi_pa_rel"] = 0.85
            (rdir / "result.json").write_text(json.dumps(res), encoding="utf-8")

        # Make P2 regress 50k -> 200k
        for rdir in (runs_ng / "pretrain-p2").iterdir():
            ev_rows = [
                json.loads(line)
                for line in (rdir / "evals.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            ev_rows[0]["pa_val_rel"] = 0.35
            ev_rows[-1]["pa_val_rel"] = 0.45
            (rdir / "evals.jsonl").write_text(
                "\n".join(json.dumps(r) for r in ev_rows) + "\n", encoding="utf-8"
            )
            res = json.loads((rdir / "result.json").read_text(encoding="utf-8"))
            res["final"]["val"]["pa_val_rel"] = 0.45
            res["final"]["pretrain_eval"]["pa_val_rel"] = 0.45
            (rdir / "result.json").write_text(json.dumps(res), encoding="utf-8")

        # Make P3 3-seed worse than 0.3698
        for seed in (0, 1, 2):
            rdir = runs_ng / "pretrain-p3-w2" / f"p3-w2-768-s{seed}"
            ph_p = rdir / "posthoc" / "evals.jsonl"
            row = json.loads(ph_p.read_text(encoding="utf-8").splitlines()[-1])
            row["scene_val_rel"] = 0.385
            ph_p.write_text(json.dumps(row) + "\n", encoding="utf-8")

        v_ng = {v["id"]: v["status"] for v in extract_report_data(runs_ng)["verdicts"]}
        assert v_ng == {"H_P0": "ng", "H_P1": "ng", "H_P2": "ng", "H_P3": "ng"}

    def test_json_summary_files_auto_detection(self, tmp_path: Path) -> None:
        runs = tmp_path / "json_runs"
        runs.mkdir()
        (runs / "pretrain-p0-oracle.json").write_text(
            json.dumps(
                {
                    "vae": {
                        "oracle_scene_val_rel_internal": 0.13,
                        "oracle_feat_dim": 2048,
                    },
                    "pa_raw": {
                        "oracle_scene_val_rel_internal": 0.21,
                        "oracle_feat_dim": 32768,
                    },
                    "pa": {
                        "oracle_scene_val_rel_internal": 0.31,
                        "oracle_feat_dim": 2048,
                    },
                }
            ),
            encoding="utf-8",
        )
        (runs / "pretrain-p0-bench.json").write_text(
            json.dumps({"gpu_util_pct": 95.0, "glimpses_per_s": 4300.0}),
            encoding="utf-8",
        )
        (runs / "pretrain-p0-canary.json").write_text(
            json.dumps(
                {
                    "id": "canary-json",
                    "status": "completed",
                    "steps": 1000,
                    "pa_val_rel": 0.58,
                    "used": 8.0,
                    "bundle_ok": True,
                    "gil_disabled": True,
                }
            ),
            encoding="utf-8",
        )
        (runs / "pretrain-p1-opt.json").write_text(
            json.dumps(
                {
                    "runs": [
                        {
                            "id": "p1-512",
                            "pa_width": 512,
                            "pa_depth": 8,
                            "pa_val_rel": 0.45,
                            "hemi_pa_rel": 0.70,
                            "hemi_vae_rel": 0.75,
                            "hemi_inith_vae_rel": 0.76,
                            "used": 8.0,
                        },
                        {
                            "id": "p1-768",
                            "pa_width": 768,
                            "pa_depth": 12,
                            "pa_val_rel": 0.44,
                            "hemi_pa_rel": 0.69,
                            "hemi_vae_rel": 0.75,
                            "hemi_inith_vae_rel": 0.76,
                            "used": 8.0,
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )
        (runs / "pretrain-p3-w2.json").write_text(
            json.dumps(
                {
                    "runs": [
                        {
                            "id": f"w2-s{s}",
                            "seed": s,
                            "pa_width": 768,
                            "pa_depth": 12,
                            "freeze_vae_pa": True,
                            "val_rel": 0.48,
                            "scene_val_rel": 0.29,
                            "scene_val_rel_r64_R200": 0.28,
                            "wall_s": 1800.0,
                        }
                        for s in (0, 1, 2)
                    ]
                }
            ),
            encoding="utf-8",
        )
        (runs / "pretrain-p3-pcalm-smoke.json").write_text(
            json.dumps(
                {
                    "id": "pcalm-json",
                    "learner": "pc-alm",
                    "freeze_vae_pa": True,
                    "status": "completed",
                    "val_rel": 0.51,
                }
            ),
            encoding="utf-8",
        )

        data = extract_report_data(runs)
        verdicts = {v["id"]: v["status"] for v in data["verdicts"]}
        assert verdicts["H_P0"] == "ok"
        assert verdicts["H_P1"] == "ok"
        assert verdicts["H_P3"] == "ok"

    def test_empty_and_missing_runs_dir_cli(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        missing_runs = tmp_path / "missing_dir"
        out_missing = tmp_path / "missing.html"
        assert main(["--runs-dir", str(missing_runs), "--out", str(out_missing)]) == 0
        html_missing = out_missing.read_text(encoding="utf-8")
        assert "未計測" in html_missing or "待機中" in html_missing

        empty_runs = tmp_path / "empty_dir"
        empty_runs.mkdir()
        out_empty = tmp_path / "empty.html"
        assert main(["--runs-dir", str(empty_runs), "--out", str(out_empty)]) == 0
        assert out_empty.exists()
        assert "Wrote" in capsys.readouterr().out

    def test_no_forbidden_imports_in_builder(self) -> None:
        src_path = (
            Path(__file__).resolve().parents[2]
            / "exp"
            / "saccade"
            / "report"
            / "build_vae_pa_pretrain.py"
        )
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        imports: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imports.append(node.module)
        for mod in imports:
            assert not mod.startswith("torch.optim")
            assert not mod.startswith("torchvision")
            assert not mod.startswith("exp.vision")
