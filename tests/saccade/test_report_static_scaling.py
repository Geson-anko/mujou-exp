"""Tests for ``exp.saccade.report.build_static_scaling`` using synthetic runs."""

import base64
import io
import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml
from PIL import Image

from exp.saccade.report.build_static_scaling import (
    _resolve_posthoc_png,
    build_report,
    extract_report_data,
    main,
    render_report_html,
)


def _write_fake_lsdir_run(
    run_dir: Path,
    *,
    name: str,
    seed: int = 0,
    policy: str = "r2",
    static_steps: int = 64,
    chunk_size: int = 64,
    batch_size: int = 16,
    train_split: str = "train",
    backbone: str = "mingru",
    d_belief: int = 1024,
    wm_layers: int = 4,
    pa_width: int = 384,
    pa_heads: int = 6,
    pa_depth: int = 6,
    act_pred_width: int = 256,
    act_pred_depth: int = 1,
    optim_kind: str = "adamw",
    tau: float = 200000.0,
    duration: float = 1024000.0,
    val_rel: float = 0.62,
    pa_rank: float = 15.5,
    wm_rank: float = 38.0,
    scene_val_rel_internal: float = 0.58,
    scene_val_rel: float = 0.45,
    scene_lin_val_rel: float = 0.46,
    glimpse_val_rel: float = 0.065,
    with_result_json: bool = True,
    status: str = "completed",
    diverged: bool = False,
    posthoc_checkpoints: list[float] | None = None,
    with_ref_vae: bool = False,
    with_pngs: bool = False,
    wide_png: bool = False,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = {
        "name": name,
        "seed": seed,
        "data": {
            "source": "lsdir",
            "lsdir": {"train_split": train_split, "valid_split": "valid"},
            "policy": policy,
            "static_steps": static_steps,
            "chunk_size": chunk_size,
            "batch_size": batch_size,
            "lag_sampling": "uniform",
        },
        "model": {
            "learner": "bp",
            "backbone": backbone,
            "use_pa": True,
            "d_belief": d_belief,
            "wm_layers": wm_layers,
            "pa_width": pa_width,
            "pa_heads": pa_heads,
            "pa_depth": pa_depth,
            "act_pred_width": act_pred_width,
            "act_pred_depth": act_pred_depth,
            "wm_window": static_steps if backbone == "window_vit" else 16,
            "wm_vit_width": 512 if backbone == "window_vit" else 384,
            "wm_vit_heads": 8 if backbone == "window_vit" else 6,
            "wm_vit_depth": 4 if backbone == "window_vit" else 2,
        },
        "optim": {"kind": optim_kind, "tau": tau},
        "measure": {"duration": duration},
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    depths = [d for d in (1, 2, 4, 8, 16, 32, 64, 128) if d <= static_steps]
    eff_val = 999.0 if diverged else val_rel
    eval_row: dict[str, Any] = {
        "t": duration if not diverged else duration * 0.1,
        "used": 8.0,
        "pa_val_rel": 0.55,
        "pa_rank": 2.0 if diverged else pa_rank,
        "wm_rank": 1.5 if diverged else wm_rank,
        "val_rel": eff_val,
        "val_rel_no_action": 0.96,
        "val_rel_copy": 1.71,
    }
    for d in depths:
        eval_row[f"val_rel_t{d}"] = eff_val + 0.05 * (1.0 - d / max(1, static_steps))
    (run_dir / "evals.jsonl").write_text(json.dumps(eval_row) + "\n", encoding="utf-8")

    timing_rows = [
        {"wall": "2026-12-08T00:00:00Z", "unit": 100, "fps": 1.2},
        {"wall": "2026-12-08T00:01:00Z", "unit": 200, "fps": 1.4},
        {"wall": "2026-12-08T00:02:00Z", "unit": 300, "fps": 1.6},
    ]
    (run_dir / "timing.jsonl").write_text(
        "\n".join(json.dumps(r) for r in timing_rows) + "\n",
        encoding="utf-8",
    )

    (run_dir / "CODE.json").write_text(
        json.dumps({"snap": "50afd32da9a77a4a", "mujou_base": "2590bc13b5e6"}),
        encoding="utf-8",
    )

    if not diverged:
        ph_dir = run_dir / "posthoc"
        ph_dir.mkdir(exist_ok=True)
        ckpts = posthoc_checkpoints if posthoc_checkpoints else [duration]
        ph_rows: list[dict[str, Any]] = []
        n_ck = len(ckpts)
        for idx, ck_t in enumerate(ckpts):
            frac = (n_ck - 1 - idx) * 0.04
            row: dict[str, Any] = {
                **eval_row,
                "t": ck_t,
                "ckpt": f"{ck_t:.1f}.pt",
                "fixed_val_rel": val_rel + 0.08 + frac,
                "glimpse_val_rel": glimpse_val_rel + frac * 0.1,
                "scene_val_rel_internal": scene_val_rel_internal + frac,
                "scene_val_rel": scene_val_rel + frac,
                "scene_lin_val_rel": scene_lin_val_rel + frac,
            }
            for d in depths:
                decay = (1.0 - d / max(1, static_steps)) * 0.35
                row[f"scene_val_rel_t{d}"] = scene_val_rel + frac + decay
                row[f"scene_lin_val_rel_t{d}"] = scene_lin_val_rel + frac + decay
            ph_rows.append(row)
            if with_ref_vae and idx == n_ck - 1:
                ph_rows.append(
                    {
                        **row,
                        "ref_vae": "s0_seed0.pt",
                        "ref_fixed_val_rel": val_rel + 0.07,
                    }
                )
        (ph_dir / "evals.jsonl").write_text(
            "\n".join(json.dumps(r) for r in ph_rows) + "\n",
            encoding="utf-8",
        )
        if with_pngs:
            ckpt_dir = ph_dir / f"{ckpts[-1]:.1f}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            width = 1040 if wide_png else 32
            Image.new("RGB", (width, 260 if wide_png else 16), (30, 70, 110)).save(
                ckpt_dir / "scene_recon.png"
            )
            Image.new("RGB", (width, 260 if wide_png else 16), (70, 110, 30)).save(
                ckpt_dir / "scene_lin_recon.png"
            )
            Image.new("RGB", (width, 1040 if wide_png else 24), (100, 60, 140)).save(
                ckpt_dir / "scene_ctx_recon.png"
            )
            Image.new("RGB", (width, 390 if wide_png else 24), (120, 80, 40)).save(
                ckpt_dir / "glimpse_recon.png"
            )

    if with_result_json:
        (run_dir / "result.json").write_text(
            json.dumps(
                {
                    "status": "failed" if diverged else status,
                    "t_end": duration * 0.1 if diverged else duration,
                    "final": {
                        "val": eval_row,
                        "timing": {"fps": 1.85},
                    },
                }
            ),
            encoding="utf-8",
        )
    else:
        (run_dir / "status.json").write_text(
            json.dumps({"state": "failed" if diverged else "running"}),
            encoding="utf-8",
        )


def _make_synthetic_lsdir_runs(
    root: Path, *, include_s3: bool = True, include_wvit: bool = True
) -> Path:
    runs = root / "runs"
    runs.mkdir()

    # 6 Oracle directories matching real runs/lsdir-s0-oracle* layout
    oracle_specs = [
        ("lsdir-s0-oracle-v1", "vae", 4400, 0.326, 0.209),
        ("lsdir-s0-oracle-v2", "vae", 12000, 0.218, 0.179),
        ("lsdir-s0-oracle-trained-vae", "vae", 12000, 0.1358, 0.1154),
        ("lsdir-s0-oracle-trained-pa", "pa", 12000, 0.3185, 0.2554),
        ("lsdir-s0-oracle-pa512x8", "pa", 12000, 0.3328, 0.2773),
        ("lsdir-s0-oracle-pa768x12", "pa", 12000, 0.3182, 0.2691),
    ]
    for oname, omode, n_tr, rel, lin_rel in oracle_specs:
        odir = runs / oname
        odir.mkdir(parents=True)
        (odir / "oracle_summary.json").write_text(
            json.dumps(
                {
                    "oracle_mode": omode,
                    "oracle_feat_dim": 2048,
                    "oracle_n_train": n_tr,
                    "oracle_n_eval": 100,
                    "oracle_scene_val_rel": rel,
                    "oracle_scene_lin_val_rel": lin_rel,
                    "oracle_scene_val_rel_internal": rel - 0.01,
                    "oracle_scene_lin_val_rel_internal": lin_rel - 0.005,
                }
            ),
            encoding="utf-8",
        )
        Image.new("RGB", (32, 16), (20, 60, 100)).save(odir / "oracle_scene_recon.png")
        Image.new("RGB", (32, 16), (60, 100, 20)).save(
            odir / "oracle_scene_lin_recon.png"
        )

    # Canary
    _write_fake_lsdir_run(
        runs / "lsdir-s0-canary-v1" / "canary-s0",
        name="saccade/lsdir-canary",
        static_steps=32,
        chunk_size=32,
        duration=512.0,
        tau=30000.0,
        optim_kind="rmsprop",
        with_result_json=True,
    )

    # Stage 0 Opt v1 (with diverged run) and v2
    _write_fake_lsdir_run(
        runs / "lsdir-s0-opt-v1" / "opt-rms-3e3-div",
        name="saccade/lsdir_s1",
        optim_kind="rmsprop",
        tau=3000.0,
        duration=307200.0,
        static_steps=32,
        chunk_size=32,
        with_result_json=False,
        diverged=True,
    )
    _write_fake_lsdir_run(
        runs / "lsdir-s0-opt-v1" / "opt-adamw-1e5",
        name="saccade/lsdir_s1",
        optim_kind="adamw",
        tau=100000.0,
        duration=307200.0,
        static_steps=32,
        chunk_size=32,
        pa_rank=15.4,
        wm_rank=23.7,
        scene_val_rel_internal=0.71,
        scene_val_rel=0.59,
        with_result_json=True,
    )
    _write_fake_lsdir_run(
        runs / "lsdir-s0-opt-v2" / "opt-adamw-3e5",
        name="saccade/lsdir_s1",
        optim_kind="adamw",
        tau=300000.0,
        duration=307200.0,
        static_steps=32,
        chunk_size=32,
        pa_rank=15.6,
        wm_rank=17.2,
        scene_val_rel_internal=0.70,
        scene_val_rel=0.58,
        with_result_json=True,
    )

    # Stage 1 (no result.json, posthoc/evals.jsonl + PNGs)
    s1_specs = [
        (
            "saccade-s1-K32-L32-5tau",
            32,
            32,
            "train",
            "r2",
            1e5,
            512000.0,
            0.664,
            0.535,
            30.6,
            False,
        ),
        (
            "saccade-s1-K64-L16-tau1e5",
            64,
            16,
            "train",
            "r2",
            1e5,
            512000.0,
            0.634,
            0.501,
            28.6,
            False,
        ),
        (
            "saccade-s1-K64-div2k800",
            64,
            64,
            "div2k_train",
            "r2",
            2e5,
            1024000.0,
            0.761,
            0.676,
            51.9,
            False,
        ),
        (
            "saccade-s1-K64-uniform",
            64,
            64,
            "train",
            "uniform",
            2e5,
            1024000.0,
            0.629,
            0.480,
            37.7,
            False,
        ),
        (
            "saccade-s1-K64-L64-tau2e5",
            64,
            64,
            "train",
            "r2",
            2e5,
            1024000.0,
            0.596,
            0.461,
            38.4,
            True,
        ),
        (
            "saccade-s1-K128-L128-tau4e5",
            128,
            128,
            "train",
            "r2",
            4e5,
            1024000.0,
            0.610,
            0.483,
            26.9,
            False,
        ),
    ]
    for rid, k, chunk, sp, pol, tau, dur, sc_int, sc_val, wm_r, wide in s1_specs:
        _write_fake_lsdir_run(
            runs / "lsdir-s1-v1" / rid,
            name=f"saccade/{rid}",
            static_steps=k,
            chunk_size=chunk,
            train_split=sp,
            policy=pol,
            tau=tau,
            duration=dur,
            scene_val_rel_internal=sc_int,
            scene_val_rel=sc_val,
            wm_rank=wm_r,
            with_result_json=False,
            with_pngs=True,
            wide_png=wide,
        )

    # Stage 2
    _write_fake_lsdir_run(
        runs / "lsdir-s2-v1" / "saccade-s2-d512-K64",
        name="saccade/s2-d512",
        d_belief=512,
        scene_val_rel_internal=0.600,
        scene_val_rel=0.468,
        wm_rank=34.4,
        with_result_json=False,
        with_pngs=True,
    )
    _write_fake_lsdir_run(
        runs / "lsdir-s2-v1" / "saccade-s2-d2048-l8-K64",
        name="saccade/s2-d2048-l8",
        d_belief=2048,
        wm_layers=8,
        scene_val_rel_internal=0.568,
        scene_val_rel=0.431,
        wm_rank=44.4,
        with_result_json=False,
        with_pngs=True,
    )
    _write_fake_lsdir_run(
        runs / "lsdir-s2-v1" / "saccade-s2-d4096-l4-K64",
        name="saccade/s2-d4096-l4",
        d_belief=4096,
        wm_layers=4,
        scene_val_rel_internal=0.587,
        scene_val_rel=0.451,
        wm_rank=40.9,
        with_result_json=False,
        with_pngs=True,
    )
    _write_fake_lsdir_run(
        runs / "lsdir-s2-v1" / "saccade-s2-act512d4-d2048-K64",
        name="saccade/s2-act512d4",
        d_belief=2048,
        act_pred_width=512,
        act_pred_depth=4,
        scene_val_rel_internal=0.586,
        scene_val_rel=0.449,
        wm_rank=44.5,
        with_result_json=True,
        with_pngs=True,
    )
    _write_fake_lsdir_run(
        runs / "lsdir-s2-v1" / "saccade-s2-pa512x8-d2048-K64",
        name="saccade/s2-pa512x8",
        d_belief=2048,
        pa_width=512,
        pa_heads=8,
        pa_depth=8,
        scene_val_rel_internal=0.595,
        scene_val_rel=0.456,
        wm_rank=41.3,
        with_result_json=True,
        with_pngs=True,
    )
    _write_fake_lsdir_run(
        runs / "lsdir-s2-v1" / "saccade-s2-pa768x12-d2048-K64",
        name="saccade/s2-pa768x12",
        d_belief=2048,
        pa_width=768,
        pa_heads=12,
        pa_depth=12,
        scene_val_rel_internal=0.560,
        scene_val_rel=0.425,
        pa_rank=17.5,
        wm_rank=46.0,
        with_result_json=False,
        with_pngs=True,
    )
    if include_wvit:
        _write_fake_lsdir_run(
            runs / "lsdir-s2-v1" / "saccade-s2-wvit-K64",
            name="saccade/s2-wvit",
            backbone="window_vit",
            d_belief=512,
            scene_val_rel_internal=0.555,
            scene_val_rel=0.420,
            wm_rank=48.0,
            with_result_json=False,
            with_pngs=True,
        )

    # Stage 3
    if include_s3:
        for seed in (0, 1, 2):
            _write_fake_lsdir_run(
                runs
                / "lsdir-s3-v1"
                / f"saccade-s3-pa512x8-d2048l8-act512d4-tau3e5-K64-s{seed}",
                name=f"saccade/s3-tau3e5-s{seed}",
                seed=seed,
                pa_width=512,
                pa_heads=8,
                pa_depth=8,
                d_belief=2048,
                wm_layers=8,
                act_pred_width=512,
                act_pred_depth=4,
                tau=300000.0,
                duration=3072000.0,
                val_rel=0.54,
                pa_rank=18.8,
                wm_rank=49.5,
                scene_val_rel_internal=0.33,
                scene_val_rel=0.27 + 0.005 * seed,
                scene_lin_val_rel=0.31,
                with_result_json=False,
                posthoc_checkpoints=[1024000.0, 2048000.0, 3072000.0],
                with_ref_vae=True,
                with_pngs=True,
                wide_png=(seed == 0),
            )
        # Simulate partially synced run (posthoc/evals.jsonl without config.yaml)
        partial_s3 = (
            runs / "lsdir-s3-v1" / "saccade-s3-pa512x8-d2048l8-act512d4-K64-6b3082c9-s0"
        )
        (partial_s3 / "posthoc").mkdir(parents=True)
        (partial_s3 / "posthoc" / "evals.jsonl").write_text(
            json.dumps(
                {
                    "t": 3072000.0,
                    "val_rel": 0.56,
                    "pa_rank": 18.2,
                    "wm_rank": 45.0,
                    "scene_val_rel_internal": 0.35,
                    "scene_val_rel": 0.29,
                    "scene_lin_val_rel": 0.32,
                    "glimpse_val_rel": 0.06,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        _write_fake_lsdir_run(
            runs
            / "lsdir-s3-v1"
            / "saccade-s3-pa512x8-d2048l8-act512d4-b1-K64-929be273-s0",
            name="saccade/s3-b1-div",
            seed=0,
            batch_size=1,
            pa_width=512,
            pa_heads=8,
            pa_depth=8,
            d_belief=2048,
            wm_layers=8,
            act_pred_width=512,
            act_pred_depth=4,
            tau=18750.0,
            duration=192000.0,
            with_result_json=False,
            diverged=True,
        )
        _write_fake_lsdir_run(
            runs
            / "lsdir-s3-v1"
            / "saccade-s3-pa512x8-d2048l8-act512d4-b1-tau75k-K64-8f9e3021-s0",
            name="saccade/s3-b1-ok",
            seed=0,
            batch_size=1,
            pa_width=512,
            pa_heads=8,
            pa_depth=8,
            d_belief=2048,
            wm_layers=8,
            act_pred_width=512,
            act_pred_depth=4,
            tau=75000.0,
            duration=192000.0,
            val_rel=0.74,
            pa_rank=15.0,
            wm_rank=16.0,
            scene_val_rel_internal=0.67,
            scene_val_rel=0.54,
            with_result_json=True,
            posthoc_checkpoints=[192000.0],
            with_pngs=True,
        )
        _write_fake_lsdir_run(
            runs / "lsdir-s3-v1" / "saccade-s3-pa768x12-d2048l8-47c434c6-s0",
            name="saccade/s3-pa768x12",
            seed=0,
            pa_width=768,
            pa_heads=12,
            pa_depth=12,
            d_belief=2048,
            wm_layers=8,
            tau=300000.0,
            duration=3072000.0,
            with_result_json=False,
            diverged=True,
        )

    return runs


class TestReportStaticScaling:
    def test_full_synthetic_roundtrip_and_fallbacks(self, tmp_path: Path) -> None:
        runs = _make_synthetic_lsdir_runs(tmp_path, include_s3=True, include_wvit=True)
        out = tmp_path / "report-static-scaling.html"

        data = extract_report_data(runs, mujou_sha="2590bc13b5e6")
        assert data["s0"]["canary"]["status"] == "completed"
        assert len(data["s0"]["oracles"]) == 6
        assert data["s0"]["oracle_pa_floor"] == pytest.approx(0.3182)
        assert data["s0"]["oracle_pa_ceiling"] == pytest.approx(0.3328)
        assert data["s0"]["io"][0]["workers_1_fps"] == pytest.approx(335.8)
        assert data["s0"]["io"][0]["workers_6_fps"] == pytest.approx(1111.3)
        assert data["s0"]["io"][0]["gil_disabled"] is True
        assert data["s0"]["oracle_trained_vae"][
            "oracle_scene_val_rel"
        ] == pytest.approx(0.1358)
        assert data["s0"]["oracle_trained_pa"]["oracle_scene_val_rel"] == pytest.approx(
            0.3185
        )
        assert data["s0"]["oracle"]["oracle_scene_val_rel"] == pytest.approx(0.1358)
        assert len(data["s0"]["opt"]) == 3
        div_run = next(r for r in data["s0"]["opt"] if r["id"] == "opt-rms-3e3-div")
        assert div_run["diverged"] is True

        # Stage 1 without result.json: fallback status/t_end/fps & winner
        assert len(data["s1"]) == 6
        s1_win = next(r for r in data["s1"] if r["id"] == "saccade-s1-K64-L64-tau2e5")
        assert s1_win["status"] == "posthoc_ready"
        assert s1_win["t_end"] == pytest.approx(1024000.0)
        assert s1_win["fps"] == pytest.approx(1.4)
        assert data["s1_winner_id"] == "saccade-s1-K64-L64-tau2e5"
        assert data["s2_baseline"]["id"] == "saccade-s1-K64-L64-tau2e5"

        # Stage 2 + wvit
        assert len(data["s2"]) == 7
        assert any(r["arm"] == "wvit" for r in data["s2"])

        # Stage 3 multi-checkpoint posthoc_all, partial run without config.yaml, and groups
        assert len(data["s3"]) == 7
        assert len(data["s3_groups"]["tau3e5_seeds"]) == 3
        assert data["s3_groups"]["tau2e5_long"] == [
            "saccade-s3-pa512x8-d2048l8-act512d4-K64-6b3082c9-s0"
        ]
        assert len(data["s3_groups"]["b1_controls"]) == 2
        assert len(data["s3_groups"]["pa768x12"]) == 1
        s3_s0 = next(
            r
            for r in data["s3"]
            if r["id"] == "saccade-s3-pa512x8-d2048l8-act512d4-tau3e5-K64-s0"
        )
        assert [row["t"] for row in s3_s0["posthoc_all"]] == [
            1024000.0,
            2048000.0,
            3072000.0,
            3072000.0,
        ]
        assert s3_s0["posthoc"]["t"] == pytest.approx(3072000.0)
        assert s3_s0["posthoc"]["ref_fixed_val_rel"] == pytest.approx(0.61)
        s3_partial = next(
            r
            for r in data["s3"]
            if r["id"] == "saccade-s3-pa512x8-d2048l8-act512d4-K64-6b3082c9-s0"
        )
        assert s3_partial["pa_width"] == 512
        assert s3_partial["tau"] == pytest.approx(200000.0)
        assert s3_partial["status"] == "posthoc_ready"
        b1_ok = next(
            r
            for r in data["s3"]
            if r["id"]
            == "saccade-s3-pa512x8-d2048l8-act512d4-b1-tau75k-K64-8f9e3021-s0"
        )
        assert b1_ok["arm"] == "B1_tau75000_s0"
        assert b1_ok["diverged"] is False

        # Wide 1040 px PNG crops cleanly to 520 px native lossless PNG
        for key in (
            "s1_K64_L64_scene_recon",
            "s3_saccade-s3-pa512x8-d2048l8-act512d4-tau3e5-K64-s0_scene_recon",
        ):
            uri = data["img"][key]
            assert uri.startswith("data:image/png;base64,")
            raw = base64.b64decode(uri.split(",", 1)[1])
            with Image.open(io.BytesIO(raw)) as im:
                assert im.width == 520
                assert im.height == 260
        assert "oracle_trained_vae_scene_recon" in data["img"]
        assert "oracle_trained_pa_scene_lin_recon" in data["img"]
        assert "s1_K64_uniform_scene_recon" not in data["img"]
        assert "s1_K64_L16_scene_ctx_recon" not in data["img"]
        assert "s2_d2048_l8_scene_ctx_recon" in data["img"]
        assert "s2_pa768x12_glimpse_recon" in data["img"]
        assert "s2_wvit_scene_recon" in data["img"]

        # All verdicts supported when all synthetic stages pass
        verdict_map = {v["id"]: v["status"] for v in data["verdicts"]}
        assert verdict_map == {
            "H_S0": "ok",
            "H_S1": "ok",
            "H_S2": "ok",
            "H_S3": "ok",
            "H_S4": "ok",
        }

        # Render HTML & verify </script> escaping
        data_with_tag = {
            **data,
            "meta": {**data["meta"], "note": "</script><script>alert(1)</script>"},
        }
        html = render_report_html(data_with_tag)
        assert "<!doctype html>" in html
        assert "<\\/script>" in html
        m = re.search(r'<script type="application/json" id="data">(.*?)</script>', html)
        assert m is not None
        parsed = json.loads(m.group(1).replace("<\\/", "</"))
        assert parsed["meta"]["mujou_sha"] == "2590bc13b5e6"

        written = build_report(runs, out, mujou_sha="2590bc13b5e6")
        assert written == out
        assert out.exists() and out.stat().st_size > 10_000

    def test_pending_verdicts_when_s3_and_wvit_missing(self, tmp_path: Path) -> None:
        runs = _make_synthetic_lsdir_runs(
            tmp_path, include_s3=False, include_wvit=False
        )
        data = extract_report_data(runs)
        verdict_map = {v["id"]: v["status"] for v in data["verdicts"]}
        assert verdict_map["H_S0"] == "ok"
        assert verdict_map["H_S1"] == "ok"
        assert verdict_map["H_S2"] == "ok"
        assert verdict_map["H_S3"] == "pending"
        assert verdict_map["H_S4"] == "pending"

    def test_resolve_posthoc_png_fallback_order(self, tmp_path: Path) -> None:
        rdir = tmp_path / "run"
        ph = rdir / "posthoc"
        (ph / "512000.0").mkdir(parents=True)
        (ph / "1024000.0").mkdir(parents=True)
        low = ph / "512000.0" / "scene_recon.png"
        high = ph / "1024000.0" / "scene_recon.png"
        flat = ph / "scene_recon.png"
        low.write_bytes(b"low")
        high.write_bytes(b"high")
        flat.write_bytes(b"flat")

        # Exact t_end match wins
        assert _resolve_posthoc_png(rdir, 512000.0, "scene_recon") == low
        # Missing exact t_end -> highest numeric dir wins
        assert _resolve_posthoc_png(rdir, 2048000.0, "scene_recon") == high
        assert _resolve_posthoc_png(rdir, None, "scene_recon") == high
        # No numeric subdirs -> fallback to flat posthoc/<kind>.png
        low.unlink()
        high.unlink()
        assert _resolve_posthoc_png(rdir, None, "scene_recon") == flat

    def test_empty_and_missing_runs_dir_cli(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        missing_runs = tmp_path / "does_not_exist"
        out_missing = tmp_path / "missing.html"
        rc_missing = main(["--runs-dir", str(missing_runs), "--out", str(out_missing)])
        assert rc_missing == 0
        assert out_missing.exists()

        empty_runs = tmp_path / "empty_runs"
        empty_runs.mkdir()
        out_empty = tmp_path / "empty.html"
        rc_empty = main(["--runs-dir", str(empty_runs), "--out", str(out_empty)])
        assert rc_empty == 0
        assert out_empty.exists()
        captured = capsys.readouterr()
        assert "Wrote" in captured.out

    def test_h_s3_enriched_ng_verdict_and_seven_oracles(self, tmp_path: Path) -> None:
        runs = _make_synthetic_lsdir_runs(tmp_path, include_s3=False, include_wvit=True)
        # Add 7th oracle (pa512x8-15tau)
        o7 = runs / "lsdir-s0-oracle-pa512x8-15tau"
        o7.mkdir(parents=True)
        (o7 / "oracle_summary.json").write_text(
            json.dumps(
                {
                    "oracle_mode": "pa",
                    "oracle_feat_dim": 2048,
                    "oracle_n_train": 12000,
                    "oracle_n_eval": 100,
                    "oracle_scene_val_rel": 0.33795,
                    "oracle_scene_lin_val_rel": 0.3001,
                    "oracle_scene_val_rel_internal": 0.31744,
                    "oracle_scene_lin_val_rel_internal": 0.29377,
                }
            ),
            encoding="utf-8",
        )
        # Raise Stage 2 PA 768x12 eval trajectory peak to 18.61
        pa_s2_eval = (
            runs / "lsdir-s2-v1" / "saccade-s2-pa768x12-d2048-K64" / "evals.jsonl"
        )
        pa_s2_eval.write_text(
            json.dumps({"t": 716800.0, "pa_rank": 18.61, "val_rel": 0.59})
            + "\n"
            + pa_s2_eval.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        s3_specs = [
            (0, 0.37312, 0.37657, 0.68630, 13.114, 58.701, 13.54),
            (1, 0.36739, 0.37466, 0.65624, 14.599, 61.423, 17.31),
            (2, 0.36886, 0.37788, 0.66354, 16.5447, 61.698, 19.10),
        ]
        for seed, sc, sc_lin, ref_v, pa_r, wm_r, pa_pk in s3_specs:
            rdir = (
                runs
                / "lsdir-s3-v1"
                / f"saccade-s3-pa512x8-d2048l8-act512d4-tau3e5-K64-s{seed}"
            )
            _write_fake_lsdir_run(
                rdir,
                name=f"saccade/s3-tau3e5-s{seed}",
                seed=seed,
                pa_width=512,
                pa_heads=8,
                pa_depth=8,
                d_belief=2048,
                wm_layers=8,
                act_pred_width=512,
                act_pred_depth=4,
                tau=300000.0,
                duration=3072000.0,
                val_rel=ref_v - 0.07,
                pa_rank=pa_r,
                wm_rank=wm_r,
                scene_val_rel=sc,
                scene_lin_val_rel=sc_lin,
                with_result_json=True,
                posthoc_checkpoints=[1024000.0, 2048000.0, 3072000.0],
                with_ref_vae=True,
            )
            ev_path = rdir / "evals.jsonl"
            ev_path.write_text(
                json.dumps({"t": 1024000.0, "pa_rank": pa_pk, "val_rel": 0.58})
                + "\n"
                + ev_path.read_text(encoding="utf-8"),
                encoding="utf-8",
            )

        data = extract_report_data(runs)
        assert data["meta"]["branch"] == "exp/2026-12-06/saccade-policies"
        assert [o["id"] for o in data["s0"]["oracles"]][-1] == (
            "lsdir-s0-oracle-pa512x8-15tau"
        )
        assert data["s0"]["oracle_pa_floor"] == pytest.approx(0.3182)
        assert data["s0"]["oracle_pa_ceiling"] == pytest.approx(0.33795)
        h_s3 = next(v for v in data["verdicts"] if v["id"] == "H_S3")
        assert h_s3["status"] == "ng"
        for expected_substr in (
            "0.3698±0.0030",
            "0.3764±0.0016",
            "0.6687±0.0157",
            "60.61±1.66",
            "-0.1368",
            "19.10",
            "18.61",
            "13.11–16.54",
            "0.3182–0.3379",
            "+0.029–0.035",
        ):
            assert expected_substr in h_s3["reason"]
