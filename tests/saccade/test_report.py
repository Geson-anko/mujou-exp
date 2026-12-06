"""Tests for ``exp.saccade.report.build`` using synthetic run directories."""

import json
import re
from pathlib import Path

import pytest
import yaml
from PIL import Image

from exp.saccade.report.build import (
    build_report,
    extract_report_data,
    main,
    render_report_html,
)


def _write_fake_run(
    run_dir: Path,
    *,
    name: str,
    policy: str,
    seed: int = 0,
    static_steps: int = 1,
    chunk_size: int = 16,
    learner: str = "bp",
    backbone: str = "mingru",
    use_pa: bool = True,
    use_trace: bool = False,
    optim_kind: str = "rmsprop",
    duration: float = 48000.0,
    val_rel: float = 0.80,
    with_pngs: bool = False,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "name": name,
        "seed": seed,
        "data": {
            "policy": policy,
            "static_steps": static_steps,
            "chunk_size": chunk_size,
        },
        "model": {
            "learner": learner,
            "backbone": backbone,
            "use_pa": use_pa,
            "use_trace": use_trace,
            "compile_model": learner == "bp" and not use_trace,
        },
        "optim": {"kind": optim_kind, "tau": 100000.0},
        "measure": {"duration": duration},
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (run_dir / "result.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "t_end": duration,
                "final": {"timing": {"fps": 12.0}},
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "CODE.json").write_text(
        json.dumps({"snap": "abcdef123456", "mujou_base": "2590bc13b5e6"}),
        encoding="utf-8",
    )

    eval_row = {
        "t": duration,
        "used": 8.0,
        "vae_mse": 0.004,
        "pa_val_rel": 0.65 if use_pa else None,
        "pa_rank": 12.0 if use_pa else None,
        "wm_rank": 10.0,
        "val_rel": val_rel,
        "val_rel_no_action": 1.05,
        "val_rel_copy": 1.50,
        "pure_spatial_val_rel": val_rel,
        "pure_temporal_own_val_rel": val_rel - 0.01,
        "pure_temporal_fixed_val_rel": val_rel + 0.01,
        "simultaneous_val_rel": val_rel + 0.02,
        "val_rel_near": val_rel - 0.005,
        "val_rel_far": val_rel + 0.005,
        "val_rel_t1": val_rel + 0.01,
        "val_rel_t2": val_rel + 0.008,
        "val_rel_t4": val_rel + 0.006,
        "val_rel_t8": val_rel + 0.004,
        "val_rel_t16": val_rel + 0.002,
        "val_rel_t32": val_rel,
    }
    (run_dir / "evals.jsonl").write_text(json.dumps(eval_row) + "\n", encoding="utf-8")
    ph_dir = run_dir / "posthoc"
    ph_dir.mkdir(exist_ok=True)
    ph_row = {
        **eval_row,
        "fixed_val_rel": val_rel + 0.03,
        "ref_fixed_val_rel": val_rel + 0.02,
        "glimpse_val_rel": 0.07 if use_pa else 0.13,
        "scene_val_rel": 1.15,
    }
    (ph_dir / "evals.jsonl").write_text(json.dumps(ph_row) + "\n", encoding="utf-8")
    if with_pngs:
        ckpt_dir = ph_dir / f"{duration:.1f}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 16), (40, 80, 120)).save(ckpt_dir / "scene_recon.png")
        Image.new("RGB", (32, 24), (120, 80, 40)).save(ckpt_dir / "glimpse_recon.png")


def _make_synthetic_runs(root: Path) -> Path:
    runs = root / "runs"
    runs.mkdir()
    (runs / "saccade_bench_io.json").write_text(
        json.dumps(
            {
                "results": [
                    {
                        "mode": "B",
                        "description": "H.264 10fps",
                        "single_fps": 875.1,
                        "multi_fps": 2859.4,
                        "projected_gb": 28.41,
                        "seek_ms": 23.2,
                        "gil_disabled": True,
                        "passes_gates": True,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    _write_fake_run(
        runs / "saccade-canary-v1" / "canary-s0",
        name="saccade/canary",
        policy="uniform",
        static_steps=32,
        duration=320.0,
        val_rel=1.99,
    )
    for pol, vr in (
        ("uniform", 0.88),
        ("r2", 0.89),
        ("roomba", 0.87),
        ("fixation_saccade", 0.85),
    ):
        _write_fake_run(
            runs / "saccade-s1-v1" / f"s1-{pol}-s0",
            name="saccade/s1",
            policy=pol,
            static_steps=32,
            duration=32000.0,
            val_rel=vr,
            with_pngs=True,
        )
    _write_fake_run(
        runs / "saccade-s1-v1" / "s1-window_vit-s0",
        name="saccade/s1-window_vit",
        policy="uniform",
        static_steps=32,
        backbone="window_vit",
        duration=32000.0,
        val_rel=0.90,
    )
    _write_fake_run(
        runs / "saccade-s1-v1" / "s1-no_pa-s0",
        name="saccade/s1-no_pa",
        policy="uniform",
        static_steps=32,
        use_pa=False,
        duration=32000.0,
        val_rel=0.94,
        with_pngs=True,
    )
    _write_fake_run(
        runs / "saccade-s1-v1" / "s1-adamw-s0",
        name="saccade/s1-adamw",
        policy="uniform",
        static_steps=32,
        optim_kind="adamw",
        duration=32000.0,
        val_rel=0.85,
    )

    for seed, batch in (
        (0, "saccade-s2-v1"),
        (1, "saccade-s2-seeds-v1"),
        (2, "saccade-s2-seeds2-v1"),
    ):
        for pol, vr in (
            ("uniform", 0.794),
            ("r2", 0.789),
            ("roomba", 0.803),
            ("fixation_saccade", 0.818),
        ):
            _write_fake_run(
                runs / batch / f"s2-{pol}-s{seed}",
                name="saccade/s2",
                policy=pol,
                seed=seed,
                duration=48000.0,
                val_rel=vr + 0.002 * seed,
                with_pngs=(seed == 0),
            )

    for pol, vr in (
        ("uniform", 0.694),
        ("roomba", 0.719),
        ("r2", 0.726),
        ("fixation_saccade", 0.756),
    ):
        _write_fake_run(
            runs / "saccade-s2-3loop-v1" / f"s2-3loop-{pol}-s0",
            name="saccade/s2",
            policy=pol,
            duration=144000.0,
            val_rel=vr,
            with_pngs=True,
        )

    _write_fake_run(
        runs / "saccade-s2-equiv-v1" / "s2-c10-s0",
        name="saccade/s2-c10",
        policy="uniform",
        chunk_size=10,
        duration=48000.0,
        val_rel=0.805,
    )
    _write_fake_run(
        runs / "saccade-s2-equiv-v1" / "s2-b1-s0",
        name="saccade/s2-b1",
        policy="uniform",
        chunk_size=1,
        duration=24000.0,
        val_rel=0.999,
    )
    _write_fake_run(
        runs / "saccade-s2-equiv-v1" / "s2-trace-s0",
        name="saccade/s2-trace",
        policy="uniform",
        chunk_size=1,
        use_trace=True,
        duration=24000.0,
        val_rel=1.011,
    )

    for pol, vr in (("uniform", 0.795), ("r2", 0.795), ("fixation_saccade", 0.830)):
        _write_fake_run(
            runs / "saccade-s3-v1" / f"s3-{pol}-s0",
            name="saccade/s3",
            policy=pol,
            learner="pc-alm",
            duration=48000.0,
            val_rel=vr,
            with_pngs=True,
        )
    return runs


def test_build_report_on_synthetic_runs(tmp_path: Path) -> None:
    runs = _make_synthetic_runs(tmp_path)
    out = tmp_path / "report.html"

    data = extract_report_data(runs, mujou_sha="2590bc13b5e6")
    assert len(data["s1"]) == 7
    assert len(data["s2_1loop"]) == 12
    assert len(data["s2_summary"]) == 4
    assert len(data["s2_3loop"]) == 4
    assert len(data["s3"]) == 3
    assert "s1_uniform_glimpse" in data["img"]
    assert "s2_3loop_uniform_scene" in data["img"]
    assert "s3_pc_uniform_scene" in data["img"]

    html = render_report_html(data)
    assert "<!doctype html>" in html
    assert '<script type="application/json" id="data">' in html
    m = re.search(r'<script type="application/json" id="data">(.*?)</script>', html)
    assert m is not None
    parsed = json.loads(m.group(1).replace("<\\/", "</"))
    assert parsed["meta"]["mujou_sha"] == "2590bc13b5e6"

    written = build_report(runs, out, mujou_sha="2590bc13b5e6")
    assert written == out
    assert out.exists() and out.stat().st_size > 10_000


def test_build_report_handles_empty_runs_dir_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty_runs = tmp_path / "empty_runs"
    empty_runs.mkdir()
    out = tmp_path / "empty_report.html"
    rc = main(["--runs-dir", str(empty_runs), "--out", str(out)])
    assert rc == 0
    assert out.exists()
    captured = capsys.readouterr()
    assert "Wrote" in captured.out
