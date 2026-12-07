"""Tests for ``exp.saccade.report.build_div2k`` using synthetic run directories."""

import base64
import io
import json
import re
from pathlib import Path

import pytest
import yaml
from PIL import Image

from exp.saccade.report.build_div2k import (
    build_report,
    extract_report_data,
    main,
    render_report_html,
)


def _write_fake_div2k_run(
    run_dir: Path,
    *,
    name: str,
    policy: str,
    seed: int = 0,
    backbone: str = "spatial_slot",
    use_pa: bool = True,
    learner: str = "bp",
    duration: float = 38400.0,
    val_rel: float = 0.75,
    scene_val_rel: float = 0.55,
    with_posthoc_jsonl: bool = True,
    with_pngs: bool = False,
    wide_png: bool = False,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "name": name,
        "seed": seed,
        "data": {
            "source": "div2k",
            "policy": policy,
            "static_steps": 32,
            "chunk_size": 16,
        },
        "model": {
            "learner": learner,
            "backbone": backbone,
            "use_pa": use_pa,
            "compile_model": learner == "bp",
            "d_belief": 1024 if backbone == "spatial_slot" else 512,
        },
        "optim": {"kind": "rmsprop", "tau": 100000.0},
        "measure": {"duration": duration},
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    eval_row = {
        "t": duration,
        "used": 8.0,
        "vae_mse": 0.0047,
        "pa_val_rel": 0.60 if use_pa else None,
        "pa_rank": 7.2 if use_pa else None,
        "wm_rank": 8.1,
        "val_rel": val_rel,
        "val_rel_no_action": 1.09,
        "val_rel_copy": 1.75,
        "val_rel_t1": val_rel + 0.10,
        "val_rel_t2": val_rel + 0.08,
        "val_rel_t4": val_rel + 0.04,
        "val_rel_t8": val_rel + 0.02,
        "val_rel_t16": val_rel + 0.01,
        "val_rel_t32": val_rel,
    }
    (run_dir / "evals.jsonl").write_text(json.dumps(eval_row) + "\n", encoding="utf-8")

    ph_dir = run_dir / "posthoc"
    ph_dir.mkdir(exist_ok=True)
    ph_row = {
        **eval_row,
        "fixed_val_rel": val_rel + 0.01,
        "ref_fixed_val_rel": val_rel + 0.005,
        "glimpse_val_rel": 0.053 if use_pa else 0.105,
        "scene_val_rel": scene_val_rel,
        "scene_lin_val_rel": scene_val_rel - 0.02,
        "scene_val_rel_t1": 0.88,
        "scene_val_rel_t2": 0.82,
        "scene_val_rel_t4": 0.72,
        "scene_val_rel_t8": 0.63,
        "scene_val_rel_t16": 0.56,
        "scene_val_rel_t32": scene_val_rel,
        "scene_lin_val_rel_t1": 0.87,
        "scene_lin_val_rel_t2": 0.77,
        "scene_lin_val_rel_t4": 0.66,
        "scene_lin_val_rel_t8": 0.59,
        "scene_lin_val_rel_t16": 0.53,
        "scene_lin_val_rel_t32": scene_val_rel - 0.02,
    }
    if with_posthoc_jsonl:
        (ph_dir / "evals.jsonl").write_text(json.dumps(ph_row) + "\n", encoding="utf-8")

    result_posthoc = {k: v for k, v in ph_row.items() if k != "ref_fixed_val_rel"}
    (run_dir / "result.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "t_end": duration,
                "final": {
                    "val": eval_row,
                    "posthoc": result_posthoc,
                    "timing": {"fps": 18.5},
                },
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "CODE.json").write_text(
        json.dumps({"snap": "594b0fbf637028c0", "mujou_base": "2590bc13b5e6"}),
        encoding="utf-8",
    )

    if with_pngs:
        ckpt_dir = ph_dir / f"{duration:.1f}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        width = 1040 if wide_png else 32
        Image.new("RGB", (width, 260 if wide_png else 16), (40, 80, 120)).save(
            ckpt_dir / "scene_recon.png"
        )
        Image.new("RGB", (width, 260 if wide_png else 16), (80, 120, 40)).save(
            ckpt_dir / "scene_lin_recon.png"
        )
        Image.new("RGB", (width, 910 if wide_png else 24), (100, 60, 140)).save(
            ckpt_dir / "scene_ctx_recon.png"
        )
        Image.new("RGB", (width, 390 if wide_png else 24), (120, 80, 40)).save(
            ckpt_dir / "glimpse_recon.png"
        )


def _make_synthetic_div2k_runs(root: Path) -> Path:
    runs = root / "runs"
    runs.mkdir()
    _write_fake_div2k_run(
        runs / "div2k-canary-v1" / "canary-s0",
        name="saccade/div2k-canary",
        policy="uniform",
        duration=320.0,
        val_rel=1.49,
        scene_val_rel=1.00,
        with_posthoc_jsonl=False,
    )
    for pol, vr, sr in (
        ("r2", 0.740, 0.511),
        ("uniform", 0.752, 0.603),
        ("roomba", 0.811, 0.702),
        ("fixation_saccade", 0.851, 0.750),
    ):
        _write_fake_div2k_run(
            runs / "div2k-d1-v1" / f"d1-{pol}-s0",
            name="saccade/div2k_s1",
            policy=pol,
            val_rel=vr,
            scene_val_rel=sr,
            with_pngs=True,
            wide_png=(pol == "r2"),
        )
    _write_fake_div2k_run(
        runs / "div2k-d1-v1" / "d1-mingru-s0",
        name="saccade/div2k-d1-mingru",
        policy="uniform",
        backbone="mingru",
        val_rel=0.755,
        scene_val_rel=0.660,
        with_pngs=True,
    )
    _write_fake_div2k_run(
        runs / "div2k-d1-v1" / "d1-window_vit-s0",
        name="saccade/div2k-d1-window_vit",
        policy="uniform",
        backbone="window_vit",
        val_rel=0.759,
        scene_val_rel=0.718,
        with_pngs=True,
    )

    for seed in (1, 2):
        for pol, vr, sr in (
            ("r2", 0.741, 0.504),
            ("uniform", 0.761, 0.574),
            ("roomba", 0.811, 0.702),
            ("fixation_saccade", 0.880, 0.751),
        ):
            _write_fake_div2k_run(
                runs / "div2k-d2-v1" / f"d2-{pol}-s{seed}",
                name="saccade/div2k_s1",
                policy=pol,
                seed=seed,
                val_rel=vr,
                scene_val_rel=sr,
            )
    _write_fake_div2k_run(
        runs / "div2k-d2-v1" / "d2-no_pa-s0",
        name="saccade/div2k-d2-no_pa",
        policy="uniform",
        use_pa=False,
        val_rel=0.790,
        scene_val_rel=0.615,
        with_pngs=True,
    )

    for pol, vr, sr in (("r2", 0.740, 0.517), ("uniform", 0.752, 0.602)):
        _write_fake_div2k_run(
            runs / "div2k-d3-v1" / f"d3-pc-{pol}-s0",
            name="saccade/div2k_pc",
            policy=pol,
            learner="pc-alm",
            val_rel=vr,
            scene_val_rel=sr,
            with_pngs=True,
        )
    return runs


class TestReportDiv2k:
    def test_synthetic_runs_roundtrip(self, tmp_path: Path) -> None:
        runs = _make_synthetic_div2k_runs(tmp_path)
        out = tmp_path / "report-div2k.html"

        data = extract_report_data(runs, mujou_sha="2590bc13b5e6")
        assert data["d0"]["canary"]["status"] == "completed"
        assert len(data["d1"]) == 6
        assert len(data["d2_all"]) == 12
        assert len(data["d2_summary"]) == 4
        assert data["d2_no_pa"]["arm"] == "no_pa"
        assert len(data["d3"]) == 2

        # Prefer posthoc/evals.jsonl so ref_fixed_val_rel is preserved.
        d1_r2 = next(r for r in data["d1"] if r["arm"] == "r2")
        assert d1_r2["posthoc"]["ref_fixed_val_rel"] == pytest.approx(0.745)

        # Wide 1040 px PNGs crop to 520 px native lossless PNG data URIs.
        r2_uri = data["img"]["d1_r2_scene_recon"]
        assert r2_uri.startswith("data:image/png;base64,")
        raw_png = base64.b64decode(r2_uri.split(",", 1)[1])
        with Image.open(io.BytesIO(raw_png)) as im:
            assert im.width == 520
            assert im.height == 260
        assert "d1_uniform_glimpse_recon" in data["img"]
        assert "d2_no_pa_glimpse_recon" in data["img"]
        assert "d3_pc_r2_scene_ctx_recon" in data["img"]

        html = render_report_html(data)
        assert "<!doctype html>" in html
        assert '<script type="application/json" id="data">' in html
        m = re.search(
            r'<script type="application/json" id="data">(.*?)</script>',
            html,
        )
        assert m is not None
        parsed = json.loads(m.group(1).replace("<\\/", "</"))
        assert parsed["meta"]["mujou_sha"] == "2590bc13b5e6"

        written = build_report(runs, out, mujou_sha="2590bc13b5e6")
        assert written == out
        assert out.exists() and out.stat().st_size > 10_000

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
