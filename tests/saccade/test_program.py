"""Integration tests for ``exp.saccade.program`` across BP, PC-ALM, backbones, and no-PA."""

import json
import math
from pathlib import Path

import pytest
import torch

from exp.lib.png import read_png
from exp.lib.video_io import U8Writer
from exp.saccade.compose import compose
from exp.saccade.data import DATA_ENV, U8FrameSource
from exp.saccade.eval import _open_sources_for_eval
from exp.saccade.program import SaccadeBuilt, SaccadeProgram, _resolve_sources


class TestSaccadeProgramVariants:
    @pytest.mark.parametrize(
        "extra_overrides",
        [
            ["model.learner=bp", "model.backbone=mingru"],
            ["model.learner=pc-alm", "model.backbone=mingru"],
            [
                "model.learner=bp",
                "model.backbone=mingru",
                "model.use_trace=true",
                "data.chunk_size=1",
                "measure.duration=0.4",
                "measure.every=0.2",
                "measure.ckpt_every=0.2",
                "ctl.log_every=0.2",
                "ctl.resume_every=0.2",
                "ctl.viz_every=0.2",
            ],
            ["model.learner=bp", "model.backbone=window_vit"],
            [
                "model.learner=bp",
                "model.backbone=spatial_slot",
                "model.wm_mem_grid=2",
                "model.wm_d_slot=8",
                "model.wm_entry_hidden=16",
                "model.d_belief=32",
            ],
            [
                "model.learner=pc-alm",
                "model.backbone=spatial_slot",
                "model.wm_mem_grid=2",
                "model.wm_d_slot=8",
                "model.wm_entry_hidden=16",
                "model.d_belief=32",
            ],
            ["model.learner=bp", "model.use_pa=false"],
        ],
    )
    def test_program_builds_advances_logs_evaluates_and_visualizes(
        self, tmp_path: Path, extra_overrides: list[str]
    ) -> None:
        conf = compose(["+experiment=tiny", *extra_overrides])
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        built = SaccadeProgram().build(conf, run_dir, None)
        assert isinstance(built, SaccadeBuilt)
        try:
            s = built.schedule
            assert s.units >= 1
            for _ in range(s.units):
                built.advance()

            log_row = built.log()
            assert math.isfinite(log_row["elbo"] or math.nan)
            assert math.isfinite(log_row["log_sigma"] or math.nan)
            if conf.model.use_pa:
                assert log_row["pa_loss"] is not None
            else:
                assert log_row["pa_loss"] is None

            val_row = built.evaluate("val")
            assert built.diverged(val_row) is None
            obj = built.objective(val_row, diverged=False)
            assert obj is not None and math.isfinite(obj)

            viz_dir = run_dir / "viz" / "step"
            built.visualize(viz_dir)
            png = read_png(viz_dir / "recon.png")
            assert png.ndim == 3 and png.shape[2] == 3
        finally:
            built.close()

    def test_bp_and_pc_alm_produce_matching_metrics_on_tiny_stream(
        self, tmp_path: Path
    ) -> None:
        bp_conf = compose(["+experiment=tiny", "model.learner=bp", "seed=5"])
        pc_conf = compose(["+experiment=tiny", "model.learner=pc-alm", "seed=5"])

        bp = SaccadeProgram().build(bp_conf, tmp_path / "bp", None)
        pc_b = SaccadeProgram().build(pc_conf, tmp_path / "pc", None)
        try:
            for _ in range(bp.schedule.units):
                bp.advance()
                pc_b.advance()

            for name, m_bp in bp.modules().items():
                m_pc = pc_b.modules()[name]
                for p_bp, p_pc in zip(
                    m_bp.parameters(), m_pc.parameters(), strict=True
                ):
                    torch.testing.assert_close(p_bp, p_pc, rtol=1e-4, atol=1e-4)

            row_bp = bp.evaluate("val")
            row_pc = pc_b.evaluate("val")
            assert row_bp["val_rel"] == pytest.approx(
                row_pc["val_rel"], rel=1e-4, abs=1e-4
            )
        finally:
            bp.close()
            pc_b.close()

    def test_posthoc_final_runs_at_end(self, tmp_path: Path) -> None:
        conf = compose(["+experiment=tiny", "measure.posthoc_final=true"])
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        built = SaccadeProgram().build(conf, run_dir, None)
        try:
            for _ in range(built.schedule.units):
                built.advance()
            fin = built.final()
            assert "posthoc" in fin
            assert "fixed_val_rel" in fin["posthoc"]
            assert (run_dir / "posthoc" / "scene_recon.png").is_file()
        finally:
            built.close()

    @pytest.mark.parametrize("learner", ["bp", "pc-alm"])
    def test_div2k_u8_source_resolution_and_spatial_slot_tiny_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, learner: str
    ) -> None:
        data_root = tmp_path / "data"
        ds_dir = data_root / "div2k-720p-test"
        gen = torch.Generator().manual_seed(12)
        for split, n_frames in (("train", 4), ("valid", 4)):
            with U8Writer(ds_dir / split, (3, 256, 256), {"split": split}) as writer:
                for _ in range(n_frames):
                    frame = torch.randint(
                        0, 256, (3, 256, 256), generator=gen, dtype=torch.uint8
                    )
                    writer.append(frame)
        top_index = {
            "format": "u8",
            "fps": 1.0,
            "width": 256,
            "height": 256,
            "videos": {
                "train": {"format": "u8", "frames": 4},
                "valid": {"format": "u8", "frames": 4},
            },
        }
        (ds_dir / "index.json").write_text(json.dumps(top_index))
        monkeypatch.setenv(DATA_ENV, str(data_root))

        conf = compose(
            [
                "+experiment=tiny",
                f"model.learner={learner}",
                "model.backbone=spatial_slot",
                "model.wm_mem_grid=2",
                "model.wm_d_slot=8",
                "model.wm_entry_hidden=16",
                "model.d_belief=32",
                "data.source=div2k",
                "data.div2k.data_version=div2k-720p-test",
                "data.static_steps=4",
                "data.chunk_size=2",
                "data.src_width=256",
                "data.src_height=256",
                "data.out_size=128",
                "data.retention_radius=16.0",
                "data.cutoff_radius=180.0",
                "measure.stage=s1",
                "measure.duration=0.4",
                "measure.every=0.4",
                "measure.ckpt_every=0.4",
                "measure.eval_n_frames=2",
                "measure.eval_n_queries=2",
                "measure.eval_depths=[1,2,4]",
                "ctl.log_every=0.2",
                "ctl.resume_every=0.4",
                "ctl.viz_every=0.4",
            ]
        )

        tr_res, ev_res = _resolve_sources(conf)
        assert len(tr_res) == 1 and tr_res[0][0] == "train"
        assert isinstance(tr_res[0][1], U8FrameSource)
        assert isinstance(ev_res, U8FrameSource)

        tr_ev, ev_ev = _open_sources_for_eval(conf)
        assert len(tr_ev) == 1 and isinstance(tr_ev[0], U8FrameSource)
        assert isinstance(ev_ev, U8FrameSource)

        run_dir = tmp_path / f"run_{learner}"
        run_dir.mkdir()
        built = SaccadeProgram().build(conf, run_dir, None)
        try:
            for _ in range(built.schedule.units):
                built.advance()
            log_row = built.log()
            assert math.isfinite(log_row["elbo"] or math.nan)
            val_row = built.evaluate("val")
            assert built.diverged(val_row) is None
            assert math.isfinite(val_row["val_rel_t1"])
            assert math.isfinite(val_row["val_rel_t4"])
            assert val_row["val_rel"] == pytest.approx(val_row["val_rel_t4"])
        finally:
            built.close()
