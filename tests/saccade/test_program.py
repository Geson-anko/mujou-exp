"""Integration tests for ``exp.saccade.program`` across BP, PC-ALM, backbones, and no-PA."""

import math
from pathlib import Path

import pytest
import torch

from exp.lib.png import read_png
from exp.saccade.compose import compose
from exp.saccade.program import SaccadeBuilt, SaccadeProgram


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
