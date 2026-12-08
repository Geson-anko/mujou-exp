"""Integration tests for ``exp.saccade.program`` across BP, PC-ALM, backbones, and no-PA."""

import json
import math
from pathlib import Path

import pytest
import torch

from exp.lib.png import read_png
from exp.lib.video_io import U8Writer
from exp.saccade.compose import compose
from exp.saccade.data import DATA_ENV, JpegPackWriter, U8FrameSource
from exp.saccade.eval import _open_sources_for_eval
from exp.saccade.program import (
    SaccadeBuilt,
    SaccadeProgram,
    _resolve_sources,
    schedule_of,
)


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
                    # act_pred_width=32 under muP (1/k_pred=8) amplifies fp32 RMSProp
                    # rounding on qkv.bias (~2e-4); float64 <1e-12 parity is in test_pc_net.py.
                    torch.testing.assert_close(p_bp, p_pc, rtol=5e-4, atol=5e-4)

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


class TestBatchedScalingAndLsdirProgram:
    def test_batched_gpu_fovea_synthetic_advance_visualize_and_resume(
        self, tmp_path: Path
    ) -> None:
        conf = compose(
            [
                "+experiment=tiny",
                "data.source=synthetic",
                "data.policy=r2",
                "data.batch_size=2",
                "data.static_steps=4",
                "data.chunk_size=2",
                "data.glimpse_micro_batch=2",
                "data.lag_sampling=uniform",
                "data.shuffle=true",
                "data.gpu_fovea=true",
                "data.synthetic_videos=1",
                "data.synthetic_frames=6",
                "data.synthetic_eval_frames=4",
                "model.wm_entry_mlp=true",
                "model.wm_pre_norm=true",
                "model.act_pred_depth=2",
                "measure.stage=s1",
                "measure.eval_n_frames=2",
                "measure.eval_n_queries=2",
                "measure.eval_depths=[1,2,4]",
                "measure.duration=1.6",
                "measure.every=0.8",
                "measure.ckpt_every=0.8",
                "ctl.log_every=0.4",
                "ctl.resume_every=0.8",
                "ctl.viz_every=0.8",
            ]
        )
        run_dir = tmp_path / "run_batched"
        run_dir.mkdir()
        ref = SaccadeProgram().build(conf, run_dir, None)
        assert isinstance(ref, SaccadeBuilt)
        try:
            assert ref.schedule.units == 4
            assert ref.schedule.seconds == pytest.approx(0.4)

            # Advance 1 chunk (mid-episode, sub_step == 2) then checkpoint & resume.
            ref.advance()
            viz_dir = run_dir / "viz" / "step1"
            ref.visualize(viz_dir)
            png = read_png(viz_dir / "recon.png")
            assert png.ndim == 3 and png.shape[2] == 3

            mujou_state, host_state = ref.resume_state()
            resumed_dir = tmp_path / "run_resumed"
            resumed_dir.mkdir()
            resumed = SaccadeProgram().build(
                conf, resumed_dir, {"mujou": mujou_state, "host": host_state}
            )
            assert isinstance(resumed, SaccadeBuilt)
            try:
                for _ in range(3):
                    ref.advance()
                    resumed.advance()

                for name, mod_ref in ref.modules().items():
                    mod_res = resumed.modules()[name]
                    for p_ref, p_res in zip(
                        mod_ref.parameters(), mod_res.parameters(), strict=True
                    ):
                        assert torch.equal(p_ref, p_res)

                log_ref = ref.log()
                log_res = resumed.log()
                assert log_ref == pytest.approx(log_res, rel=0.0, abs=0.0)
                assert math.isfinite(log_ref["elbo"] or math.nan)
                assert math.isfinite(log_ref["wm_loss"] or math.nan)

                val_row = ref.evaluate("val")
                assert ref.diverged(val_row) is None
                assert math.isfinite(val_row["val_rel_t4"])
            finally:
                resumed.close()
        finally:
            ref.close()

    def test_lsdir_s1_compose_and_lsdir_source_resolution(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        conf = compose(["+experiment=lsdir_s1"])
        assert conf.name == "saccade/lsdir_s1"
        assert conf.data.source == "lsdir"
        assert conf.data.batch_size == 16
        assert conf.data.glimpse_micro_batch == 256
        assert conf.data.static_steps == 32
        assert conf.data.chunk_size == 32
        assert conf.data.s_max == 128
        assert conf.data.lag_sampling == "uniform"
        assert conf.data.shuffle is True
        assert conf.data.gpu_fovea is True
        assert conf.data.policy == "r2"
        assert conf.model.backbone == "mingru"
        assert conf.model.wm_entry_mlp is True
        assert conf.model.wm_pre_norm is True
        assert conf.model.act_pred_depth == 1
        assert conf.optim.kind == "rmsprop"
        assert conf.optim.tau == pytest.approx(30000.0)
        assert conf.optim.tau_m == pytest.approx(460.8)
        assert conf.optim.tau_v == pytest.approx(5120.0)
        sched = schedule_of(conf)
        assert sched.units == 6000
        assert sched.seconds == pytest.approx(51.2)

        # Verify _resolve_sources handles source == "lsdir" with mixed jpeg_pack + u8 splits.
        data_root = tmp_path / "data"
        ds_dir = data_root / "lsdir-720p-test"
        gen = torch.Generator().manual_seed(7)
        with JpegPackWriter(ds_dir / "train", (3, 128, 128), {"split": "train"}) as w:
            for _ in range(4):
                w.append(
                    torch.randint(
                        0, 256, (3, 128, 128), generator=gen, dtype=torch.uint8
                    )
                )
        with U8Writer(ds_dir / "valid", (3, 128, 128), {"split": "valid"}) as w:
            for _ in range(2):
                w.append(
                    torch.randint(
                        0, 256, (3, 128, 128), generator=gen, dtype=torch.uint8
                    )
                )
        top_index = {
            "format": "jpeg_pack",
            "fps": 1.0,
            "width": 128,
            "height": 128,
            "videos": {
                "train": {"format": "jpeg_pack", "frames": 4},
                "valid": {"format": "u8", "frames": 2},
            },
        }
        (ds_dir / "index.json").write_text(json.dumps(top_index))
        monkeypatch.setenv(DATA_ENV, str(data_root))

        tiny_lsdir = compose(
            [
                "+experiment=lsdir_s1",
                "data.lsdir.data_version=lsdir-720p-test",
                "data.batch_size=2",
                "data.static_steps=4",
                "data.chunk_size=2",
                "data.src_width=128",
                "data.src_height=128",
                "data.retention_radius=16.0",
                "data.cutoff_radius=90.0",
                "model.d_belief=32",
                "model.wm_layers=2",
                "model.pa_width=64",
                "model.pa_heads=2",
                "model.pa_depth=2",
                "model.pa_pred_width=32",
                "model.pa_pred_heads=2",
                "model.act_pred_width=32",
                "model.act_pred_heads=2",
                "measure.eval_n_frames=2",
                "measure.eval_n_queries=2",
                "measure.eval_clip_len=4",
                "measure.eval_depths=[1,2,4]",
                "measure.duration=0.8",
                "measure.every=0.8",
                "measure.ckpt_every=0.8",
                "ctl.log_every=0.4",
                "ctl.resume_every=0.8",
                "ctl.viz_every=0.8",
            ]
        )
        tr_res, ev_res = _resolve_sources(tiny_lsdir)
        assert len(tr_res) == 1 and tr_res[0][0] == "train"
        assert len(tr_res[0][1]) == 4
        assert isinstance(ev_res, U8FrameSource)

        built = SaccadeProgram().build(tiny_lsdir, tmp_path / "run_lsdir", None)
        try:
            built.advance()
            built.advance()
            row = built.log()
            assert math.isfinite(row["elbo"] or math.nan)
        finally:
            built.close()
