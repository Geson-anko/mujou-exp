"""Tests for ``exp.saccade.pretrain``: bundles, guards, PretrainProgram E2E/resume, and SaccadeProgram init+freeze."""

import json
import math
from pathlib import Path

import pytest
import torch
from torch import nn

from exp.lib import ckpt
from exp.lib.png import read_png
from exp.lib.rundir import Exit, verify_manifest
from exp.saccade import runner
from exp.saccade.compose import compose, to_dict
from exp.saccade.pa import PA_GRID, build_pa
from exp.saccade.pretrain import (
    BUNDLE_FORMAT_VERSION,
    PretrainBuilt,
    PretrainProgram,
    load_pretrained_vae_pa,
    pretrain_schedule_of,
    save_pretrained_vae_pa,
)
from exp.saccade.program import SaccadeBuilt, SaccadeProgram
from exp.saccade.vae import build_vae


@pytest.fixture(autouse=True)
def _mock_runner_free_threaded_and_omp(monkeypatch: pytest.MonkeyPatch) -> None:
    """Earlier tests in the pytest session may have loaded torch._dynamo."""
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setattr(runner, "assert_free_threaded", lambda where: None)


def _tiny_pretrain_overrides(*extra: str) -> list[str]:
    # batch_size=2, pretrain_k_gaze=2, time.frame=0.1 -> advance_dt = 0.4 s/step
    return [
        "+experiment=pretrain_vae_pa",
        "data.source=synthetic",
        "data.synthetic_frames=10",
        "data.synthetic_eval_frames=8",
        "data.src_width=256",
        "data.src_height=256",
        "data.batch_size=2",
        "data.pretrain_k_gaze=2",
        "data.glimpse_micro_batch=2",
        "data.pretrain_variable_fovea=true",
        "data.pretrain_r_min=8.0",
        "data.pretrain_r_max=32.0",
        "data.pretrain_big_r_min=120.0",
        "data.pretrain_big_r_max=400.0",
        "data.pa_mask_mode=multi_block",
        "model.compile_model=false",
        "model.precision=fp32",
        "model.vae_width=8",
        "model.pa_width=64",
        "model.pa_heads=2",
        "model.pa_depth=2",
        "model.pa_pred_width=32",
        "model.pa_pred_heads=2",
        "model.pa_pred_depth=1",
        "optim.vae_tau=50.0",
        "optim.pa_tau=50.0",
        "optim.vae_warmup_s=0.4",
        "optim.pa_warmup_s=0.4",
        "measure.duration=0.8",
        "measure.every=0.4",
        "measure.ckpt_every=0.4",
        "ctl.log_every=0.4",
        "ctl.resume_every=0.4",
        "ctl.viz_every=0.4",
        *extra,
    ]


def _write_job(
    run_dir: Path, overrides: list[str], *, run_id: str = "pretrain-test"
) -> Path:
    conf = compose(overrides)
    run_dir.mkdir(parents=True, exist_ok=True)
    job = {
        "run_id": run_id,
        "group": "g0",
        "program": conf.program,
        "config": to_dict(conf),
        "code": {"snap": "test"},
    }
    path = run_dir / "job.json"
    path.write_text(json.dumps(job))
    return path


class _SimulatedCompiledWrapper(nn.Module):
    """Minimal ``torch.compile``-like wrapper exposing ``_orig_mod`` and ``_orig_mod.`` keys."""

    def __init__(self, mod: nn.Module) -> None:
        super().__init__()
        self._orig_mod = mod


class TestPretrainBundleRoundTrip:
    @pytest.mark.parametrize(
        "variable_fovea", [True, False], ids=["random_r_R", "fixed"]
    )
    def test_save_load_bundle_roundtrip_metadata_and_orig_mod_stripping(
        self, tmp_path: Path, variable_fovea: bool
    ) -> None:
        conf = compose(
            _tiny_pretrain_overrides(
                f"data.pretrain_variable_fovea={str(variable_fovea).lower()}",
                "data.retention_radius=24.0",
                "data.cutoff_radius=360.0",
            )
        )
        vae = build_vae(
            seed=7,
            patch=conf.model.vae_patch,
            channels=conf.model.vae_channels,
            width=conf.model.vae_width,
        )
        pa_enc, pa_pred = build_pa(
            seed=8,
            dim_in=4 * conf.model.vae_channels,
            grid=PA_GRID,
            width=conf.model.pa_width,
            heads=conf.model.pa_heads,
            depth=conf.model.pa_depth,
            pred_width=conf.model.pa_pred_width,
            pred_heads=conf.model.pa_pred_heads,
            pred_depth=conf.model.pa_pred_depth,
        )

        # Save through simulated compiled wrappers (with _orig_mod attribute).
        bundle_dir = tmp_path / "bundle_from_compiled"
        pt_path, meta_path = save_pretrained_vae_pa(
            bundle_dir,
            vae=_SimulatedCompiledWrapper(vae),  # type: ignore[arg-type]
            pa_encoder=_SimulatedCompiledWrapper(pa_enc),  # type: ignore[arg-type]
            pa_predictor=_SimulatedCompiledWrapper(pa_pred),  # type: ignore[arg-type]
            conf=conf,
            meta={"frame": 3, "t": 1.2, "group": "grp-1"},
        )
        assert pt_path.is_file()
        assert meta_path.is_file()

        payload = torch.load(pt_path, map_location="cpu", weights_only=True)
        for sec in ("vae", "pa_encoder", "pa_predictor"):
            assert not any("_orig_mod." in k for k in payload[sec]), (
                f"found _orig_mod. in saved {sec}"
            )

        meta = json.loads(meta_path.read_text())
        for field in (
            "format_version",
            "patch_size",
            "in_channels",
            "vae_latent_dim",
            "vae_width",
            "pa_dim",
            "pa_depth",
            "pa_heads",
            "pa_pred_dim",
            "pa_pred_depth",
            "pa_pred_heads",
            "out_size",
            "foveation_mode",
            "r_bounds",
            "R_bounds",
            "retention_radius",
            "cutoff_radius",
            "frame",
            "t",
            "group",
            "seed",
            "mujou_sha",
            "git_sha",
        ):
            assert field in meta, f"missing metadata field {field}"
        assert meta["format_version"] == BUNDLE_FORMAT_VERSION
        assert meta["frame"] == 3
        assert meta["t"] == pytest.approx(1.2)
        assert meta["group"] == "grp-1"
        if variable_fovea:
            assert meta["foveation_mode"] == "random_r_R"
            assert meta["r_bounds"] == [8.0, 32.0]
            assert meta["R_bounds"] == [120.0, 400.0]
        else:
            assert meta["foveation_mode"] == "fixed"
            assert meta["r_bounds"] == [24.0, 24.0]
            assert meta["R_bounds"] == [360.0, 360.0]

        # 1. Load clean bundle into fresh uncompiled modules.
        vae_u = build_vae(
            seed=99,
            patch=conf.model.vae_patch,
            channels=conf.model.vae_channels,
            width=conf.model.vae_width,
        )
        enc_u, pred_u = build_pa(
            seed=99,
            dim_in=4 * conf.model.vae_channels,
            grid=PA_GRID,
            width=conf.model.pa_width,
            heads=conf.model.pa_heads,
            depth=conf.model.pa_depth,
            pred_width=conf.model.pa_pred_width,
            pred_heads=conf.model.pa_pred_heads,
            pred_depth=conf.model.pa_pred_depth,
        )
        loaded_meta = load_pretrained_vae_pa(
            bundle_dir,
            vae=vae_u,
            pa_encoder=enc_u,
            pa_predictor=pred_u,
            conf=conf,
        )
        assert loaded_meta["foveation_mode"] == meta["foveation_mode"]
        for m_ref, m_got in ((vae, vae_u), (pa_enc, enc_u), (pa_pred, pred_u)):
            for p_ref, p_got in zip(
                m_ref.parameters(), m_got.parameters(), strict=True
            ):
                assert torch.equal(p_ref, p_got)

        # 2. Load clean bundle into simulated compiled wrappers (_orig_mod resolution).
        vae_w = build_vae(
            seed=123,
            patch=conf.model.vae_patch,
            channels=conf.model.vae_channels,
            width=conf.model.vae_width,
        )
        enc_w, pred_w = build_pa(
            seed=123,
            dim_in=4 * conf.model.vae_channels,
            grid=PA_GRID,
            width=conf.model.pa_width,
            heads=conf.model.pa_heads,
            depth=conf.model.pa_depth,
            pred_width=conf.model.pa_pred_width,
            pred_heads=conf.model.pa_pred_heads,
            pred_depth=conf.model.pa_pred_depth,
        )
        load_pretrained_vae_pa(
            pt_path,
            vae=_SimulatedCompiledWrapper(vae_w),  # type: ignore[arg-type]
            pa_encoder=_SimulatedCompiledWrapper(enc_w),  # type: ignore[arg-type]
            pa_predictor=_SimulatedCompiledWrapper(pred_w),  # type: ignore[arg-type]
            conf=conf,
        )
        for m_ref, m_got in ((vae, vae_w), (pa_enc, enc_w), (pa_pred, pred_w)):
            for p_ref, p_got in zip(
                m_ref.parameters(), m_got.parameters(), strict=True
            ):
                assert torch.equal(p_ref, p_got)

        # 3. Load a .pt payload containing _orig_mod. keys into uncompiled modules.
        dirty_pt = tmp_path / "dirty_orig_mod.pt"
        dirty_payload = {
            "format_version": BUNDLE_FORMAT_VERSION,
            "vae": {f"_orig_mod.{k}": v for k, v in payload["vae"].items()},
            "pa_encoder": {
                f"_orig_mod.{k}": v for k, v in payload["pa_encoder"].items()
            },
            "pa_predictor": {
                f"_orig_mod.{k}": v for k, v in payload["pa_predictor"].items()
            },
            "meta": meta,
        }
        torch.save(dirty_payload, dirty_pt)
        vae_d = build_vae(seed=555, width=conf.model.vae_width)
        enc_d, pred_d = build_pa(
            seed=555,
            width=conf.model.pa_width,
            heads=conf.model.pa_heads,
            depth=conf.model.pa_depth,
            pred_width=conf.model.pa_pred_width,
            pred_heads=conf.model.pa_pred_heads,
            pred_depth=conf.model.pa_pred_depth,
        )
        load_pretrained_vae_pa(
            dirty_pt, vae=vae_d, pa_encoder=enc_d, pa_predictor=pred_d, conf=conf
        )
        for m_ref, m_got in ((vae, vae_d), (pa_enc, enc_d), (pa_pred, pred_d)):
            for p_ref, p_got in zip(
                m_ref.parameters(), m_got.parameters(), strict=True
            ):
                assert torch.equal(p_ref, p_got)

    def test_load_pretrained_raises_structured_value_error_on_mismatch(
        self, tmp_path: Path
    ) -> None:
        conf = compose(_tiny_pretrain_overrides())
        vae = build_vae(seed=1, width=conf.model.vae_width)
        pa_enc, pa_pred = build_pa(
            seed=2,
            width=conf.model.pa_width,
            heads=conf.model.pa_heads,
            depth=conf.model.pa_depth,
            pred_width=conf.model.pa_pred_width,
            pred_heads=conf.model.pa_pred_heads,
            pred_depth=conf.model.pa_pred_depth,
        )
        bundle_dir = tmp_path / "bundle"
        save_pretrained_vae_pa(
            bundle_dir, vae=vae, pa_encoder=pa_enc, pa_predictor=pa_pred, conf=conf
        )

        # Architecture mismatch (pa_dim & pa_depth & vae_latent_dim)
        bad_vae = build_vae(seed=1, channels=4, width=conf.model.vae_width)
        bad_enc, bad_pred = build_pa(
            seed=2,
            dim_in=16,
            width=128,
            heads=4,
            depth=3,
            pred_width=32,
            pred_heads=2,
        )
        with pytest.raises(ValueError) as exc_info:
            load_pretrained_vae_pa(
                bundle_dir, vae=bad_vae, pa_encoder=bad_enc, pa_predictor=bad_pred
            )
        msg = str(exc_info.value)
        for expected_field in ("vae_latent_dim", "pa_dim", "pa_depth", "pa_heads"):
            assert expected_field in msg

        # out_size mismatch via conf
        bad_out_conf = compose(_tiny_pretrain_overrides("data.out_size=64"))
        with pytest.raises(ValueError, match="out_size"):
            load_pretrained_vae_pa(
                bundle_dir,
                vae=vae,
                pa_encoder=pa_enc,
                pa_predictor=pa_pred,
                conf=bad_out_conf,
            )


class TestPretrainBuiltAndProgram:
    def test_pretrain_built_rejects_lsdir_valid_split(self, tmp_path: Path) -> None:
        conf = compose(
            [
                "+experiment=pretrain_vae_pa",
                "data.lsdir.valid_split=valid",
                "model.compile_model=false",
                "model.precision=fp32",
            ]
        )
        with pytest.raises(ValueError, match="div2k_train"):
            PretrainBuilt(conf, tmp_path / "forbidden", None)

    @pytest.mark.parametrize("pretrain_optim", ["adamw", "step_adamw_cosine"])
    def test_pretrain_program_runner_e2e_bundles_and_resume_equivalence(
        self, tmp_path: Path, pretrain_optim: str
    ) -> None:
        overrides = _tiny_pretrain_overrides(
            f"optim.pretrain_optim={pretrain_optim}",
            "optim.pretrain_lr=1e-3",
            "optim.pretrain_decay_steps=4",
        )
        conf = compose(overrides)
        sched = pretrain_schedule_of(conf)
        assert sched.units == 2
        assert sched.seconds == pytest.approx(0.4)

        run_dir = tmp_path / f"run_{pretrain_optim}"
        job = _write_job(run_dir, overrides, run_id=f"pretrain-{pretrain_optim}")
        rc = runner.run(PretrainProgram(), job, attempt=1)
        assert rc == Exit.OK

        verify_manifest(run_dir)
        result = json.loads((run_dir / "result.json").read_text())
        assert result["status"] == "completed"
        assert "pretrain_eval" in result["final"]

        # Milestone ckpt bundles, best bundle, and final bundle must all exist.
        for t_val in (0.4, 0.8):
            t_tag = f"{t_val:09.1f}"
            ckpt_pt = run_dir / "ckpt" / t_tag / "pretrained_vae_pa.pt"
            ckpt_meta = run_dir / "ckpt" / t_tag / "pretrained_vae_pa.meta.json"
            assert ckpt_pt.is_file()
            assert ckpt_meta.is_file()

        assert (run_dir / "pretrained_vae_pa_best.pt").is_file()
        assert (run_dir / "pretrained_vae_pa_best.meta.json").is_file()
        assert (run_dir / "pretrained_vae_pa.pt").is_file()
        assert (run_dir / "pretrained_vae_pa.meta.json").is_file()
        assert (run_dir / "viz" / "00000.4" / "recon.png").is_file()
        assert (run_dir / "pretrain_eval" / "pretrain_multiscale.png").is_file()
        assert (run_dir / "pretrain_eval" / "pretrain_hemifield.png").is_file()

        stream_rows = [
            json.loads(line)
            for line in (run_dir / "stream.jsonl").read_text().splitlines()
            if line.strip()
        ]
        assert len(stream_rows) == 2
        for s_row in stream_rows:
            for key in ("elbo", "nll", "kl", "sq", "pa_loss", "used", "log_sigma"):
                assert s_row[key] is not None and math.isfinite(s_row[key])

        # Mid-run resume equivalence (step 1 -> resume -> step 2).
        whole_dir = tmp_path / f"whole_{pretrain_optim}"
        resumed_dir = tmp_path / f"resumed_{pretrain_optim}"
        whole_dir.mkdir()
        resumed_dir.mkdir()

        built_whole = PretrainProgram().build(conf, whole_dir, None)
        try:
            built_whole.advance()
            mujou_state, host_state = built_whole.resume_state()
            ckpt.save_resume(
                resumed_dir,
                group="g_res",
                frame=1,
                mujou_state=mujou_state,
                host=host_state,
                offsets={},
            )
            loaded = ckpt.load_resume(resumed_dir, group="g_res")
            assert loaded is not None

            built_res = PretrainProgram().build(conf, resumed_dir, loaded)
            try:
                built_whole.advance()
                built_res.advance()

                for name, mod_w in built_whole.modules().items():
                    mod_r = built_res.modules()[name]
                    for pw, pr in zip(
                        mod_w.parameters(), mod_r.parameters(), strict=True
                    ):
                        assert torch.equal(pw, pr)

                assert built_whole.log() == pytest.approx(
                    built_res.log(), rel=0.0, abs=0.0
                )
                assert built_whole.evaluate("val") == pytest.approx(
                    built_res.evaluate("val"), rel=0.0, abs=0.0
                )
            finally:
                built_res.close()
        finally:
            built_whole.close()


class TestSaccadeProgramInitAndFreeze:
    @pytest.mark.parametrize("learner", ["bp", "pc-alm"])
    def test_saccade_program_init_vae_pa_from_freeze_and_resume_does_not_overwrite(
        self, tmp_path: Path, learner: str
    ) -> None:
        # 1. Create two distinct pretrained bundles (seed=10 and seed=99).
        pre_conf_a = compose(_tiny_pretrain_overrides("seed=10"))
        pre_dir_a = tmp_path / "pre_a"
        pre_dir_a.mkdir()
        pre_a = PretrainProgram().build(pre_conf_a, pre_dir_a, None)
        try:
            pre_a.advance()
            pre_a.final()
        finally:
            pre_a.close()

        pre_conf_b = compose(_tiny_pretrain_overrides("seed=99"))
        pre_dir_b = tmp_path / "pre_b"
        pre_dir_b.mkdir()
        pre_b = PretrainProgram().build(pre_conf_b, pre_dir_b, None)
        try:
            pre_b.advance()
            pre_b.final()
        finally:
            pre_b.close()

        bundle_a = pre_dir_a / "pretrained_vae_pa.pt"
        bundle_b = pre_dir_b / "pretrained_vae_pa.pt"
        payload_a = torch.load(bundle_a, map_location="cpu", weights_only=True)

        # 2. Build SaccadeProgram with init_vae_pa_from=bundle_a and freeze_vae_pa=True.
        sac_overrides = [
            "+experiment=tiny",
            f"model.learner={learner}",
            f"model.init_vae_pa_from={bundle_a}",
            "model.freeze_vae_pa=true",
            "measure.duration=0.8",
            "measure.every=0.8",
            "measure.ckpt_every=0.8",
            "ctl.log_every=0.4",
            "ctl.resume_every=0.4",
        ]
        sac_conf = compose(sac_overrides)
        sac_dir = tmp_path / f"sac_{learner}"
        sac_dir.mkdir()
        built = SaccadeProgram().build(sac_conf, sac_dir, None)
        assert isinstance(built, SaccadeBuilt)
        try:
            # Loaded Stage 1/2 weights must equal bundle_a and have requires_grad=False.
            for mod_name, payload_key in (
                ("vae", "vae"),
                ("pa_enc", "pa_encoder"),
                ("pa_pred", "pa_predictor"),
            ):
                mod = built.modules()[mod_name]
                for p in mod.parameters():
                    assert p.requires_grad is False
                for k, v in mod.state_dict().items():
                    assert torch.equal(v, payload_a[payload_key][k])

            wm_before = [
                p.detach().clone() for p in built.models.world_model.parameters()
            ]
            act_before = [
                p.detach().clone() for p in built.models.action_predictor.parameters()
            ]

            built.advance()

            # Stage 1/2 weights stay bit-exact; Stage 3 weights update.
            for mod_name, payload_key in (
                ("vae", "vae"),
                ("pa_enc", "pa_encoder"),
                ("pa_pred", "pa_predictor"),
            ):
                for k, v in built.modules()[mod_name].state_dict().items():
                    assert torch.equal(v, payload_a[payload_key][k])

            assert any(
                not torch.equal(p, p0)
                for p, p0 in zip(
                    built.models.world_model.parameters(), wm_before, strict=True
                )
            )
            assert any(
                not torch.equal(p, p0)
                for p, p0 in zip(
                    built.models.action_predictor.parameters(), act_before, strict=True
                )
            )

            log_row = built.log()
            assert math.isfinite(log_row["wm_loss"] or math.nan)
            assert log_row["elbo"] == 0.0
            assert log_row["pa_loss"] == 0.0

            # 3. Verify resume does NOT overwrite resumed weights with init_vae_pa_from.
            mujou_state, host_state = built.resume_state()
            ckpt.save_resume(
                sac_dir,
                group="g_sac",
                frame=1,
                mujou_state=mujou_state,
                host=host_state,
                offsets={},
            )
            loaded_resume = ckpt.load_resume(sac_dir, group="g_sac")
            assert loaded_resume is not None

            # Point init_vae_pa_from to bundle_b (different weights) during resume!
            sac_conf_other_init = compose(
                [
                    *sac_overrides,
                    f"model.init_vae_pa_from={bundle_b}",
                ]
            )
            res_dir = tmp_path / f"sac_res_{learner}"
            res_dir.mkdir()
            resumed = SaccadeProgram().build(
                sac_conf_other_init, res_dir, loaded_resume
            )
            try:
                # Resumed Stage 1/2 weights must STILL match bundle_a (from resume), NOT bundle_b!
                for mod_name, payload_key in (
                    ("vae", "vae"),
                    ("pa_enc", "pa_encoder"),
                    ("pa_pred", "pa_predictor"),
                ):
                    for k, v in resumed.modules()[mod_name].state_dict().items():
                        assert torch.equal(v, payload_a[payload_key][k])
                # Stage 3 resumed weights also match built's post-step-1 weights.
                for p_b, p_r in zip(
                    built.models.world_model.parameters(),
                    resumed.models.world_model.parameters(),
                    strict=True,
                ):
                    assert torch.equal(p_b, p_r)

                # Subsequent advance remains identical between built and resumed.
                built.advance()
                resumed.advance()
                for p_b, p_r in zip(
                    built.models.world_model.parameters(),
                    resumed.models.world_model.parameters(),
                    strict=True,
                ):
                    assert torch.equal(p_b, p_r)
                recon_dir = res_dir / "viz"
                resumed.visualize(recon_dir)
                assert read_png(recon_dir / "recon.png").ndim == 3
            finally:
                resumed.close()
        finally:
            built.close()

    def test_saccade_program_batched_frozen_bp_updates_wm_only(
        self, tmp_path: Path
    ) -> None:
        """Batched ``B_img > 1`` frozen BP skips unused noise reshape and trains WM."""
        sac_overrides = [
            "+experiment=tiny",
            "data.source=synthetic",
            "data.synthetic_videos=1",
            "data.synthetic_frames=8",
            "data.synthetic_eval_frames=16",
            "measure.stage=s1",
            "data.src_width=256",
            "data.src_height=256",
            "data.out_size=128",
            "data.retention_radius=16.0",
            "data.cutoff_radius=128.0",
            "data.batch_size=2",
            "data.static_steps=4",
            "data.chunk_size=4",
            "data.glimpse_micro_batch=4",
            "data.gpu_fovea=true",
            "model.learner=bp",
            "model.freeze_vae_pa=true",
            "model.vae_patch=8",
            "model.vae_channels=8",
            "model.vae_width=8",
            "model.pa_width=16",
            "model.pa_heads=2",
            "model.pa_depth=1",
            "model.pa_pred_width=16",
            "model.pa_pred_heads=2",
            "model.pa_pred_depth=1",
            "model.d_belief=16",
            "model.wm_layers=1",
            "model.act_pred_width=16",
            "model.act_pred_heads=2",
            "model.act_pred_depth=1",
            "model.precision=fp32",
            "model.compile_model=false",
            "optim.kind=adamw",
            "optim.tau=50.0",
            "measure.duration=1.6",
            "measure.every=1.6",
            "measure.eval_n_frames=2",
            "measure.eval_n_queries=2",
            "measure.eval_clip_len=4",
            "measure.eval_depths=[1,2,4]",
        ]
        conf = compose(sac_overrides)
        run_dir = tmp_path / "batched_frozen_bp"
        run_dir.mkdir()
        built = SaccadeProgram().build(conf, run_dir, None)
        try:
            vae_before = [p.detach().clone() for p in built.models.vae.parameters()]
            assert built.models.pa_encoder is not None
            pa_before = [
                p.detach().clone() for p in built.models.pa_encoder.parameters()
            ]
            wm_before = [
                p.detach().clone() for p in built.models.world_model.parameters()
            ]

            built.advance()
            log_row = built.log()
            assert log_row["elbo"] == 0.0
            assert log_row["pa_loss"] == 0.0
            assert log_row["wm_loss"] is not None and math.isfinite(log_row["wm_loss"])

            for b, a in zip(vae_before, built.models.vae.parameters(), strict=True):
                assert torch.equal(b, a)
            for b, a in zip(
                pa_before, built.models.pa_encoder.parameters(), strict=True
            ):
                assert torch.equal(b, a)
            assert any(
                not torch.equal(b, a)
                for b, a in zip(
                    wm_before, built.models.world_model.parameters(), strict=True
                )
            )
        finally:
            built.close()

    def test_repo_shas_never_leaks_parent_sha_into_mujou_sha(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from exp.saccade import pretrain as pretrain_mod

        fake_root = tmp_path / "snap"
        (fake_root / "mujou").mkdir(parents=True)
        (fake_root / "CODE.json").write_text(
            json.dumps(
                {
                    "snap": "deadbeef1234",
                    "mujou_base": "2590bc13b5e6be91edb2d99b4abff037562a4ad3",
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr(pretrain_mod, "_REPO_ROOT", fake_root)
        monkeypatch.chdir(fake_root)
        pretrain_mod._repo_shas.cache_clear()
        try:
            git_sha, mujou_sha = pretrain_mod._repo_shas()
            assert git_sha == "deadbeef1234"
            assert mujou_sha == "2590bc13b5e6be91edb2d99b4abff037562a4ad3"
            assert git_sha != mujou_sha
        finally:
            pretrain_mod._repo_shas.cache_clear()
