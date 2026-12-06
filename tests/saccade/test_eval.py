"""Tests for ``exp.saccade.eval`` (Zurich 3-axis eval, baselines, ridge readout, decoders)."""

import json
import math
from pathlib import Path

import pytest
import torch

from exp.lib import ckpt
from exp.lib.png import read_png
from exp.saccade.compose import compose, to_dict
from exp.saccade.data import SyntheticVideoSource
from exp.saccade.eval import (
    GlimpseDecoder,
    SceneDecoder,
    ZurichEvalSet,
    _collect_posthoc_samples,
    apply_tokenwise_ridge,
    build_models,
    build_s1_eval_set,
    build_s2_eval_set,
    evaluate_checkpoint,
    fit_glimpse_decoder,
    fit_scene_decoder,
    fit_tokenwise_ridge,
    main as eval_main,
)


class TestS1AndS2EvalSets:
    def test_s1_eval_set_common_queries_depths_and_baselines(self) -> None:
        conf = compose(
            [
                "+experiment=tiny",
                "data.static_steps=8",
                "measure.stage=s1",
                "measure.eval_n_frames=4",
                "measure.eval_n_queries=4",
                "measure.eval_depths=[1,2,4]",
            ]
        )
        ev_src = SyntheticVideoSource(16, height=480, width=854, seed=7)
        s1 = build_s1_eval_set(
            ev_src,
            n_frames=4,
            n_queries=4,
            depths=(1, 2, 4),
        )
        assert s1.frames.shape == (4, 3, 480, 854)
        assert s1.target_actions.shape == (4, 4, 2)
        assert s1.target_obs.shape == (4, 4, 3, 128, 128)

        models = build_models(conf)
        row = s1.evaluate(models, policy="uniform", precision="fp32")
        for key in (
            "used",
            "vae_mse",
            "log_sigma",
            "pa_val_rel",
            "pa_rank",
            "wm_rank",
            "val_rel_t1",
            "val_rel_t2",
            "val_rel_t4",
            "val_rel",
            "val_rel_no_action",
            "val_rel_copy",
            "objective",
        ):
            assert key in row
            assert math.isfinite(row[key])
        assert row["val_rel"] == pytest.approx(row["val_rel_t4"])
        assert row["pa_rank"] >= 1.0
        assert row["wm_rank"] >= 1.0

    @pytest.mark.parametrize(
        ("backbone", "use_pa"),
        [("mingru", True), ("window_vit", True), ("mingru", False)],
    )
    def test_s2_eval_set_three_axis_and_near_far(
        self, backbone: str, use_pa: bool
    ) -> None:
        conf = compose(
            [
                "+experiment=tiny",
                f"model.backbone={backbone}",
                f"model.use_pa={str(use_pa).lower()}",
                "measure.stage=s2",
            ]
        )
        ev_src = SyntheticVideoSource(24, height=480, width=854, seed=11)
        eval_set = ZurichEvalSet.from_conf(conf, ev_src)
        models = build_models(conf)
        row = eval_set.evaluate(models, policy="roomba", precision="fp32")

        for axis in (
            "pure_spatial",
            "pure_temporal_own",
            "pure_temporal_fixed",
            "simultaneous",
        ):
            assert math.isfinite(row[f"{axis}_val_rel"])
            assert math.isfinite(row[f"{axis}_no_action"])
            assert math.isfinite(row[f"{axis}_copy"])
        assert math.isfinite(row["val_rel"])
        assert math.isfinite(row["val_rel_no_action"])
        assert math.isfinite(row["val_rel_copy"])
        if use_pa:
            assert "pa_val_rel" in row and "pa_rank" in row
        else:
            assert "pa_val_rel" not in row

    def test_s2_deterministic_across_calls(self) -> None:
        conf = compose(["+experiment=tiny"])
        ev_src = SyntheticVideoSource(24, height=480, width=854, seed=5)
        s2_a = build_s2_eval_set(
            ev_src, n_clips=2, clip_len=10, probe_times=(3, 6), deltas=(1, 2)
        )
        s2_b = build_s2_eval_set(
            ev_src, n_clips=2, clip_len=10, probe_times=(3, 6), deltas=(1, 2)
        )
        assert torch.equal(s2_a.clips, s2_b.clips)
        assert torch.equal(s2_a.spatial_obs, s2_b.spatial_obs)
        assert torch.equal(s2_a.fixed_future_obs, s2_b.fixed_future_obs)
        models = build_models(conf)
        assert s2_a.evaluate(models, policy="r2") == s2_b.evaluate(models, policy="r2")


class TestFixedTargetRidgeAndDecoders:
    def test_tokenwise_ridge_recovery_oracle(self) -> None:
        gen = torch.Generator().manual_seed(0)
        n_tr, n_te, n_tok, d_in, d_out = 80, 20, 8, 12, 4
        w_true = torch.randn((n_tok, d_in, d_out), generator=gen, dtype=torch.float64)
        b_true = torch.randn((1, n_tok, d_out), generator=gen, dtype=torch.float64)

        x_tr = torch.randn((n_tr, n_tok, d_in), generator=gen, dtype=torch.float64)
        y_tr = torch.einsum("ntk,tkd->ntd", x_tr, w_true) + b_true
        x_te = torch.randn((n_te, n_tok, d_in), generator=gen, dtype=torch.float64)
        y_te = torch.einsum("ntk,tkd->ntd", x_te, w_true) + b_true

        ridge = fit_tokenwise_ridge(x_tr.float(), y_tr.float(), alphas=(1e-6, 1e-3))
        y_hat = apply_tokenwise_ridge(ridge, x_te.float()).double()
        rel_err = float((y_hat - y_te).square().mean() / y_te.var())
        assert rel_err < 1e-4

    def test_glimpse_and_scene_decoder_shapes_and_posthoc_cli(
        self, tmp_path: Path
    ) -> None:
        g_dec = GlimpseDecoder(in_dim=64)
        assert g_dec(torch.randn(3, 64, 64)).shape == (3, 3, 128, 128)
        s_dec = SceneDecoder(d_belief=32)
        assert s_dec.embed.out_features == 128 * 4 * 4
        assert s_dec(torch.randn(3, 32)).shape == (3, 3, 128, 128)

        # Fit sanity on correlated synthetic targets
        gen = torch.Generator().manual_seed(1)
        e_tr = torch.randn((12, 64, 64), generator=gen)
        o_tr = torch.randint(
            0, 256, (12, 3, 128, 128), generator=gen, dtype=torch.uint8
        )
        fitted_g = fit_glimpse_decoder(e_tr, o_tr, steps=10, batch=4, seed=0)
        assert fitted_g(e_tr[:2]).shape == (2, 3, 128, 128)

        b_tr = torch.randn((12, 32), generator=gen)
        f_tr = torch.randint(
            0, 256, (12, 3, 480, 854), generator=gen, dtype=torch.uint8
        )
        fitted_s = fit_scene_decoder(b_tr, f_tr, steps=10, batch=4, seed=0)
        assert fitted_s(b_tr[:2]).shape == (2, 3, 128, 128)

        # Full evaluate_checkpoint & posthoc CLI with --ref-vae
        conf = compose(["+experiment=tiny"])
        models = build_models(conf)
        ref_models = build_models(conf, seed=99)

        run_dir = tmp_path / "run"
        run_dir.mkdir()
        (run_dir / "config.yaml").write_text(json.dumps(to_dict(conf)))
        ckpt.save_eval(
            run_dir,
            program="saccade",
            group="g0",
            t=0.0,
            frame=0,
            modules=models.modules(),
        )
        ref_path = ckpt.save_eval(
            tmp_path / "ref",
            program="saccade",
            group="gref",
            t=0.0,
            frame=0,
            modules=ref_models.modules(),
        )

        out = eval_main(
            [
                str(run_dir),
                "--ref-vae",
                str(ref_path),
                "--fit-steps",
                "10",
                "--fit-batch",
                "4",
            ]
        )
        evals = [
            json.loads(line) for line in (out / "evals.jsonl").read_text().splitlines()
        ]
        assert len(evals) == 1
        row = evals[0]
        for key in (
            "fixed_val_rel",
            "ref_fixed_val_rel",
            "glimpse_mse",
            "glimpse_val_rel",
            "scene_mse",
            "scene_val_rel",
        ):
            assert key in row
            assert math.isfinite(row[key])

        g_png = read_png(out / "00000.0" / "glimpse_recon.png")
        s_png = read_png(out / "00000.0" / "scene_recon.png")
        assert g_png.ndim == 3 and g_png.shape[2] == 3
        assert s_png.ndim == 3 and s_png.shape[2] == 3
        # Glimpse grid has 3 rows (true, vae, pa), scene grid has 2 rows (true, scene)
        assert g_png.shape[0] == 3 * (128 + 2)
        assert s_png.shape[0] == 2 * (128 + 2)

        # Also exercise evaluate_checkpoint directly with >64 glimpses (multi-chunk split)
        tr_src = [SyntheticVideoSource(12, height=480, width=854, seed=2)]
        ev_src = SyntheticVideoSource(80, height=480, width=854, seed=3)
        direct = evaluate_checkpoint(
            conf,
            models,
            train_sources=tr_src,
            eval_source=ev_src,
            out_dir=tmp_path / "direct",
            ref_vae=ref_models.vae,
            posthoc_steps=5,
            posthoc_batch=4,
            run_posthoc=True,
        )
        assert direct["fixed_val_rel"] >= 0.0
        assert math.isfinite(direct["glimpse_val_rel"])
        assert math.isfinite(direct["scene_val_rel"])

        # Verify multi-probe collection (4 probes/clip) and capped e_ctx/o_ctx.
        collected = _collect_posthoc_samples(
            models,
            [ev_src],
            policy="uniform",
            precision="fp32",
            n_clips=2,
            clip_len=10,
            static_frame=False,
            out_size=128,
            retention_radius=28.0,
            cutoff_radius=480.0,
            seed=0,
            max_glimpses=12,
        )
        assert collected["e_pred_q"].shape[0] == 2 * 4
        assert collected["b_final"].shape[0] == 2 * 4
        assert collected["frames_final"].shape == (2 * 4, 3, 128, 128)
        assert collected["e_ctx"].shape[0] == 12

    def test_posthoc_target_queries_are_identical_across_policies(self) -> None:
        conf = compose(["+experiment=tiny"])
        models = build_models(conf)
        ref_models = build_models(conf, seed=77)
        ev_src = SyntheticVideoSource(24, height=480, width=854, seed=9)

        c_uni = _collect_posthoc_samples(
            models,
            [ev_src],
            policy="uniform",
            precision="fp32",
            n_clips=2,
            clip_len=10,
            static_frame=False,
            out_size=128,
            retention_radius=28.0,
            cutoff_radius=480.0,
            seed=123,
            ref_vae=ref_models.vae,
        )
        c_rmb = _collect_posthoc_samples(
            models,
            [ev_src],
            policy="roomba",
            precision="fp32",
            n_clips=2,
            clip_len=10,
            static_frame=False,
            out_size=128,
            retention_radius=28.0,
            cutoff_radius=480.0,
            seed=123,
            ref_vae=ref_models.vae,
        )
        assert torch.equal(c_uni["y_own_q"], c_rmb["y_own_q"])
        assert torch.equal(c_uni["y_ref_q"], c_rmb["y_ref_q"])
