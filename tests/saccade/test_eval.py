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
    SceneRidge,
    ZurichEvalSet,
    _collect_posthoc_samples,
    _eval_scene_decoder,
    _split_clip_ids,
    _warp_glimpses,
    _warp_indexed,
    apply_tokenwise_ridge,
    build_models,
    build_s1_eval_set,
    build_s2_eval_set,
    evaluate_checkpoint,
    fit_glimpse_decoder,
    fit_scene_decoder,
    fit_scene_ridge,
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
            "scene_lin_mse",
            "scene_lin_val_rel",
            "scene_lin_alpha",
        ):
            assert key in row
            assert math.isfinite(row[key])

        g_png = read_png(out / "00000.0" / "glimpse_recon.png")
        s_png = read_png(out / "00000.0" / "scene_recon.png")
        sl_png = read_png(out / "00000.0" / "scene_lin_recon.png")
        assert g_png.ndim == 3 and g_png.shape[2] == 3
        assert s_png.ndim == 3 and s_png.shape[2] == 3
        assert sl_png.ndim == 3 and sl_png.shape[2] == 3
        # Glimpse grid has 3 rows (true, vae, pa), scene grids have 2 rows (true, pred)
        assert g_png.shape[0] == 3 * (128 + 2)
        assert s_png.shape[0] == 2 * (128 + 2)
        assert sl_png.shape[0] == 2 * (128 + 2)

        # Verify --ckpt stem and --device CLI wiring.
        out_stem = tmp_path / "posthoc_stem"
        eval_main(
            [
                str(run_dir),
                "--ckpt",
                "00000.0",
                "--device",
                "cpu",
                "--out",
                str(out_stem),
                "--fit-steps",
                "4",
                "--fit-batch",
                "4",
            ]
        )
        assert (out_stem / "00000.0" / "scene_lin_recon.png").is_file()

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

    def test_scene_ridge_linear_recovery_oracle(self) -> None:
        gen = torch.Generator().manual_seed(42)
        n_tr, n_te, d_in, side = 160, 40, 16, 16
        p_out = 3 * side * side
        w_true = torch.randn((d_in, p_out), generator=gen, dtype=torch.float64) * 0.05
        b_true = torch.full((1, p_out), 0.5, dtype=torch.float64)

        x_tr = torch.randn((n_tr, d_in), generator=gen, dtype=torch.float64)
        y_tr = (x_tr @ w_true + b_true).reshape(n_tr, 3, side, side)
        x_te = torch.randn((n_te, d_in), generator=gen, dtype=torch.float64)
        y_te = (x_te @ w_true + b_true).reshape(n_te, 3, side, side)

        ridge = fit_scene_ridge(
            x_tr.float(),
            y_tr.float(),
            out_size=side,
            chunk_size=32,
        )
        assert isinstance(ridge, SceneRidge)
        assert ridge.alpha in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)
        y_hat = ridge.predict(x_te.float(), chunk_size=16).double()
        rel_err = float((y_hat - y_te).square().mean() / y_te.var())
        assert rel_err < 1e-4

    def test_warp_glimpses_chunking_equivalence(self) -> None:
        gen = torch.Generator().manual_seed(7)
        frames = torch.randint(
            0, 256, (11, 3, 64, 96), generator=gen, dtype=torch.uint8
        )
        actions = torch.rand((11, 2), generator=gen, dtype=torch.float32) * 2.0 - 1.0
        full = _warp_glimpses(
            frames,
            actions,
            out_size=64,
            retention_radius=8.0,
            cutoff_radius=50.0,
            batch_size=32,
        )
        chunked = _warp_glimpses(
            frames,
            actions,
            out_size=64,
            retention_radius=8.0,
            cutoff_radius=50.0,
            batch_size=4,
        )
        assert torch.equal(full, chunked)

        idx = torch.tensor([0, 3, 3, 10, 5, 1, 7, 2, 9], dtype=torch.long)
        act_idx = actions[: len(idx)]
        expected = _warp_glimpses(
            frames[idx],
            act_idx,
            out_size=64,
            retention_radius=8.0,
            cutoff_radius=50.0,
            batch_size=32,
        )
        actual = _warp_indexed(
            frames,
            idx,
            act_idx,
            out_size=64,
            retention_radius=8.0,
            cutoff_radius=50.0,
            batch_size=4,
        )
        assert torch.equal(expected, actual)

        with pytest.raises(ValueError, match="batch_size"):
            _warp_glimpses(frames, actions, batch_size=0)

    def test_leak_free_internal_split_and_eval_source_isolation(
        self, tmp_path: Path
    ) -> None:
        tr_ids, va_ids = _split_clip_ids(800, val_frac=0.1)
        assert va_ids is not None
        assert len(tr_ids) == 720
        assert len(va_ids) == 80
        assert set(tr_ids.tolist()) & set(va_ids.tolist()) == set()
        assert set(tr_ids.tolist()) | set(va_ids.tolist()) == set(range(800))

        # Clip IDs across depths stay disjoint across internal train and val.
        n_clips, n_depths = 20, 4
        c_ids = torch.arange(n_clips, dtype=torch.long).repeat_interleave(n_depths)
        tr_c, va_c = _split_clip_ids(n_clips, val_frac=0.1)
        assert va_c is not None
        is_tr = torch.zeros(n_clips, dtype=torch.bool)
        is_tr[tr_c] = True
        assert (
            set(c_ids[is_tr[c_ids]].tolist()) & set(c_ids[~is_tr[c_ids]].tolist())
            == set()
        )

        # Held-out eval_source never influences fitting, alpha, or internal early stopping.
        conf = compose(
            [
                "+experiment=tiny",
                "data.static_steps=4",
                "measure.stage=s1",
                "measure.eval_n_frames=4",
                "measure.eval_n_queries=2",
                "measure.eval_depths=[1,2,4]",
                "measure.posthoc_train_clips=12",
                "measure.posthoc_eval_clips=4",
            ]
        )
        models = build_models(conf)
        tr_src = [SyntheticVideoSource(12, height=180, width=320, seed=5)]
        ev_a = SyntheticVideoSource(6, height=180, width=320, seed=100)
        ev_b = SyntheticVideoSource(6, height=180, width=320, seed=999)
        row_a = evaluate_checkpoint(
            conf,
            models,
            train_sources=tr_src,
            eval_source=ev_a,
            out_dir=tmp_path / "a",
            posthoc_steps=8,
            posthoc_batch=4,
            run_posthoc=True,
        )
        row_b = evaluate_checkpoint(
            conf,
            models,
            train_sources=tr_src,
            eval_source=ev_b,
            out_dir=tmp_path / "b",
            posthoc_steps=8,
            posthoc_batch=4,
            run_posthoc=True,
        )
        assert row_a["scene_val_rel_internal"] == pytest.approx(
            row_b["scene_val_rel_internal"]
        )
        assert row_a["scene_lin_alpha"] == row_b["scene_lin_alpha"]
        assert row_a["scene_val_rel"] != row_b["scene_val_rel"]

    def test_scene_decoder_weight_decay_and_early_stopping(self) -> None:
        gen = torch.Generator().manual_seed(17)
        n_clips = 20
        b = torch.randn((n_clips, 16), generator=gen)
        frames = torch.randint(
            0, 256, (n_clips, 3, 128, 128), generator=gen, dtype=torch.uint8
        )
        dec_no_wd = fit_scene_decoder(
            b, frames, steps=16, batch=4, lr=1e-2, weight_decay=0.0, seed=0
        )
        dec_wd = fit_scene_decoder(
            b, frames, steps=16, batch=4, lr=1e-2, weight_decay=1.0, seed=0
        )
        assert dec_wd.val_rel_internal is not None
        assert math.isfinite(dec_wd.val_rel_internal)
        norm_no_wd = sum(
            float(p.detach().square().sum())
            for p in dec_no_wd.parameters()
            if p.dim() >= 2
        )
        norm_wd = sum(
            float(p.detach().square().sum())
            for p in dec_wd.parameters()
            if p.dim() >= 2
        )
        assert norm_wd < norm_no_wd

        # Verify early stopping restores an earlier better checkpoint (cloned, unaliased).
        # dec_final trains on the exact same sorted tr_c without early stopping (val_frac=0.0).
        tr_c, va_c = _split_clip_ids(n_clips, val_frac=0.1)
        assert va_c is not None
        tr_sorted = tr_c.sort().values
        frames_es = torch.full((n_clips, 3, 128, 128), 128, dtype=torch.uint8)
        frames_es[tr_sorted] = torch.randint(
            0, 256, (len(tr_sorted), 3, 128, 128), generator=gen, dtype=torch.uint8
        )
        dec_es = fit_scene_decoder(
            b, frames_es, steps=20, batch=4, lr=5e-2, weight_decay=0.0, seed=1
        )
        dec_final = fit_scene_decoder(
            b[tr_sorted],
            frames_es[tr_sorted],
            steps=20,
            batch=4,
            lr=5e-2,
            weight_decay=0.0,
            val_frac=0.0,
            seed=1,
        )
        mse_es = _eval_scene_decoder(dec_es, b[va_c], frames_es[va_c])[0]
        mse_final = _eval_scene_decoder(dec_final, b[va_c], frames_es[va_c])[0]
        assert mse_es <= mse_final + 1e-6

    def test_static_s1_posthoc_curves_and_visual_pngs(self, tmp_path: Path) -> None:
        conf = compose(
            [
                "+experiment=tiny",
                "data.static_steps=8",
                "measure.stage=s1",
                "measure.eval_n_frames=4",
                "measure.eval_n_queries=2",
                "measure.eval_depths=[1,2,4,8]",
                "measure.posthoc_train_clips=14",
                "measure.posthoc_eval_clips=6",
                "measure.posthoc_val_frac=0.15",
                "measure.posthoc_weight_decay=1e-2",
            ]
        )
        models = build_models(conf)
        tr_src = [SyntheticVideoSource(20, height=180, width=320, seed=2)]
        ev_src = SyntheticVideoSource(10, height=180, width=320, seed=3)

        out_dir = tmp_path / "s1_posthoc"
        row = evaluate_checkpoint(
            conf,
            models,
            train_sources=tr_src,
            eval_source=ev_src,
            out_dir=out_dir,
            posthoc_steps=8,
            posthoc_batch=4,
            run_posthoc=True,
        )
        for key in (
            "scene_mse",
            "scene_val_rel",
            "scene_val_rel_internal",
            "scene_lin_mse",
            "scene_lin_val_rel",
            "scene_lin_alpha",
            "scene_val_rel_t1",
            "scene_val_rel_t2",
            "scene_val_rel_t4",
            "scene_val_rel_t8",
            "scene_lin_val_rel_t1",
            "scene_lin_val_rel_t2",
            "scene_lin_val_rel_t4",
            "scene_lin_val_rel_t8",
        ):
            assert key in row and math.isfinite(row[key])
        assert row["scene_val_rel"] == pytest.approx(row["scene_val_rel_t8"])
        assert row["scene_lin_val_rel"] == pytest.approx(row["scene_lin_val_rel_t8"])

        g_png = read_png(out_dir / "glimpse_recon.png")
        s_png = read_png(out_dir / "scene_recon.png")
        sl_png = read_png(out_dir / "scene_lin_recon.png")
        ctx_png = read_png(out_dir / "scene_ctx_recon.png")
        assert g_png.shape[0] == 3 * (128 + 2)
        assert s_png.shape[0] == 2 * (128 + 2)
        assert sl_png.shape[0] == 2 * (128 + 2)
        assert ctx_png.shape[0] == (1 + 4) * (128 + 2)
        assert ctx_png.shape[1] == 6 * (128 + 2)
