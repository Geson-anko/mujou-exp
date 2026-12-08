"""Tests for ``exp.saccade.eval`` (Zurich 3-axis eval, baselines, ridge readout, decoders)."""

import json
import math
from pathlib import Path

import pytest
import torch
from torch import Tensor

from exp.lib import ckpt
from exp.lib.metrics import effective_rank
from exp.lib.png import read_png
from exp.lib.video_io import U8Writer
from exp.saccade.compose import compose, to_dict
from exp.saccade.data import DATA_ENV, SyntheticVideoSource, U8FrameSource
from exp.saccade.eval import (
    GlimpseDecoder,
    SceneDecoder,
    SceneRidge,
    ZurichEvalSet,
    _collect_posthoc_samples,
    _eval_scene_decoder,
    _open_sources_for_eval,
    _run_wm_sequences,
    _safe_effective_rank,
    _split_clip_ids,
    _warp_glimpses,
    _warp_indexed,
    apply_tokenwise_ridge,
    build_models,
    build_s1_eval_set,
    build_s2_eval_set,
    evaluate_checkpoint,
    evaluate_scene_decoder_oracle,
    fit_glimpse_decoder,
    fit_scene_decoder,
    fit_scene_ridge,
    fit_tokenwise_ridge,
    main as eval_main,
)
from exp.saccade.world_model import CausalWindowViT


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
        assert ridge.mean.device.type == "cpu" and ridge.mean.dtype == torch.float64
        assert ridge.std.device.type == "cpu" and ridge.std.dtype == torch.float64
        assert ridge.weight.device.type == "cpu" and ridge.weight.dtype == torch.float64
        y_hat = ridge.predict(x_te.float(), chunk_size=16).double()
        rel_err = float((y_hat - y_te).square().mean() / y_te.var())
        assert rel_err < 1e-4

        # Verify chunked accumulation matches single-chunk and device override returns CPU tensors.
        ridge_small = fit_scene_ridge(
            x_tr.float(),
            y_tr.float(),
            out_size=side,
            chunk_size=7,
            device="cpu",
        )
        assert ridge_small.alpha == ridge.alpha
        assert torch.allclose(ridge_small.mean, ridge.mean, atol=1e-10, rtol=0.0)
        assert torch.allclose(ridge_small.std, ridge.std, atol=1e-10, rtol=0.0)
        assert torch.allclose(ridge_small.weight, ridge.weight, atol=1e-10, rtol=0.0)
        assert ridge_small.val_rel_internal == pytest.approx(
            ridge.val_rel_internal, abs=1e-10
        )

        if torch.cuda.is_available():
            ridge_cuda = fit_scene_ridge(
                x_tr.float(),
                y_tr.float(),
                out_size=side,
                chunk_size=32,
                device="cuda",
            )
            assert ridge_cuda.mean.device.type == "cpu"
            assert ridge_cuda.std.device.type == "cpu"
            assert ridge_cuda.weight.device.type == "cpu"
            assert ridge_cuda.alpha == ridge.alpha
            assert torch.allclose(ridge_cuda.mean, ridge.mean, atol=1e-10, rtol=0.0)
            assert torch.allclose(ridge_cuda.std, ridge.std, atol=1e-10, rtol=0.0)
            assert torch.allclose(ridge_cuda.weight, ridge.weight, atol=1e-10, rtol=0.0)

        with pytest.raises(ValueError, match="chunk_size"):
            fit_scene_ridge(x_tr.float(), y_tr.float(), out_size=side, chunk_size=0)

        # Verify sufficient-stats alpha selection & affine M refit match naive un-shortcutted Ridge (d=64, multi-depth).
        n_clips, n_depths, d_big, side_s = 40, 2, 64, 8
        p_s = 3 * side_s * side_s
        x_m = torch.randn(
            (n_clips * n_depths, d_big), generator=gen, dtype=torch.float64
        )
        w_m = torch.randn((d_big, p_s), generator=gen, dtype=torch.float64) * 0.08
        clip_ids_m = torch.arange(n_clips, dtype=torch.long).repeat_interleave(n_depths)
        y_base = torch.sigmoid(
            x_m.reshape(n_clips, n_depths, d_big)[:, 0] @ w_m
        ).reshape(n_clips, 3, side_s, side_s)
        y_m_u8 = (y_base * 255.0).round().clamp(0, 255).to(torch.uint8)
        # Add noise so optimal alpha is strictly interior (not smallest alpha).
        x_m = x_m + 0.35 * torch.randn(
            (n_clips * n_depths, d_big), generator=gen, dtype=torch.float64
        )
        alphas_m = (1e-3, 1e-1, 1.0, 10.0, 100.0)
        ridge_fast = fit_scene_ridge(
            x_m.float(),
            y_m_u8,
            alphas=alphas_m,
            val_frac=0.2,
            clip_ids=clip_ids_m,
            out_size=side_s,
            chunk_size=13,
            device="cpu",
        )
        # Naive closed-form oracle with explicit per-alpha validation pass & full refit.
        tr_c, va_c = _split_clip_ids(n_clips, val_frac=0.2)
        assert va_c is not None
        is_tr = torch.zeros(n_clips, dtype=torch.bool)
        is_tr[tr_c] = True
        tr_mask = is_tr[clip_ids_m]
        va_mask = ~tr_mask
        x_f = x_m.float().double()
        mean_tr = x_f[tr_mask].mean(0, keepdim=True)
        std_tr = x_f[tr_mask].std(0, unbiased=False, keepdim=True).clamp(min=1e-8)
        aug_tr = torch.cat(
            [
                (x_f[tr_mask] - mean_tr) / std_tr,
                torch.ones((int(tr_mask.sum()), 1), dtype=torch.float64),
            ],
            dim=-1,
        )
        aug_va = torch.cat(
            [
                (x_f[va_mask] - mean_tr) / std_tr,
                torch.ones((int(va_mask.sum()), 1), dtype=torch.float64),
            ],
            dim=-1,
        )
        yf_all = (y_m_u8[clip_ids_m].double() / 255.0).reshape(n_clips * n_depths, p_s)
        yf_tr, yf_va = yf_all[tr_mask], yf_all[va_mask]
        eye_m = torch.eye(d_big + 1, dtype=torch.float64)
        eye_m[-1, -1] = 0.0
        best_err_ref = math.inf
        best_alpha_ref = alphas_m[0]
        for alpha in alphas_m:
            reg = (alpha * aug_tr.shape[0]) * eye_m
            reg[-1, -1] = 1e-12
            w_ref = torch.linalg.solve(aug_tr.T @ aug_tr + reg, aug_tr.T @ yf_tr)
            err_ref = float((aug_va @ w_ref - yf_va).square().mean())
            if err_ref < best_err_ref:
                best_err_ref = err_ref
                best_alpha_ref = alpha
        va_var_ref = float(
            (yf_va - yf_va.mean(0, keepdim=True)).square().mean().clamp(min=1e-12)
        )
        mean_all_ref = x_f.mean(0, keepdim=True)
        std_all_ref = x_f.std(0, unbiased=False, keepdim=True).clamp(min=1e-8)
        aug_all_ref = torch.cat(
            [
                (x_f - mean_all_ref) / std_all_ref,
                torch.ones((x_f.shape[0], 1), dtype=torch.float64),
            ],
            dim=-1,
        )
        reg_all_ref = (best_alpha_ref * x_f.shape[0]) * eye_m
        reg_all_ref[-1, -1] = 1e-12
        w_all_ref = torch.linalg.solve(
            aug_all_ref.T @ aug_all_ref + reg_all_ref, aug_all_ref.T @ yf_all
        )
        assert ridge_fast.alpha == best_alpha_ref
        assert ridge_fast.val_rel_internal == pytest.approx(
            best_err_ref / va_var_ref, abs=1e-10
        )
        assert torch.allclose(ridge_fast.mean, mean_all_ref, atol=1e-10, rtol=0.0)
        assert torch.allclose(ridge_fast.std, std_all_ref, atol=1e-10, rtol=0.0)
        assert torch.allclose(ridge_fast.weight, w_all_ref, atol=1e-10, rtol=0.0)

        if torch.cuda.is_available():
            ridge_fast_cuda = fit_scene_ridge(
                x_m.float(),
                y_m_u8,
                alphas=alphas_m,
                val_frac=0.2,
                clip_ids=clip_ids_m,
                out_size=side_s,
                chunk_size=13,
                device="cuda",
            )
            assert ridge_fast_cuda.alpha == ridge_fast.alpha
            assert torch.allclose(
                ridge_fast_cuda.weight, ridge_fast.weight, atol=1e-10, rtol=0.0
            )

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

    def test_scene_decoder_per_dim_standardization_oracle(self) -> None:
        gen = torch.Generator().manual_seed(2026)
        n_tr, n_te, d = 80, 20, 4
        z_tr = torch.randn((n_tr, d), generator=gen)
        z_te = torch.randn((n_te, d), generator=gen)
        # Deliberately give dim 0 scale 1.0, dim 1 scale 1e-3, dim 2 dead (0.0).
        scales = torch.tensor([[1.0, 1e-3, 0.0, 0.5]])
        b_tr = z_tr * scales
        b_te = z_te * scales

        def make_targets(z: Tensor) -> Tensor:
            # Target depends equally on normalized dim 0 and normalized dim 1.
            r = torch.sigmoid(1.5 * z[:, 0])[:, None, None].expand(-1, 128, 128)
            g = torch.sigmoid(1.5 * z[:, 1])[:, None, None].expand(-1, 128, 128)
            b_ch = 0.5 * (r + g)
            img = torch.stack([r, g, b_ch], dim=1)
            return (img * 255.0).round().clamp(0, 255).to(torch.uint8)

        frames_tr = make_targets(z_tr)
        frames_te = make_targets(z_te)
        dec = fit_scene_decoder(
            b_tr,
            frames_tr,
            steps=300,
            batch=8,
            lr=2e-3,
            weight_decay=0.0,
            val_frac=0.1,
            seed=0,
        )
        assert dec._b_mean.shape == (1, d)
        assert dec._b_sd.shape == (1, d)
        assert float(dec._b_sd[0, 2]) == pytest.approx(1.0)
        assert float(dec._b_sd[0, 1]) < 2e-3

        _, rel_err, _, _ = _eval_scene_decoder(dec, b_te, frames_te)
        assert rel_err < 0.02

    def test_tokenwise_ridge_chunked_matches_unchunked_float64(self) -> None:
        gen = torch.Generator().manual_seed(11)
        n_tr, n_te, n_tok, d_in, d_out = 25, 9, 6, 8, 4
        x_tr = torch.randn((n_tr, n_tok, d_in), generator=gen, dtype=torch.float64)
        w_true = torch.randn((n_tok, d_in, d_out), generator=gen, dtype=torch.float64)
        b_true = torch.randn((1, n_tok, d_out), generator=gen, dtype=torch.float64)
        y_tr = (
            torch.einsum("ntk,tkd->ntd", x_tr, w_true)
            + b_true
            + 0.05
            * torch.randn((n_tr, n_tok, d_out), generator=gen, dtype=torch.float64)
        )
        x_te = torch.randn((n_te, n_tok, d_in), generator=gen, dtype=torch.float64)

        alphas = (1e-4, 1e-2, 1.0)
        ridge_chunked = fit_tokenwise_ridge(x_tr, y_tr, alphas=alphas, chunk_size=7)
        ridge_full = fit_tokenwise_ridge(x_tr, y_tr, alphas=alphas, chunk_size=100)
        assert ridge_chunked.alpha == ridge_full.alpha
        assert torch.allclose(ridge_chunked.mean, ridge_full.mean, atol=1e-12, rtol=0.0)
        assert torch.allclose(ridge_chunked.std, ridge_full.std, atol=1e-12, rtol=0.0)
        assert torch.allclose(
            ridge_chunked.weight, ridge_full.weight, atol=1e-12, rtol=0.0
        )

        # Compare directly against unchunked closed-form normal equations in float64.
        mean_ref = x_tr.mean(0, keepdim=True)
        std_ref = x_tr.std(0, unbiased=False, keepdim=True).clamp(min=1e-8)
        z_ref = (x_tr - mean_ref) / std_ref
        aug_ref = torch.cat(
            [z_ref, torch.ones((n_tr, n_tok, 1), dtype=torch.float64)], dim=-1
        ).transpose(0, 1)
        xtx = torch.einsum("tni,tnj->tij", aug_ref, aug_ref)
        xty = torch.einsum("tni,tnk->tik", aug_ref, y_tr.transpose(0, 1))
        eye = torch.eye(d_in + 1, dtype=torch.float64)
        eye[-1, -1] = 1e-12
        w_ref = torch.linalg.solve(xtx + (ridge_chunked.alpha * n_tr) * eye[None], xty)
        assert torch.allclose(ridge_chunked.weight, w_ref, atol=1e-12, rtol=0.0)

        z_te = (x_te - mean_ref) / std_ref
        aug_te = torch.cat(
            [z_te, torch.ones((n_te, n_tok, 1), dtype=torch.float64)], dim=-1
        )
        y_hat_ref = torch.einsum("ntk,tkd->ntd", aug_te, w_ref)
        y_hat_chunked = apply_tokenwise_ridge(ridge_chunked, x_te)
        assert torch.allclose(y_hat_chunked, y_hat_ref, atol=1e-12, rtol=0.0)

        with pytest.raises(ValueError, match="chunk_size"):
            fit_tokenwise_ridge(x_tr, y_tr, chunk_size=0)

    def test_evaluate_scene_decoder_oracle_isolation_and_cli(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _InMemorySource:
            def __init__(self, frames: Tensor) -> None:
                self._frames = frames

            def __len__(self) -> int:
                return int(self._frames.shape[0])

            def iter_from(self, start_frame: int = 0):
                for idx in range(start_frame, len(self)):
                    yield self._frames[idx]

            def read_slice(self, indices) -> Tensor:
                return self._frames[list(indices)]

        def make_color_frames(n: int, seed: int) -> Tensor:
            g = torch.Generator().manual_seed(seed)
            c = torch.rand((n, 3, 1, 1), generator=g) * 0.8 + 0.1
            return (c.expand(n, 3, 128, 128) * 255.0).round().to(torch.uint8)

        # 1. End-to-end reconstruction check on simple synthetic images.
        conf_conv = compose(
            [
                "+experiment=tiny",
                "data.static_steps=4",
                "measure.stage=s1",
                "measure.eval_clip_len=4",
                "measure.eval_depths=[1,2,4]",
                "model.vae_patch=64",
                "model.vae_channels=4",
                "measure.posthoc_train_clips=80",
                "measure.posthoc_eval_clips=16",
                "measure.posthoc_steps=300",
                "measure.posthoc_batch=8",
                "measure.posthoc_weight_decay=1e-4",
            ]
        )
        res_conv = evaluate_scene_decoder_oracle(
            [_InMemorySource(make_color_frames(80, 1))],
            _InMemorySource(make_color_frames(16, 2)),
            conf_conv,
            device="cpu",
            lr=2e-3,
            out_dir=tmp_path / "oracle_conv",
        )
        assert res_conv["oracle_feat_dim"] == 4 * 4
        assert res_conv["oracle_n_train"] == 80
        assert res_conv["oracle_n_eval"] == 16
        assert res_conv["oracle_scene_val_rel"] < 0.25
        assert res_conv["oracle_scene_lin_val_rel"] < 0.15
        assert (tmp_path / "oracle_conv" / "oracle_summary.json").is_file()
        assert (tmp_path / "oracle_conv" / "oracle_scene_recon.png").is_file()
        assert (tmp_path / "oracle_conv" / "oracle_scene_lin_recon.png").is_file()

        # 2. Eval_source isolation check (100% isolated from fitting, alpha, early stopping).
        conf_iso = compose(
            [
                "+experiment=tiny",
                "data.static_steps=4",
                "measure.stage=s1",
                "measure.eval_clip_len=4",
                "measure.eval_depths=[1,2,4]",
                "model.vae_patch=16",
                "model.vae_channels=4",
                "measure.posthoc_train_clips=16",
                "measure.posthoc_eval_clips=6",
                "measure.posthoc_steps=16",
                "measure.posthoc_batch=4",
            ]
        )
        tr_src = [SyntheticVideoSource(16, height=128, width=128, seed=1)]
        ev_a = SyntheticVideoSource(6, height=128, width=128, seed=2)
        ev_b = SyntheticVideoSource(6, height=128, width=128, seed=99)

        res_a = evaluate_scene_decoder_oracle(
            tr_src,
            ev_a,
            conf_iso,
            device="cpu",
        )
        res_b = evaluate_scene_decoder_oracle(
            tr_src,
            ev_b,
            conf_iso,
            device="cpu",
        )
        assert res_a["oracle_feat_dim"] == 8 * 8 * conf_iso.model.vae_channels
        assert res_a["oracle_scene_val_rel_internal"] == pytest.approx(
            res_b["oracle_scene_val_rel_internal"]
        )
        assert res_a["oracle_scene_lin_val_rel_internal"] == pytest.approx(
            res_b["oracle_scene_lin_val_rel_internal"]
        )
        assert res_a["oracle_scene_lin_alpha"] == res_b["oracle_scene_lin_alpha"]
        assert math.isfinite(res_a["oracle_scene_val_rel"])
        assert math.isfinite(res_a["oracle_scene_lin_val_rel"])

        # 3. PA-Full oracle mode and CLI --oracle without run_dir.
        conf_pa = compose(
            [
                "+experiment=tiny",
                "measure.posthoc_train_clips=12",
                "measure.posthoc_eval_clips=4",
                "measure.posthoc_steps=8",
                "measure.posthoc_batch=4",
            ]
        )
        models = build_models(conf_pa)
        res_pa = evaluate_scene_decoder_oracle(
            tr_src,
            ev_a,
            conf_pa,
            models=models,
            oracle_mode="pa",
            device="cpu",
        )
        assert res_pa["oracle_mode"] == "pa"
        assert res_pa["oracle_feat_dim"] == conf_pa.model.wm_entry_channels * 16
        assert math.isfinite(res_pa["oracle_scene_val_rel"])

        cli_out = tmp_path / "cli_oracle"
        out_path = eval_main(
            [
                "--oracle",
                "--source",
                "synthetic",
                "--train-clips",
                "12",
                "--eval-clips",
                "4",
                "--steps",
                "8",
                "--fit-batch",
                "4",
                "--fit-lr",
                "5e-4",
                "--out",
                str(cli_out),
            ]
        )
        assert out_path == cli_out
        assert (cli_out / "oracle_summary.json").is_file()

        # Verify _open_sources_for_eval supports source == "lsdir".
        data_root = tmp_path / "data"
        ds_dir = data_root / "lsdir-720p-test"
        for split, n_f in (("train", 4), ("valid", 2)):
            with U8Writer(ds_dir / split, (3, 64, 64)) as w:
                for i in range(n_f):
                    w.append(torch.full((3, 64, 64), i, dtype=torch.uint8))
        (ds_dir / "index.json").write_text(
            json.dumps(
                {
                    "format": "lsdir",
                    "videos": {
                        "train": {"format": "u8", "frames": 4},
                        "valid": {"format": "u8", "frames": 2},
                    },
                }
            )
        )
        monkeypatch.setenv(DATA_ENV, str(data_root))
        lsdir_conf = compose(
            [
                "+experiment=tiny",
                "data.source=lsdir",
                "data.lsdir.data_version=lsdir-720p-test",
                "data.static_steps=4",
                "measure.eval_clip_len=4",
            ]
        )
        ls_tr, ls_ev = _open_sources_for_eval(lsdir_conf)
        assert len(ls_tr) == 1 and isinstance(ls_tr[0], U8FrameSource)
        assert isinstance(ls_ev, U8FrameSource)
        assert len(ls_tr[0]) == 4 and len(ls_ev) == 2

    def test_build_models_scaling_flags_warp_device_and_depth_filter(self) -> None:
        conf = compose(
            [
                "+experiment=tiny",
                "data.static_steps=4",
                "measure.stage=s1",
                "measure.eval_clip_len=8",
                "measure.eval_depths=[1,2,4,8,16]",
                "model.d_belief=64",
                "model.wm_entry_mlp=true",
                "model.wm_pre_norm=true",
                "model.act_pred_width=64",
                "model.act_pred_heads=2",
                "model.act_pred_depth=2",
            ]
        )
        models = build_models(conf)
        wm = models.world_model
        assert wm.entry_mlp is not None
        assert wm.pre_norm is True
        assert wm.norms is not None and wm.out_norm is not None
        assert len(models.action_predictor.extra_blocks) == 1

        ev_src = SyntheticVideoSource(8, height=180, width=320, seed=5)
        z_eval = ZurichEvalSet.from_conf(conf, ev_src)
        assert z_eval.s1 is not None
        assert z_eval.s1.depths == (1, 2, 4)
        row = z_eval.evaluate(models, policy="r2", precision="fp32")
        assert math.isfinite(row["val_rel"])

        gen = torch.Generator().manual_seed(3)
        frames = torch.randint(0, 256, (3, 3, 64, 96), generator=gen, dtype=torch.uint8)
        actions_multi = (
            torch.rand((3, 5, 2), generator=gen, dtype=torch.float32) * 2.0 - 1.0
        )
        warped_multi = _warp_glimpses(
            frames,
            actions_multi,
            out_size=32,
            retention_radius=6.0,
            cutoff_radius=45.0,
            batch_size=2,
        )
        assert warped_multi.shape == (3, 5, 3, 32, 32)
        assert warped_multi.device.type == "cpu"

        warped_flat = _warp_glimpses(
            frames.repeat_interleave(5, dim=0),
            actions_multi.reshape(15, 2),
            out_size=32,
            retention_radius=6.0,
            cutoff_radius=45.0,
            device="cpu",
        ).reshape(3, 5, 3, 32, 32)
        assert torch.equal(warped_multi, warped_flat)

        if torch.cuda.is_available():
            warped_cuda = _warp_glimpses(
                frames,
                actions_multi,
                out_size=32,
                retention_radius=6.0,
                cutoff_radius=45.0,
                device="cuda",
            )
            assert warped_cuda.device.type == "cuda"
            assert (warped_cuda.cpu().int() - warped_multi.int()).abs().max() <= 1

    def test_posthoc_lr_wiring_and_safe_effective_rank(self, tmp_path: Path) -> None:
        x_fin = torch.randn((8, 16), generator=torch.Generator().manual_seed(0))
        assert _safe_effective_rank(x_fin) == pytest.approx(effective_rank(x_fin))
        assert _safe_effective_rank(x_fin[:1]) == 1.0

        x_nan = x_fin.clone()
        x_nan[0, 0] = float("nan")
        assert math.isnan(_safe_effective_rank(x_nan))

        x_inf = x_fin.clone()
        x_inf[2, 3] = float("inf")
        assert math.isnan(_safe_effective_rank(x_inf))

        # Diverged world model should produce NaN wm_rank without crashing svdvals.
        conf_div = compose(
            [
                "+experiment=tiny",
                "data.static_steps=4",
                "measure.stage=s1",
                "measure.eval_n_frames=4",
                "measure.eval_n_queries=2",
                "measure.eval_depths=[1,2,4]",
            ]
        )
        models_div = build_models(conf_div)
        with torch.no_grad():
            for p in models_div.world_model.parameters():
                p.fill_(float("nan"))
        ev_src = SyntheticVideoSource(8, height=180, width=320, seed=7)
        s1 = build_s1_eval_set(ev_src, n_frames=4, n_queries=2, depths=(1, 2, 4))
        row_div = s1.evaluate(models_div, policy="uniform", precision="fp32")
        assert math.isnan(row_div["wm_rank"])

        # Verify conf.measure.posthoc_lr flows into evaluate_checkpoint decoders.
        tr_src = [SyntheticVideoSource(12, height=180, width=320, seed=2)]
        base_overrides = [
            "+experiment=tiny",
            "data.static_steps=4",
            "measure.stage=s1",
            "measure.eval_n_frames=4",
            "measure.eval_n_queries=2",
            "measure.eval_depths=[1,2,4]",
            "measure.posthoc_train_clips=12",
            "measure.posthoc_eval_clips=4",
            "measure.posthoc_steps=6",
            "measure.posthoc_batch=4",
        ]
        conf_lo = compose([*base_overrides, "measure.posthoc_lr=1e-8"])
        conf_hi = compose([*base_overrides, "measure.posthoc_lr=1e-3"])
        models = build_models(conf_lo)
        row_lo = evaluate_checkpoint(
            conf_lo,
            models,
            train_sources=tr_src,
            eval_source=ev_src,
            out_dir=tmp_path / "lr_lo",
            run_posthoc=True,
        )
        row_hi = evaluate_checkpoint(
            conf_hi,
            models,
            train_sources=tr_src,
            eval_source=ev_src,
            out_dir=tmp_path / "lr_hi",
            run_posthoc=True,
        )
        assert row_lo["glimpse_val_rel"] != pytest.approx(row_hi["glimpse_val_rel"])
        assert row_lo["scene_val_rel"] != pytest.approx(row_hi["scene_val_rel"])

    def test_run_wm_sequences_window_vit_chunking_equivalence(self) -> None:
        conf = compose(
            [
                "+experiment=tiny",
                "model.backbone=window_vit",
                "model.wm_window=6",
            ]
        )
        vit = build_models(conf).world_model
        assert isinstance(vit, CausalWindowViT)
        vit.double()
        gen = torch.Generator().manual_seed(19)
        e_seq = torch.randn(
            (7, 10, 64, conf.model.pa_width), generator=gen, dtype=torch.float64
        )
        a_seq = torch.rand((7, 10, 2), generator=gen, dtype=torch.float64) * 2.0 - 1.0

        with torch.no_grad():
            seg_ids = torch.zeros((7, 10), dtype=torch.long)
            expected = vit.forward_windows(
                e_seq, a_seq, prefix_len=0, segment_ids=seg_ids
            )
            actual, states = _run_wm_sequences(vit, e_seq, a_seq, chunk_size=3)
        assert states is None
        assert torch.allclose(actual, expected, atol=1e-12, rtol=0.0)

        with pytest.raises(ValueError, match="chunk_size"):
            _run_wm_sequences(vit, e_seq, a_seq, chunk_size=0)
