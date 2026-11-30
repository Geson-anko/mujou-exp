"""Theoretical oracle tests for P3 PC-ALM joint VAE -> PA (``exp.vision.pa_pc``):

1. Exact BP equivalence in float64: multi-step parameter updates of ``VAEPAPC``
   under ``mujou.run_manually`` match BP (``pa.joint_terms`` + ``iid.lr_at`` +
   AdamW/muP) to machine precision on every step (both warmup and cosine decay)
   for both shapes (``t16c32``, ``t8c8``) and both arms (``T0``, ``S1``).
2. Locality & zero VAE credit: ``VAENode.next`` is strictly unidirectional,
   changing PA weights never changes ``VAENode`` updates, hidden input tokens
   never leak into ``PAEncoderNode`` outputs or gradients, and NaNs in masked
   rows or visible targets do not corrupt gradients.
3. Non-deadbeat async convergence & $\\alpha = 0$ PC degeneration: under
   non-deadbeat ``dt < tau.period`` and a shuffled async node order (no final
   sync pass), $r \\to 0$ and $\\lambda \\to -g_{\\mathrm{in}}$; with
   ``lam=inf, r=inf``, $\\lambda \\equiv 0$ and $r \\to -g_{\\mathrm{in}}$.
4. State ownership & checkpoint compatibility: ``run.state_dict()`` includes
   all three nodes' weights (``vae``, ``encoder``, ``predictor``) and restores
   identically into a fresh ``VAEPAPC``; checkpoints load into ``pa.h_fn`` /
   ``pa.vae_fn``.
"""

import copy
import json
import math
import random

import mujou.pc as pc
import pytest
import torch
import yaml

import mujou
from exp.lib.elbo import gauss_kl, gauss_nll
from exp.vision import fnd_jepa, pa, pa_pc, tok_vae
from exp.vision.compose import from_dict
from exp.vision.iid import lr_at
from tests.vision.test_pa import PA_WIDTH, small_conf, tours_128
from tests.vision.test_tok_vae import WIDTH, stacks


def _make_pair(
    shape_name: str,
    *,
    dtype: torch.dtype = torch.float64,
    layer_scale: float | None = None,
    linear_pred: bool = False,
):
    conf = from_dict(small_conf())
    shape = tok_vae.SHAPES[shape_name]
    vae_bp = tok_vae.build(shape, seed=3, device="cpu", width=WIDTH).to(dtype)
    mods_bp = pa.build(conf, seed=5, layer_scale=layer_scale, linear_pred=linear_pred)
    for m in mods_bp.modules().values():
        m.to(dtype)
    vae_pc = copy.deepcopy(vae_bp)
    mods_pc = copy.deepcopy(mods_bp)
    return conf, shape, (vae_bp, mods_bp), (vae_pc, mods_pc)


class TestExactBPEquivalence:
    @pytest.mark.parametrize("shape_name", list(tok_vae.SHAPES))
    @pytest.mark.parametrize("arm", ["T0", "S1"])
    def test_multi_step_matches_bp_to_machine_precision(self, shape_name, arm):
        conf, shape, (vae_bp, mods_bp), (vae_pc, mods_pc) = _make_pair(shape_name)
        b, steps, lr, warmup = 2, 4, 1e-3, 2  # all 4 steps have lr > 0 (warmup + decay)
        heads, times = conf.model.head_count, 4
        g = 128 // shape.patch

        opt_bp = pa._optimizer(vae_bp, mods_bp, conf, lr)
        tau = pa_pc.default_tau()
        opts_pc = pa_pc.make_optimizers(
            vae_pc, mods_pc, conf, lr=lr, warmup=warmup, steps=steps
        )
        net = pa_pc.VAEPAPC(
            vae_pc,
            mods_pc,
            batch=b,
            frames=8,
            size=128,
            heads=heads,
            times=times,
            tau=tau,
            optimizers=opts_pc,
            learn_interval=pa_pc.STEPS_PER_BATCH * tau.period,
            device="cpu",
        )

        gen = torch.Generator().manual_seed(42)
        timed = fnd_jepa.ARMS[arm].timed
        ones = torch.ones(b, dtype=torch.bool)

        with mujou.run_manually(net) as run:
            run.step(tau.period)
            for s in range(steps):
                x = stacks(b, 8, 128, seed=10 + s)
                u = torch.rand(x.shape, generator=gen, dtype=torch.float64)
                eps = torch.randn(
                    b, 4, g, g, shape.channels, generator=gen, dtype=torch.float64
                )
                hidden = fnd_jepa.draw_masks(b, 4, 8, timed, gen)[0]

                # BP oracle using pa.py's exact iid.lr_at schedule.
                rate = lr_at(s, lr=lr, warmup=warmup, steps=steps)
                assert rate > 0
                for grp in opt_bp.param_groups:
                    grp["lr"] = rate * grp["mult"]
                opt_bp.zero_grad(set_to_none=True)
                mu, lv = vae_bp.posterior(x)
                z = mu + (0.5 * lv).exp() * eps
                y_hat = vae_bp.decode(z)
                y_pix = (x.double() + u) / 256.0
                elbo = (
                    gauss_nll(y_pix, y_hat, vae_bp.log_sigma).mean()
                    + gauss_kl(mu, lv).flatten(1).sum(1).mean()
                ) / x[0].numel()
                toks = tok_vae.merge(mu.detach())
                p_out = pa.pa_terms(
                    mods_bp, toks, toks, hidden, heads=heads, times=times
                )
                (elbo + p_out["loss"]).backward()
                opt_bp.step()

                # PC-ALM step (5 Jacobi steps).
                run.write(
                    {
                        net.prev: {
                            "x": x,
                            "u": u,
                            "eps": eps,
                            "hidden": hidden,
                            "ell": torch.zeros(b, dtype=torch.float64),
                            "mask": ones,
                            "reset": ones,
                        }
                    }
                )
                for _ in range(pa_pc.STEPS_PER_BATCH):
                    run.step(tau.period)

        for p_bp, p_pc in zip(vae_bp.parameters(), vae_pc.parameters(), strict=True):
            torch.testing.assert_close(p_pc, p_bp, rtol=1e-10, atol=1e-10)
        for p_bp, p_pc in zip(mods_bp.parameters(), mods_pc.parameters(), strict=True):
            torch.testing.assert_close(p_pc, p_bp, rtol=1e-10, atol=1e-10)

    @pytest.mark.parametrize("arm", ["Fs", "Ds", "Ls"])
    def test_p2c_pullback_causal_noln_matches_bp_to_machine_precision(self, arm):
        linear_pred = arm in ("Ds", "Ls")
        lookahead = arm == "Ls"
        conf, shape, (vae_bp, mods_bp), (vae_pc, mods_pc) = _make_pair(
            "t8c8", dtype=torch.float64, layer_scale=0.05, linear_pred=linear_pred
        )
        b, steps, lr, pa_lr, warmup = 2, 4, 1e-3, 2e-4, 2
        heads, times = conf.model.head_count, 4
        g = 128 // shape.patch
        vis_w = 0.25

        opt_bp = pa._optimizer(vae_bp, mods_bp, conf, lr, pa_lr=pa_lr)
        tau = pa_pc.default_tau()
        opts_pc = pa_pc.make_optimizers(
            vae_pc, mods_pc, conf, lr=lr, pa_lr=pa_lr, warmup=warmup, steps=steps
        )
        net = pa_pc.VAEPAPC(
            vae_pc,
            mods_pc,
            batch=b,
            frames=8,
            size=128,
            heads=heads,
            times=times,
            tau=tau,
            optimizers=opts_pc,
            learn_interval=pa_pc.STEPS_PER_BATCH * tau.period,
            pullback=True,
            causal=True,
            final_ln=False,
            scaled=True,
            vis_weight=vis_w,
            lookahead=lookahead,
            device="cpu",
        )

        gen = torch.Generator().manual_seed(77)
        ones = torch.ones(b, dtype=torch.bool)
        dense_mask = torch.zeros(b, 4, 64, dtype=torch.bool)
        dense_mask[:, 1:] = True
        dense_flat = dense_mask.reshape(b, -1)
        la_mask = torch.ones(b, 64, dtype=torch.bool)

        with mujou.run_manually(net) as run:
            run.step(tau.period)
            for s in range(steps):
                x = stacks(b, 8, 128, seed=20 + s)
                x_fut = stacks(b, 2, 128, seed=90 + s) if lookahead else None
                u = torch.rand(x.shape, generator=gen, dtype=torch.float64)
                eps = torch.randn(
                    b, 4, g, g, shape.channels, generator=gen, dtype=torch.float64
                )
                hidden = (
                    la_mask
                    if lookahead
                    else dense_flat
                    if linear_pred
                    else pa.draw_future_masks(b, 4, 8, gen)
                )
                ell = torch.tensor([0.0, float(s) * 0.5], dtype=torch.float64)

                rate = lr_at(s, lr=lr, warmup=warmup, steps=steps)
                rate_pa = lr_at(s, lr=pa_lr, warmup=warmup, steps=steps)
                for grp in opt_bp.param_groups:
                    base = rate if grp["owner"] == "vae" else rate_pa
                    grp["lr"] = base * grp["mult"]
                opt_bp.zero_grad(set_to_none=True)
                mu, lv = vae_bp.posterior(x)
                z = mu + (0.5 * lv).exp() * eps
                y_hat = vae_bp.decode(z)
                y_pix = (x.double() + u) / 256.0
                elbo = (
                    gauss_nll(y_pix, y_hat, vae_bp.log_sigma).mean()
                    + gauss_kl(mu, lv).flatten(1).sum(1).mean()
                ) / x[0].numel()
                w = pa.pullback_scale(vae_bp)
                toks = tok_vae.merge(mu.detach() * w)
                y_fut = None
                if x_fut is not None:
                    with torch.no_grad():
                        y_fut = tok_vae.merge(vae_bp.posterior(x_fut)[0].detach() * w)
                p_out = pa.pa_terms(
                    mods_bp,
                    toks,
                    toks,
                    hidden,
                    heads=heads,
                    times=times,
                    ell=ell,
                    vis_weight=vis_w,
                    causal=True,
                    final_ln=False,
                    y_fut=y_fut,
                )
                (elbo + p_out["loss"]).backward()
                opt_bp.step()

                x_pc = torch.cat([x, x_fut], dim=1) if x_fut is not None else x
                run.write(
                    {
                        net.prev: {
                            "x": x_pc,
                            "u": u,
                            "eps": eps,
                            "hidden": hidden,
                            "ell": ell,
                            "mask": ones,
                            "reset": ones,
                        }
                    }
                )
                for _ in range(pa_pc.STEPS_PER_BATCH):
                    run.step(tau.period)

        for p_bp, p_pc in zip(vae_bp.parameters(), vae_pc.parameters(), strict=True):
            torch.testing.assert_close(p_pc, p_bp, rtol=1e-10, atol=1e-10)
        for p_bp, p_pc in zip(mods_bp.parameters(), mods_pc.parameters(), strict=True):
            torch.testing.assert_close(p_pc, p_bp, rtol=1e-10, atol=1e-10)


class TestLocalityAndAsync:
    def test_vae_receives_zero_credit_from_pa(self):
        conf, shape, _, (vae_a, mods_a) = _make_pair("t16c32", dtype=torch.float32)
        vae_b = copy.deepcopy(vae_a)
        mods_b = pa.build(conf, seed=999)
        tau = pa_pc.default_tau()
        b = 2
        g = 128 // shape.patch
        x = stacks(b, 8, 128, seed=1)
        gen = torch.Generator().manual_seed(7)
        u = torch.rand(x.shape, generator=gen)
        eps = torch.randn(b, 4, g, g, shape.channels, generator=gen)
        hidden = fnd_jepa.draw_masks(b, 4, 8, True, gen)[0]
        ones = torch.ones(b, dtype=torch.bool)

        for vae_m, mods_m in ((vae_a, mods_a), (vae_b, mods_b)):
            opts = pa_pc.make_optimizers(
                vae_m, mods_m, conf, lr=1e-3, warmup=1, steps=5
            )
            net = pa_pc.VAEPAPC(
                vae_m,
                mods_m,
                batch=b,
                frames=8,
                size=128,
                heads=conf.model.head_count,
                times=4,
                tau=tau,
                optimizers=opts,
                learn_interval=pa_pc.STEPS_PER_BATCH * tau.period,
            )
            assert net.vae.next.recv_spec is None
            assert net.pa_enc.prev.send_spec is None
            with mujou.run_manually(net) as run:
                run.step(tau.period)
                run.write(
                    {
                        net.prev: {
                            "x": x,
                            "u": u,
                            "eps": eps,
                            "hidden": hidden,
                            "ell": torch.zeros(b, dtype=torch.float64),
                            "mask": ones,
                            "reset": ones,
                        }
                    }
                )
                for _ in range(pa_pc.STEPS_PER_BATCH):
                    run.step(tau.period)

        for pa_p, pb_p in zip(vae_a.parameters(), vae_b.parameters(), strict=True):
            assert torch.equal(pa_p, pb_p)

    def test_hidden_tokens_never_leak_into_encoder_output_or_grad(self):
        conf, _, _, (vae_m, mods_m) = _make_pair("t16c32", dtype=torch.float64)
        tau = pa_pc.default_tau()
        opts = pa_pc.make_optimizers(vae_m, mods_m, conf, lr=1e-3, warmup=1, steps=5)
        net = pa_pc.VAEPAPC(
            vae_m,
            mods_m,
            batch=2,
            frames=8,
            size=128,
            heads=conf.model.head_count,
            times=4,
            tau=tau,
            optimizers=opts,
            learn_interval=math.inf,
        )
        gen = torch.Generator().manual_seed(19)
        toks = torch.randn(2, 256, 32, generator=gen, dtype=torch.float64)
        hidden = fnd_jepa.draw_masks(2, 4, 8, True, gen)[0]
        moved = torch.where(hidden[..., None], toks * 100.0 - 7.0, toks)
        delta = torch.randn(2, 256, PA_WIDTH, generator=gen, dtype=torch.float64)

        h0 = net.pa_enc._encode_visible(toks, hidden)
        h1 = net.pa_enc._encode_visible(moved, hidden)
        assert torch.equal(h0, h1)
        assert (h0[hidden] == 0).all()

        params = list(net.pa_enc.encoder.parameters())
        g0 = torch.autograd.grad((h0 * -delta).sum(), params, materialize_grads=True)
        g1 = torch.autograd.grad((h1 * -delta).sum(), params, materialize_grads=True)
        for a, b in zip(g0, g1, strict=True):
            assert torch.equal(a, b)

    @pytest.mark.parametrize("linear_pred", [False, True])
    @pytest.mark.parametrize("vis_weight", [0.0, 0.25])
    def test_masked_out_nans_do_not_corrupt_gradients(self, linear_pred, vis_weight):
        conf, shape, _, (vae_m, mods_m) = _make_pair(
            "t8c8", dtype=torch.float32, linear_pred=linear_pred
        )
        tau = pa_pc.default_tau()
        b = 2
        g = 128 // shape.patch
        opts = pa_pc.make_optimizers(vae_m, mods_m, conf, lr=1e-3, warmup=1, steps=5)
        net = pa_pc.VAEPAPC(
            vae_m,
            mods_m,
            batch=b,
            frames=8,
            size=128,
            heads=conf.model.head_count,
            times=4,
            tau=tau,
            optimizers=opts,
            learn_interval=pa_pc.STEPS_PER_BATCH * tau.period,
            scaled=True,
            vis_weight=vis_weight,
        )
        x = stacks(b, 8, 128, seed=3)
        gen = torch.Generator().manual_seed(23)
        u = torch.rand(x.shape, generator=gen)
        eps = torch.randn(b, 4, g, g, shape.channels, generator=gen)
        hidden = fnd_jepa.draw_masks(b, 4, 8, True, gen)[0]
        # Row 1 is masked out (valid=False) and filled with NaNs including ell.
        u[1].fill_(float("nan"))
        eps[1].fill_(float("nan"))
        ell = torch.tensor([0.5, float("nan")], dtype=torch.float64)
        mask = torch.tensor([True, False])
        reset = torch.ones(b, dtype=torch.bool)

        with mujou.run_manually(net) as run:
            run.step(tau.period)
            run.write(
                {
                    net.prev: {
                        "x": x,
                        "u": u,
                        "eps": eps,
                        "hidden": hidden,
                        "ell": ell,
                        "mask": mask,
                        "reset": reset,
                    }
                }
            )
            for _ in range(pa_pc.STEPS_PER_BATCH):
                run.step(tau.period)

        assert all(torch.isfinite(p).all() for p in vae_m.parameters())
        assert all(torch.isfinite(p).all() for p in mods_m.parameters())

    def test_async_non_deadbeat_shuffled_schedule_converges(self):
        conf, shape, _, (vae_m, mods_m) = _make_pair("t8c8", dtype=torch.float64)
        tau = pa_pc.default_tau()
        b = 2
        g = 128 // shape.patch
        heads = conf.model.head_count
        opts = pa_pc.make_optimizers(vae_m, mods_m, conf, lr=1e-3, warmup=1, steps=5)
        net = pa_pc.VAEPAPC(
            vae_m,
            mods_m,
            batch=b,
            frames=8,
            size=128,
            heads=heads,
            times=4,
            tau=tau,
            optimizers=opts,
            learn_interval=math.inf,
        )
        x = stacks(b, 8, 128, seed=2)
        gen = torch.Generator().manual_seed(11)
        u = torch.rand(x.shape, generator=gen, dtype=torch.float64)
        eps = torch.randn(
            b, 4, g, g, shape.channels, generator=gen, dtype=torch.float64
        )
        hidden = fnd_jepa.draw_masks(b, 4, 8, True, gen)[0]
        ones = torch.ones(b, dtype=torch.bool)

        with torch.no_grad():
            toks = tok_vae.merge(vae_m.posterior(x)[0])
        h_ctx = net.pa_enc._encode_visible(toks, hidden).detach().requires_grad_()
        assert isinstance(net.pa_pred.predictor, pa_pc.Predictor)
        y_hat = net.pa_pred._predict_transformer(
            net.pa_pred.predictor, h_ctx, hidden, None
        )
        err = (y_hat - toks).square().mean(-1)
        loss_sum = ((err * hidden).sum(1) / hidden.sum(1)).sum()
        (want_g_in,) = torch.autograd.grad(loss_sum, [h_ctx])

        # Non-deadbeat dt (0.5 ms < tau.period = 2 ms) with shuffled node order
        # and NO final synchronous settling pass: r -> 0 and lam -> -g_in.
        rng = random.Random(1234)
        nodes = [net.inp, net.vae, net.pa_enc, net.pa_pred]
        dt_small = 0.5e-3
        with mujou.run_manually(net) as run:
            run.step(dt_small)
            run.write(
                {
                    net.prev: {
                        "x": x,
                        "u": u,
                        "eps": eps,
                        "hidden": hidden,
                        "ell": torch.zeros(b, dtype=torch.float64),
                        "mask": ones,
                        "reset": ones,
                    }
                }
            )
            for _ in range(160):
                order = list(nodes)
                rng.shuffle(order)
                for node in order:
                    run.step(dt_small / len(nodes), node)
            got_r = net.pa_enc.r.clone()
            got_lam = net.pa_enc.lam.clone()

        torch.testing.assert_close(got_r, torch.zeros_like(got_r), rtol=0, atol=1e-9)
        torch.testing.assert_close(got_lam, -want_g_in, rtol=1e-8, atol=1e-9)

    def test_alpha_zero_degenerates_to_pc(self):
        conf, shape, _, (vae_m, mods_m) = _make_pair("t8c8", dtype=torch.float64)
        tau_pc = pc.TimeConstants(h=4e-3, lam=math.inf, r=math.inf)
        b = 2
        g = 128 // shape.patch
        heads = conf.model.head_count
        opts = pa_pc.make_optimizers(vae_m, mods_m, conf, lr=1e-3, warmup=1, steps=5)
        net = pa_pc.VAEPAPC(
            vae_m,
            mods_m,
            batch=b,
            frames=8,
            size=128,
            heads=heads,
            times=4,
            tau=tau_pc,
            optimizers=opts,
            learn_interval=math.inf,
        )
        x = stacks(b, 8, 128, seed=4)
        gen = torch.Generator().manual_seed(31)
        u = torch.rand(x.shape, generator=gen, dtype=torch.float64)
        eps = torch.randn(
            b, 4, g, g, shape.channels, generator=gen, dtype=torch.float64
        )
        hidden = fnd_jepa.draw_masks(b, 4, 8, True, gen)[0]
        ones = torch.ones(b, dtype=torch.bool)

        with torch.no_grad():
            toks = tok_vae.merge(vae_m.posterior(x)[0])
        h_ctx = net.pa_enc._encode_visible(toks, hidden).detach().requires_grad_()
        assert isinstance(net.pa_pred.predictor, pa_pc.Predictor)
        y_hat = net.pa_pred._predict_transformer(
            net.pa_pred.predictor, h_ctx, hidden, None
        )
        err = (y_hat - toks).square().mean(-1)
        loss_sum = ((err * hidden).sum(1) / hidden.sum(1)).sum()
        (want_g_in,) = torch.autograd.grad(loss_sum, [h_ctx])

        with mujou.run_manually(net) as run:
            run.step(1e-3)
            run.write(
                {
                    net.prev: {
                        "x": x,
                        "u": u,
                        "eps": eps,
                        "hidden": hidden,
                        "ell": torch.zeros(b, dtype=torch.float64),
                        "mask": ones,
                        "reset": ones,
                    }
                }
            )
            for _ in range(140):
                run.step(1e-3)
            got_r = net.pa_enc.r.clone()
            got_lam = net.pa_enc.lam.clone()

        assert torch.equal(got_lam, torch.zeros_like(got_lam))
        torch.testing.assert_close(got_r, -want_g_in, rtol=1e-10, atol=1e-10)

    def test_state_dict_round_trip_restores_all_node_weights(self):
        conf, shape, _, (vae_a, mods_a) = _make_pair("t16c32", dtype=torch.float32)
        tau = pa_pc.default_tau()
        b = 2
        g = 128 // shape.patch
        opts_a = pa_pc.make_optimizers(vae_a, mods_a, conf, lr=1e-3, warmup=1, steps=5)
        net_a = pa_pc.VAEPAPC(
            vae_a,
            mods_a,
            batch=b,
            frames=8,
            size=128,
            heads=conf.model.head_count,
            times=4,
            tau=tau,
            optimizers=opts_a,
            learn_interval=pa_pc.STEPS_PER_BATCH * tau.period,
        )
        x = stacks(b, 8, 128, seed=5)
        gen = torch.Generator().manual_seed(9)
        u = torch.rand(x.shape, generator=gen)
        eps = torch.randn(b, 4, g, g, shape.channels, generator=gen)
        hidden = fnd_jepa.draw_masks(b, 4, 8, True, gen)[0]
        ones = torch.ones(b, dtype=torch.bool)

        with mujou.run_manually(net_a) as run:
            run.step(tau.period)
            run.write(
                {
                    net_a.prev: {
                        "x": x,
                        "u": u,
                        "eps": eps,
                        "hidden": hidden,
                        "ell": torch.zeros(b, dtype=torch.float64),
                        "mask": ones,
                        "reset": ones,
                    }
                }
            )
            for _ in range(pa_pc.STEPS_PER_BATCH):
                run.step(tau.period)
            saved = run.state_dict()

        # Verify every learning node owns and exports its module weights.
        assert "vae" in saved["nodes"]["vae"]["state"]
        assert "encoder" in saved["nodes"]["pa_enc"]["state"]
        assert "predictor" in saved["nodes"]["pa_pred"]["state"]

        # Restore into a brand-new network with different initial weights.
        vae_b = tok_vae.build(shape, seed=77, device="cpu", width=WIDTH)
        mods_b = pa.build(conf, seed=88)
        opts_b = pa_pc.make_optimizers(vae_b, mods_b, conf, lr=1e-3, warmup=1, steps=5)
        net_b = pa_pc.VAEPAPC(
            vae_b,
            mods_b,
            batch=b,
            frames=8,
            size=128,
            heads=conf.model.head_count,
            times=4,
            tau=tau,
            optimizers=opts_b,
            learn_interval=pa_pc.STEPS_PER_BATCH * tau.period,
        )
        with mujou.run_manually(net_b, state=saved):
            pass

        for p0, p1 in zip(vae_a.parameters(), vae_b.parameters(), strict=True):
            assert torch.equal(p0, p1)
        for p0, p1 in zip(mods_a.parameters(), mods_b.parameters(), strict=True):
            assert torch.equal(p0, p1)


@pytest.mark.slow
class TestPCRun:
    def test_end_to_end_and_pa_code_compatibility(self, tmp_path):
        root = tours_128(tmp_path / "d")
        cfg = tmp_path / "config.yaml"
        cfg.write_text(yaml.safe_dump(small_conf()))
        out = tmp_path / "run_pc"
        pa_pc.main(
            [
                "--hires-data", root.name,
                "--root", str(root),
                "--shape", "t8c8",
                "--arm", "S1",
                "--lr", "1e-3",
                "--steps", "3",
                "--batch", "4",
                "--warmup", "1",
                "--vae-width", str(WIDTH),
                "--val-count", "6",
                "--held-count", "8",
                "--log-every", "1",
                "--config", str(cfg),
                "--checkpoint-blocks",
                "--device", "cpu",
                "--out", str(out),
            ]
        )  # fmt: skip
        rows = [json.loads(r) for r in (out / "val.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == [0, 3]
        ck = sorted((out / "ckpt").iterdir())[-1]
        x = stacks(1, 8, 128, seed=0)
        assert pa.vae_fn(str(ck), "cpu")(x).shape == (1, 8192)
        assert pa.h_fn(str(ck), "cpu")(x).shape == (1, 256 * PA_WIDTH)
