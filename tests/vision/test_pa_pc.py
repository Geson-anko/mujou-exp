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
import subprocess
import sys

import mujou.pc as pc
import pytest
import torch
import yaml

import mujou
from exp.lib.elbo import gauss_kl, gauss_nll
from exp.vision import fnd_jepa, pa, pa_pc, tok_vae
from exp.vision.compose import from_dict
from exp.vision.iid import lr_at
from exp.vision.schema.model import HEAD_DIM
from tests.vision.test_pa import PA_WIDTH, small_conf, tours_128
from tests.vision.test_tok_vae import WIDTH, stacks


def _make_pair(
    shape_name: str,
    *,
    dtype: torch.dtype = torch.float64,
    layer_scale: float | None = None,
    linear_pred: bool = False,
    norm: str = "pre",
    enc_width: int | None = None,
    enc_blocks: int | None = None,
    pred_width: int = pa.PRED_WIDTH,
    pred_blocks: int = pa.PRED_BLOCKS,
    conf_width: int | None = None,
    enc_mask_token: bool = False,
):
    d = small_conf()
    if conf_width is not None:
        d["model"] |= {"width": conf_width}
    conf = from_dict(d)
    shape = tok_vae.SHAPES[shape_name]
    vae_bp = tok_vae.build(shape, seed=3, device="cpu", width=WIDTH).to(dtype)
    mods_bp = pa.build(
        conf,
        seed=5,
        pred_width=pred_width,
        pred_blocks=pred_blocks,
        layer_scale=layer_scale,
        linear_pred=linear_pred,
        norm=norm,
        enc_width=enc_width,
        enc_blocks=enc_blocks,
        enc_mask_token=enc_mask_token,
    )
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

    @pytest.mark.parametrize("shape_name", list(tok_vae.SHAPES))
    @pytest.mark.parametrize("arm", ["G", "Gs"])
    @pytest.mark.parametrize("norm", list(pa.NORMS))
    def test_v2_general_masks_principled_norms_beta_and_scaling_matches_bp(
        self, shape_name, arm, norm
    ):
        enc_width, enc_blocks, beta = 128, 3, 2.5
        # conf_width=256 != enc_width=128 exercises enc_width override in muP optimizers.
        conf, shape, (vae_bp, mods_bp), (vae_pc, mods_pc) = _make_pair(
            shape_name,
            dtype=torch.float64,
            norm=norm,
            enc_width=enc_width,
            enc_blocks=enc_blocks,
            pred_width=64,
            pred_blocks=1,
            conf_width=256,
        )
        b, steps, lr, pa_lr, warmup = 2, 4, 1e-3, 2e-4, 2
        heads, times = enc_width // HEAD_DIM, 4
        g = 128 // shape.patch
        scaled = arm == "Gs"

        opt_bp = pa._optimizer(
            vae_bp, mods_bp, conf, lr, pa_lr=pa_lr, enc_width=enc_width
        )
        tau = pa_pc.default_tau()
        opts_pc = pa_pc.make_optimizers(
            vae_pc,
            mods_pc,
            conf,
            lr=lr,
            pa_lr=pa_lr,
            warmup=warmup,
            steps=steps,
            enc_width=enc_width,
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
            scaled=scaled,
            beta=beta,
            device="cpu",
        )

        gen = torch.Generator().manual_seed(101)
        ones = torch.ones(b, dtype=torch.bool)
        with mujou.run_manually(net) as run:
            run.step(tau.period)
            for s in range(steps):
                x = stacks(b, 8, 128, seed=30 + s)
                u = torch.rand(x.shape, generator=gen, dtype=torch.float64)
                eps = torch.randn(
                    b, 4, g, g, shape.channels, generator=gen, dtype=torch.float64
                )
                hidden = pa.draw_general_masks(b, 4, 8, gen)
                ell_pc = (
                    torch.tensor([0.0, float(s) * 0.5], dtype=torch.float64)
                    if scaled
                    else torch.zeros(b, dtype=torch.float64)
                )
                ell_bp = ell_pc if scaled else None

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
                    + beta * gauss_kl(mu, lv).flatten(1).sum(1).mean()
                ) / x[0].numel()
                toks = tok_vae.merge(mu.detach())
                p_out = pa.pa_terms(
                    mods_bp, toks, toks, hidden, heads=heads, times=times, ell=ell_bp
                )
                (elbo + p_out["loss"]).backward()
                opt_bp.step()

                run.write(
                    {
                        net.prev: {
                            "x": x,
                            "u": u,
                            "eps": eps,
                            "hidden": hidden,
                            "ell": ell_pc,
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

    def test_beta_zero_and_beta_one_exact_oracle_and_invalid_rejected(self):
        # 1. beta=1.0 matches omitted beta bit-for-bit.
        conf, shape, (vae_def, mods_def), (vae_one, mods_one) = _make_pair(
            "t8c8",
            dtype=torch.float64,
            norm="peri",
            enc_blocks=2,
            pred_width=64,
            pred_blocks=1,
        )
        b, steps, lr, warmup = 2, 2, 1e-3, 1
        heads, times = conf.model.head_count, 4
        g = 128 // shape.patch
        tau = pa_pc.default_tau()
        ones = torch.ones(b, dtype=torch.bool)
        for v_m, m_m, explicit_beta in (
            (vae_def, mods_def, False),
            (vae_one, mods_one, True),
        ):
            opts = pa_pc.make_optimizers(
                v_m, m_m, conf, lr=lr, warmup=warmup, steps=steps
            )
            if explicit_beta:
                net = pa_pc.VAEPAPC(
                    v_m,
                    m_m,
                    batch=b,
                    frames=8,
                    size=128,
                    heads=heads,
                    times=times,
                    tau=tau,
                    optimizers=opts,
                    learn_interval=pa_pc.STEPS_PER_BATCH * tau.period,
                    beta=1.0,
                )
            else:
                net = pa_pc.VAEPAPC(
                    v_m,
                    m_m,
                    batch=b,
                    frames=8,
                    size=128,
                    heads=heads,
                    times=times,
                    tau=tau,
                    optimizers=opts,
                    learn_interval=pa_pc.STEPS_PER_BATCH * tau.period,
                )
            gen = torch.Generator().manual_seed(55)
            with mujou.run_manually(net) as run:
                run.step(tau.period)
                for s in range(steps):
                    x = stacks(b, 8, 128, seed=s)
                    u = torch.rand(x.shape, generator=gen, dtype=torch.float64)
                    eps = torch.randn(
                        b, 4, g, g, shape.channels, generator=gen, dtype=torch.float64
                    )
                    hidden = pa.draw_general_masks(b, 4, 8, gen)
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
        for p0, p1 in zip(vae_def.parameters(), vae_one.parameters(), strict=True):
            assert torch.equal(p0, p1)
        for p0, p1 in zip(mods_def.parameters(), mods_one.parameters(), strict=True):
            assert torch.equal(p0, p1)

        # 2. beta=0.0 matches BP with beta=0.0 and preserves raw KL in vae_stats.
        conf, shape, (vae_bp, mods_bp), (vae_pc, mods_pc) = _make_pair(
            "t8c8",
            dtype=torch.float64,
            norm="hybrid",
            enc_blocks=2,
            pred_width=64,
            pred_blocks=1,
        )
        opt_bp = pa._optimizer(vae_bp, mods_bp, conf, lr)
        opts_pc = pa_pc.make_optimizers(
            vae_pc, mods_pc, conf, lr=lr, warmup=warmup, steps=steps
        )
        net0 = pa_pc.VAEPAPC(
            vae_pc, mods_pc, batch=b, frames=8, size=128, heads=heads, times=times,
            tau=tau, optimizers=opts_pc, learn_interval=pa_pc.STEPS_PER_BATCH * tau.period,
            beta=0.0,
        )  # fmt: skip
        gen = torch.Generator().manual_seed(66)
        with mujou.run_manually(net0) as run:
            run.step(tau.period)
            x = stacks(b, 8, 128, seed=7)
            u = torch.rand(x.shape, generator=gen, dtype=torch.float64)
            eps = torch.randn(
                b, 4, g, g, shape.channels, generator=gen, dtype=torch.float64
            )
            hidden = pa.draw_general_masks(b, 4, 8, gen)
            rate = lr_at(0, lr=lr, warmup=warmup, steps=steps)
            for grp in opt_bp.param_groups:
                grp["lr"] = rate * grp["mult"]
            opt_bp.zero_grad(set_to_none=True)
            out_bp = pa.joint_terms(
                vae_bp, mods_bp, x, u, eps, hidden, heads=heads, times=times, beta=0.0
            )
            out_bp["loss"].backward()
            opt_bp.step()

            run.write(
                {
                    net0.prev: {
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
            vs = run.read(net0.vae_stats)

        assert float(vs["elbo"]) == pytest.approx(
            float(vs["nll"]) / x[0].numel(), rel=1e-6
        )
        assert float(vs["kl"]) > 0.0
        for p_bp, p_pc in zip(vae_bp.parameters(), vae_pc.parameters(), strict=True):
            torch.testing.assert_close(p_pc, p_bp, rtol=1e-10, atol=1e-10)
        for p_bp, p_pc in zip(mods_bp.parameters(), mods_pc.parameters(), strict=True):
            torch.testing.assert_close(p_pc, p_bp, rtol=1e-10, atol=1e-10)

        # 3. Invalid beta values raise ValueError.
        for bad in (-0.1, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="beta"):
                pa_pc.VAEPAPC(
                    vae_pc, mods_pc, batch=b, frames=8, size=128, heads=heads,
                    times=times, tau=tau, optimizers=opts_pc, learn_interval=None,
                    beta=bad,
                )  # fmt: skip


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

    def test_masked_out_nans_surviving_row_matches_single_sample_bp_v2(self):
        enc_width, enc_blocks, beta = PA_WIDTH, 2, 2.5
        conf, shape, (vae_bp, mods_bp), (vae_pc, mods_pc) = _make_pair(
            "t8c8",
            dtype=torch.float64,
            norm="peri",
            enc_width=enc_width,
            enc_blocks=enc_blocks,
            pred_width=64,
            pred_blocks=1,
        )
        b, lr, pa_lr, warmup, steps = 2, 1e-3, 2e-4, 1, 5
        heads, times = enc_width // HEAD_DIM, 4
        g = 128 // shape.patch
        tau = pa_pc.default_tau()

        opt_bp = pa._optimizer(vae_bp, mods_bp, conf, lr, pa_lr=pa_lr)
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
            scaled=True,
            beta=beta,
            device="cpu",
        )

        x = stacks(b, 8, 128, seed=17)
        gen = torch.Generator().manual_seed(29)
        u = torch.rand(x.shape, generator=gen, dtype=torch.float64)
        eps = torch.randn(
            b, 4, g, g, shape.channels, generator=gen, dtype=torch.float64
        )
        hidden = pa.draw_general_masks(b, 4, 8, gen)
        ell = torch.tensor([1.5, float("nan")], dtype=torch.float64)
        u[1].fill_(float("nan"))
        eps[1].fill_(float("nan"))
        mask = torch.tensor([True, False])
        reset = torch.ones(b, dtype=torch.bool)

        # Single-sample BP oracle on surviving row 0 only.
        rate = lr_at(0, lr=lr, warmup=warmup, steps=steps)
        rate_pa = lr_at(0, lr=pa_lr, warmup=warmup, steps=steps)
        for grp in opt_bp.param_groups:
            grp["lr"] = (rate if grp["owner"] == "vae" else rate_pa) * grp["mult"]
        opt_bp.zero_grad(set_to_none=True)
        out_bp = pa.joint_terms(
            vae_bp,
            mods_bp,
            x[:1],
            u[:1],
            eps[:1],
            hidden[:1],
            heads=heads,
            times=times,
            ell=ell[:1],
            beta=beta,
        )
        out_bp["loss"].backward()
        opt_bp.step()

        # PC-ALM step with row 1 masked out and filled with NaNs.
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

            for p_bp, p_pc in zip(
                vae_bp.parameters(), vae_pc.parameters(), strict=True
            ):
                assert torch.isfinite(p_pc).all()
                torch.testing.assert_close(p_pc, p_bp, rtol=1e-10, atol=1e-10)
            for p_bp, p_pc in zip(
                mods_bp.parameters(), mods_pc.parameters(), strict=True
            ):
                assert torch.isfinite(p_pc).all()
                torch.testing.assert_close(p_pc, p_bp, rtol=1e-10, atol=1e-10)

            # All-False mask with all-NaN u/eps/ell leaves all parameters unchanged.
            vae_before = [p.clone() for p in vae_pc.parameters()]
            mods_before = [p.clone() for p in mods_pc.parameters()]
            u_nan = torch.full_like(u, float("nan"))
            eps_nan = torch.full_like(eps, float("nan"))
            ell_nan = torch.full_like(ell, float("nan"))
            all_false = torch.zeros(b, dtype=torch.bool)
            run.write(
                {
                    net.prev: {
                        "x": x,
                        "u": u_nan,
                        "eps": eps_nan,
                        "hidden": hidden,
                        "ell": ell_nan,
                        "mask": all_false,
                        "reset": reset,
                    }
                }
            )
            for _ in range(pa_pc.STEPS_PER_BATCH):
                run.step(tau.period)

        for p0, p1 in zip(vae_before, vae_pc.parameters(), strict=True):
            assert torch.equal(p0, p1)
        for p0, p1 in zip(mods_before, mods_pc.parameters(), strict=True):
            assert torch.equal(p0, p1)

    @pytest.mark.parametrize(("norm", "enc_blocks"), [("pre", None), ("peri", 2)])
    def test_make_optimizers_infers_enc_width_and_rejects_mismatch(
        self, norm, enc_blocks
    ):
        d = small_conf()
        d["model"] |= {"width": 256, "param": "mup"}
        conf = from_dict(d)
        enc_w = 512  # != conf.model.width (256) -> k_w = 2.0 -> mult = 0.5
        vae = tok_vae.build(tok_vae.SHAPES["t8c8"], seed=0, device="cpu", width=WIDTH)
        mods = pa.build(
            conf, seed=0, norm=norm, enc_width=enc_w, enc_blocks=enc_blocks,
            pred_width=64, pred_blocks=1,
        )  # fmt: skip
        if norm == "pre":
            assert isinstance(mods.encoder, pa.TokenEncoder)
        else:
            assert isinstance(mods.encoder, pa.PAEncoder)
        opts_auto = pa_pc.make_optimizers(vae, mods, conf, lr=1e-3, warmup=1, steps=5)
        opts_expl = pa_pc.make_optimizers(
            vae, mods, conf, lr=1e-3, warmup=1, steps=5, enc_width=enc_w
        )
        for key in ("pa_enc", "pa_pred"):
            opt_a, opt_e = opts_auto[key], opts_expl[key]
            assert isinstance(opt_a, pa_pc.CosineAdamW)
            assert isinstance(opt_e, pa_pc.CosineAdamW)
            assert opt_a.scale == opt_e.scale
        enc_opt = opts_auto["pa_enc"]
        assert isinstance(enc_opt, pa_pc.CosineAdamW)
        assert isinstance(mods.predictor, pa_pc.Predictor)
        assert enc_opt.scale[mods.predictor.embed.weight] == pytest.approx(0.5)
        with pytest.raises(ValueError, match="enc_width"):
            pa_pc.make_optimizers(
                vae, mods, conf, lr=1e-3, warmup=1, steps=5, enc_width=256
            )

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

    @pytest.mark.parametrize("norm", ["peri", "hybrid", "pre-qk"])
    def test_hidden_tokens_never_leak_for_principled_norms_and_general_masks(
        self, norm
    ):
        conf, _, _, (vae_m, mods_m) = _make_pair(
            "t16c32",
            dtype=torch.float64,
            norm=norm,
            enc_width=PA_WIDTH,
            enc_blocks=2,
            pred_width=64,
            pred_blocks=1,
        )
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
        hidden = pa.draw_general_masks(2, 4, 8, gen)
        moved = torch.where(hidden[..., None], toks * 100.0 - 7.0, toks)
        delta = torch.randn(2, 256, PA_WIDTH, generator=gen, dtype=torch.float64)

        h0 = net.pa_enc._encode_visible(toks, hidden)
        h1 = net.pa_enc._encode_visible(moved, hidden)
        assert torch.equal(h0, h1)
        assert (h0[hidden] == 0).all()

        params = [p for p in net.pa_enc.encoder.parameters() if p.requires_grad]
        g0 = torch.autograd.grad((h0 * -delta).sum(), params, materialize_grads=True)
        g1 = torch.autograd.grad((h1 * -delta).sum(), params, materialize_grads=True)
        for a, b_g in zip(g0, g1, strict=True):
            assert torch.equal(a, b_g)

    def test_vae_zero_credit_for_v2_gs_peri_beta(self):
        conf, shape, _, (vae_a, mods_a) = _make_pair(
            "t8c8",
            dtype=torch.float32,
            norm="peri",
            enc_width=PA_WIDTH,
            enc_blocks=3,
            pred_width=64,
            pred_blocks=1,
        )
        vae_b = copy.deepcopy(vae_a)
        mods_b = pa.build(
            conf,
            seed=999,
            norm="peri",
            enc_width=PA_WIDTH,
            enc_blocks=3,
            pred_width=64,
            pred_blocks=1,
        )
        tau = pa_pc.default_tau()
        b = 2
        g = 128 // shape.patch
        x = stacks(b, 8, 128, seed=1)
        gen = torch.Generator().manual_seed(7)
        u = torch.rand(x.shape, generator=gen)
        eps = torch.randn(b, 4, g, g, shape.channels, generator=gen)
        hidden = pa.draw_general_masks(b, 4, 8, gen)
        ell = torch.tensor([0.0, 2.0], dtype=torch.float64)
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
                scaled=True,
                beta=2.0,
            )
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
                            "mask": ones,
                            "reset": ones,
                        }
                    }
                )
                for _ in range(pa_pc.STEPS_PER_BATCH):
                    run.step(tau.period)

        for pa_p, pb_p in zip(vae_a.parameters(), vae_b.parameters(), strict=True):
            assert torch.equal(pa_p, pb_p)

    @pytest.mark.parametrize("norm", ["peri", "hybrid", "pre-qk"])
    def test_async_non_deadbeat_shuffled_schedule_converges_for_principled_norms(
        self, norm
    ):
        conf, shape, _, (vae_m, mods_m) = _make_pair(
            "t8c8",
            dtype=torch.float64,
            norm=norm,
            enc_width=PA_WIDTH,
            enc_blocks=2,
            pred_width=64,
            pred_blocks=1,
        )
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
            scaled=True,
            beta=2.0,
        )
        x = stacks(b, 8, 128, seed=2)
        gen = torch.Generator().manual_seed(11)
        u = torch.rand(x.shape, generator=gen, dtype=torch.float64)
        eps = torch.randn(
            b, 4, g, g, shape.channels, generator=gen, dtype=torch.float64
        )
        hidden = pa.draw_general_masks(b, 4, 8, gen)
        ell = torch.tensor([0.0, 1.5], dtype=torch.float64)
        ones = torch.ones(b, dtype=torch.bool)

        with torch.no_grad():
            toks = tok_vae.merge(vae_m.posterior(x)[0])
        h_ctx = net.pa_enc._encode_visible(toks, hidden).detach().requires_grad_()
        assert isinstance(net.pa_pred.predictor, pa_pc.Predictor)
        y_hat = net.pa_pred._predict_transformer(
            net.pa_pred.predictor, h_ctx, hidden, ell
        )
        err = (y_hat - toks).square().mean(-1)
        loss_sum = ((err * hidden).sum(1) / hidden.sum(1)).sum()
        (want_g_in,) = torch.autograd.grad(loss_sum, [h_ctx])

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
                        "ell": ell,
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

    @pytest.mark.parametrize("norm", ["peri", "hybrid", "pre-qk"])
    def test_alpha_zero_degenerates_to_pc_for_principled_norms(self, norm):
        conf, shape, _, (vae_m, mods_m) = _make_pair(
            "t8c8",
            dtype=torch.float64,
            norm=norm,
            enc_width=PA_WIDTH,
            enc_blocks=2,
            pred_width=64,
            pred_blocks=1,
        )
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
        hidden = pa.draw_general_masks(b, 4, 8, gen)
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

    def test_end_to_end_v2_gs_hybrid_beta_enc_scaling_and_pa_halves(self, tmp_path):
        root = tours_128(tmp_path / "d", n=32)
        cfg = tmp_path / "config.yaml"
        cfg.write_text(yaml.safe_dump(small_conf()))
        out = tmp_path / "run_pc_v2"
        pa_pc.main(
            [
                "--hires-data", root.name,
                "--root", str(root),
                "--shape", "t8c8",
                "--arm", "Gs",
                "--norm", "hybrid",
                "--beta", "2.0",
                "--enc-width", "128",
                "--enc-blocks", "3",
                "--s-max", "2",
                "--pred-width", "64",
                "--pred-blocks", "1",
                "--lr", "1e-3",
                "--steps", "2",
                "--batch", "4",
                "--warmup", "1",
                "--vae-width", str(WIDTH),
                "--val-count", "4",
                "--held-count", "6",
                "--log-every", "1",
                "--config", str(cfg),
                "--device", "cpu",
                "--out", str(out),
            ]
        )  # fmt: skip
        settings = json.loads((out / "pa.json").read_text())
        assert settings["learner"] == "pc-alm"
        assert settings["arm"] == "Gs"
        assert settings["norm"] == "hybrid"
        assert settings["beta"] == 2.0
        assert settings["enc_width"] == 128
        assert settings["enc_blocks"] == 3
        rows = [json.loads(r) for r in (out / "val.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == [0, 2]
        for r in rows:
            assert r["val_loss"] == pytest.approx(
                r["val_nll"] + 2.0 * r["val_kl"], rel=1e-6
            )

        first, ck = (
            sorted((out / "ckpt").iterdir())[0],
            sorted((out / "ckpt").iterdir())[-1],
        )
        x = stacks(1, 8, 128, seed=0)
        assert pa.vae_fn(str(ck), "cpu")(x).shape == (1, 8192)
        assert pa.h_fn(str(ck), "cpu")(x).shape == (1, 256 * 128)
        assert pa.vae_halves(str(ck), "cpu")(x, "left").shape == (1, 128 * 32)
        assert pa.h_halves(str(ck), "cpu")(x, "left").shape == (1, 128 * 128)
        assert pa.h_halves(f"{first},{ck}", "cpu")(x, "left").shape == (1, 128 * 128)


def _sample_all_g2_kinds_pc(
    *, times: int = 4, grid: int = 8, s_max: int = 8, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select one deterministic sample of each G2 kind (0: fwd, 1: bwd, 2: tube)."""
    gen = torch.Generator().manual_seed(seed)
    kinds, deltas, ell, enc_hidden, pred_mask = pa.draw_g2_masks(
        60, times, grid, s_max, gen
    )
    idx = [int((kinds == k).nonzero()[0, 0]) for k in (0, 1, 2)]
    pick = torch.tensor(idx, dtype=torch.long)
    return (
        kinds[pick],
        deltas[pick],
        ell[pick],
        enc_hidden[pick],
        pred_mask[pick],
    )


def _g2_credit_oracle(
    vae_m: tok_vae.TubeletVAE,
    mods_m: pa.JEPAModules,
    x: torch.Tensor,
    x_target: torch.Tensor,
    enc_hidden: torch.Tensor,
    pred_mask: torch.Tensor,
    ell: torch.Tensor,
    *,
    heads: int,
    times: int,
) -> torch.Tensor:
    """Exact theoretical credit ``d(sum_b L_b)/d(h_ctx)`` for G2 PC-ALM in float64."""
    with torch.no_grad():
        toks_in = tok_vae.merge(vae_m.posterior(x)[0])
        toks_tgt = tok_vae.merge(vae_m.posterior(x_target)[0])
        keep, ctx_valid, slot = fnd_jepa.context_index(enc_hidden)
        ctx = pa.encode_pa(mods_m, toks_in, heads, keep, ctx_valid, times=times)
        scattered = pa.take(ctx, slot)
        h_ctx = torch.where(
            enc_hidden[..., None], torch.zeros_like(scattered), scattered
        )
    leaf = h_ctx.detach().requires_grad_()
    pred = mods_m.predictor
    assert isinstance(pred, pa_pc.Predictor)
    dim = pred.mask_token.shape[0]
    table = pred.st_positions(times, ell).to(leaf)
    z = torch.where(enc_hidden[..., None], pred.mask_token, pred.embed(leaf)) + table
    for block in pred.blocks:
        assert isinstance(block, pa_pc.Block)
        z = fnd_jepa.attend(block, z, dim // HEAD_DIM)
    y_hat = pred.out(pred.norm(z))
    err = (y_hat - toks_tgt).square().mean(-1)
    loss_sum = ((err * pred_mask).sum(1) / pred_mask.sum(1)).sum()
    (want_g_in,) = torch.autograd.grad(loss_sum, [leaf])
    return want_g_in


class TestG2PCALM:
    @pytest.mark.parametrize("vis_weight", [0.0, 0.25])
    def test_g2_hybrid_pb1_beta2_matches_bp_to_machine_precision(self, vis_weight):
        enc_width, enc_blocks, beta = 128, 2, 2.0
        conf, shape, (vae_bp, mods_bp), (vae_pc, mods_pc) = _make_pair(
            "t8c8",
            dtype=torch.float64,
            norm="hybrid",
            enc_width=enc_width,
            enc_blocks=enc_blocks,
            pred_width=64,
            pred_blocks=1,
            conf_width=256,
        )
        b, steps, lr, pa_lr, warmup = 3, 4, 1e-3, 3e-4, 2
        heads, times = enc_width // HEAD_DIM, 4
        g = 128 // shape.patch

        opt_bp = pa._optimizer(
            vae_bp, mods_bp, conf, lr, pa_lr=pa_lr, enc_width=enc_width
        )
        tau = pa_pc.default_tau()
        opts_pc = pa_pc.make_optimizers(
            vae_pc,
            mods_pc,
            conf,
            lr=lr,
            pa_lr=pa_lr,
            warmup=warmup,
            steps=steps,
            enc_width=enc_width,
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
            scaled=True,
            vis_weight=vis_weight,
            two_stack=True,
            beta=beta,
            device="cpu",
        )
        assert net.vae.next.recv_spec is None
        assert net.pa_enc.prev.send_spec is None

        gen = torch.Generator().manual_seed(202)
        ones = torch.ones(b, dtype=torch.bool)
        with mujou.run_manually(net) as run:
            run.step(tau.period)
            for s in range(steps):
                x = stacks(b, 8, 128, seed=40 + s)
                x_target = stacks(b, 8, 128, seed=80 + s)
                u = torch.rand(x.shape, generator=gen, dtype=torch.float64)
                eps = torch.randn(
                    b, 4, g, g, shape.channels, generator=gen, dtype=torch.float64
                )
                if s < steps - 1:
                    _, _, ell, enc_hidden, pred_mask = _sample_all_g2_kinds_pc(
                        seed=100 + s
                    )
                    x_target[2] = x[2]
                else:
                    # Final step: all cross-stack rows (pred_mask all True -> has_vis all False).
                    enc_hidden = torch.zeros(b, 256, dtype=torch.bool)
                    pred_mask = torch.ones(b, 256, dtype=torch.bool)
                    ell = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64)

                # BP oracle via pa.joint_terms.
                rate = lr_at(s, lr=lr, warmup=warmup, steps=steps)
                rate_pa = lr_at(s, lr=pa_lr, warmup=warmup, steps=steps)
                for grp in opt_bp.param_groups:
                    base = rate if grp["owner"] == "vae" else rate_pa
                    grp["lr"] = base * grp["mult"]
                opt_bp.zero_grad(set_to_none=True)
                out_bp = pa.joint_terms(
                    vae_bp,
                    mods_bp,
                    x,
                    u,
                    eps,
                    enc_hidden,
                    heads=heads,
                    times=times,
                    ell=ell,
                    vis_weight=vis_weight,
                    pred_mask=pred_mask,
                    x_target=x_target,
                    beta=beta,
                )
                out_bp["loss"].backward()
                opt_bp.step()

                # PC-ALM step.
                run.write(
                    {
                        net.prev: {
                            "x": x,
                            "x_target": x_target,
                            "u": u,
                            "eps": eps,
                            "hidden": enc_hidden,
                            "pred_mask": pred_mask,
                            "ell": ell,
                            "mask": ones,
                            "reset": ones,
                        }
                    }
                )
                for _ in range(pa_pc.STEPS_PER_BATCH):
                    run.step(tau.period)

        for p_bp, p_pc in zip(vae_bp.parameters(), vae_pc.parameters(), strict=True):
            assert torch.isfinite(p_pc).all()
            torch.testing.assert_close(p_pc, p_bp, rtol=1e-10, atol=1e-10)
        for p_bp, p_pc in zip(mods_bp.parameters(), mods_pc.parameters(), strict=True):
            assert torch.isfinite(p_pc).all()
            torch.testing.assert_close(p_pc, p_bp, rtol=1e-10, atol=1e-10)

    def test_x_target_modification_leaves_vae_node_update_unchanged(self):
        enc_width, enc_blocks, beta = PA_WIDTH, 2, 2.0
        conf, shape, (vae_a, mods_a), (vae_b, mods_b) = _make_pair(
            "t8c8",
            dtype=torch.float64,
            norm="hybrid",
            enc_width=enc_width,
            enc_blocks=enc_blocks,
            pred_width=64,
            pred_blocks=1,
        )
        b, steps, lr, pa_lr, warmup = 3, 2, 1e-3, 3e-4, 1
        heads, times = enc_width // HEAD_DIM, 4
        g = 128 // shape.patch
        tau = pa_pc.default_tau()
        ones = torch.ones(b, dtype=torch.bool)

        x_seq = [stacks(b, 8, 128, seed=10 + s) for s in range(steps)]
        xt_a_seq = [stacks(b, 8, 128, seed=20 + s) for s in range(steps)]
        xt_b_seq = [stacks(b, 8, 128, seed=90 + s) for s in range(steps)]
        gen = torch.Generator().manual_seed(33)
        u_seq = [
            torch.rand(x_seq[s].shape, generator=gen, dtype=torch.float64)
            for s in range(steps)
        ]
        eps_seq = [
            torch.randn(b, 4, g, g, shape.channels, generator=gen, dtype=torch.float64)
            for _ in range(steps)
        ]
        mask_seq = [_sample_all_g2_kinds_pc(seed=50 + s) for s in range(steps)]

        for vae_m, mods_m, xt_seq in (
            (vae_a, mods_a, xt_a_seq),
            (vae_b, mods_b, xt_b_seq),
        ):
            opts = pa_pc.make_optimizers(
                vae_m, mods_m, conf, lr=lr, pa_lr=pa_lr, warmup=warmup, steps=steps
            )
            net = pa_pc.VAEPAPC(
                vae_m,
                mods_m,
                batch=b,
                frames=8,
                size=128,
                heads=heads,
                times=times,
                tau=tau,
                optimizers=opts,
                learn_interval=pa_pc.STEPS_PER_BATCH * tau.period,
                scaled=True,
                two_stack=True,
                beta=beta,
                device="cpu",
            )
            with mujou.run_manually(net) as run:
                run.step(tau.period)
                for s in range(steps):
                    _, _, ell, enc_hidden, pred_mask = mask_seq[s]
                    run.write(
                        {
                            net.prev: {
                                "x": x_seq[s],
                                "x_target": xt_seq[s],
                                "u": u_seq[s],
                                "eps": eps_seq[s],
                                "hidden": enc_hidden,
                                "pred_mask": pred_mask,
                                "ell": ell,
                                "mask": ones,
                                "reset": ones,
                            }
                        }
                    )
                    for _ in range(pa_pc.STEPS_PER_BATCH):
                        run.step(tau.period)

        for pa_p, pb_p in zip(vae_a.parameters(), vae_b.parameters(), strict=True):
            assert torch.equal(pa_p, pb_p)
        assert any(
            not torch.allclose(pa_p, pb_p)
            for pa_p, pb_p in zip(mods_a.parameters(), mods_b.parameters(), strict=True)
        )

    @pytest.mark.parametrize("surviving_kind", [0, 2])
    def test_masked_out_nans_and_corrupted_x_target_match_single_sample_bp(
        self, surviving_kind
    ):
        enc_width, enc_blocks, beta, vis_w = PA_WIDTH, 2, 2.0, 0.25
        conf, shape, (vae_bp, mods_bp), (vae_pc, mods_pc) = _make_pair(
            "t8c8",
            dtype=torch.float64,
            norm="hybrid",
            enc_width=enc_width,
            enc_blocks=enc_blocks,
            pred_width=64,
            pred_blocks=1,
        )
        b, lr, pa_lr, warmup, steps = 2, 1e-3, 3e-4, 1, 5
        heads, times = enc_width // HEAD_DIM, 4
        g = 128 // shape.patch
        tau = pa_pc.default_tau()

        opt_bp = pa._optimizer(vae_bp, mods_bp, conf, lr, pa_lr=pa_lr)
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
            scaled=True,
            vis_weight=vis_w,
            two_stack=True,
            beta=beta,
            device="cpu",
        )

        x = stacks(b, 8, 128, seed=17)
        x_target = stacks(b, 8, 128, seed=27)
        _, _, ell3, hid3, pmask3 = _sample_all_g2_kinds_pc(seed=61)
        pick = torch.tensor([surviving_kind, 1], dtype=torch.long)
        enc_hidden = hid3[pick].clone()
        pred_mask = pmask3[pick].clone()
        ell = ell3[pick].clone()
        if surviving_kind == 2:
            x_target[0] = x[0]

        gen = torch.Generator().manual_seed(29)
        u = torch.rand(x.shape, generator=gen, dtype=torch.float64)
        eps = torch.randn(
            b, 4, g, g, shape.channels, generator=gen, dtype=torch.float64
        )
        # Masked-out row 1 gets NaN u/eps/ell and extreme corrupted x_target.
        u[1].fill_(float("nan"))
        eps[1].fill_(float("nan"))
        ell[1] = float("nan")
        x_target[1].fill_(255)
        mask = torch.tensor([True, False])
        reset = torch.ones(b, dtype=torch.bool)

        # Single-sample BP oracle on surviving row 0 only.
        rate = lr_at(0, lr=lr, warmup=warmup, steps=steps)
        rate_pa = lr_at(0, lr=pa_lr, warmup=warmup, steps=steps)
        for grp in opt_bp.param_groups:
            grp["lr"] = (rate if grp["owner"] == "vae" else rate_pa) * grp["mult"]
        opt_bp.zero_grad(set_to_none=True)
        out_bp = pa.joint_terms(
            vae_bp,
            mods_bp,
            x[:1],
            u[:1],
            eps[:1],
            enc_hidden[:1],
            heads=heads,
            times=times,
            ell=ell[:1],
            vis_weight=vis_w,
            pred_mask=pred_mask[:1],
            x_target=x_target[:1],
            beta=beta,
        )
        out_bp["loss"].backward()
        opt_bp.step()

        with mujou.run_manually(net) as run:
            run.step(tau.period)
            run.write(
                {
                    net.prev: {
                        "x": x,
                        "x_target": x_target,
                        "u": u,
                        "eps": eps,
                        "hidden": enc_hidden,
                        "pred_mask": pred_mask,
                        "ell": ell,
                        "mask": mask,
                        "reset": reset,
                    }
                }
            )
            for _ in range(pa_pc.STEPS_PER_BATCH):
                run.step(tau.period)

            for p_bp, p_pc in zip(
                vae_bp.parameters(), vae_pc.parameters(), strict=True
            ):
                assert torch.isfinite(p_pc).all()
                torch.testing.assert_close(p_pc, p_bp, rtol=1e-10, atol=1e-10)
            for p_bp, p_pc in zip(
                mods_bp.parameters(), mods_pc.parameters(), strict=True
            ):
                assert torch.isfinite(p_pc).all()
                torch.testing.assert_close(p_pc, p_bp, rtol=1e-10, atol=1e-10)

            # All-False mask with all-NaN u/eps/ell leaves all parameters bit-unchanged.
            vae_before = [p.clone() for p in vae_pc.parameters()]
            mods_before = [p.clone() for p in mods_pc.parameters()]
            run.write(
                {
                    net.prev: {
                        "x": x,
                        "x_target": x_target,
                        "u": torch.full_like(u, float("nan")),
                        "eps": torch.full_like(eps, float("nan")),
                        "hidden": enc_hidden,
                        "pred_mask": pred_mask,
                        "ell": torch.full_like(ell, float("nan")),
                        "mask": torch.zeros(b, dtype=torch.bool),
                        "reset": reset,
                    }
                }
            )
            for _ in range(pa_pc.STEPS_PER_BATCH):
                run.step(tau.period)

        for p0, p1 in zip(vae_before, vae_pc.parameters(), strict=True):
            assert torch.equal(p0, p1)
        for p0, p1 in zip(mods_before, mods_pc.parameters(), strict=True):
            assert torch.equal(p0, p1)

    def test_async_non_deadbeat_shuffled_schedule_converges_for_g2(self):
        enc_width, enc_blocks, beta = PA_WIDTH, 2, 2.0
        conf, shape, _, (vae_m, mods_m) = _make_pair(
            "t8c8",
            dtype=torch.float64,
            norm="hybrid",
            enc_width=enc_width,
            enc_blocks=enc_blocks,
            pred_width=64,
            pred_blocks=1,
        )
        tau = pa_pc.default_tau()
        b = 3
        g = 128 // shape.patch
        heads, times = enc_width // HEAD_DIM, 4
        opts = pa_pc.make_optimizers(vae_m, mods_m, conf, lr=1e-3, warmup=1, steps=5)
        net = pa_pc.VAEPAPC(
            vae_m,
            mods_m,
            batch=b,
            frames=8,
            size=128,
            heads=heads,
            times=times,
            tau=tau,
            optimizers=opts,
            learn_interval=math.inf,
            scaled=True,
            two_stack=True,
            beta=beta,
            device="cpu",
        )
        x = stacks(b, 8, 128, seed=12)
        x_target = stacks(b, 8, 128, seed=22)
        x_target[2] = x[2]
        gen = torch.Generator().manual_seed(41)
        u = torch.rand(x.shape, generator=gen, dtype=torch.float64)
        eps = torch.randn(
            b, 4, g, g, shape.channels, generator=gen, dtype=torch.float64
        )
        _, _, ell, enc_hidden, pred_mask = _sample_all_g2_kinds_pc(seed=73)
        ones = torch.ones(b, dtype=torch.bool)

        want_g_in = _g2_credit_oracle(
            vae_m, mods_m, x, x_target, enc_hidden, pred_mask, ell,
            heads=heads, times=times,
        )  # fmt: skip

        rng = random.Random(1234)
        nodes = [net.inp, net.vae, net.pa_enc, net.pa_pred]
        dt_small = 0.5e-3
        with mujou.run_manually(net) as run:
            run.step(dt_small)
            run.write(
                {
                    net.prev: {
                        "x": x,
                        "x_target": x_target,
                        "u": u,
                        "eps": eps,
                        "hidden": enc_hidden,
                        "pred_mask": pred_mask,
                        "ell": ell,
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

    def test_alpha_zero_degenerates_to_pc_for_g2(self):
        enc_width, enc_blocks, beta = PA_WIDTH, 2, 2.0
        conf, shape, _, (vae_m, mods_m) = _make_pair(
            "t8c8",
            dtype=torch.float64,
            norm="hybrid",
            enc_width=enc_width,
            enc_blocks=enc_blocks,
            pred_width=64,
            pred_blocks=1,
        )
        tau_pc = pc.TimeConstants(h=4e-3, lam=math.inf, r=math.inf)
        b = 3
        g = 128 // shape.patch
        heads, times = enc_width // HEAD_DIM, 4
        opts = pa_pc.make_optimizers(vae_m, mods_m, conf, lr=1e-3, warmup=1, steps=5)
        net = pa_pc.VAEPAPC(
            vae_m,
            mods_m,
            batch=b,
            frames=8,
            size=128,
            heads=heads,
            times=times,
            tau=tau_pc,
            optimizers=opts,
            learn_interval=math.inf,
            scaled=True,
            two_stack=True,
            beta=beta,
            device="cpu",
        )
        x = stacks(b, 8, 128, seed=14)
        x_target = stacks(b, 8, 128, seed=24)
        x_target[2] = x[2]
        gen = torch.Generator().manual_seed(43)
        u = torch.rand(x.shape, generator=gen, dtype=torch.float64)
        eps = torch.randn(
            b, 4, g, g, shape.channels, generator=gen, dtype=torch.float64
        )
        _, _, ell, enc_hidden, pred_mask = _sample_all_g2_kinds_pc(seed=79)
        ones = torch.ones(b, dtype=torch.bool)

        want_g_in = _g2_credit_oracle(
            vae_m, mods_m, x, x_target, enc_hidden, pred_mask, ell,
            heads=heads, times=times,
        )  # fmt: skip

        with mujou.run_manually(net) as run:
            run.step(1e-3)
            run.write(
                {
                    net.prev: {
                        "x": x,
                        "x_target": x_target,
                        "u": u,
                        "eps": eps,
                        "hidden": enc_hidden,
                        "pred_mask": pred_mask,
                        "ell": ell,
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

    def test_two_stack_rejects_linear_pred_and_lookahead_and_train_wires_s_max(
        self, tmp_path
    ):
        conf, _, _, (vae_lin, mods_lin) = _make_pair(
            "t8c8", dtype=torch.float32, linear_pred=True
        )
        tau = pa_pc.default_tau()
        opts_lin = pa_pc.make_optimizers(
            vae_lin, mods_lin, conf, lr=1e-3, warmup=1, steps=5
        )
        with pytest.raises(ValueError, match="LinearKoopmanPredictor.*two_stack"):
            pa_pc.VAEPAPC(
                vae_lin,
                mods_lin,
                batch=2,
                frames=8,
                size=128,
                heads=conf.model.head_count,
                times=4,
                tau=tau,
                optimizers=opts_lin,
                learn_interval=None,
                two_stack=True,
            )

        _, _, _, (vae_std, mods_std) = _make_pair("t8c8", dtype=torch.float32)
        opts_std = pa_pc.make_optimizers(
            vae_std, mods_std, conf, lr=1e-3, warmup=1, steps=5
        )
        with pytest.raises(ValueError, match="lookahead.*two_stack"):
            pa_pc.VAEPAPC(
                vae_std,
                mods_std,
                batch=2,
                frames=8,
                size=128,
                heads=conf.model.head_count,
                times=4,
                tau=tau,
                optimizers=opts_std,
                learn_interval=None,
                lookahead=True,
                two_stack=True,
            )

        # pa_pc.train wires s_max into pa_val (fails fast on 24-frame videos with s_max=4).
        short_root = tours_128(tmp_path / "d128_short", n=24)
        with pytest.raises(ValueError, match="G2 s_max=4 fits in no validation video"):
            pa_pc.train(
                from_dict(small_conf()),
                tmp_path / "out_short_pc",
                root=short_root,
                hires_data=short_root.name,
                shape=tok_vae.SHAPES["t8c8"],
                arm="G2",
                lr=1e-3,
                steps=1,
                batch=2,
                warmup=1,
                s_max=4,
                val_count=2,
                held_count=4,
            )

    @pytest.mark.slow
    def test_end_to_end_g2_pc_alm_and_pa_codes(self, tmp_path):
        root = tours_128(tmp_path / "d", n=64)
        cfg = tmp_path / "config.yaml"
        cfg.write_text(yaml.safe_dump(small_conf()))
        out = tmp_path / "run_pc_g2"
        pa_pc.main(
            [
                "--hires-data", root.name,
                "--root", str(root),
                "--shape", "t8c8",
                "--arm", "G2",
                "--norm", "hybrid",
                "--beta", "2.0",
                "--enc-width", "128",
                "--enc-blocks", "2",
                "--s-max", "2",
                "--pred-width", "64",
                "--pred-blocks", "1",
                "--lr", "1e-3",
                "--pa-lr", "3e-4",
                "--steps", "2",
                "--batch", "4",
                "--warmup", "1",
                "--vae-width", str(WIDTH),
                "--val-count", "4",
                "--held-count", "6",
                "--log-every", "1",
                "--config", str(cfg),
                "--device", "cpu",
                "--out", str(out),
            ]
        )  # fmt: skip
        settings = json.loads((out / "pa.json").read_text())
        assert settings["learner"] == "pc-alm"
        assert settings["arm"] == "G2"
        assert settings["s_max"] == 2
        assert settings["norm"] == "hybrid"
        assert settings["predictor"] == {"width": 64, "blocks": 1}
        assert settings["beta"] == 2.0
        assert settings["layer_scale"] is None

        rows = [json.loads(r) for r in (out / "val.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == [0, 2]
        for r in rows:
            assert all(
                math.isfinite(r[k]) for k in ("val_loss", "val_mse", "val_rel", "rank")
            )
            assert r["val_loss"] == pytest.approx(
                r["val_nll"] + 2.0 * r["val_kl"], rel=1e-6
            )

        first, ck = (
            sorted((out / "ckpt").iterdir())[0],
            sorted((out / "ckpt").iterdir())[-1],
        )
        x = stacks(1, 8, 128, seed=0)
        assert pa.vae_fn(str(ck), "cpu")(x).shape == (1, 8192)
        assert pa.h_fn(str(ck), "cpu")(x).shape == (1, 256 * 128)
        assert pa.vae_halves(str(ck), "cpu")(x, "left").shape == (1, 128 * 32)
        assert pa.h_halves(str(ck), "cpu")(x, "left").shape == (1, 128 * 128)
        assert pa.h_halves(f"{first},{ck}", "cpu")(x, "left").shape == (1, 128 * 128)


class TestPCEncMaskTokenAndBF16:
    def test_pc_alm_enc_mask_token_matches_bp_float64(self):
        conf, shape, (vae_bp, mods_bp), (vae_pc, mods_pc) = _make_pair(
            "t8c8",
            dtype=torch.float64,
            norm="hybrid",
            enc_width=128,
            enc_blocks=2,
            pred_width=64,
            pred_blocks=1,
            enc_mask_token=True,
        )
        b, lr, warmup, steps = 2, 1e-3, 2, 4
        heads, times, g = conf.model.head_count, 4, 128 // shape.patch
        tau = pa_pc.default_tau()
        opts = pa_pc.make_optimizers(
            vae_pc, mods_pc, conf, lr=lr, warmup=warmup, steps=steps, enc_width=128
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
            optimizers=opts,
            learn_interval=pa_pc.STEPS_PER_BATCH * tau.period,
            two_stack=True,
            scaled=True,
        )
        opt_bp = pa._optimizer(vae_bp, mods_bp, conf, lr, enc_width=128)
        gen = torch.Generator().manual_seed(21)
        x = stacks(b, 8, 128, seed=9)
        x_target = stacks(b, 8, 128, seed=10)
        u = torch.rand(x.shape, generator=gen, dtype=torch.float64)
        eps = torch.randn(
            b, 4, g, g, shape.channels, generator=gen, dtype=torch.float64
        )
        _, _, ell, hidden, pred_mask = pa.draw_g2_masks(b, 4, 8, 4, gen)
        ones = torch.ones(b, dtype=torch.bool)

        opt_bp.zero_grad(set_to_none=True)
        pa.joint_backward(
            vae_bp, mods_bp, x, u, eps, hidden, heads=heads, times=times,
            ell=ell, x_target=x_target, pred_mask=pred_mask,
        )  # fmt: skip
        for group in opt_bp.param_groups:
            group["lr"] = lr_at(0, lr=lr, warmup=warmup, steps=steps) * group["mult"]
        opt_bp.step()

        with mujou.run_manually(net) as run:
            run.step(tau.period)
            run.write(
                {
                    net.prev: {
                        "x": x,
                        "x_target": x_target,
                        "u": u,
                        "eps": eps,
                        "hidden": hidden,
                        "pred_mask": pred_mask,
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
        for name in ("encoder", "predictor"):
            m_bp = mods_bp.modules()[name]
            m_pc = mods_pc.modules()[name]
            for p_bp, p_pc in zip(m_bp.parameters(), m_pc.parameters(), strict=True):
                torch.testing.assert_close(p_pc, p_bp, rtol=1e-10, atol=1e-10)

    def test_pc_alm_bf16_keeps_state_fp32_and_matches_fp32_step(self):
        conf, shape, (vae_fp, mods_fp), (vae_bf, mods_bf) = _make_pair(
            "t8c8",
            dtype=torch.float32,
            norm="hybrid",
            enc_width=128,
            enc_blocks=2,
            pred_width=64,
            pred_blocks=1,
            enc_mask_token=True,
        )
        b, lr, warmup, steps = 2, 1e-3, 2, 4
        heads, times, g = conf.model.head_count, 4, 128 // shape.patch
        tau = pa_pc.default_tau()
        opts_fp = pa_pc.make_optimizers(
            vae_fp, mods_fp, conf, lr=lr, warmup=warmup, steps=steps, enc_width=128
        )
        opts_bf = pa_pc.make_optimizers(
            vae_bf, mods_bf, conf, lr=lr, warmup=warmup, steps=steps, enc_width=128
        )
        net_fp = pa_pc.VAEPAPC(
            vae_fp, mods_fp, batch=b, frames=8, size=128, heads=heads, times=times,
            tau=tau, optimizers=opts_fp, learn_interval=pa_pc.STEPS_PER_BATCH * tau.period,
            amp_bf16=False,
        )  # fmt: skip
        net_bf = pa_pc.VAEPAPC(
            vae_bf, mods_bf, batch=b, frames=8, size=128, heads=heads, times=times,
            tau=tau, optimizers=opts_bf, learn_interval=pa_pc.STEPS_PER_BATCH * tau.period,
            amp_bf16=True,
        )  # fmt: skip
        gen = torch.Generator().manual_seed(33)
        x = stacks(b, 8, 128, seed=11)
        u = torch.rand(x.shape, generator=gen, dtype=torch.float32)
        eps = torch.randn(
            b, 4, g, g, shape.channels, generator=gen, dtype=torch.float32
        )
        hidden = fnd_jepa.draw_masks(b, 4, 8, True, gen)[0]
        ones = torch.ones(b, dtype=torch.bool)
        payload = {
            "x": x,
            "u": u,
            "eps": eps,
            "hidden": hidden,
            "ell": torch.zeros(b, dtype=torch.float64),
            "mask": ones,
            "reset": ones,
        }
        with mujou.run_manually(net_fp) as r_fp, mujou.run_manually(net_bf) as r_bf:
            r_fp.step(tau.period)
            r_bf.step(tau.period)
            r_fp.write({net_fp.prev: payload})
            r_bf.write({net_bf.prev: payload})
            for _ in range(pa_pc.STEPS_PER_BATCH):
                r_fp.step(tau.period)
                r_bf.step(tau.period)

        assert net_bf.pa_enc.r.dtype == torch.float32
        assert net_bf.pa_enc.lam.dtype == torch.float32
        assert vae_bf.log_sigma.dtype == torch.float32
        torch.testing.assert_close(
            net_bf.pa_enc.r, net_fp.pa_enc.r, rtol=5e-2, atol=5e-2
        )
        torch.testing.assert_close(
            net_bf.pa_enc.lam, net_fp.pa_enc.lam, rtol=5e-2, atol=5e-2
        )

    def test_pc_alm_compile_preserves_locality_and_clean_state_dict(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from tests.vision.test_pa_pc import TestPCEncMaskTokenAndBF16; "
                "TestPCEncMaskTokenAndBF16.check_compiled_step()",
            ],
            check=True,
            timeout=300,
        )

    @staticmethod
    def check_compiled_step():
        conf, shape, (vae_e, mods_e), (vae_c, mods_c) = _make_pair(
            "t8c8",
            dtype=torch.float32,
            norm="hybrid",
            enc_width=128,
            enc_blocks=2,
            pred_width=64,
            pred_blocks=1,
            enc_mask_token=True,
        )
        b, lr, warmup, steps = 2, 1e-3, 2, 4
        heads, times, g = conf.model.head_count, 4, 128 // shape.patch
        tau = pa_pc.default_tau()
        opts_e = pa_pc.make_optimizers(
            vae_e, mods_e, conf, lr=lr, warmup=warmup, steps=steps, enc_width=128
        )
        opts_c = pa_pc.make_optimizers(
            vae_c, mods_c, conf, lr=lr, warmup=warmup, steps=steps, enc_width=128
        )
        net_e = pa_pc.VAEPAPC(
            vae_e, mods_e, batch=b, frames=8, size=128, heads=heads, times=times,
            tau=tau, optimizers=opts_e,
            learn_interval=pa_pc.STEPS_PER_BATCH * tau.period,
            compile_model=False,
        )  # fmt: skip
        net_c = pa_pc.VAEPAPC(
            vae_c, mods_c, batch=b, frames=8, size=128, heads=heads, times=times,
            tau=tau, optimizers=opts_c,
            learn_interval=pa_pc.STEPS_PER_BATCH * tau.period,
            compile_model=True,
        )  # fmt: skip
        gen = torch.Generator().manual_seed(37)
        x = stacks(b, 8, 128, seed=13)
        u = torch.rand(x.shape, generator=gen, dtype=torch.float32)
        eps = torch.randn(
            b, 4, g, g, shape.channels, generator=gen, dtype=torch.float32
        )
        hidden = fnd_jepa.draw_masks(b, 4, 8, True, gen)[0]
        ones = torch.ones(b, dtype=torch.bool)
        payload = {
            "x": x,
            "u": u,
            "eps": eps,
            "hidden": hidden,
            "ell": torch.zeros(b, dtype=torch.float64),
            "mask": ones,
            "reset": ones,
        }
        with mujou.run_manually(net_e) as r_e, mujou.run_manually(net_c) as r_c:
            r_e.step(tau.period)
            r_c.step(tau.period)
            r_e.write({net_e.prev: payload})
            r_c.write({net_c.prev: payload})
            for _ in range(pa_pc.STEPS_PER_BATCH):
                r_e.step(tau.period)
                r_c.step(tau.period)
            pa_e = r_e.read(net_e.pa_stats)
            pa_c = r_c.read(net_c.pa_stats)

        assert torch.isfinite(pa_c["loss"])
        torch.testing.assert_close(pa_c["loss"], pa_e["loss"], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(net_c.pa_enc.r, net_e.pa_enc.r, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(
            net_c.pa_enc.lam, net_e.pa_enc.lam, rtol=1e-5, atol=1e-5
        )
        for mod in (vae_c, mods_c.encoder, mods_c.predictor):
            assert not any("_orig_mod" in k for k in mod.state_dict())
