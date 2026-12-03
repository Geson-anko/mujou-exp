"""Tests of PA and its joint step with the VAE (``exp.vision.pa``): PA's loss
is of the hidden tokens alone, the hidden inputs reach no prediction, the
VAE takes no gradient of it and the joint
loss's VAE gradient is its ELBO's alone, the validation stacks are
``fnd_val``'s places and masks of the same frames at 128 px, and a run and
its two codes end to end."""

import json
import math
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn
from torch.nn import functional as F

from exp.lib import ckpt
from exp.lib.video_io import U8Reader
from exp.vision import fnd_jepa, pa, tok_vae
from exp.vision.compose import from_dict, to_dict
from exp.vision.fnd_guard import HALVES, half_keep
from exp.vision.fnd_jepa import encode
from exp.vision.fnd_val import val_set
from exp.vision.hi128 import hires_conf
from exp.vision.iid import Units
from exp.vision.jepa import Predictor
from exp.vision.jepa_iid import v16_config
from exp.vision.models import INIT_STD
from exp.vision.pa import (
    ARMS,
    NORMS,
    RMS_EPS,
    LinearKoopmanPredictor,
    MuEmbed,
    PAEncoder,
    PANormBlock,
    PAViTPart,
    _optimizer,
    build,
    configure_precision,
    draw_extrap_masks,
    draw_future_masks,
    draw_general_masks,
    draw_lookahead,
    draw_stack_pairs,
    draw_tubelet_spaced,
    encode_encoder,
    encode_pa,
    h_fn,
    h_halves,
    has_enc_mask_token,
    joint_backward,
    joint_terms,
    load,
    main,
    pa_terms,
    pa_val,
    pullback_scale,
    state_fn,
    vae_fn,
    vae_halves,
    val_rows,
)
from exp.vision.schema import RunConf
from exp.vision.schema.data import DataConf, ToursConf
from exp.vision.schema.model import BASE_WIDTH, HEAD_DIM, ModelConf
from tests.vision.test_hi128 import LENGTHS, LO, enlarged, lo_frames, write_data
from tests.vision.test_tok_vae import WIDTH, stacks

PA_WIDTH = 128  # the small PA's encoder (2 heads of 64)


def small_conf() -> dict:
    d = v16_config()
    d["device"] = "cpu"
    d["model"] |= {"width": PA_WIDTH, "patch": 8}
    return d


def mods_and_masks(arm: str = "S1", b: int = 4):
    conf = from_dict(small_conf())
    mods = build(conf, seed=0)
    gen = torch.Generator().manual_seed(1)
    hidden = fnd_jepa.draw_masks(b, 4, 8, fnd_jepa.ARMS[arm].timed, gen)[0]
    x = torch.randn(b, 256, 32, generator=gen)
    return conf, mods, hidden, x


class TestLoss:
    def test_the_visible_targets_take_no_part(self):
        conf, mods, hidden, x = mods_and_masks()
        heads = conf.model.head_count
        with torch.no_grad():
            base = pa_terms(mods, x, x, hidden, heads=heads, times=4)["loss"]
            y = torch.where(hidden[..., None], x, x + 10.0)  # every visible moved
            same = pa_terms(mods, x, y, hidden, heads=heads, times=4)["loss"]
            z = torch.where(hidden[..., None], x + 1.0, x)  # every hidden moved
            other = pa_terms(mods, x, z, hidden, heads=heads, times=4)["loss"]
        assert torch.equal(base, same)
        assert not torch.equal(base, other)

    @pytest.mark.parametrize("arm", ["T0", "S1"])
    def test_the_hidden_inputs_reach_no_prediction(self, arm):
        """``MuEmbed`` embeds every token and the context passes the visible
        ones alone: moving the hidden inputs moves no prediction."""
        conf, mods, hidden, x = mods_and_masks(arm)
        heads = conf.model.head_count
        with torch.no_grad():
            base = pa_terms(mods, x, x, hidden, heads=heads, times=4)
            moved = torch.where(hidden[..., None], x * 100.0 - 7.0, x)
            got = pa_terms(mods, moved, x, hidden, heads=heads, times=4)
            seen = torch.where(hidden[..., None], x, x + 1.0)  # the visible moved
            other = pa_terms(mods, seen, x, hidden, heads=heads, times=4)
        assert torch.equal(got["predictions"], base["predictions"])
        assert torch.equal(got["loss"], base["loss"])
        assert not torch.equal(other["predictions"], base["predictions"])

    def test_by_its_predictions(self):
        conf, mods, hidden, x = mods_and_masks("T0")
        heads = conf.model.head_count
        with torch.no_grad():
            out = pa_terms(mods, x, x, hidden, heads=heads, times=4)
        err = (out["predictions"] - x).double().square().mean(-1)
        per = (err * hidden).sum(1) / hidden.sum(1)
        torch.testing.assert_close(out["loss"].double(), per.mean(), rtol=1e-6, atol=0)

    def test_extrap_masks_are_whole_time_symmetric_and_non_leaky(self):
        gen = torch.Generator().manual_seed(0)
        m = draw_extrap_masks(200, 4, 8, gen)
        assert m.shape == (200, 256) and m.dtype == torch.bool
        by_t = m.reshape(200, 4, 64)
        # Every spatial position within a timestep shares the exact same mask.
        assert torch.equal(by_t, by_t[:, :, :1].expand_as(by_t))
        t_mask = by_t[:, :, 0]
        # Always 1 or 2 hidden timesteps (so >= 2 visible timesteps).
        h_counts = t_mask.sum(1)
        assert int(h_counts.min()) == 1 and int(h_counts.max()) == 2
        # All 4 time-symmetric patterns are represented.
        seen = {tuple(row.tolist()) for row in t_mask}
        assert seen == {
            (False, False, True, True),
            (True, True, False, False),
            (False, False, False, True),
            (True, False, False, False),
        }
        with pytest.raises(ValueError, match="times=4"):
            draw_extrap_masks(4, 2, 8, gen)

        # Hidden inputs reach no prediction even with ell and vis_weight > 0.
        conf, mods, _, x = mods_and_masks("S1", b=4)
        hidden = draw_extrap_masks(4, 4, 8, torch.Generator().manual_seed(2))
        ell = torch.tensor([0.0, 1.0, 2.0, 3.0])
        heads = conf.model.head_count
        with torch.no_grad():
            base = pa_terms(
                mods, x, x, hidden, heads=heads, times=4, ell=ell, vis_weight=0.5
            )
            moved = torch.where(hidden[..., None], x * 100.0 - 7.0, x)
            got = pa_terms(
                mods, moved, x, hidden, heads=heads, times=4, ell=ell, vis_weight=0.5
            )
            no_ell = pa_terms(
                mods, x, x, hidden, heads=heads, times=4, ell=None, vis_weight=0.5
            )
        assert torch.equal(got["predictions"], base["predictions"])
        assert torch.equal(got["loss"], base["loss"])
        assert not torch.equal(no_ell["predictions"], base["predictions"])
        # Exact hand-computed hidden + vis_weight * visible loss.
        err = (base["predictions"] - x).double().square().mean(-1)
        vis = ~hidden
        want = (
            (err * hidden).sum(1) / hidden.sum(1)
            + 0.5 * (err * vis).sum(1) / vis.sum(1)
        ).mean()
        torch.testing.assert_close(base["loss"].double(), want, rtol=1e-6, atol=0)

    def test_draw_tubelet_spaced_offsets_and_s1_equivalence(self, tmp_path):
        # Encode each frame index into pixel [0, 0, 0] for exact offset verification.
        n = 60
        vid = torch.arange(n, dtype=torch.uint8)[:, None, None, None].expand(
            n, 3, 16, 16
        )
        root = write_data(tmp_path / "d", {"A": vid.clone(), "Zurich": vid.clone()})
        conf = RunConf(
            name="t",
            data=DataConf(tours=ToursConf(held_out="Zurich", size=16)),
            model=ModelConf(patch=2),
        )
        u1 = Units(conf, root, "all", seed=11)
        u2 = Units(conf, root, "all", seed=11)
        x_base = u1.draw(6)
        x_s1 = draw_tubelet_spaced(u2, torch.ones(6, dtype=torch.long))
        assert torch.equal(x_base, x_s1)

        sp = torch.tensor([1, 2, 4, 8], dtype=torch.long)
        xs = draw_tubelet_spaced(u2, sp)
        assert xs.shape == (4, 8, 3, 16, 16)
        for i, s in enumerate(sp.tolist()):
            f = xs[i, :, 0, 0, 0].tolist()
            # Consecutive pairs within each tubelet.
            for j in range(0, 8, 2):
                assert f[j + 1] - f[j] == 1
            # Spacing 2*s between tubelet starts.
            for j in range(0, 6, 2):
                assert f[j + 2] - f[j] == 2 * s

        with pytest.raises(ValueError, match="spacings"):
            draw_tubelet_spaced(u2, torch.tensor([0]))
        with pytest.raises(ValueError, match="fits in no video"):
            draw_tubelet_spaced(u2, torch.tensor([100]))

    def test_causal_zero_future_leak_and_zero_train_test_shift(self):
        conf = from_dict(small_conf())
        mods = build(conf, seed=0, layer_scale=0.05)
        heads = conf.model.head_count
        gen = torch.Generator().manual_seed(9)
        x = torch.randn(2, 256, 32, generator=gen)
        # Moving tokens at t=2,3 must not change outputs at t=0,1 (exact zero leak).
        x_fut_moved = x.clone()
        x_fut_moved[:, 128:] = x_fut_moved[:, 128:] * 50.0 + 13.0
        with torch.no_grad():
            h_full = encode_pa(mods, x, heads, times=4, causal=True)
            h_moved = encode_pa(mods, x_fut_moved, heads, times=4, causal=True)
        torch.testing.assert_close(
            h_full[:, :128], h_moved[:, :128], rtol=1e-6, atol=1e-6
        )
        assert not torch.allclose(h_full[:, 128:], h_moved[:, 128:])

        # Zero train-test context shift: prefix {0,1} masked vs unmasked matches!
        hidden = torch.zeros(2, 256, dtype=torch.bool)
        hidden[:, 128:] = True  # hide t=2,3
        keep, valid, _ = fnd_jepa.context_index(hidden)
        with torch.no_grad():
            h_ctx = encode_pa(mods, x, heads, keep, valid, times=4, causal=True)
        torch.testing.assert_close(h_ctx, h_full[:, :128], rtol=1e-6, atol=1e-6)

        # Future masks always keep {0,1} visible and hide {2,3} or {3}.
        fm = draw_future_masks(100, 4, 8, gen)
        by_t = fm.reshape(100, 4, 64)
        assert torch.equal(by_t, by_t[:, :, :1].expand_as(by_t))
        seen = {tuple(r.tolist()) for r in by_t[:, :, 0]}
        assert seen == {(False, False, True, True), (False, False, False, True)}

    def test_layer_scale_zero_matches_norm_of_embed(self):
        conf = from_dict(small_conf())
        mods = build(conf, seed=0, layer_scale=0.0)
        x = torch.randn(2, 256, 32)
        with torch.no_grad():
            got = encode_pa(mods, x, conf.model.head_count, times=4, causal=True)
            enc = mods.encoder
            assert isinstance(enc, fnd_jepa.TokenEncoder)
            emb, norm = enc.vit[0].embed, enc.vit[-1].norm
            assert emb is not None and norm is not None
            want = norm(emb(x))
        torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6)

    def test_pullback_scale_rms_one_and_zero_vae_grad(self):
        conf, vae, mods, (x, u, eps, _) = joint("t8c8", b=2)
        w = pullback_scale(vae)
        assert w.shape == (8,) and not w.requires_grad
        torch.testing.assert_close(
            w.square().mean().sqrt(), torch.tensor(1.0), rtol=1e-5, atol=1e-6
        )
        hidden = draw_future_masks(2, 4, 8, torch.Generator().manual_seed(3))
        out = joint_terms(
            vae,
            mods,
            x,
            u,
            eps,
            hidden,
            heads=conf.model.head_count,
            times=4,
            pullback=True,
            causal=True,
        )
        out["pa"].backward()
        assert all(p.grad is None for p in vae.parameters())
        assert all(
            p.grad is not None
            for n, p in mods.encoder.named_parameters()
            if not n.endswith((".norm.weight", ".norm.bias"))
        )

    def test_linear_koopman_is_strictly_affine_and_causal(self):
        conf = from_dict(small_conf())
        mods = build(conf, seed=0, layer_scale=0.05, linear_pred=True)
        pred = mods.predictor
        assert isinstance(pred, LinearKoopmanPredictor)
        # Strictly affine in h at fixed tau: f(a*h1 + (1-a)*h2) == a*f(h1) + (1-a)*f(h2).
        gen = torch.Generator().manual_seed(4)
        h1 = torch.randn(2, 64, PA_WIDTH, generator=gen)
        h2 = torch.randn(2, 64, PA_WIDTH, generator=gen)
        tau = torch.tensor([0.5, 2.0])
        with torch.no_grad():
            y1 = pred.predict(h1, tau)
            y2 = pred.predict(h2, tau)
            ym = pred.predict(0.3 * h1 + 0.7 * h2, tau)
        torch.testing.assert_close(ym, 0.3 * y1 + 0.7 * y2, rtol=1e-5, atol=1e-6)
        # Zero future leakage in pa_terms: perturbing x at t=3 does not move
        # 1-step predictions for t=1,2.
        x = torch.randn(2, 256, 32, generator=gen)
        x_moved = x.clone()
        x_moved[:, 192:] = x_moved[:, 192:] * 100.0 + 7.0
        hidden = torch.zeros(2, 256, dtype=torch.bool)
        hidden[:, 64:] = True
        with torch.no_grad():
            p0 = pa_terms(
                mods, x, x, hidden, heads=conf.model.head_count, times=4, final_ln=False
            )["predictions"]
            p1 = pa_terms(
                mods,
                x_moved,
                x,
                hidden,
                heads=conf.model.head_count,
                times=4,
                final_ln=False,
            )["predictions"]
        torch.testing.assert_close(p0[:, :192], p1[:, :192], rtol=1e-6, atol=1e-6)
        # Optimizer muP works cleanly with LinearKoopmanPredictor.
        vae = tok_vae.build(tok_vae.SHAPES["t8c8"], seed=3, device="cpu", width=WIDTH)
        opt = _optimizer(vae, mods, conf, lr=1e-3, pa_lr=1e-4)
        assert any(g["owner"] == "pa" for g in opt.param_groups)

    def test_draw_lookahead_zero_overlap_and_ls_zero_vae_grad(self, tmp_path):
        n = 60
        vid = torch.arange(n, dtype=torch.uint8)[:, None, None, None].expand(
            n, 3, 16, 16
        )
        root = write_data(tmp_path / "d", {"A": vid.clone(), "Zurich": vid.clone()})
        conf = RunConf(
            name="t",
            data=DataConf(tours=ToursConf(held_out="Zurich", size=16)),
            model=ModelConf(patch=2),
        )
        u = Units(conf, root, "all", seed=13)
        lags = torch.tensor([1, 2, 4, 8], dtype=torch.long)
        xs, futs = draw_lookahead(u, lags)
        assert xs.shape == (4, 8, 3, 16, 16) and futs.shape == (4, 2, 3, 16, 16)
        for i, d in enumerate(lags.tolist()):
            f = xs[i, :, 0, 0, 0].tolist()
            ff = futs[i, :, 0, 0, 0].tolist()
            assert [f[k + 1] - f[k] for k in range(7)] == [1] * 7
            assert ff == [f[-1] + 2 * d - 1, f[-1] + 2 * d]

        # Zero VAE gradient from PA lookahead loss.
        conf_pa = from_dict(small_conf())
        mods = build(conf_pa, seed=0, layer_scale=0.05, linear_pred=True)
        vae = tok_vae.build(tok_vae.SHAPES["t8c8"], seed=3, device="cpu", width=WIDTH)
        x = stacks(2, 8, 128, seed=1)
        x_fut = stacks(2, 2, 128, seed=2)
        gen = torch.Generator().manual_seed(7)
        u_dq = torch.rand(x.shape, generator=gen)
        eps = torch.randn(2, 4, 16, 16, 8, generator=gen)
        hidden = torch.ones(2, 64, dtype=torch.bool)
        ell = torch.tensor([0.0, 2.0])
        out = joint_terms(
            vae,
            mods,
            x,
            u_dq,
            eps,
            hidden,
            heads=conf_pa.model.head_count,
            times=4,
            ell=ell,
            vis_weight=0.25,
            pullback=True,
            causal=True,
            final_ln=False,
            x_fut=x_fut,
        )
        out["pa"].backward()
        assert all(p.grad is None for p in vae.parameters())
        assert all(
            p.grad is not None
            for n, p in mods.encoder.named_parameters()
            if not n.endswith((".norm.weight", ".norm.bias"))
        )


def joint(name: str, b: int = 2):
    """A small VAE of ``name`` and PA, ``b`` 128 px stacks, their noise and
    masks."""
    conf, mods, hidden, _ = mods_and_masks(b=b)
    shape = tok_vae.SHAPES[name]
    vae = tok_vae.build(shape, seed=3, device="cpu", width=WIDTH)
    x = stacks(b, 8, 128)
    gen = torch.Generator().manual_seed(7)
    g = 128 // shape.patch
    u = torch.rand(x.shape, generator=gen)
    eps = torch.randn(b, 4, g, g, shape.channels, generator=gen)
    return conf, vae, mods, (x, u, eps, hidden)


class TestJoint:
    @pytest.mark.parametrize("name", list(tok_vae.SHAPES))
    def test_pa_loss_alone_reaches_no_vae_parameter(self, name):
        conf, vae, mods, args = joint(name)
        out = joint_terms(vae, mods, *args, heads=conf.model.head_count, times=4)
        out["pa"].backward()
        assert all(p.grad is None for p in vae.parameters())
        assert all(
            p.grad is not None
            for n, p in mods.encoder.named_parameters()
            if not n.endswith((".norm.weight", ".norm.bias"))
        )

    @pytest.mark.parametrize("name", list(tok_vae.SHAPES))
    def test_the_joint_loss_gives_the_vae_its_elbo_gradient(self, name):
        conf, vae, mods, args = joint(name)
        x, u, eps, _ = args
        out = joint_terms(vae, mods, *args, heads=conf.model.head_count, times=4)
        torch.testing.assert_close(out["loss"], out["elbo"] + out["pa"])
        out["loss"].backward()
        got = [p.grad.clone() for p in vae.parameters() if p.grad is not None]
        vae.zero_grad(set_to_none=True)
        elbo = tok_vae.neg_elbo(vae, x, u, eps)["loss"] / (8 * 3 * 128 * 128)
        elbo.backward()
        want = [p.grad for p in vae.parameters() if p.grad is not None]
        assert len(got) == len(want) == len(list(vae.parameters()))
        for a, b in zip(got, want, strict=True):
            torch.testing.assert_close(a, b, rtol=1e-6, atol=0)
        torch.testing.assert_close(out["elbo"], elbo.detach())

    def test_the_blocks_computed_again_give_the_same_step(self):
        """``again`` (``--checkpoint-blocks``) recomputes the same operations
        in the backward: the same loss and gradients."""
        conf, vae, mods, args = joint("t16c32")
        params = [*vae.parameters(), *mods.parameters()]
        grads = []
        for again in (False, True):
            for p in params:
                p.grad = None
            out = joint_terms(vae, mods, *args, heads=conf.model.head_count, times=4,
                              again=again)  # fmt: skip
            out["loss"].backward()
            grads.append((out["loss"].detach(), [p.grad for p in params]))
        (l0, g0), (l1, g1) = grads
        assert torch.equal(l0, l1)
        for a, b in zip(g0, g1, strict=True):
            assert (a is None) == (b is None)
            if a is not None:
                torch.testing.assert_close(a, b, rtol=1e-6, atol=0)

    def test_the_targets_are_the_vaes_tokens(self):
        conf, vae, mods, args = joint("t8c8")
        out = joint_terms(vae, mods, *args, heads=conf.model.head_count, times=4)
        assert not out["tokens"].requires_grad
        torch.testing.assert_close(out["tokens"], tok_vae.tokens(vae, args[0]))

    @pytest.mark.parametrize("name", list(tok_vae.SHAPES))
    @pytest.mark.parametrize("again", [False, True])
    def test_micro_batch_matches_full_batch_gradients(self, name, again):
        conf, vae, mods, args = joint(name, b=4)
        params = [*vae.parameters(), *mods.parameters()]
        results = []
        for mb in (None, 2):
            for p in params:
                p.grad = None
            out = joint_backward(
                vae, mods, *args, heads=conf.model.head_count, times=4,
                again=again, micro_batch=mb,
            )  # fmt: skip
            results.append(
                (out, [None if p.grad is None else p.grad.clone() for p in params])
            )
        (o0, g0), (o1, g1) = results
        for k in o0:
            torch.testing.assert_close(o0[k], o1[k], rtol=1e-5, atol=1e-6)
        for a, b in zip(g0, g1, strict=True):
            assert (a is None) == (b is None)
            if a is not None:
                torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)

    @pytest.mark.parametrize("bad", [0, -2, 3])
    def test_invalid_micro_batch_rejected(self, bad):
        conf, vae, mods, args = joint("t16c32", b=4)
        with pytest.raises(ValueError, match="micro_batch"):
            joint_backward(
                vae, mods, *args, heads=conf.model.head_count, times=4, micro_batch=bad
            )

    def test_micro_batch_matches_full_batch_with_ell_and_vis_weight(self):
        conf, vae, mods, (x, u, eps, _) = joint("t8c8", b=4)
        hidden = draw_extrap_masks(4, 4, 8, torch.Generator().manual_seed(5))
        ell = torch.tensor([0.0, 1.0, 2.5, 4.0])
        params = [*vae.parameters(), *mods.parameters()]
        results = []
        for mb in (None, 2):
            for p in params:
                p.grad = None
            out = joint_backward(
                vae, mods, x, u, eps, hidden, heads=conf.model.head_count, times=4,
                ell=ell, vis_weight=0.5, again=True, micro_batch=mb,
            )  # fmt: skip
            results.append(
                (out, [None if p.grad is None else p.grad.clone() for p in params])
            )
        (o0, g0), (o1, g1) = results
        for k in o0:
            torch.testing.assert_close(o0[k], o1[k], rtol=1e-5, atol=1e-6)
        for a, b in zip(g0, g1, strict=True):
            assert (a is None) == (b is None)
            if a is not None:
                torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)

    def test_optimizer_decouples_vae_and_pa_lr(self):
        conf, vae, mods, _ = joint("t8c8", b=2)
        opt = _optimizer(vae, mods, conf, lr=1e-3, pa_lr=1e-4)
        vae_groups = [g for g in opt.param_groups if g["owner"] == "vae"]
        pa_groups = [g for g in opt.param_groups if g["owner"] == "pa"]
        assert len(vae_groups) == 1
        assert math.isclose(vae_groups[0]["lr"], 1e-3)
        assert len(pa_groups) >= 1
        for g in pa_groups:
            assert math.isclose(g["lr"], 1e-4 * g["mult"])


class TestVal:
    def test_the_places_and_masks_of_fnd_val_at_128(self, tmp_path):
        frames = lo_frames(LENGTHS)
        lo = write_data(tmp_path / "lo", frames)
        hi = write_data(tmp_path / "hi", {v: enlarged(x) for v, x in frames.items()})
        conf = RunConf(name="t", data=DataConf(tours=ToursConf(held_out="H", size=LO)),
                       model=ModelConf(patch=LO // 8))  # fmt: skip
        vs = val_set(conf, lo, fnd_jepa.ARMS["S1"], s_max=1, times=4, count=12,
                     held=5, batch=2)  # fmt: skip
        hconf = hires_conf(to_dict(conf), hi.name, "cpu")
        got = pa_val(hi, hconf, "S1", times=4, grid=8, count=12, held=5)
        assert got.video == vs.video
        assert torch.equal(got.masks, vs.masks)
        for a, b in ((got.stacks, vs.stacks), (got.held, vs.held)):
            down = F.avg_pool2d(a.flatten(0, 1).double(), 2).unflatten(0, a.shape[:2])
            assert torch.equal(down, b.double())


def tours_128(root: Path, n: int = 24) -> Path:
    g = torch.Generator().manual_seed(0)
    return write_data(root, {
        v: torch.randint(256, (n, 3, 128, 128), generator=g, dtype=torch.uint8)
        for v in ("A", "B", "C", "Zurich")
    })  # fmt: skip


@pytest.mark.slow
class TestRun:
    def test_train_and_the_two_codes(self, tmp_path):
        root = tours_128(tmp_path / "d")
        cfg = tmp_path / "config.yaml"
        cfg.write_text(yaml.safe_dump(small_conf()))
        out = tmp_path / "run"
        main(["--hires-data", root.name, "--root", str(root), "--shape", "t8c8",
              "--arm", "S1", "--lr", "1e-3", "--steps", "3", "--batch", "4",
              "--warmup", "1", "--vae-width", str(WIDTH), "--val-count", "6",
              "--held-count", "8", "--log-every", "1", "--config", str(cfg),
              "--checkpoint-blocks", "--device", "cpu", "--out", str(out)])  # fmt: skip
        rows = [json.loads(r) for r in (out / "val.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == [0, 3]
        for r in rows:
            assert all(math.isfinite(r[k]) for k in ("val_loss", "val_mse", "val_rel"))
            assert len(r["kl_channels"]) == 8 and r["rank"] > 1
        train = [json.loads(r) for r in (out / "train.jsonl").read_text().splitlines()]
        assert len(train) == 3 and train[0]["grad_vae"] > 0 < train[0]["grad_pa"]
        assert sorted(p.name for p in (out / "recon").iterdir()) == [
            "000000.png", "000003.png"]  # fmt: skip
        settings = json.loads((out / "pa.json").read_text())
        assert settings["val"]["video"] in ("A", "B", "C")
        assert settings["vae"]["shape"]["name"] == "t8c8"
        assert settings["checkpoint_blocks"]
        ck = sorted((out / "ckpt").iterdir())[-1]
        x = U8Reader(root / "Zurich")[0:8][None]
        _, _, vae, _ = load(ck, "cpu")
        code = vae_fn(str(ck), "cpu")(x)
        torch.testing.assert_close(code, tok_vae.tokens(vae, x).flatten(1))
        assert code.shape == (1, 8192)
        assert h_fn(str(ck), "cpu")(x).shape == (1, 256 * PA_WIDTH)
        # the encoder of step 0 on the tokens of step 3 (the control)
        first = sorted((out / "ckpt").iterdir())[0]
        assert first != ck
        conf0, _, _, mods0 = load(first, "cpu")
        want = encode(mods0, tok_vae.tokens(vae, x), conf0.model.head_count)
        mixed = h_fn(f"{first},{ck}", "cpu")(x)
        torch.testing.assert_close(mixed, want.flatten(1), rtol=0, atol=0)
        assert torch.equal(h_fn(f"{ck},{ck}", "cpu")(x), h_fn(str(ck), "cpu")(x))
        assert not torch.equal(mixed, h_fn(str(first), "cpu")(x))
        for fn in (h_fn, vae_fn):
            with pytest.raises(ValueError, match="--hires-data"):
                fn(str(ck), "cpu")(x[..., :64, :64])

    def test_train_extrap_es_with_pa_lr_and_vis_weight(self, tmp_path):
        root = tours_128(tmp_path / "d", n=32)
        cfg = tmp_path / "config.yaml"
        cfg.write_text(yaml.safe_dump(small_conf()))
        out = tmp_path / "run_es"
        main([
            "--hires-data", root.name, "--root", str(root), "--shape", "t8c8",
            "--arm", "Es", "--lr", "1e-3", "--pa-lr", "1e-4", "--s-max", "2",
            "--vis-weight", "0.5", "--pred-width", "64", "--pred-blocks", "1",
            "--steps", "2", "--batch", "4", "--micro-batch", "2", "--warmup", "1",
            "--vae-width", str(WIDTH), "--val-count", "4", "--held-count", "6",
            "--log-every", "1", "--config", str(cfg), "--device", "cpu",
            "--out", str(out),
        ])  # fmt: skip
        settings = json.loads((out / "pa.json").read_text())
        assert settings["arm"] == "Es"
        assert settings["pa_lr"] == 1e-4
        assert settings["s_max"] == 2
        assert settings["vis_weight"] == 0.5
        assert settings["predictor"] == {"width": 64, "blocks": 1}
        rows = [json.loads(r) for r in (out / "val.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == [0, 2]
        assert all(math.isfinite(r["val_rel"]) for r in rows)

    def test_train_p2b_pullback_causal_layerscale_end_to_end(self, tmp_path):
        root = tours_128(tmp_path / "d", n=32)
        cfg = tmp_path / "config.yaml"
        cfg.write_text(yaml.safe_dump(small_conf()))
        out = tmp_path / "run_p2b"
        main([
            "--hires-data", root.name, "--root", str(root), "--shape", "t8c8",
            "--arm", "Fs", "--lr", "1e-3", "--pa-lr", "2e-4", "--s-max", "2",
            "--vis-weight", "0.1", "--pullback", "--causal", "--layer-scale", "0.05",
            "--pred-width", "64", "--pred-blocks", "1",
            "--steps", "2", "--batch", "4", "--micro-batch", "2", "--warmup", "1",
            "--vae-width", str(WIDTH), "--val-count", "4", "--held-count", "6",
            "--log-every", "1", "--config", str(cfg), "--device", "cpu",
            "--out", str(out),
        ])  # fmt: skip
        settings = json.loads((out / "pa.json").read_text())
        assert settings["arm"] == "Fs"
        assert settings["pullback"] is True
        assert settings["causal"] is True
        assert settings["layer_scale"] == 0.05
        ck = sorted((out / "ckpt").iterdir())[-1]
        x = U8Reader(root / "Zurich")[0:8][None]
        assert h_fn(str(ck), "cpu")(x).shape == (1, 256 * PA_WIDTH)
        assert vae_fn(str(ck), "cpu")(x).shape == (1, 8192)

    def test_train_p2c_linear_koopman_no_final_ln_end_to_end(self, tmp_path):
        root = tours_128(tmp_path / "d", n=32)
        cfg = tmp_path / "config.yaml"
        cfg.write_text(yaml.safe_dump(small_conf()))
        out = tmp_path / "run_p2c"
        main([
            "--hires-data", root.name, "--root", str(root), "--shape", "t8c8",
            "--arm", "Ds", "--lr", "1e-3", "--pa-lr", "2e-4", "--s-max", "2",
            "--vis-weight", "0.25", "--pullback", "--causal", "--layer-scale", "0.05",
            "--no-final-ln", "--steps", "2", "--batch", "4", "--micro-batch", "2",
            "--warmup", "1", "--vae-width", str(WIDTH), "--val-count", "4",
            "--held-count", "6", "--log-every", "1", "--config", str(cfg),
            "--device", "cpu", "--out", str(out),
        ])  # fmt: skip
        settings = json.loads((out / "pa.json").read_text())
        assert settings["arm"] == "Ds"
        assert settings["final_ln"] is False
        assert settings["linear_pred"] is True
        ck = sorted((out / "ckpt").iterdir())[-1]
        x = U8Reader(root / "Zurich")[0:8][None]
        assert h_fn(str(ck), "cpu")(x).shape == (1, 256 * PA_WIDTH)

    def test_train_p2d_lookahead_ls_end_to_end(self, tmp_path):
        root = tours_128(tmp_path / "d", n=32)
        cfg = tmp_path / "config.yaml"
        cfg.write_text(yaml.safe_dump(small_conf()))
        out = tmp_path / "run_p2d"
        main([
            "--hires-data", root.name, "--root", str(root), "--shape", "t8c8",
            "--arm", "Ls", "--lr", "1e-3", "--pa-lr", "2e-4", "--s-max", "4",
            "--vis-weight", "0.25", "--pullback", "--causal", "--layer-scale", "0.05",
            "--no-final-ln", "--steps", "2", "--batch", "4", "--micro-batch", "2",
            "--warmup", "1", "--vae-width", str(WIDTH), "--val-count", "4",
            "--held-count", "6", "--log-every", "1", "--config", str(cfg),
            "--device", "cpu", "--out", str(out),
        ])  # fmt: skip
        settings = json.loads((out / "pa.json").read_text())
        assert settings["arm"] == "Ls"
        assert settings["linear_pred"] is True
        rows = [json.loads(r) for r in (out / "val.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == [0, 2]
        assert all(math.isfinite(r["val_rel"]) for r in rows)
        ck = sorted((out / "ckpt").iterdir())[-1]
        first = sorted((out / "ckpt").iterdir())[0]
        x = U8Reader(root / "Zurich")[0:8][None]
        assert state_fn(str(ck), "cpu")(x).shape == (1, 14336)
        assert state_fn(f"{first},{ck}", "cpu")(x).shape == (1, 14336)

    def test_train_v2_gs_peri_beta_enc_scaling_and_halves_end_to_end(self, tmp_path):
        root = tours_128(tmp_path / "d", n=32)
        cfg = tmp_path / "config.yaml"
        cfg.write_text(yaml.safe_dump(small_conf()))
        out = tmp_path / "run_v2"
        main([
            "--hires-data", root.name, "--root", str(root), "--shape", "t8c8",
            "--arm", "Gs", "--norm", "peri", "--beta", "2.0",
            "--enc-width", "128", "--enc-blocks", "3",
            "--lr", "1e-3", "--s-max", "2",
            "--pred-width", "64", "--pred-blocks", "1",
            "--steps", "2", "--batch", "4", "--warmup", "1",
            "--vae-width", str(WIDTH), "--val-count", "4", "--held-count", "6",
            "--log-every", "1", "--config", str(cfg), "--device", "cpu",
            "--out", str(out),
        ])  # fmt: skip
        settings = json.loads((out / "pa.json").read_text())
        assert settings["arm"] == "Gs"
        assert settings["norm"] == "peri"
        assert settings["beta"] == 2.0
        assert settings["enc_width"] == 128
        assert settings["enc_blocks"] == 3
        rows = [json.loads(r) for r in (out / "val.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == [0, 2]
        for r in rows:
            assert all(math.isfinite(r[k]) for k in ("val_loss", "val_mse", "val_rel"))
            assert r["val_loss"] == pytest.approx(
                r["val_nll"] + 2.0 * r["val_kl"], rel=1e-6
            )

        first, ck = (
            sorted((out / "ckpt").iterdir())[0],
            sorted((out / "ckpt").iterdir())[-1],
        )
        assert first != ck
        conf_l, _, vae_t, mods_t = load(ck, "cpu")
        assert isinstance(mods_t.encoder, PAEncoder)
        assert sum(len(p.blocks) for p in mods_t.encoder.vit) == 3
        assert conf_l.model.width == 128

        x = U8Reader(root / "Zurich")[0:8][None]
        y = stacks(1, 8, 128, seed=99)
        assert vae_fn(str(ck), "cpu")(x).shape == (1, 8192)
        assert h_fn(str(ck), "cpu")(x).shape == (1, 256 * 128)
        assert not torch.equal(
            h_fn(f"{first},{ck}", "cpu")(x), h_fn(str(first), "cpu")(x)
        )

        fn_vae = vae_halves(str(ck), "cpu")
        fn_h = h_halves(str(ck), "cpu")
        fn_mix = h_halves(f"{first},{ck}", "cpu")
        fn_first = h_halves(str(first), "cpu")
        _, _, _, mods0 = load(first, "cpu")
        toks_t = tok_vae.tokens(vae_t, x)

        for half in HALVES:
            outside = _outside_128(half)
            changed_out = torch.where(outside, y, x)
            changed_in = torch.where(outside, x, y)
            c_vae = fn_vae(x, half)
            c_h = fn_h(x, half)
            c_mix = fn_mix(x, half)
            assert c_vae.shape == (1, 128 * 32)
            assert c_h.shape == (1, 128 * 128)
            assert c_mix.shape == (1, 128 * 128)
            # Zero leakage from hidden half into visible half representation.
            assert torch.equal(fn_vae(changed_out, half), c_vae)
            assert torch.equal(fn_h(changed_out, half), c_h)
            assert torch.equal(fn_mix(changed_out, half), c_mix)
            assert not torch.allclose(fn_vae(changed_in, half), c_vae)
            assert not torch.allclose(fn_h(changed_in, half), c_h)
            # Comma-ckpt init-h@vae mixes step-0 encoder with step-t VAE.
            keep = half_keep(half).flatten().nonzero().squeeze(1)[None]
            with torch.no_grad():
                want_mix = encode_pa(
                    mods0, toks_t, 128 // HEAD_DIM, keep, times=4
                ).flatten(1)
            torch.testing.assert_close(c_mix, want_mix.float(), rtol=0, atol=0)
            assert not torch.equal(c_mix, fn_first(x, half))

        for fn in (fn_vae, fn_h):
            with pytest.raises(ValueError, match="--hires-data"):
                fn(x[..., :64, :64], "left")
            with pytest.raises(ValueError, match="no half"):
                fn(x, "middle")


# -- v2: generalized masks, principled norms, beta, and encoder scaling ---------


def _outside_128(half: str) -> torch.Tensor:
    """The pixels ``(8, 3, 128, 128)`` outside ``half``."""
    m = torch.ones(8, 3, 128, 128, dtype=torch.bool)
    h = 64
    inside = {
        "left": (..., slice(0, h)),
        "right": (..., slice(h, None)),
        "top": (..., slice(0, h), slice(None)),
        "bottom": (..., slice(h, None), slice(None)),
        "early": (slice(0, 4),),
        "late": (slice(4, None),),
    }
    m[inside[half]] = False
    return m


def _classify_general_mask(m_tgg: torch.Tensor) -> str:
    """Strictly classify one ``(T, g, g)`` bool mask into ``forward``,
    ``backward``, ``tube``, ``invalid_temporal``, or ``invalid``."""
    times, g, _ = m_tgg.shape
    if torch.equal(m_tgg, m_tgg[:, :1, :1].expand_as(m_tgg)):
        t_seq = m_tgg[:, 0, 0].tolist()
        for k in range(1, times):
            if t_seq == [False] * k + [True] * (times - k):
                return "forward"
            if t_seq == [True] * k + [False] * (times - k):
                return "backward"
        return "invalid_temporal"
    if torch.equal(m_tgg, m_tgg[:1].expand_as(m_tgg)):
        s = m_tgg[0]
        area = int(s.sum())
        lo = max(1, math.ceil(0.25 * g * g))
        hi = min(g * g - 1, math.floor(0.75 * g * g))
        if not (lo <= area <= hi):
            return "invalid"
        rows = s.any(1).nonzero().flatten().tolist()
        cols = s.any(0).nonzero().flatten().tolist()
        r0, r1 = rows[0], rows[-1]
        c0, c1 = cols[0], cols[-1]
        contiguous = rows == list(range(r0, r1 + 1)) and cols == list(range(c0, c1 + 1))
        if contiguous and bool(s[r0 : r1 + 1, c0 : c1 + 1].all()):
            if area == (r1 - r0 + 1) * (c1 - c0 + 1):
                return "tube"
    return "invalid"


class TestGeneralMasks:
    def test_all_three_modes_and_strictly_zero_middle_interpolation(self):
        assert "G" in ARMS and "Gs" in ARMS
        b, times, grid = 600, 4, 8
        m = draw_general_masks(b, times, grid, torch.Generator().manual_seed(0))
        m_dup = draw_general_masks(b, times, grid, torch.Generator().manual_seed(0))
        assert torch.equal(m, m_dup)
        assert m.shape == (b, times * grid * grid) and m.dtype == torch.bool
        counts = m.sum(1)
        assert int(counts.min()) > 0 and int(counts.max()) < times * grid * grid

        by_tgg = m.reshape(b, times, grid, grid)
        modes = [_classify_general_mask(by_tgg[i]) for i in range(b)]
        assert set(modes) == {"forward", "backward", "tube"}
        # Each of the 3 modes has p = 1/3 (mean 200, sd ~ 11.5 -> [140, 260] is > 5 sd).
        for mode in ("forward", "backward", "tube"):
            c = modes.count(mode)
            assert 140 <= c <= 260, (mode, c)
        # Forward and backward extrapolation cover every split k in {1, 2, 3}.
        fwd_ks = {
            int((~by_tgg[i, :, 0, 0]).sum())
            for i, mode in enumerate(modes)
            if mode == "forward"
        }
        bwd_ks = {
            int(by_tgg[i, :, 0, 0].sum())
            for i, mode in enumerate(modes)
            if mode == "backward"
        }
        assert fwd_ks == {1, 2, 3}
        assert bwd_ks == {1, 2, 3}
        # Spatial tubes vary in area within [ceil(0.25 g^2), floor(0.75 g^2)].
        tube_areas = {
            int(by_tgg[i, 0].sum()) for i, mode in enumerate(modes) if mode == "tube"
        }
        assert min(tube_areas) >= 16 and max(tube_areas) <= 48 and len(tube_areas) > 3

    def test_edge_cases_and_invalid_args(self):
        gen = torch.Generator().manual_seed(1)
        empty = draw_general_masks(0, 4, 8, gen)
        assert empty.shape == (0, 256) and empty.dtype == torch.bool

        small = draw_general_masks(60, 2, 2, gen)
        assert small.shape == (60, 8)
        modes = {_classify_general_mask(small[i].reshape(2, 2, 2)) for i in range(60)}
        assert modes == {"forward", "backward", "tube"}

        for bad_args in ((-1, 4, 8), (4, 1, 8), (4, 4, 1)):
            with pytest.raises(ValueError):
                draw_general_masks(*bad_args, gen)

    @pytest.mark.parametrize("arm", ["G", "Gs"])
    def test_pa_val_g_and_gs_use_general_masks(self, arm, tmp_path):
        root = tours_128(tmp_path / "d", n=32)
        conf = from_dict(small_conf())
        hconf = hires_conf(to_dict(conf), root.name, "cpu")
        val = pa_val(root, hconf, arm, times=4, grid=8, count=30, held=6)
        assert val.masks.shape == (30, 256)
        modes = {
            _classify_general_mask(val.masks[i].reshape(4, 8, 8)) for i in range(30)
        }
        assert modes.issubset({"forward", "backward", "tube"}) and len(modes) == 3

    @pytest.mark.parametrize("arm", ["G", "Gs"])
    def test_g_and_gs_zero_hidden_leakage_and_zero_vae_grad(self, arm):
        conf, vae, mods, (x, u, eps, _) = joint("t8c8", b=4)
        gen = torch.Generator().manual_seed(17)
        hidden = draw_general_masks(4, 4, 8, gen)
        ell = torch.tensor([0.0, 1.0, 2.0, 3.0]) if arm == "Gs" else None
        heads = conf.model.head_count

        # Zero hidden-token leakage into PA predictions, loss, and encoder grads.
        toks = torch.randn(4, 256, 32, generator=gen)
        moved = torch.where(hidden[..., None], toks * 100.0 - 7.0, toks)
        params = [p for p in mods.encoder.parameters() if p.requires_grad]
        o0 = pa_terms(mods, toks, toks, hidden, heads=heads, times=4, ell=ell)
        g0 = torch.autograd.grad(o0["loss"], params, materialize_grads=True)
        o1 = pa_terms(mods, moved, toks, hidden, heads=heads, times=4, ell=ell)
        g1 = torch.autograd.grad(o1["loss"], params, materialize_grads=True)
        assert torch.equal(o0["predictions"], o1["predictions"])
        assert torch.equal(o0["loss"].detach(), o1["loss"].detach())
        for a, b_g in zip(g0, g1, strict=True):
            assert torch.equal(a, b_g)

        # Zero VAE gradient from PA loss.
        out = joint_terms(vae, mods, x, u, eps, hidden, heads=heads, times=4, ell=ell)
        out["pa"].backward()
        assert all(p.grad is None for p in vae.parameters())
        assert all(
            p.grad is not None
            for n, p in mods.encoder.named_parameters()
            if not n.endswith((".norm.weight", ".norm.bias"))
        )


def _hand_block_forward(
    block: PANormBlock,
    x: torch.Tensor,
    heads: int,
    norm: str,
    attn_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Exact float64 mathematical oracle for ``PANormBlock`` with arbitrary
    (including non-unit) ``RMSNorm`` weights."""
    b, length, d = x.shape
    dh = d // heads

    def rms(t: torch.Tensor, mod: nn.Module | None) -> torch.Tensor:
        assert isinstance(mod, nn.RMSNorm) and mod.weight is not None
        return t * torch.rsqrt(t.square().mean(-1, keepdim=True) + RMS_EPS) * mod.weight

    if norm == "peri":
        h = rms(x, block.norm1)
        q, k, v = block.qkv(h).reshape(b, length, 3, heads, dh).permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        y = x + rms(block.proj(attn.transpose(1, 2).reshape(b, length, d)), block.post1)
        mlp = block.fc2(F.gelu(block.fc1(rms(y, block.norm2))))
        return y + rms(mlp, block.post2)
    if norm == "hybrid":
        q, k, v = block.qkv(x).reshape(b, length, 3, heads, dh).permute(2, 0, 3, 1, 4)
        q = rms(q, block.q_norm)
        k = rms(k, block.k_norm)
        v = rms(v, block.v_norm)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        y = x + block.proj(attn.transpose(1, 2).reshape(b, length, d))
        mlp = block.fc2(F.gelu(block.fc1(y)))
        return rms(y + mlp, block.ffn_norm)
    if norm == "pre-qk":
        h = rms(x, block.norm1)
        q, k, v = block.qkv(h).reshape(b, length, 3, heads, dh).permute(2, 0, 3, 1, 4)
        q, k = rms(q, block.q_norm), rms(k, block.k_norm)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        y = x + block.proj(attn.transpose(1, 2).reshape(b, length, d))
        mlp = block.fc2(F.gelu(block.fc1(rms(y, block.norm2))))
        return y + mlp
    raise ValueError(f"unexpected norm {norm!r}")


class TestPrincipledNorms:
    @pytest.mark.parametrize("norm", ["peri", "hybrid", "pre-qk"])
    @pytest.mark.parametrize("causal", [False, True])
    def test_block_matches_hand_formula_float64(self, norm, causal):
        dim, heads = 32, 4
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13)
            block = PANormBlock(dim, heads, norm=norm).double()
        gen = torch.Generator().manual_seed(29)
        with torch.no_grad():
            for mod in block.modules():
                if isinstance(mod, nn.RMSNorm) and mod.weight is not None:
                    mod.weight.copy_(
                        0.5
                        + torch.rand(
                            mod.weight.shape, generator=gen, dtype=torch.float64
                        )
                    )
        x = torch.randn(2, 6, dim, generator=gen, dtype=torch.float64)
        mask = (
            torch.tril(torch.ones(6, 6, dtype=torch.bool))[None, None]
            if causal
            else None
        )
        with torch.no_grad():
            got = block.forward_masked(x, mask)
            want = _hand_block_forward(block, x, heads, norm, mask)
        torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-12)
        if not causal:
            with torch.no_grad():
                assert torch.equal(block(x), got)

    def test_hybrid_post_rmsnorm_and_qkv_vs_qk_norm_invariants(self):
        dim, heads = 32, 4
        gen = torch.Generator().manual_seed(41)
        x = torch.randn(2, 8, dim, generator=gen, dtype=torch.float64)

        # 1. Zero residual branches: peri and pre-qk are identity, hybrid is RMSNorm(x).
        for norm in ("peri", "pre-qk", "hybrid"):
            blk = PANormBlock(dim, heads, norm=norm).double()
            with torch.no_grad():
                for lin in (blk.proj, blk.fc2):
                    lin.weight.zero_()
                    lin.bias.zero_()
                got = blk(x)
            if norm == "hybrid":
                want = F.rms_norm(x, (dim,), eps=RMS_EPS)
                torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-12)
            else:
                torch.testing.assert_close(got, x, rtol=1e-12, atol=1e-12)

        # 2. Hybrid full block & encoder output has unit token RMS and identity final norm.
        conf = from_dict(small_conf())
        mods_h = build(conf, seed=3, norm="hybrid", enc_width=128, enc_blocks=2)
        for m in mods_h.modules().values():
            m.double()
        toks = torch.randn(2, 256, 32, generator=gen, dtype=torch.float64)
        with torch.no_grad():
            h_ln = encode_pa(mods_h, toks, heads=2, times=4, final_ln=True)
            h_no = encode_pa(mods_h, toks, heads=2, times=4, final_ln=False)
        assert torch.equal(h_ln, h_no)
        tok_rms = h_ln.square().mean(-1).sqrt()
        assert (tok_rms > 1.0 - 1e-3).all() and (tok_rms <= 1.0 + 1e-12).all()

        # 3. QKV-Norm (hybrid) vs QK-Norm (pre-qk): scaling V rows by 10x leaves hybrid
        #    nearly invariant, whereas pre-qk scales attention output linearly by 10x;
        #    scaling Q rows by 10x leaves BOTH nearly invariant.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(5)
            b_hyb = PANormBlock(dim, heads, norm="hybrid").double()
            b_pqk = PANormBlock(dim, heads, norm="pre-qk").double()
        with torch.no_grad():
            for blk in (b_hyb, b_pqk):
                blk.qkv.weight.copy_(
                    0.5 * torch.randn(3 * dim, dim, generator=gen, dtype=torch.float64)
                    if blk is b_hyb
                    else b_hyb.qkv.weight
                )
                blk.qkv.bias.zero_()
                blk.proj.weight.copy_(
                    0.5 * torch.randn(dim, dim, generator=gen, dtype=torch.float64)
                    if blk is b_hyb
                    else b_hyb.proj.weight
                )
                blk.proj.bias.zero_()
                blk.fc2.weight.zero_()
                blk.fc2.bias.zero_()
            base_hyb = b_hyb(x)
            base_pqk = b_pqk(x)

            # Scale V rows by 10x.
            b_hyb.qkv.weight[2 * dim :].mul_(10.0)
            b_pqk.qkv.weight[2 * dim :].mul_(10.0)
            v10_hyb = b_hyb(x)
            v10_pqk = b_pqk(x)
            # Undo V scale, then scale Q rows by 10x.
            b_hyb.qkv.weight[2 * dim :].div_(10.0)
            b_pqk.qkv.weight[2 * dim :].div_(10.0)
            b_hyb.qkv.weight[:dim].mul_(10.0)
            b_pqk.qkv.weight[:dim].mul_(10.0)
            q10_hyb = b_hyb(x)
            q10_pqk = b_pqk(x)

        torch.testing.assert_close(
            v10_pqk - x, 10.0 * (base_pqk - x), rtol=1e-11, atol=1e-11
        )
        assert (v10_hyb - base_hyb).abs().max() < 1e-4
        assert (q10_hyb - base_hyb).abs().max() < 1e-4
        assert (q10_pqk - base_pqk).abs().max() < 1e-4

    def test_peri_entry_norm_invariant(self):
        conf = from_dict(small_conf())
        gen = torch.Generator().manual_seed(11)
        toks = torch.randn(2, 256, 32, generator=gen, dtype=torch.float64)
        for norm in ("peri", "pre-qk"):
            mods = build(conf, seed=0, norm=norm, enc_width=128, enc_blocks=2)
            assert isinstance(mods.encoder, PAEncoder)
            mods.encoder.double()
            with torch.no_grad():
                for part in mods.encoder.vit:
                    for blk in part.blocks:
                        assert isinstance(blk, PANormBlock)
                        blk.proj.weight.zero_()
                        blk.proj.bias.zero_()
                        blk.fc2.weight.zero_()
                        blk.fc2.bias.zero_()
                embed = mods.encoder.vit[0].embed
                assert isinstance(embed, MuEmbed)
                raw = embed.proj(toks) + embed.pos
                got = encode_pa(mods, toks, heads=2, times=4, final_ln=False)
                want = F.rms_norm(raw, (128,), eps=RMS_EPS) if norm == "peri" else raw
            torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-12)

    def test_pre_qk_depth_init_ratio_oracle(self):
        conf = from_dict(small_conf())
        m1 = build(conf, seed=7, norm="pre-qk", enc_width=128, enc_blocks=1)
        m4 = build(conf, seed=7, norm="pre-qk", enc_width=128, enc_blocks=4)
        assert isinstance(m1.encoder, PAEncoder) and isinstance(m4.encoder, PAEncoder)
        b1 = m1.encoder.vit[0].blocks[0]
        b4 = m4.encoder.vit[0].blocks[0]
        assert isinstance(b1, PANormBlock) and isinstance(b4, PANormBlock)
        torch.testing.assert_close(
            b4.proj.weight.double(),
            0.5 * b1.proj.weight.double(),
            rtol=1e-12,
            atol=1e-12,
        )
        torch.testing.assert_close(
            b4.fc2.weight.double(), 0.5 * b1.fc2.weight.double(), rtol=1e-12, atol=1e-12
        )
        assert torch.equal(b4.qkv.weight, b1.qkv.weight)
        # Verify INIT_STD factor is present (not bare 1/sqrt(2L)).
        d_sp = small_conf()
        d_sp["model"] |= {"width": BASE_WIDTH, "param": "sp"}
        m_sp = build(
            from_dict(d_sp), seed=0, norm="pre-qk", enc_width=256, enc_blocks=4
        )
        assert isinstance(m_sp.encoder, PAEncoder)
        b_sp = m_sp.encoder.vit[0].blocks[0]
        assert isinstance(b_sp, PANormBlock)
        assert float(b_sp.proj.weight.detach().std()) < 2.0 * INIT_STD / math.sqrt(8)

    @pytest.mark.parametrize("norm", list(NORMS))
    def test_forward_backward_finite_and_zero_cross_sample_mixing(self, norm):
        conf = from_dict(small_conf())
        mods = build(conf, seed=2, norm=norm, enc_width=128, enc_blocks=3)
        mods.encoder.double()
        gen = torch.Generator().manual_seed(31)
        x = torch.randn(3, 256, 32, generator=gen, dtype=torch.float64)
        h = encode_pa(mods, x, heads=2, times=4)
        assert torch.isfinite(h).all()
        params = [p for p in mods.encoder.parameters() if p.requires_grad]
        g_all = torch.autograd.grad(
            h.square().mean(), params, retain_graph=True, materialize_grads=True
        )
        assert all(torch.isfinite(g).all() for g in g_all)
        assert all(g.abs().sum() > 0 for g in g_all)

        # Perturbing sample 1 must not move sample 0 or 2 outputs or sample-0 gradients.
        x2 = x.clone()
        x2[1] = x2[1] * 50.0 + 7.0
        h2 = encode_pa(mods, x2, heads=2, times=4)
        torch.testing.assert_close(h2[0], h[0], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(h2[2], h[2], rtol=1e-12, atol=1e-12)
        assert not torch.allclose(h2[1], h[1])
        g_s0 = torch.autograd.grad(h[0].square().sum(), params, retain_graph=True)
        g_s0_p = torch.autograd.grad(h2[0].square().sum(), params)
        for a, b_g in zip(g_s0, g_s0_p, strict=True):
            torch.testing.assert_close(a, b_g, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("norm", list(NORMS))
    @pytest.mark.parametrize("arm", ["G", "Gs"])
    def test_zero_hidden_leakage_across_all_norms_and_general_masks(self, norm, arm):
        conf = from_dict(small_conf())
        mods = build(
            conf,
            seed=0,
            norm=norm,
            enc_width=128,
            enc_blocks=2,
            pred_width=64,
            pred_blocks=1,
        )
        gen = torch.Generator().manual_seed(53)
        hidden = draw_general_masks(4, 4, 8, gen)
        ell = torch.tensor([0.0, 1.0, 2.0, 3.0]) if arm == "Gs" else None
        x = torch.randn(4, 256, 32, generator=gen)
        moved = torch.where(hidden[..., None], x * 100.0 - 7.0, x)
        seen = torch.where(hidden[..., None], x, x + 1.0)
        params = [p for p in mods.encoder.parameters() if p.requires_grad]

        o0 = pa_terms(mods, x, x, hidden, heads=2, times=4, ell=ell)
        g0 = torch.autograd.grad(o0["loss"], params, materialize_grads=True)
        o1 = pa_terms(mods, moved, x, hidden, heads=2, times=4, ell=ell)
        g1 = torch.autograd.grad(o1["loss"], params, materialize_grads=True)
        with torch.no_grad():
            o2 = pa_terms(mods, seen, x, hidden, heads=2, times=4, ell=ell)
        assert torch.equal(o0["predictions"], o1["predictions"])
        assert torch.equal(o0["loss"].detach(), o1["loss"].detach())
        for a, b_g in zip(g0, g1, strict=True):
            assert torch.equal(a, b_g)
        assert not torch.equal(o2["predictions"], o0["predictions"])

    @pytest.mark.parametrize("norm", list(NORMS))
    def test_checkpoint_blocks_again_matches_across_all_norms(self, norm):
        conf, vae, _, (x, u, eps, _) = joint("t16c32", b=2)
        mods = build(
            conf,
            seed=0,
            norm=norm,
            enc_width=128,
            enc_blocks=3,
            pred_width=64,
            pred_blocks=1,
        )
        hidden = draw_general_masks(2, 4, 8, torch.Generator().manual_seed(7))
        params = [*vae.parameters(), *mods.parameters()]
        grads = []
        for again in (False, True):
            for p in params:
                p.grad = None
            out = joint_terms(
                vae, mods, x, u, eps, hidden, heads=2, times=4, again=again
            )
            out["loss"].backward()
            grads.append((out["loss"].detach(), [p.grad for p in params]))
        (l0, g0), (l1, g1) = grads
        assert torch.equal(l0, l1)
        for a, b_g in zip(g0, g1, strict=True):
            assert (a is None) == (b_g is None)
            if a is not None and b_g is not None:
                torch.testing.assert_close(a, b_g, rtol=1e-6, atol=0)

    @pytest.mark.parametrize("norm", ["peri", "hybrid", "pre-qk"])
    def test_mup_optimizer_mults_for_scaled_enc_width(self, norm):
        d = small_conf()
        d["model"] |= {"width": BASE_WIDTH, "param": "mup"}
        conf = from_dict(d)
        enc_w = 2 * BASE_WIDTH  # 512 -> k_w = 2.0 -> mult = 0.5
        mods = build(conf, seed=0, norm=norm, enc_width=enc_w, enc_blocks=2)
        vae = tok_vae.build(tok_vae.SHAPES["t8c8"], seed=0, device="cpu", width=WIDTH)
        opt = _optimizer(vae, mods, conf, lr=1e-3, pa_lr=1e-3, enc_width=enc_w)
        mult_of = {id(p): g["mult"] for g in opt.param_groups for p in g["params"]}
        assert isinstance(mods.encoder, PAEncoder)
        assert isinstance(mods.predictor, Predictor)
        embed = mods.encoder.vit[0].embed
        assert isinstance(embed, MuEmbed)

        assert mult_of[id(embed.proj.weight)] == pytest.approx(1.0)
        assert mult_of[id(mods.predictor.embed.weight)] == pytest.approx(0.5)
        for part in mods.encoder.vit:
            for blk in part.blocks:
                assert isinstance(blk, PANormBlock)
                for lin in (blk.qkv, blk.proj, blk.fc1, blk.fc2):
                    assert mult_of[id(lin.weight)] == pytest.approx(0.5)
                    assert lin.bias is not None
                    assert mult_of[id(lin.bias)] == pytest.approx(1.0)
        for mod in mods.encoder.modules():
            if isinstance(mod, nn.RMSNorm) and mod.weight is not None:
                assert mult_of[id(mod.weight)] == pytest.approx(1.0)
        for p in vae.parameters():
            assert mult_of[id(p)] == pytest.approx(1.0)

        # Omitting enc_width auto-infers actual encoder width (512 != conf.model.width=256).
        opt_auto = _optimizer(vae, mods, conf, lr=1e-3, pa_lr=1e-3)
        mult_auto = {
            id(p): g["mult"] for g in opt_auto.param_groups for p in g["params"]
        }
        assert mult_auto == mult_of
        with pytest.raises(ValueError, match="enc_width"):
            _optimizer(vae, mods, conf, lr=1e-3, pa_lr=1e-3, enc_width=BASE_WIDTH)

    def test_invalid_norm_and_enc_dims_rejected(self):
        conf = from_dict(small_conf())
        with pytest.raises(ValueError, match="norm"):
            build(conf, seed=0, norm="post")
        for bad_w in (0, -64):
            with pytest.raises(ValueError):
                build(conf, seed=0, norm="peri", enc_width=bad_w)
        for bad_b in (0, -1):
            with pytest.raises(ValueError):
                build(conf, seed=0, norm="peri", enc_blocks=bad_b)
        for bad_dim, bad_heads in ((0, 4), (-64, 4), (32, 0), (32, -2), (30, 4)):
            with pytest.raises(ValueError, match="positive multiple"):
                PANormBlock(bad_dim, bad_heads, norm="peri")
        with pytest.raises(ValueError, match="norm"):
            PANormBlock(32, 4, norm="post")

    def test_pa_encoder_accepts_norm_none_symmetrically(self):
        embed = MuEmbed(dim_in=32, times=4, grid=8, dim=64)
        blk = PANormBlock(64, 2, norm="peri")
        part = PAViTPart([blk], embed=embed, norm=None)
        enc = PAEncoder([part])
        x = torch.randn(2, 256, 32, generator=torch.Generator().manual_seed(17))
        with torch.no_grad():
            want = part(x)
            got_fwd = enc(x)
            got_enc = encode_encoder(enc, x, heads=2, times=4)
        torch.testing.assert_close(got_fwd, want, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(got_enc, want, rtol=1e-6, atol=1e-6)


class TestBetaAndScaling:
    @pytest.mark.parametrize("beta", [0.0, 2.5])
    def test_joint_terms_beta_oracle_and_zero_pa_grad_to_vae(self, beta):
        conf, vae, mods, (x, u, eps, _) = joint("t8c8", b=2)
        vae.double()
        for m in mods.modules().values():
            m.double()
        u = u.double()
        eps = eps.double()
        hidden = draw_general_masks(2, 4, 8, torch.Generator().manual_seed(9))
        heads = conf.model.head_count
        d_vals = x[0].numel()

        out = joint_terms(vae, mods, x, u, eps, hidden, heads=heads, times=4, beta=beta)
        want_elbo = (out["nll"] + beta * out["kl"]) / d_vals
        torch.testing.assert_close(out["elbo"], want_elbo, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(
            out["loss"], out["elbo"] + out["pa"], rtol=1e-12, atol=1e-12
        )

        # PA loss alone sends zero grad to VAE.
        out["pa"].backward(retain_graph=True)
        assert all(p.grad is None for p in vae.parameters())
        vae.zero_grad(set_to_none=True)
        for p in mods.parameters():
            p.grad = None

        # Joint loss gives VAE strictly its beta-ELBO / D gradient.
        out["loss"].backward()
        got_vae = [p.grad.clone() for p in vae.parameters() if p.grad is not None]
        vae.zero_grad(set_to_none=True)
        ref = tok_vae.neg_elbo(vae, x, u, eps, beta=beta)["loss"] / d_vals
        ref.backward()
        want_vae = [p.grad for p in vae.parameters() if p.grad is not None]
        assert len(got_vae) == len(want_vae) == len(list(vae.parameters()))
        for a, b_g in zip(got_vae, want_vae, strict=True):
            torch.testing.assert_close(a, b_g, rtol=1e-11, atol=1e-11)

        # beta=1.0 matches omitted beta bit-for-bit.
        with torch.no_grad():
            o_def = joint_terms(vae, mods, x, u, eps, hidden, heads=heads, times=4)
            o_one = joint_terms(
                vae, mods, x, u, eps, hidden, heads=heads, times=4, beta=1.0
            )
        for k in ("loss", "elbo", "pa", "nll", "kl"):
            assert torch.equal(o_def[k], o_one[k]), k

    def test_joint_backward_micro_batch_matches_with_beta(self):
        conf, vae, mods, (x, u, eps, _) = joint("t8c8", b=4)
        hidden = draw_general_masks(4, 4, 8, torch.Generator().manual_seed(15))
        params = [*vae.parameters(), *mods.parameters()]
        results = []
        for mb in (None, 2):
            for p in params:
                p.grad = None
            out = joint_backward(
                vae, mods, x, u, eps, hidden, heads=conf.model.head_count, times=4,
                beta=2.5, micro_batch=mb,
            )  # fmt: skip
            results.append(
                (out, [None if p.grad is None else p.grad.clone() for p in params])
            )
        (o0, g0), (o1, g1) = results
        for k in o0:
            torch.testing.assert_close(o0[k], o1[k], rtol=1e-5, atol=1e-6)
        for a, b_g in zip(g0, g1, strict=True):
            assert (a is None) == (b_g is None)
            if a is not None and b_g is not None:
                torch.testing.assert_close(a, b_g, rtol=1e-5, atol=1e-6)

    def test_val_rows_beta_scales_val_loss_only(self, tmp_path):
        root = tours_128(tmp_path / "d", n=24)
        conf = from_dict(small_conf())
        hconf = hires_conf(to_dict(conf), root.name, "cpu")
        val = pa_val(root, hconf, "G", times=4, grid=8, count=4, held=4)
        vae = tok_vae.build(tok_vae.SHAPES["t8c8"], seed=0, device="cpu", width=WIDTH)
        mods = build(conf, seed=0, norm="peri", enc_width=128, enc_blocks=2)
        r1 = val_rows(vae, mods, val, heads=2, times=4, beta=1.0)
        r2 = val_rows(vae, mods, val, heads=2, times=4, beta=2.5)
        assert r1["val_nll"] == pytest.approx(r2["val_nll"], rel=1e-12)
        assert r1["val_kl"] == pytest.approx(r2["val_kl"], rel=1e-12)
        assert r1["kl_channels"] == pytest.approx(r2["kl_channels"], rel=1e-12)
        assert r1["val_loss"] == pytest.approx(r1["val_nll"] + r1["val_kl"], rel=1e-6)
        assert r2["val_loss"] == pytest.approx(
            r2["val_nll"] + 2.5 * r2["val_kl"], rel=1e-6
        )

    @pytest.mark.parametrize("norm", list(NORMS))
    def test_enc_width_enc_blocks_scaling_and_checkpoint_round_trip(
        self, norm, tmp_path
    ):
        enc_w, enc_b = 192, 3  # 3 heads of 64, 3 blocks (non-multiple of 4)
        conf = from_dict(small_conf())
        vae = tok_vae.build(tok_vae.SHAPES["t8c8"], seed=1, device="cpu", width=WIDTH)
        mods = build(
            conf, seed=2, norm=norm, enc_width=enc_w, enc_blocks=enc_b,
            pred_width=64, pred_blocks=1,
        )  # fmt: skip
        run = tmp_path / f"run_{norm}"
        run.mkdir()
        (run / "config.yaml").write_text(yaml.safe_dump(to_dict(conf)))
        settings = {
            "vae": {
                "shape": {"name": "t8c8", "patch": 8, "channels": 8},
                "width": WIDTH,
            },
            "predictor": {"width": 64, "blocks": 1},
            "times": 4,
            "grid": 8,
            "norm": norm,
            "enc_width": enc_w,
            "enc_blocks": enc_b,
            "beta": 1.5,
        }
        (run / "pa.json").write_text(json.dumps(settings))
        ck = ckpt.save_eval(
            run, program="pa", group="iid", t=0.0, frame=0,
            modules={"vae": vae, **mods.modules()},
        )  # fmt: skip

        conf_l, sets_l, vae_l, mods_l = load(ck, "cpu")
        assert conf_l.model.width == enc_w
        assert sets_l["norm"] == norm and sets_l["enc_blocks"] == enc_b
        assert isinstance(mods_l.encoder, (fnd_jepa.TokenEncoder, PAEncoder))
        assert sum(len(p.blocks) for p in mods_l.encoder.vit) == enc_b

        x = stacks(2, 8, 128, seed=5)
        code_h = h_fn(str(ck), "cpu")(x)
        with torch.no_grad():
            want_h = encode_pa(
                mods_l, tok_vae.tokens(vae_l, x), enc_w // HEAD_DIM, times=4
            ).flatten(1)
        assert code_h.shape == (2, 256 * enc_w)
        assert torch.equal(code_h, want_h.float())
        assert vae_fn(str(ck), "cpu")(x).shape == (2, 8192)
        assert h_halves(str(ck), "cpu")(x, "left").shape == (2, 128 * enc_w)
        assert vae_halves(str(ck), "cpu")(x, "left").shape == (2, 128 * 32)


# -- G2: generalized 2-stack dense spatiotemporal prediction --------------------


def _sample_all_g2_kinds(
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


class TestG2Arm:
    def test_draw_g2_masks_three_kinds_distribution_and_contracts(self):
        assert "G2" in ARMS
        assert "draw_g2_masks" in pa.__all__
        b, times, grid, s_max = 900, 4, 8, 8
        kinds, deltas, ell, enc_hidden, pred_mask = pa.draw_g2_masks(
            b, times, grid, s_max, torch.Generator().manual_seed(0)
        )
        dup = pa.draw_g2_masks(b, times, grid, s_max, torch.Generator().manual_seed(0))
        for a, b_t in zip(
            (kinds, deltas, ell, enc_hidden, pred_mask), dup, strict=True
        ):
            assert torch.equal(a, b_t)

        assert kinds.shape == (b,) and kinds.dtype == torch.long
        assert deltas.shape == (b,) and deltas.dtype == torch.long
        assert ell.shape == (b,) and ell.dtype == torch.float64
        assert enc_hidden.shape == (b, times * grid * grid)
        assert enc_hidden.dtype == torch.bool
        assert pred_mask.shape == (b, times * grid * grid)
        assert pred_mask.dtype == torch.bool

        assert set(kinds.tolist()) == {0, 1, 2}
        # Uniform 1/3 over b=900: mean=300, sd~14.1 -> [230, 370] is ~5 sd.
        for k in (0, 1, 2):
            c = int((kinds == k).sum())
            assert 230 <= c <= 370, (k, c)

        fwd_abs: set[int] = set()
        bwd_abs: set[int] = set()
        tube_areas: set[int] = set()
        for i in range(b):
            k = int(kinds[i])
            d = int(deltas[i])
            e = float(ell[i])
            if k == 0:
                assert 1 <= d <= s_max
                assert e > 0.0
                assert e == pytest.approx(math.log2(d) + 1.0, rel=1e-12, abs=1e-12)
                assert not bool(enc_hidden[i].any())
                assert bool(pred_mask[i].all())
                fwd_abs.add(d)
            elif k == 1:
                assert -s_max <= d <= -1
                assert e < 0.0
                assert e == pytest.approx(-(math.log2(-d) + 1.0), rel=1e-12, abs=1e-12)
                assert not bool(enc_hidden[i].any())
                assert bool(pred_mask[i].all())
                bwd_abs.add(-d)
            else:
                assert k == 2
                assert d == 0
                assert e == 0.0
                m_tgg = enc_hidden[i].reshape(times, grid, grid)
                assert _classify_general_mask(m_tgg) == "tube"
                assert torch.equal(pred_mask[i], enc_hidden[i])
                tube_areas.add(int(m_tgg[0].sum()))

        assert 1 in fwd_abs and s_max in fwd_abs and len(fwd_abs) > 3
        assert 1 in bwd_abs and s_max in bwd_abs and len(bwd_abs) > 3
        assert min(tube_areas) >= 16 and max(tube_areas) <= 48 and len(tube_areas) > 3

    def test_draw_g2_masks_edge_cases_and_invalid_args(self):
        gen = torch.Generator().manual_seed(11)
        single = pa.draw_g2_masks(1, 2, 2, 1, gen)
        assert single[0].shape == (1,) and single[3].shape == (1, 8)

        kinds, deltas, ell, enc_hidden, pred_mask = pa.draw_g2_masks(90, 2, 2, 1, gen)
        assert set(kinds.tolist()) == {0, 1, 2}
        for i in range(90):
            k = int(kinds[i])
            if k == 0:
                assert int(deltas[i]) == 1 and float(ell[i]) == 1.0
                assert not bool(enc_hidden[i].any()) and bool(pred_mask[i].all())
            elif k == 1:
                assert int(deltas[i]) == -1 and float(ell[i]) == -1.0
                assert not bool(enc_hidden[i].any()) and bool(pred_mask[i].all())
            else:
                assert int(deltas[i]) == 0 and float(ell[i]) == 0.0
                assert _classify_general_mask(enc_hidden[i].reshape(2, 2, 2)) == "tube"
                assert torch.equal(pred_mask[i], enc_hidden[i])

        for bad_args in (
            (0, 4, 8, 8),
            (-1, 4, 8, 8),
            (4, 1, 8, 8),
            (4, 4, 1, 8),
            (4, 4, 8, 0),
            (4, 4, 8, -3),
        ):
            with pytest.raises(ValueError):
                pa.draw_g2_masks(*bad_args, gen)

    def test_pa_terms_g2_oracle_zero_leakage_and_all_masked_vis_weight(self):
        conf = from_dict(small_conf())
        mods = build(
            conf,
            seed=3,
            norm="hybrid",
            enc_width=PA_WIDTH,
            enc_blocks=2,
            pred_width=64,
            pred_blocks=1,
        )
        for m in mods.modules().values():
            m.double()
        heads = PA_WIDTH // HEAD_DIM
        _, _, ell, enc_hidden, pred_mask = _sample_all_g2_kinds(seed=5)
        gen = torch.Generator().manual_seed(19)
        x = torch.randn(3, 256, 32, generator=gen, dtype=torch.float64)
        y_target = torch.randn(3, 256, 32, generator=gen, dtype=torch.float64)
        y_target[2] = x[2]

        out = pa_terms(
            mods,
            x,
            y_target,
            enc_hidden,
            heads=heads,
            times=4,
            ell=ell,
            pred_mask=pred_mask,
        )
        assert torch.isfinite(out["loss"])
        assert torch.isfinite(out["per"]).all()
        assert torch.isfinite(out["predictions"]).all()

        # Exact float64 hand oracle for pred_mask loss.
        err = (out["predictions"] - y_target).square().mean(-1)
        per_want = (err * pred_mask).sum(1) / pred_mask.sum(1)
        torch.testing.assert_close(out["per"], per_want, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(
            out["loss"].detach(), per_want.mean(), rtol=1e-12, atol=1e-12
        )

        # Backward produces finite non-zero gradients on encoder and predictor.
        enc_params = [p for p in mods.encoder.parameters() if p.requires_grad]
        pred_params = [p for p in mods.predictor.parameters() if p.requires_grad]
        grads = torch.autograd.grad(
            out["loss"], [*enc_params, *pred_params], materialize_grads=True
        )
        assert all(torch.isfinite(g).all() for g in grads)
        assert all(g.abs().sum() > 0 for g in grads)

        # Backward compatibility: pred_mask=None matches pred_mask=hidden bit-for-bit.
        std_hidden = draw_general_masks(3, 4, 8, gen)
        with torch.no_grad():
            o_def = pa_terms(mods, x, x, std_hidden, heads=heads, times=4)
            o_exp = pa_terms(
                mods, x, x, std_hidden, heads=heads, times=4, pred_mask=std_hidden
            )
        assert torch.equal(o_def["loss"], o_exp["loss"])
        assert torch.equal(o_def["predictions"], o_exp["predictions"])

        # Zero hidden-input leakage on spatial-tube row (row 2).
        x_hid_moved = torch.where(enc_hidden[..., None], x * 100.0 - 7.0, x)
        o0 = pa_terms(
            mods, x, y_target, enc_hidden, heads=heads, times=4, ell=ell,
            pred_mask=pred_mask,
        )  # fmt: skip
        g0 = torch.autograd.grad(o0["loss"], enc_params, materialize_grads=True)
        o1 = pa_terms(
            mods, x_hid_moved, y_target, enc_hidden, heads=heads, times=4, ell=ell,
            pred_mask=pred_mask,
        )  # fmt: skip
        g1 = torch.autograd.grad(o1["loss"], enc_params, materialize_grads=True)
        assert torch.equal(o0["predictions"], o1["predictions"])
        assert torch.equal(o0["loss"].detach(), o1["loss"].detach())
        for a, b_g in zip(g0, g1, strict=True):
            assert torch.equal(a, b_g)

        # Visible targets on spatial-tube row take no part when vis_weight=0.
        y_vis_moved = torch.where(pred_mask[..., None], y_target, y_target + 10.0)
        with torch.no_grad():
            o_vis_moved = pa_terms(
                mods, x, y_vis_moved, enc_hidden, heads=heads, times=4, ell=ell,
                pred_mask=pred_mask,
            )  # fmt: skip
        assert torch.equal(o_vis_moved["loss"], o0["loss"].detach())

        # Zero cross-sample leakage: perturbing row 1 leaves rows 0, 2 fixed and
        # row 0 matches an isolated b=1 call.
        x_p = x.clone()
        y_p = y_target.clone()
        x_p[1] = x_p[1] * 50.0 + 11.0
        y_p[1] = y_p[1] * 50.0 - 9.0
        with torch.no_grad():
            o_p = pa_terms(
                mods, x_p, y_p, enc_hidden, heads=heads, times=4, ell=ell,
                pred_mask=pred_mask,
            )  # fmt: skip
            o_single = pa_terms(
                mods, x[:1], y_target[:1], enc_hidden[:1], heads=heads, times=4,
                ell=ell[:1], pred_mask=pred_mask[:1],
            )  # fmt: skip
        torch.testing.assert_close(
            o_p["predictions"][0], o0["predictions"][0], rtol=1e-12, atol=1e-12
        )
        torch.testing.assert_close(
            o_p["predictions"][2], o0["predictions"][2], rtol=1e-12, atol=1e-12
        )
        torch.testing.assert_close(o_p["per"][0], o0["per"][0], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(o_p["per"][2], o0["per"][2], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(
            o_single["predictions"][0], o0["predictions"][0], rtol=1e-12, atol=1e-12
        )
        torch.testing.assert_close(
            o_single["per"][0], o0["per"][0], rtol=1e-12, atol=1e-12
        )
        assert not torch.allclose(o_p["predictions"][1], o0["predictions"][1])

        # Signed ell sensitivity: flipping ell sign changes rows 0 & 1, not row 2 (ell=0).
        with torch.no_grad():
            o_neg = pa_terms(
                mods, x, y_target, enc_hidden, heads=heads, times=4, ell=-ell,
                pred_mask=pred_mask,
            )  # fmt: skip
        assert not torch.allclose(o_neg["predictions"][0], o0["predictions"][0])
        assert not torch.allclose(o_neg["predictions"][1], o0["predictions"][1])
        assert torch.equal(o_neg["predictions"][2], o0["predictions"][2])

        # vis_weight > 0 on mixed batch averages ONLY rows with visible tokens (has_vis).
        vis_w = 0.5
        o_vis = pa_terms(
            mods, x, y_target, enc_hidden, heads=heads, times=4, ell=ell,
            pred_mask=pred_mask, vis_weight=vis_w,
        )  # fmt: skip
        vis = ~pred_mask
        has_vis = vis.any(1)
        assert has_vis.tolist() == [False, False, True]
        vis_per = (err * vis).sum(1) / vis.sum(1).clamp(min=1)
        want_vis_loss = per_want.mean() + vis_w * vis_per[has_vis].mean()
        torch.testing.assert_close(
            o_vis["loss"].detach(), want_vis_loss, rtol=1e-12, atol=1e-12
        )

        # vis_weight > 0 when ALL rows have pred_mask=True yields 0.0 visible term (no NaN).
        all_false = torch.zeros(2, 256, dtype=torch.bool)
        all_true = torch.ones(2, 256, dtype=torch.bool)
        ell_cross = torch.tensor([1.0, -2.0], dtype=torch.float64)
        o_novis = pa_terms(
            mods, x[:2], y_target[:2], all_false, heads=heads, times=4, ell=ell_cross,
            pred_mask=all_true, vis_weight=0.0,
        )  # fmt: skip
        o_allmasked_vis = pa_terms(
            mods, x[:2], y_target[:2], all_false, heads=heads, times=4, ell=ell_cross,
            pred_mask=all_true, vis_weight=0.5,
        )  # fmt: skip
        assert torch.isfinite(o_allmasked_vis["loss"])
        torch.testing.assert_close(
            o_allmasked_vis["loss"].detach(),
            o_novis["loss"].detach(),
            rtol=1e-12,
            atol=1e-12,
        )
        g_allmasked = torch.autograd.grad(
            o_allmasked_vis["loss"], [*enc_params, *pred_params], materialize_grads=True
        )
        assert all(torch.isfinite(g).all() for g in g_allmasked)

    def test_joint_terms_and_micro_batch_g2_zero_x_target_vae_grad(self):
        conf = from_dict(small_conf())
        shape = tok_vae.SHAPES["t8c8"]
        vae = tok_vae.build(shape, seed=3, device="cpu", width=WIDTH).double()
        mods = build(
            conf,
            seed=5,
            norm="hybrid",
            enc_width=PA_WIDTH,
            enc_blocks=2,
            pred_width=64,
            pred_blocks=1,
        )
        for m in mods.modules().values():
            m.double()
        heads = PA_WIDTH // HEAD_DIM
        b = 3
        g = 128 // shape.patch
        x = stacks(b, 8, 128, seed=1)
        x_target_a = stacks(b, 8, 128, seed=2)
        x_target_a[2] = x[2]
        x_target_b = stacks(b, 8, 128, seed=99)
        gen = torch.Generator().manual_seed(13)
        u = torch.rand(x.shape, generator=gen, dtype=torch.float64)
        eps = torch.randn(
            b, 4, g, g, shape.channels, generator=gen, dtype=torch.float64
        )
        _, _, ell, enc_hidden, pred_mask = _sample_all_g2_kinds(seed=7)

        # 1. tokens_target is detached tok_vae.tokens(vae, x_target) and PA sends 0 grad to VAE.
        out_a = joint_terms(
            vae, mods, x, u, eps, enc_hidden, heads=heads, times=4, ell=ell,
            pred_mask=pred_mask, x_target=x_target_a, beta=2.0,
        )  # fmt: skip
        assert "tokens_target" in out_a
        assert not out_a["tokens_target"].requires_grad
        torch.testing.assert_close(
            out_a["tokens_target"], tok_vae.tokens(vae, x_target_a),
            rtol=1e-12, atol=1e-12,
        )  # fmt: skip
        out_a["pa"].backward(retain_graph=True)
        assert all(p.grad is None for p in vae.parameters())

        # 2. Modifying x_target leaves VAE gradients bit-identical and equal to beta-ELBO/D.
        vae.zero_grad(set_to_none=True)
        for p in mods.parameters():
            p.grad = None
        out_a["loss"].backward()
        vae_grad_a = [p.grad.clone() for p in vae.parameters() if p.grad is not None]
        pa_grad_a = [
            None if p.grad is None else p.grad.clone() for p in mods.parameters()
        ]

        vae.zero_grad(set_to_none=True)
        for p in mods.parameters():
            p.grad = None
        out_b = joint_terms(
            vae, mods, x, u, eps, enc_hidden, heads=heads, times=4, ell=ell,
            pred_mask=pred_mask, x_target=x_target_b, beta=2.0,
        )  # fmt: skip
        out_b["loss"].backward()
        vae_grad_b = [p.grad.clone() for p in vae.parameters() if p.grad is not None]
        pa_grad_b = [
            None if p.grad is None else p.grad.clone() for p in mods.parameters()
        ]
        assert len(vae_grad_a) == len(vae_grad_b) == len(list(vae.parameters()))
        for ga, gb in zip(vae_grad_a, vae_grad_b, strict=True):
            assert torch.equal(ga, gb)
        assert any(
            ga is not None and gb is not None and not torch.allclose(ga, gb)
            for ga, gb in zip(pa_grad_a, pa_grad_b, strict=True)
        )

        # Compare against standalone beta-ELBO / D gradient.
        vae.zero_grad(set_to_none=True)
        ref = tok_vae.neg_elbo(vae, x, u, eps, beta=2.0)["loss"] / x[0].numel()
        ref.backward()
        vae_grad_ref = [p.grad.clone() for p in vae.parameters() if p.grad is not None]
        for ga, gr in zip(vae_grad_a, vae_grad_ref, strict=True):
            torch.testing.assert_close(ga, gr, rtol=1e-11, atol=1e-11)

        # 3. Default call (x_target=None, pred_mask=None) omits tokens_target and matches legacy.
        std_hidden = draw_general_masks(b, 4, 8, gen)
        with torch.no_grad():
            o_legacy = joint_terms(
                vae, mods, x, u, eps, std_hidden, heads=heads, times=4
            )
            o_none = joint_terms(
                vae, mods, x, u, eps, std_hidden, heads=heads, times=4,
                pred_mask=None, x_target=None,
            )  # fmt: skip
        assert "tokens_target" not in o_legacy and "tokens_target" not in o_none
        assert torch.equal(o_legacy["loss"], o_none["loss"])

        # 4. joint_backward micro_batch=2 matches full batch (b=4) for again in (False, True).
        vae32 = tok_vae.build(shape, seed=3, device="cpu", width=WIDTH)
        mods32 = build(
            conf, seed=5, norm="hybrid", enc_width=PA_WIDTH, enc_blocks=2,
            pred_width=64, pred_blocks=1,
        )  # fmt: skip
        x4 = stacks(4, 8, 128, seed=10)
        xt4 = stacks(4, 8, 128, seed=11)
        g4 = torch.Generator().manual_seed(21)
        u4 = torch.rand(x4.shape, generator=g4)
        eps4 = torch.randn(4, 4, g, g, shape.channels, generator=g4)
        _, _, ell4, hid4, pmask4 = pa.draw_g2_masks(4, 4, 8, 8, g4)
        params = [*vae32.parameters(), *mods32.parameters()]
        for again in (False, True):
            results = []
            for mb in (None, 2):
                for p in params:
                    p.grad = None
                out_jb = joint_backward(
                    vae32, mods32, x4, u4, eps4, hid4, heads=heads, times=4,
                    ell=ell4, pred_mask=pmask4, x_target=xt4, beta=2.0,
                    again=again, micro_batch=mb,
                )  # fmt: skip
                results.append(
                    (
                        out_jb,
                        [None if p.grad is None else p.grad.clone() for p in params],
                    )
                )
            (o0, g0), (o1, g1) = results
            for k in o0:
                torch.testing.assert_close(o0[k], o1[k], rtol=1e-5, atol=1e-6)
            for a, b_g in zip(g0, g1, strict=True):
                assert (a is None) == (b_g is None)
                if a is not None and b_g is not None:
                    torch.testing.assert_close(a, b_g, rtol=1e-5, atol=1e-6)

    def test_draw_stack_pairs_boundaries_short_video_exclusion_and_shifts(
        self, tmp_path
    ):
        assert "draw_stack_pairs" in pa.__all__

        def _encoded_vid(vid_id: int, length: int) -> torch.Tensor:
            out = torch.zeros(length, 3, 16, 16, dtype=torch.uint8)
            out[:, 0] = vid_id
            out[:, 1] = torch.arange(length, dtype=torch.uint8)[:, None, None]
            return out

        lengths = {"V0": 20, "V1": 40, "V2": 25, "Zurich": 30}
        ids = {"V0": 1, "V1": 2, "V2": 3, "Zurich": 99}
        root = write_data(
            tmp_path / "d",
            {name: _encoded_vid(ids[name], n) for name, n in lengths.items()},
        )
        conf = RunConf(
            name="t",
            data=DataConf(
                tours=ToursConf(held_out="Zurich", size=16, frames=8, stride=1)
            ),
            model=ModelConf(patch=2),
        )
        units = Units(conf, root, "all", seed=17)
        deltas = torch.tensor([-2, -1, 0, 1, 2], dtype=torch.long).repeat(40)
        xs, xts = draw_stack_pairs(units, deltas)
        assert xs.shape == (len(deltas), 8, 3, 16, 16)
        assert xts.shape == xs.shape

        seen_vids_le1: set[int] = set()
        seen_vids_abs2: set[int] = set()
        for i, d in enumerate(deltas.tolist()):
            vx = xs[i, :, 0, 0, 0].tolist()
            vt = xts[i, :, 0, 0, 0].tolist()
            # Strictly within a single training video (never held-out Zurich=99).
            assert len(set(vx)) == 1 and vx == vt and vx[0] in {1, 2, 3}
            fx = xs[i, :, 1, 0, 0].tolist()
            ft = xts[i, :, 1, 0, 0].tolist()
            assert [fx[k + 1] - fx[k] for k in range(7)] == [1] * 7
            assert [ft[k + 1] - ft[k] for k in range(7)] == [1] * 7
            assert [ft[k] - fx[k] for k in range(8)] == [d * 8] * 8
            if d == 0:
                assert torch.equal(xs[i], xts[i])
            else:
                assert set(fx).isdisjoint(set(ft))
            if abs(d) <= 1:
                seen_vids_le1.add(vx[0])
            else:
                seen_vids_abs2.add(vx[0])

        # V0 (len=20) fits |d| <= 1 (span+8=15 < 20) but not |d| == 2 (span+16=23 >= 20).
        assert seen_vids_le1 == {1, 2, 3}
        assert seen_vids_abs2 == {2, 3}

        # Non-unit stride also shifts by deltas[i] * frames * stride.
        conf_s2 = RunConf(
            name="t2",
            data=DataConf(
                tours=ToursConf(held_out="Zurich", size=16, frames=4, stride=2)
            ),
            model=ModelConf(patch=2),
        )
        units_s2 = Units(conf_s2, root, "all", seed=19)
        d_s2 = torch.tensor([-2, 0, 2], dtype=torch.long)
        xs2, xts2 = draw_stack_pairs(units_s2, d_s2)
        for i, d in enumerate(d_s2.tolist()):
            vx = xs2[i, :, 0, 0, 0].tolist()
            vt = xts2[i, :, 0, 0, 0].tolist()
            assert len(set(vx)) == 1 and vx == vt
            fx = xs2[i, :, 1, 0, 0].tolist()
            ft = xts2[i, :, 1, 0, 0].tolist()
            assert [fx[k + 1] - fx[k] for k in range(3)] == [2] * 3
            assert [ft[k] - fx[k] for k in range(4)] == [d * 4 * 2] * 4

        # Unfitting offsets (positive or negative) raise ValueError.
        for bad in (torch.tensor([5]), torch.tensor([-5])):
            with pytest.raises(ValueError, match="fits in no video"):
                draw_stack_pairs(units, bad)

    @pytest.mark.parametrize(
        "pick_rows",
        [
            [0, 1, 2, 0],  # chunk 0: 0 tubes, chunk 1: 1 tube
            [0, 2, 2, 2],  # chunk 0: 1 tube, chunk 1: 2 tubes
            [0, 1, 0, 1],  # chunk 0: 0 tubes, chunk 1: 0 tubes
        ],
    )
    def test_joint_backward_g2_micro_batch_vis_weight_matches_full_batch_float64(
        self, pick_rows
    ):
        conf = from_dict(small_conf())
        shape = tok_vae.SHAPES["t8c8"]
        vae = tok_vae.build(shape, seed=3, device="cpu", width=WIDTH).double()
        mods = build(
            conf,
            seed=5,
            norm="hybrid",
            enc_width=PA_WIDTH,
            enc_blocks=2,
            pred_width=64,
            pred_blocks=1,
        )
        for m in mods.modules().values():
            m.double()
        heads = PA_WIDTH // HEAD_DIM
        g = 128 // shape.patch
        b = 4
        x = stacks(b, 8, 128, seed=10)
        xt = stacks(b, 8, 128, seed=11)
        gen = torch.Generator().manual_seed(23)
        u = torch.rand(x.shape, generator=gen, dtype=torch.float64)
        eps = torch.randn(
            b, 4, g, g, shape.channels, generator=gen, dtype=torch.float64
        )
        _, _, ell3, hid3, pmask3 = _sample_all_g2_kinds(seed=9)
        idx = torch.tensor(pick_rows, dtype=torch.long)
        ell = ell3[idx].clone()
        hid = hid3[idx].clone()
        pmask = pmask3[idx].clone()
        for row_i, k in enumerate(pick_rows):
            if k == 2:
                xt[row_i] = x[row_i]

        params = [*vae.parameters(), *mods.parameters()]
        results = []
        for mb in (None, 2):
            for p in params:
                p.grad = None
            out = joint_backward(
                vae,
                mods,
                x,
                u,
                eps,
                hid,
                heads=heads,
                times=4,
                ell=ell,
                vis_weight=0.5,
                pred_mask=pmask,
                x_target=xt,
                beta=2.0,
                again=True,
                micro_batch=mb,
            )
            results.append(
                (out, [None if p.grad is None else p.grad.clone() for p in params])
            )
        (o0, g0), (o1, g1) = results
        for k in o0:
            torch.testing.assert_close(o0[k], o1[k], rtol=1e-12, atol=1e-12)
        for a, b_g in zip(g0, g1, strict=True):
            assert (a is None) == (b_g is None)
            if a is not None and b_g is not None:
                torch.testing.assert_close(a, b_g, rtol=1e-12, atol=1e-12)

        # Confirm vis_weight=0.5 actually changes pa loss when any tube row exists.
        if 2 in pick_rows:
            with torch.no_grad():
                o_novis = joint_terms(
                    vae,
                    mods,
                    x,
                    u,
                    eps,
                    hid,
                    heads=heads,
                    times=4,
                    ell=ell,
                    vis_weight=0.0,
                    pred_mask=pmask,
                    x_target=xt,
                    beta=2.0,
                )
            assert not torch.allclose(o0["pa"], o_novis["pa"])

    def test_pa_val_g2_shifts_s_max_and_train_wiring(self, tmp_path):
        def _encoded_vid(vid_id: int, length: int) -> torch.Tensor:
            out = torch.zeros(length, 3, 16, 16, dtype=torch.uint8)
            out[:, 0] = vid_id
            out[:, 1] = torch.arange(length, dtype=torch.uint8)[:, None, None]
            return out

        vids = {
            name: _encoded_vid(i + 1, 64)
            for i, name in enumerate(("A", "B", "C", "Zurich"))
        }
        root = write_data(tmp_path / "d16", vids)
        conf = RunConf(
            name="t",
            data=DataConf(
                tours=ToursConf(held_out="Zurich", size=16, frames=8, stride=1)
            ),
            model=ModelConf(patch=2),
        )
        v1 = pa_val(root, conf, "G2", times=4, grid=8, count=30, held=4, s_max=1)
        v4 = pa_val(root, conf, "G2", times=4, grid=8, count=30, held=4, s_max=4)
        v4_dup = pa_val(root, conf, "G2", times=4, grid=8, count=30, held=4, s_max=4)

        assert v4.future is None
        assert (
            v4.targets is not None and v4.pred_masks is not None and v4.ell is not None
        )
        assert v4_dup.targets is not None and v4_dup.ell is not None
        assert v1.ell is not None
        assert v4.stacks.shape == (30, 8, 3, 16, 16)
        assert v4.targets.shape == v4.stacks.shape
        assert v4.masks.shape == (30, 256) and v4.pred_masks.shape == (30, 256)
        assert v4.ell.shape == (30,) and v4.ell.dtype == torch.float64
        assert torch.equal(v4.stacks, v4_dup.stacks)
        assert torch.equal(v4.targets, v4_dup.targets)
        assert torch.equal(v4.ell, v4_dup.ell)

        # s_max=1 restricts |ell| <= 1.0; s_max=4 samples larger horizons |ell| > 1.0.
        assert float(v1.ell.abs().max()) <= 1.0 + 1e-12
        assert float(v4.ell.abs().max()) > 1.0

        val_vid_id = {"A": 1, "B": 2, "C": 3}[v4.video]
        for i in range(30):
            vx = v4.stacks[i, :, 0, 0, 0].tolist()
            vt = v4.targets[i, :, 0, 0, 0].tolist()
            assert vx == [val_vid_id] * 8 and vt == [val_vid_id] * 8
            fx = v4.stacks[i, :, 1, 0, 0].tolist()
            ft = v4.targets[i, :, 1, 0, 0].tolist()
            e = float(v4.ell[i])
            if e == 0.0:
                d = 0
                assert torch.equal(v4.stacks[i], v4.targets[i])
                assert torch.equal(v4.masks[i], v4.pred_masks[i])
            else:
                d = round(2.0 ** (abs(e) - 1.0)) * (1 if e > 0 else -1)
                assert not bool(v4.masks[i].any()) and bool(v4.pred_masks[i].all())
            assert [ft[k] - fx[k] for k in range(8)] == [d * 8] * 8

        # Oversized s_max raises ValueError deterministically even with small count.
        with pytest.raises(ValueError, match="fits in no validation video"):
            pa_val(root, conf, "G2", times=4, grid=8, count=2, held=4, s_max=8)
        with pytest.raises(ValueError, match="s_max"):
            pa_val(root, conf, "G2", times=4, grid=8, count=2, held=4, s_max=0)

        # pa.train wires s_max into pa_val (fails fast on 24-frame videos with s_max=4).
        short_root = tours_128(tmp_path / "d128_short", n=24)
        with pytest.raises(ValueError, match="G2 s_max=4 fits in no validation video"):
            pa.train(
                from_dict(small_conf()),
                tmp_path / "out_short",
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
    def test_train_g2_hybrid_pb1_smoke_and_codes(self, tmp_path):
        root = tours_128(tmp_path / "d", n=64)
        cfg = tmp_path / "config.yaml"
        cfg.write_text(yaml.safe_dump(small_conf()))
        out = tmp_path / "run_g2"
        main([
            "--hires-data", root.name, "--root", str(root), "--shape", "t8c8",
            "--arm", "G2", "--norm", "hybrid", "--s-max", "2",
            "--pred-width", "64", "--pred-blocks", "1",
            "--enc-width", "128", "--enc-blocks", "2",
            "--beta", "2.0", "--lr", "1e-3", "--pa-lr", "3e-4",
            "--steps", "2", "--batch", "4", "--micro-batch", "2", "--warmup", "1",
            "--vae-width", str(WIDTH), "--val-count", "4", "--held-count", "6",
            "--log-every", "1", "--config", str(cfg), "--device", "cpu",
            "--out", str(out),
        ])  # fmt: skip
        settings = json.loads((out / "pa.json").read_text())
        assert settings["arm"] == "G2"
        assert settings["s_max"] == 2
        assert settings["norm"] == "hybrid"
        assert settings["predictor"] == {"width": 64, "blocks": 1}
        assert settings["beta"] == 2.0
        assert settings["layer_scale"] is None

        val_lines = [
            json.loads(r) for r in (out / "val.jsonl").read_text().splitlines()
        ]
        assert [r["step"] for r in val_lines] == [0, 2]
        for r in val_lines:
            assert all(
                math.isfinite(r[k])
                for k in ("val_loss", "val_mse", "val_pred", "val_rel", "rank")
            )
            assert r["val_loss"] == pytest.approx(
                r["val_nll"] + 2.0 * r["val_kl"], rel=1e-6
            )

        train_lines = [
            json.loads(r) for r in (out / "train.jsonl").read_text().splitlines()
        ]
        assert len(train_lines) == 2
        assert all(math.isfinite(r["loss"]) for r in train_lines)
        assert train_lines[0]["grad_vae"] > 0 < train_lines[0]["grad_pa"]

        ckpts = sorted((out / "ckpt").iterdir())
        first, ck = ckpts[0], ckpts[-1]
        assert first != ck
        _, _, _, mods_l = load(ck, "cpu")
        assert isinstance(mods_l.encoder, PAEncoder)
        assert isinstance(mods_l.predictor, Predictor)
        assert len(mods_l.predictor.blocks) == 1

        x = U8Reader(root / "Zurich")[0:8][None]
        y = stacks(1, 8, 128, seed=77)
        assert vae_fn(str(ck), "cpu")(x).shape == (1, 8192)
        assert h_fn(str(ck), "cpu")(x).shape == (1, 256 * 128)
        assert h_fn(f"{first},{ck}", "cpu")(x).shape == (1, 256 * 128)

        fn_h = h_halves(str(ck), "cpu")
        fn_vae = vae_halves(str(ck), "cpu")
        for half in ("left", "early"):
            outside = _outside_128(half)
            changed_out = torch.where(outside, y, x)
            c_h = fn_h(x, half)
            c_vae = fn_vae(x, half)
            assert c_h.shape == (1, 128 * 128)
            assert c_vae.shape == (1, 128 * 32)
            assert torch.equal(fn_h(changed_out, half), c_h)
            assert torch.equal(fn_vae(changed_out, half), c_vae)


class TestEncMaskTokenAndPrecision:
    def test_enc_mask_token_fixed_length_nan_immunity_and_distinct_tokens(self):
        conf = from_dict(small_conf())
        mods_plain = build(
            conf, seed=11, pred_width=64, pred_blocks=1, norm="hybrid",
            enc_width=128, enc_blocks=2, enc_mask_token=False,
        )  # fmt: skip
        mods = build(
            conf, seed=11, pred_width=64, pred_blocks=1, norm="hybrid",
            enc_width=128, enc_blocks=2, enc_mask_token=True,
        )  # fmt: skip
        assert not has_enc_mask_token(mods_plain.encoder)
        assert has_enc_mask_token(mods.encoder)
        assert isinstance(mods.encoder, PAEncoder)
        embed = mods.encoder.vit[0].embed
        assert isinstance(embed, MuEmbed)
        assert embed.mask_token is not None
        assert isinstance(mods.predictor, Predictor)
        assert embed.mask_token is not mods.predictor.mask_token

        gen = torch.Generator().manual_seed(17)
        x = torch.randn(2, 256, 32, generator=gen)
        y = torch.randn(2, 256, 32, generator=gen)
        hidden = torch.zeros(2, 256, dtype=torch.bool)
        hidden[0, 64:192] = True
        hidden[1, :128] = True
        x_nan = torch.where(hidden[..., None], float("nan"), x)
        x_other = torch.where(hidden[..., None], 999.0, x)

        out_clean = pa_terms(mods, x, y, hidden, heads=2, times=4)
        out_nan = pa_terms(mods, x_nan, y, hidden, heads=2, times=4)
        out_other = pa_terms(mods, x_other, y, hidden, heads=2, times=4)
        assert torch.isfinite(out_nan["loss"])
        assert torch.equal(out_nan["predictions"], out_clean["predictions"])
        assert torch.equal(out_other["predictions"], out_clean["predictions"])

        # Loss receives gradients on both encoder mask_token and predictor mask_token.
        params = [p for p in mods.parameters() if p.requires_grad]
        grads_nan = torch.autograd.grad(out_nan["loss"], params, retain_graph=True)
        for p, g in zip(params, grads_nan, strict=True):
            assert torch.isfinite(g).all()
        param_ids = [id(p) for p in params]
        enc_mt_idx = param_ids.index(id(embed.mask_token))
        pred_mt_idx = param_ids.index(id(mods.predictor.mask_token))
        assert grads_nan[enc_mt_idx].abs().sum() > 0
        assert grads_nan[pred_mt_idx].abs().sum() > 0

        # Non-masked positions in encoder output match direct embed(x, hidden) forward.
        with torch.no_grad():
            h_full = encode_pa(mods, x, heads=2, times=4, hidden=hidden)
        assert h_full.shape == (2, 256, 128)

    @pytest.mark.slow
    def test_h_halves_enc_mask_token_zero_leakage(self, tmp_path):
        root = tours_128(tmp_path / "d_mt", n=64)
        cfg = tmp_path / "config.yaml"
        cfg.write_text(yaml.safe_dump(small_conf()))
        out = tmp_path / "run_g2_mt"
        main([
            "--hires-data", root.name, "--root", str(root), "--shape", "t8c8",
            "--arm", "G2", "--norm", "hybrid", "--s-max", "2",
            "--pred-width", "64", "--pred-blocks", "1",
            "--enc-width", "128", "--enc-blocks", "2",
            "--enc-mask-token", "--precision", "tf32",
            "--lr", "1e-3", "--pa-lr", "3e-4",
            "--steps", "1", "--batch", "4", "--micro-batch", "2", "--warmup", "1",
            "--vae-width", str(WIDTH), "--val-count", "4", "--held-count", "6",
            "--log-every", "1", "--config", str(cfg), "--device", "cpu",
            "--out", str(out),
        ])  # fmt: skip
        settings = json.loads((out / "pa.json").read_text())
        assert settings["enc_mask_token"] is True
        assert settings["precision"] == "tf32"
        ck = sorted((out / "ckpt").iterdir())[-1]
        x = U8Reader(root / "Zurich")[0:8][None]
        y = stacks(1, 8, 128, seed=79)
        fn_h = h_halves(str(ck), "cpu")
        for half in ("left", "early"):
            changed_out = torch.where(_outside_128(half), y, x)
            c_h = fn_h(x, half)
            assert c_h.shape == (1, 128 * 128)
            assert torch.equal(fn_h(changed_out, half), c_h)

    def test_configure_precision_and_bf16_joint_backward(self, monkeypatch):
        monkeypatch.setenv("OMP_NUM_THREADS", "1")
        with pytest.raises(ValueError, match="precision"):
            configure_precision("cpu", "fp16")
        assert configure_precision("cpu", "tf32")["precision"] == "tf32"
        assert configure_precision("cpu", "bf16")["precision"] == "bf16"

        conf = from_dict(small_conf())
        shape = tok_vae.SHAPES["t8c8"]
        vae_fp = tok_vae.build(shape, seed=3, device="cpu", width=WIDTH)
        vae_bf = tok_vae.build(shape, seed=3, device="cpu", width=WIDTH)
        mods_fp = build(
            conf, seed=5, pred_width=64, pred_blocks=1, norm="hybrid",
            enc_width=128, enc_blocks=2, enc_mask_token=True,
        )  # fmt: skip
        mods_bf = build(
            conf, seed=5, pred_width=64, pred_blocks=1, norm="hybrid",
            enc_width=128, enc_blocks=2, enc_mask_token=True,
        )  # fmt: skip
        x = stacks(2, 8, 128, seed=5)
        gen = torch.Generator().manual_seed(7)
        u = torch.rand(x.shape, generator=gen)
        eps = torch.randn(2, 4, 16, 16, 8, generator=gen)
        hidden = fnd_jepa.draw_masks(2, 4, 8, True, gen)[0]
        r_fp = joint_backward(
            vae_fp, mods_fp, x, u, eps, hidden, heads=2, times=4, precision="fp32"
        )
        r_bf = joint_backward(
            vae_bf, mods_bf, x, u, eps, hidden, heads=2, times=4, precision="bf16"
        )
        for k, v in r_bf.items():
            assert v.dtype == torch.float32
            assert torch.isfinite(v)
            torch.testing.assert_close(v, r_fp[k], rtol=5e-2, atol=5e-2)
        for m in (vae_bf, *mods_bf.modules().values()):
            for p in m.parameters():
                if p.requires_grad and p.grad is not None:
                    assert torch.isfinite(p.grad).all()

    def test_compile_joint_backward_matches_eager_and_clean_keys(self, tmp_path):
        conf = from_dict(small_conf())
        shape = tok_vae.SHAPES["t8c8"]
        vae_e = tok_vae.build(shape, seed=3, device="cpu", width=WIDTH)
        vae_c = tok_vae.build(shape, seed=3, device="cpu", width=WIDTH)
        mods_e = build(
            conf, seed=5, pred_width=64, pred_blocks=1, norm="hybrid",
            enc_width=128, enc_blocks=2, enc_mask_token=True,
        )  # fmt: skip
        mods_c = build(
            conf, seed=5, pred_width=64, pred_blocks=1, norm="hybrid",
            enc_width=128, enc_blocks=2, enc_mask_token=True,
        )  # fmt: skip
        x = stacks(2, 8, 128, seed=5)
        gen = torch.Generator().manual_seed(7)
        u = torch.rand(x.shape, generator=gen)
        eps = torch.randn(2, 4, 16, 16, 8, generator=gen)
        hidden = fnd_jepa.draw_masks(2, 4, 8, True, gen)[0]
        r_eager = joint_backward(vae_e, mods_e, x, u, eps, hidden, heads=2, times=4)
        compiled_terms = torch.compile(joint_terms, backend="eager")
        r_comp = joint_backward(
            vae_c, mods_c, x, u, eps, hidden, heads=2, times=4,
            terms_fn=compiled_terms,
        )  # fmt: skip
        for k, v in r_comp.items():
            assert torch.isfinite(v)
            torch.testing.assert_close(v, r_eager[k], rtol=1e-5, atol=1e-5)
        for mod in (vae_c, mods_c.encoder, mods_c.predictor):
            assert not any("_orig_mod" in k for k in mod.state_dict())

        # CLI --compile records setting in pa.json without mutating state_dict keys.
        root = tours_128(tmp_path / "d_comp", n=48)
        cfg = tmp_path / "cfg_comp.yaml"
        cfg.write_text(yaml.safe_dump(small_conf()))
        out = tmp_path / "run_comp"
        main([
            "--hires-data", root.name, "--root", str(root), "--shape", "t8c8",
            "--arm", "G2", "--norm", "hybrid", "--s-max", "2",
            "--pred-width", "64", "--pred-blocks", "1",
            "--enc-width", "128", "--enc-blocks", "1",
            "--enc-mask-token", "--compile",
            "--lr", "1e-3", "--steps", "1", "--batch", "2", "--warmup", "1",
            "--vae-width", str(WIDTH), "--val-count", "2", "--held-count", "4",
            "--log-every", "1", "--config", str(cfg), "--device", "cpu",
            "--out", str(out),
        ])  # fmt: skip
        settings = json.loads((out / "pa.json").read_text())
        assert settings["compile"] is True
        ck = sorted((out / "ckpt").iterdir())[-1]
        _, _, vae_ld, mods_ld = load(ck, "cpu")
        for mod in (vae_ld, mods_ld.encoder, mods_ld.predictor):
            assert not any("_orig_mod" in k for k in mod.state_dict())
