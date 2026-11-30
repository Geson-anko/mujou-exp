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
from torch.nn import functional as F

from exp.lib.video_io import U8Reader
from exp.vision import fnd_jepa, tok_vae
from exp.vision.compose import from_dict, to_dict
from exp.vision.fnd_jepa import encode
from exp.vision.fnd_val import val_set
from exp.vision.hi128 import hires_conf
from exp.vision.iid import Units
from exp.vision.jepa_iid import v16_config
from exp.vision.pa import (
    LinearKoopmanPredictor,
    _optimizer,
    build,
    draw_extrap_masks,
    draw_future_masks,
    draw_lookahead,
    draw_tubelet_spaced,
    encode_pa,
    h_fn,
    joint_backward,
    joint_terms,
    load,
    main,
    pa_terms,
    pa_val,
    pullback_scale,
    state_fn,
    vae_fn,
)
from exp.vision.schema import RunConf
from exp.vision.schema.data import DataConf, ToursConf
from exp.vision.schema.model import ModelConf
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
