"""Tests of the tubelet VAE (``exp.vision.tok_vae``): the tubelets and PA's
2 x 2 merge are permutations of the stated order, a token sees its own
tubelet only (bit for bit), and the ELBO of a constant VAE by hand."""

import math

import pytest
import torch
from torch import nn

from exp.vision.tok_vae import (
    SHAPES,
    Shape,
    TubeletVAE,
    build,
    from_tubelets,
    merge,
    neg_elbo,
    to_tubelets,
    unmerge,
)

WIDTH = 8  # the small VAE's convs


def stacks(b: int, n: int, s: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(256, (b, n, 3, s, s), generator=g, dtype=torch.uint8)


class TestTubelets:
    @pytest.mark.parametrize("patch", [8, 16])
    def test_round_trip(self, patch):
        x = torch.randn(2, 4, 3, 32, 32, dtype=torch.float64)
        t = to_tubelets(x, patch)
        g = 32 // patch
        assert t.shape == (2 * 2 * g * g, 6, patch, patch)
        assert torch.equal(from_tubelets(t, 2, 2, g), x)

    def test_a_tubelet_is_its_frames_and_square(self):
        x = torch.randn(2, 4, 3, 32, 32)
        t = to_tubelets(x, 16).reshape(2, 2, 2, 2, 6, 16, 16)  # (B, T, G, G, ...)
        b, j, r, c = 1, 1, 0, 1
        want = x[b, 2 * j : 2 * j + 2, :, 16 * r : 16 * r + 16, 16 * c : 16 * c + 16]
        assert torch.equal(t[b, j, r, c], want.reshape(6, 16, 16))


class TestMerge:
    @pytest.mark.parametrize("grid,channels", [(8, 32), (16, 8)])
    def test_every_value_at_its_place(self, grid, channels):
        f = grid // 8
        tok = torch.arange(2 * 4 * grid * grid * channels, dtype=torch.float64)
        tok = tok.reshape(2, 4, grid, grid, channels)
        m = merge(tok)
        assert m.shape == (2, 256, 32)
        want = torch.empty_like(m)
        for j in range(4):
            for row in range(8):
                for col in range(8):
                    omega = j * 64 + row * 8 + col
                    for a in range(f):
                        for b in range(f):
                            k = (f * a + b) * channels
                            want[:, omega, k : k + channels] = tok[
                                :, j, f * row + a, f * col + b
                            ]
        assert torch.equal(m, want)

    @pytest.mark.parametrize("grid,channels", [(8, 32), (16, 8)])
    def test_unmerge_inverts_merge(self, grid, channels):
        tok = torch.randn(2, 4, grid, grid, channels, dtype=torch.float64)
        merged = merge(tok)
        assert torch.equal(unmerge(merged, grid), tok)
        assert torch.equal(merge(unmerge(merged, grid)), merged)

    def test_unmerge_rejects_bad_shapes(self):
        with pytest.raises(ValueError, match="grid"):
            unmerge(torch.zeros(1, 256, 32), 7)
        with pytest.raises(ValueError, match="token count"):
            unmerge(torch.zeros(1, 250, 32), 8)
        with pytest.raises(ValueError, match="token dim"):
            unmerge(torch.zeros(1, 256, 30), 16)


class TestClosed:
    @pytest.mark.parametrize("name", list(SHAPES))
    def test_a_tubelet_moves_its_token_alone(self, name):
        shape = SHAPES[name]
        torch.manual_seed(1)
        vae = TubeletVAE(shape, WIDTH)  # its rows of l drawn too (build zeroes them)
        s = 2 * shape.patch
        x = stacks(2, 4, s)
        y = x.clone()
        p = shape.patch
        y[1, 2:4, :, 0:p, p : 2 * p] = (
            255 - y[1, 2:4, :, 0:p, p : 2 * p]
        )  # (1, 1, 0, 1)
        with torch.no_grad():
            mu_x, lv_x = vae.posterior(x)
            mu_y, lv_y = vae.posterior(y)
        moved = torch.zeros(2, 2, 2, 2, dtype=torch.bool)
        moved[1, 1, 0, 1] = True
        for a, b in ((mu_x, mu_y), (lv_x, lv_y)):
            same = (a == b).all(-1)
            assert torch.equal(same, ~moved)

    @pytest.mark.parametrize("name", list(SHAPES))
    def test_a_token_moves_its_tubelet_alone(self, name):
        shape = SHAPES[name]
        vae = build(shape, seed=1, device="cpu", width=WIDTH)
        z = torch.randn(2, 2, 2, 2, shape.channels)
        z2 = z.clone()
        z2[0, 1, 1, 0] += 1.0
        with torch.no_grad():
            a = to_tubelets(vae.decode(z), shape.patch).reshape(2, 2, 2, 2, -1)
            b = to_tubelets(vae.decode(z2), shape.patch).reshape(2, 2, 2, 2, -1)
        same = (a == b).all(-1)
        moved = torch.zeros(2, 2, 2, 2, dtype=torch.bool)
        moved[0, 1, 1, 0] = True
        assert torch.equal(same, ~moved)


def constant_vae(shape: Shape, mu0: float, lv0: float, b: float) -> TubeletVAE:
    """The VAE whose $\\mu$, $\\ell$ are ``mu0``, ``lv0`` and $\\hat y$ is
    ``b`` everywhere (zero weights, those biases)."""
    vae = TubeletVAE(shape, WIDTH).double()
    with torch.no_grad():
        for m in (*vae.encoder, *vae.decoder):
            if isinstance(m, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
                assert m.bias is not None
                m.weight.zero_()
                m.bias.zero_()
        head, last = vae.encoder[-1], vae.decoder[-1]
        assert isinstance(head, nn.Linear) and isinstance(last, nn.Conv2d)
        head.bias[: shape.channels] = mu0
        head.bias[shape.channels :] = lv0
        assert last.bias is not None
        last.bias.fill_(b)
        vae.log_sigma.fill_(math.log(0.1))
    return vae


class TestElbo:
    def test_by_hand(self):
        shape = SHAPES["t8c8"]
        mu0, lv0, b = 0.3, -0.5, 0.25
        vae = constant_vae(shape, mu0, lv0, b)
        x = torch.full((2, 4, 3, 16, 16), 100, dtype=torch.uint8)
        u = torch.full(x.shape, 0.5, dtype=torch.float64)
        eps = torch.zeros(2, 2, 2, 2, 8, dtype=torch.float64)
        with torch.no_grad():
            out = neg_elbo(vae, x, u, eps)
        p = 4 * 3 * 16 * 16  # the values of a stack
        d = 2 * 2 * 2 * 8  # the latents of a stack
        sigma = 0.1
        y = 100.5 / 256
        nll = 0.5 * p * (y - b) ** 2 / sigma**2 + p * (math.log(sigma) +
                                                       0.5 * math.log(2 * math.pi))  # fmt: skip
        kl = d * 0.5 * (mu0**2 + math.exp(lv0) - 1 - lv0)
        assert float(out["nll"]) == pytest.approx(nll, rel=1e-6)
        assert float(out["kl"]) == pytest.approx(kl, rel=1e-6)
        assert float(out["loss"]) == pytest.approx(nll + kl, rel=1e-6)
        assert float(out["sq"]) == pytest.approx(p * (y - b) ** 2, rel=1e-6)
        per = 0.5 * (mu0**2 + math.exp(lv0) - 1 - lv0) * 2 * 2 * 2 * 2  # B T G G
        torch.testing.assert_close(out["kl_channels"],
                                   torch.full((8,), per, dtype=torch.float64))  # fmt: skip

    @pytest.mark.parametrize("beta", [0.0, 0.5, 1.0, 2.5])
    def test_beta_elbo_by_hand_and_beta_one_exact_match(self, beta):
        shape = SHAPES["t8c8"]
        mu0, lv0, b = 0.3, -0.5, 0.25
        vae = constant_vae(shape, mu0, lv0, b)
        x = torch.full((2, 4, 3, 16, 16), 100, dtype=torch.uint8)
        u = torch.full(x.shape, 0.5, dtype=torch.float64)
        eps = torch.zeros(2, 2, 2, 2, 8, dtype=torch.float64)
        with torch.no_grad():
            base = neg_elbo(vae, x, u, eps)
            out = neg_elbo(vae, x, u, eps, beta=beta)
        p = 4 * 3 * 16 * 16
        d = 2 * 2 * 2 * 8
        sigma = 0.1
        y = 100.5 / 256
        nll = 0.5 * p * (y - b) ** 2 / sigma**2 + p * (
            math.log(sigma) + 0.5 * math.log(2 * math.pi)
        )
        kl = d * 0.5 * (mu0**2 + math.exp(lv0) - 1 - lv0)
        assert float(out["nll"]) == pytest.approx(nll, rel=1e-12)
        assert float(out["kl"]) == pytest.approx(kl, rel=1e-12)
        assert float(out["loss"]) == pytest.approx(nll + beta * kl, rel=1e-12)
        assert torch.equal(out["kl_channels"], base["kl_channels"])
        if beta == 1.0:
            for k in base:
                assert torch.equal(out[k], base[k]), k

    @pytest.mark.parametrize("beta", [0.0, 2.5])
    def test_beta_gradient_matches_weighted_sum(self, beta):
        shape = SHAPES["t8c8"]
        vae = build(shape, seed=1, device="cpu", width=WIDTH).double()
        x = stacks(2, 4, 16, seed=3)
        gen = torch.Generator().manual_seed(5)
        u = torch.rand(x.shape, generator=gen, dtype=torch.float64)
        eps = torch.randn(
            2, 2, 2, 2, shape.channels, generator=gen, dtype=torch.float64
        )
        out = neg_elbo(vae, x, u, eps, beta=beta)
        if beta == 0.0:
            assert torch.equal(out["loss"], out["nll"])
        g_got = torch.autograd.grad(
            out["loss"], list(vae.parameters()), retain_graph=True
        )
        ref_loss = out["nll"] if beta == 0.0 else out["nll"] + beta * out["kl"]
        g_want = torch.autograd.grad(ref_loss, list(vae.parameters()))
        for a, b_g in zip(g_got, g_want, strict=True):
            torch.testing.assert_close(a, b_g, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize(
        "bad", [-1e-6, -1.0, float("nan"), float("inf"), float("-inf")]
    )
    def test_invalid_beta_rejected(self, bad):
        shape = SHAPES["t8c8"]
        vae = build(shape, seed=0, device="cpu", width=WIDTH)
        x = stacks(1, 4, 16, seed=0)
        u = torch.full(x.shape, 0.5)
        eps = torch.zeros(1, 2, 2, 2, shape.channels)
        with pytest.raises(ValueError, match="beta"):
            neg_elbo(vae, x, u, eps, beta=bad)

    def test_neg_elbo_amp_bf16_keeps_outputs_and_grads_fp32_near_ref(self):
        shape = SHAPES["t8c8"]
        vae_fp = build(shape, seed=1, device="cpu", width=WIDTH)
        vae_bf = build(shape, seed=1, device="cpu", width=WIDTH)
        x = stacks(2, 4, 16, seed=9)
        gen = torch.Generator().manual_seed(11)
        u = torch.rand(x.shape, generator=gen, dtype=torch.float32)
        eps = torch.randn(
            2, 2, 2, 2, shape.channels, generator=gen, dtype=torch.float32
        )
        out_fp = neg_elbo(vae_fp, x, u, eps, amp_bf16=False)
        out_bf = neg_elbo(vae_bf, x, u, eps, amp_bf16=True)
        for k in ("loss", "nll", "kl", "sq", "mu", "kl_channels"):
            assert out_bf[k].dtype == torch.float32
            torch.testing.assert_close(out_bf[k], out_fp[k], rtol=5e-2, atol=5e-2)
        g_fp = torch.autograd.grad(out_fp["loss"], list(vae_fp.parameters()))
        g_bf = torch.autograd.grad(out_bf["loss"], list(vae_bf.parameters()))
        for a, b_g in zip(g_fp, g_bf, strict=True):
            assert b_g.dtype == torch.float32
            assert torch.isfinite(b_g).all()
            torch.testing.assert_close(b_g, a, rtol=1.5e-1, atol=1.5e-1)
