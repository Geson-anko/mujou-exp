"""Theoretical oracle tests for exp.saccade.vae (Stage 1 PatchVAE p8c8)."""

import math

import pytest
import torch
from torch import nn

from exp.saccade.vae import (
    CHANNELS,
    PA_GRID,
    PATCH,
    SIGMA0_SQ,
    SIZE,
    WIDTH,
    PatchVAE,
    build_vae,
    from_patches,
    merge,
    neg_elbo,
    picture,
    to_patches,
    tokens,
    unmerge,
)


def _u8_images(b: int, s: int = SIZE, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(256, (b, 3, s, s), generator=g, dtype=torch.uint8)


def _constant_vae(mu0: float, lv0: float, out_bias: float) -> PatchVAE:
    vae = PatchVAE(patch=PATCH, channels=CHANNELS, width=WIDTH).double()
    with torch.no_grad():
        for m in (*vae.encoder, *vae.decoder):
            if isinstance(m, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
                assert m.bias is not None
                m.weight.zero_()
                m.bias.zero_()
        head, last = vae.encoder[-1], vae.decoder[-1]
        assert isinstance(head, nn.Linear) and isinstance(last, nn.Conv2d)
        head.bias[:CHANNELS] = mu0
        head.bias[CHANNELS:] = lv0
        assert last.bias is not None
        last.bias.fill_(out_bias)
        vae.log_sigma.fill_(math.log(0.1))
    return vae


class TestPatchAndMerge:
    def test_to_and_from_patches_round_trip(self):
        x = torch.randn(2, 3, 32, 32, dtype=torch.float64)
        p = to_patches(x, patch=8)
        assert p.shape == (2 * 4 * 4, 3, 8, 8)
        assert torch.equal(from_patches(p, b=2, grid=4), x)

        # Verify row-major patch ordering at (b=1, r=2, c=3).
        p_grid = p.reshape(2, 4, 4, 3, 8, 8)
        assert torch.equal(p_grid[1, 2, 3], x[1, :, 16:24, 24:32])

    def test_merge_and_unmerge_exact_layout(self):
        lat = torch.arange(2 * 16 * 16 * 8, dtype=torch.float64).reshape(2, 16, 16, 8)
        merged = merge(lat)
        assert merged.shape == (2, PA_GRID * PA_GRID, 32)
        want = torch.empty_like(merged)
        for row in range(PA_GRID):
            for col in range(PA_GRID):
                omega = row * PA_GRID + col
                for a in range(2):
                    for b in range(2):
                        k = (2 * a + b) * 8
                        want[:, omega, k : k + 8] = lat[:, 2 * row + a, 2 * col + b]
        assert torch.equal(merged, want)
        assert torch.equal(unmerge(merged, grid=16), lat)

    def test_unmerge_invalid_shapes_raise(self):
        with pytest.raises(ValueError, match="grid"):
            unmerge(torch.zeros(1, 64, 32), grid=7)
        with pytest.raises(ValueError, match="token count"):
            unmerge(torch.zeros(1, 63, 32), grid=16)
        with pytest.raises(ValueError, match="token dim"):
            unmerge(torch.zeros(1, 64, 30), grid=16)


class TestPatchVAE:
    def test_exact_parameter_count_and_init_invariants(self):
        vae = build_vae(seed=0)
        n_params = sum(p.numel() for p in vae.parameters())
        assert n_params == 317_076

        head = vae.encoder[-1]
        assert isinstance(head, nn.Linear)
        assert torch.equal(
            head.weight[CHANNELS:], torch.zeros_like(head.weight[CHANNELS:])
        )
        assert torch.equal(head.bias[CHANNELS:], torch.zeros_like(head.bias[CHANNELS:]))
        assert float(vae.log_sigma.detach()) == pytest.approx(
            0.5 * math.log(SIGMA0_SQ), rel=1e-7
        )

        # Initial logvar is identically 0 (s = 1) for any input.
        x = _u8_images(2, s=SIZE, seed=3)
        with torch.no_grad():
            _, logvar = vae.posterior(x)
        assert torch.equal(logvar, torch.zeros_like(logvar))

    def test_patch_closure_encoder_and_decoder(self):
        vae = build_vae(seed=1)
        head = vae.encoder[-1]
        assert isinstance(head, nn.Linear)
        # Draw non-zero logvar rows to test closure on both mu and logvar.
        with torch.no_grad():
            head.weight[CHANNELS:].normal_(0.0, 0.1)
            head.bias[CHANNELS:].normal_(0.0, 0.1)

        x = _u8_images(2, s=32, seed=2)
        y = x.clone()
        # Flip only patch (b=1, r=1, c=2) -> pixels [8:16, 16:24].
        y[1, :, 8:16, 16:24] = 255 - y[1, :, 8:16, 16:24]
        with torch.no_grad():
            mu_x, lv_x = vae.posterior(x)
            mu_y, lv_y = vae.posterior(y)
        moved = torch.zeros(2, 4, 4, dtype=torch.bool)
        moved[1, 1, 2] = True
        for a, b in ((mu_x, mu_y), (lv_x, lv_y)):
            assert torch.equal((a == b).all(-1), ~moved)

        # Decoder closure: moving one latent patch moves only its decoded patch.
        z = torch.randn(2, 4, 4, CHANNELS)
        z2 = z.clone()
        z2[0, 2, 1] += 1.5
        with torch.no_grad():
            dx = to_patches(vae.decode(z), PATCH).reshape(2, 4, 4, -1)
            dy = to_patches(vae.decode(z2), PATCH).reshape(2, 4, 4, -1)
        dec_moved = torch.zeros(2, 4, 4, dtype=torch.bool)
        dec_moved[0, 2, 1] = True
        assert torch.equal((dx == dy).all(-1), ~dec_moved)

    @pytest.mark.parametrize("beta", [0.0, 0.5, 1.0, 2.5])
    def test_float64_neg_elbo_matches_hand_oracle(self, beta: float):
        mu0, lv0, out_b = 0.3, -0.5, 0.25
        vae = _constant_vae(mu0, lv0, out_b)
        x = torch.full((2, 3, SIZE, SIZE), 100, dtype=torch.uint8)
        u = torch.full(x.shape, 0.5, dtype=torch.float64)
        eps = torch.zeros(2, 16, 16, CHANNELS, dtype=torch.float64)
        with torch.no_grad():
            out = neg_elbo(vae, x, u, eps, beta=beta)

        p = 3 * SIZE * SIZE  # 49,152
        d = 16 * 16 * CHANNELS  # 2,048
        sigma = 0.1
        y_val = 100.5 / 256.0
        nll = 0.5 * p * (y_val - out_b) ** 2 / sigma**2 + p * (
            math.log(sigma) + 0.5 * math.log(2.0 * math.pi)
        )
        kl = d * 0.5 * (mu0**2 + math.exp(lv0) - 1.0 - lv0)
        want_loss = (nll + beta * kl) / p

        assert out["loss"].dtype == torch.float64
        assert out["mu"].dtype == torch.float64
        assert out["logvar"].dtype == torch.float64
        assert out["y_hat"].dtype == torch.float64
        assert float(out["nll"]) == pytest.approx(nll, rel=1e-12, abs=1e-12)
        assert float(out["kl"]) == pytest.approx(kl, rel=1e-12, abs=1e-12)
        assert float(out["loss"]) == pytest.approx(want_loss, rel=1e-12, abs=1e-12)
        assert float(out["sq"]) == pytest.approx(p * (y_val - out_b) ** 2, rel=1e-12)
        per_ch = 0.5 * (mu0**2 + math.exp(lv0) - 1.0 - lv0) * (2 * 16 * 16)
        torch.testing.assert_close(
            out["kl_channels"],
            torch.full((CHANNELS,), per_ch, dtype=torch.float64),
            rtol=1e-12,
            atol=1e-12,
        )

    def test_amp_bf16_keeps_outputs_and_grads_fp32_near_reference(self):
        vae_fp = build_vae(seed=5)
        vae_bf = build_vae(seed=5)
        x = _u8_images(2, s=SIZE, seed=7)
        gen = torch.Generator().manual_seed(11)
        u = torch.rand(x.shape, generator=gen, dtype=torch.float32)
        eps = torch.randn(2, 16, 16, CHANNELS, generator=gen, dtype=torch.float32)

        out_fp = neg_elbo(vae_fp, x, u, eps, amp_bf16=False)
        out_bf = neg_elbo(vae_bf, x, u, eps, amp_bf16=True)
        for k in ("loss", "nll", "kl", "sq", "mu", "logvar", "y_hat", "kl_channels"):
            assert out_bf[k].dtype == torch.float32
            torch.testing.assert_close(out_bf[k], out_fp[k], rtol=5e-2, atol=5e-2)

        g_fp = torch.autograd.grad(out_fp["loss"], list(vae_fp.parameters()))
        g_bf = torch.autograd.grad(out_bf["loss"], list(vae_bf.parameters()))
        for a, b_g in zip(g_fp, g_bf, strict=True):
            assert b_g.dtype == torch.float32
            assert torch.isfinite(b_g).all()
            torch.testing.assert_close(b_g, a, rtol=1.5e-1, atol=1.5e-1)

    def test_tokens_detached_and_picture_shape(self):
        vae = build_vae(seed=2)
        x = _u8_images(2, s=SIZE, seed=4)
        tok = tokens(vae, x)
        assert tok.shape == (2, 64, 32)
        assert not tok.requires_grad
        with torch.no_grad():
            mu, _ = vae.posterior(x)
        torch.testing.assert_close(tok, merge(mu), rtol=0, atol=0)

        pic = picture(vae, x)
        assert pic.dtype == torch.uint8
        assert pic.shape == (2 * (SIZE + 2), 2 * (SIZE + 2), 3)

    @pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf")])
    def test_invalid_beta_raises(self, bad: float):
        vae = build_vae(seed=0)
        x = _u8_images(1, s=SIZE, seed=0)
        u = torch.zeros_like(x, dtype=torch.float32)
        eps = torch.zeros(1, 16, 16, CHANNELS)
        with pytest.raises(ValueError, match="beta"):
            neg_elbo(vae, x, u, eps, beta=bad)
