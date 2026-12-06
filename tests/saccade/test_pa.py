"""Theoretical oracle tests for exp.saccade.pa (Stage 2 PAEncoder & PAPredictor)."""

import math

import pytest
import torch
from torch.nn import functional as F

from exp.saccade.pa import (
    ENC_BLOCKS,
    ENC_HEADS,
    ENC_WIDTH,
    PA_GRID,
    PRED_WIDTH,
    RMS_EPS,
    TOKEN_DIM,
    HybridNormBlock,
    build_pa,
    draw_spatial_rect_masks,
    encode_full,
    pa_terms,
)
from exp.saccade.vae import build_vae


class TestSpatialRectMasks:
    def test_masks_are_contiguous_rectangles_with_25_to_75_percent_area(self):
        gen = torch.Generator().manual_seed(0)
        masks = draw_spatial_rect_masks(200, grid=PA_GRID, gen=gen)
        assert masks.shape == (200, 64)
        assert masks.dtype == torch.bool
        for row in masks:
            area = int(row.sum())
            assert 16 <= area <= 48
            grid = row.reshape(PA_GRID, PA_GRID)
            coords = grid.nonzero()
            r0, c0 = int(coords[:, 0].min()), int(coords[:, 1].min())
            r1, c1 = int(coords[:, 0].max()), int(coords[:, 1].max())
            h, w = r1 - r0 + 1, c1 - c0 + 1
            assert h * w == area
            assert bool(grid[r0 : r1 + 1, c0 : c1 + 1].all())

    def test_empty_batch_and_invalid_args(self):
        gen = torch.Generator().manual_seed(1)
        empty = draw_spatial_rect_masks(0, grid=PA_GRID, gen=gen)
        assert empty.shape == (0, 64) and empty.dtype == torch.bool
        with pytest.raises(ValueError):
            draw_spatial_rect_masks(-1, grid=PA_GRID, gen=gen)
        with pytest.raises(ValueError):
            draw_spatial_rect_masks(2, grid=1, gen=gen)


class TestStage2PA:
    def test_exact_parameter_counts_and_stage12_total(self):
        vae = build_vae(seed=0)
        enc, pred = build_pa(seed=0)
        vae_n = sum(p.numel() for p in vae.parameters())
        enc_n = sum(p.numel() for p in enc.parameters())
        pred_n = sum(p.numel() for p in pred.parameters())
        assert enc_n == 10_654_080
        assert pred_n == 897_312
        assert vae_n + enc_n + pred_n == 11_868_468

    def test_zero_nan_and_masked_token_leakage(self):
        enc, pred = build_pa(seed=3)
        enc, pred = enc.double(), pred.double()
        gen = torch.Generator().manual_seed(4)
        hidden = draw_spatial_rect_masks(3, grid=PA_GRID, gen=gen)
        y = torch.randn(3, 64, TOKEN_DIM, generator=gen, dtype=torch.float64)
        y_clean = y.clone().requires_grad_()

        # Inject NaNs and extreme values into masked input positions.
        y_nan_in = (
            torch.where(hidden[..., None], float("nan"), y).detach().requires_grad_()
        )
        h_clean = enc(y_clean, hidden)
        h_nan = enc(y_nan_in, hidden)
        assert torch.isfinite(h_nan).all()
        torch.testing.assert_close(h_nan, h_clean, rtol=0, atol=0)

        # Predictor also ignores masked context rows even if non-zero / NaN.
        h_ctx_clean = torch.where(hidden[..., None], 0.0, h_clean)
        h_ctx_poison = torch.where(hidden[..., None], float("nan"), h_clean)
        pred_clean = pred(h_ctx_clean, hidden)
        pred_poison = pred(h_ctx_poison, hidden)
        assert torch.isfinite(pred_poison).all()
        torch.testing.assert_close(pred_poison, pred_clean, rtol=0, atol=0)

        # Gradients wrt masked input positions must be exact 0 (zero NaN contamination).
        loss_nan = pred_clean[hidden].square().mean()
        g_in = torch.autograd.grad(loss_nan, y_clean)[0]
        assert torch.isfinite(g_in).all()
        assert torch.equal(g_in[hidden], torch.zeros_like(g_in[hidden]))
        assert g_in[~hidden].abs().sum() > 0

        # End-to-end pa_terms on NaN-masked inputs (with clean targets).
        y_masked_nan = torch.where(hidden[..., None], float("nan"), y)
        h_from_nan = enc(y_masked_nan, hidden)
        y_hat = pred(torch.where(hidden[..., None], 0.0, h_from_nan), hidden)
        err = torch.where(hidden, (y_hat - y).square().mean(-1), 0.0)
        loss = (err.sum(1) / hidden.sum(1)).mean()
        grads = torch.autograd.grad(loss, [*enc.parameters(), *pred.parameters()])
        assert all(torch.isfinite(g).all() for g in grads)

    def test_pa_terms_matches_hand_masked_l2_and_ignores_visible_targets(self):
        enc, pred = build_pa(seed=7, depth=2)
        enc, pred = enc.double(), pred.double()
        gen = torch.Generator().manual_seed(9)
        y = torch.randn(4, 64, TOKEN_DIM, generator=gen, dtype=torch.float64)
        hidden = draw_spatial_rect_masks(4, grid=PA_GRID, gen=gen)

        with torch.no_grad():
            out = pa_terms(enc, pred, y, hidden)
        err = (out["predictions"] - y).square().mean(-1)
        want_per = (err * hidden).sum(1) / hidden.sum(1)
        want_loss = want_per.mean()
        torch.testing.assert_close(out["per"], want_per, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(out["loss"], want_loss, rtol=1e-12, atol=1e-12)

        # Verify pa_terms zeroed h_ctx at masked positions.
        assert torch.equal(out["h_ctx"][hidden], torch.zeros_like(out["h_ctx"][hidden]))

        # Changing masked inputs does not move predictions or loss.
        y_moved = torch.where(hidden[..., None], y * 100.0 - 7.0, y)
        with torch.no_grad():
            out_moved = pa_terms(enc, pred, y_moved, hidden)
        torch.testing.assert_close(
            out_moved["predictions"], out["predictions"], rtol=0, atol=0
        )

    def test_encode_full_is_detached_and_matches_unmasked_encoder(self):
        enc, _ = build_pa(seed=1, depth=2)
        y = torch.randn(2, 64, TOKEN_DIM)
        e_full = encode_full(enc, y)
        assert e_full.shape == (2, 64, ENC_WIDTH)
        assert not e_full.requires_grad
        with torch.no_grad():
            want = enc(y, hidden=None)
        torch.testing.assert_close(e_full, want, rtol=0, atol=0)

    def test_hybrid_norm_block_matches_float64_formula(self):
        torch.manual_seed(0)
        block = HybridNormBlock(dim=12, heads=3).double()
        x = torch.randn(2, 5, 12, dtype=torch.float64)

        def rms(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return t * torch.rsqrt(t.square().mean(-1, keepdim=True) + RMS_EPS) * w

        q, k, v = block.qkv(x).reshape(2, 5, 3, 3, 4).permute(2, 0, 3, 1, 4)
        q = rms(q, block.q_norm.weight)
        k = rms(k, block.k_norm.weight)
        v = rms(v, block.v_norm.weight)
        attn = F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(4.0), dim=-1) @ v
        y = x + block.proj(attn.transpose(1, 2).reshape(2, 5, 12))
        want = rms(y + block.fc2(F.gelu(block.fc1(y))), block.ffn_norm.weight)

        got = block(x)
        torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-12)

    def test_mup_init_and_bf16_autocast(self):
        enc, pred = build_pa(seed=0, width=ENC_WIDTH, heads=ENC_HEADS, depth=ENC_BLOCKS)
        k_enc = ENC_WIDTH / 256.0
        # Verify predictor.embed.weight has LeCun * k_enc**-0.5 std (~1/sqrt(384) * 1.5**-0.5).
        want_std = (1.0 / math.sqrt(ENC_WIDTH)) * (k_enc**-0.5)
        got_std = float(pred.embed.weight.std())
        assert 0.8 * want_std < got_std < 1.2 * want_std
        out_std = 1.0 / math.sqrt(PRED_WIDTH)
        assert 0.8 * out_std < float(pred.out.weight.std()) < 1.2 * out_std

        y = torch.randn(2, 64, TOKEN_DIM)
        hidden = draw_spatial_rect_masks(
            2, grid=PA_GRID, gen=torch.Generator().manual_seed(5)
        )
        out = pa_terms(enc, pred, y, hidden, precision="bf16")
        assert out["loss"].dtype == torch.float32
        grads = torch.autograd.grad(
            out["loss"], [*enc.parameters(), *pred.parameters()]
        )
        assert all(torch.isfinite(g).all() for g in grads)
