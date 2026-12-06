"""Theoretical oracle tests for exp.saccade.world_model (Stage 3 WM & ActionPredictor)."""

import math

import pytest
import torch
from torch import Tensor

from exp.saccade.pa import ENC_WIDTH, INIT_STD, TOKEN_DIM, build_pa
from exp.saccade.vae import build_vae
from exp.saccade.world_model import (
    BELIEF_DIM,
    PRED_WIDTH,
    ActionPredictor,
    CausalWindowViT,
    StatefulMinGRUStack,
    build_world_model,
    encode_lag,
    wm_loss,
)


def _step_by_step_oracle(
    wm: StatefulMinGRUStack,
    e_seq: Tensor,
    a_seq: Tensor,
    states: tuple[Tensor, ...],
    resets: Tensor,
) -> tuple[Tensor, tuple[Tensor, ...]]:
    """Explicit step-by-step forward oracle with mid-chunk resets."""
    u_seq = wm.encode_inputs(e_seq, a_seq)
    b, length, _ = u_seq.shape
    cur = states
    outs: list[Tensor] = []
    for t in range(length):
        y_t, cur = wm.step_forward(u_seq[:, t], cur, reset=resets[:, t])
        outs.append(y_t)
    assert len(outs) == length and b == u_seq.shape[0]
    return torch.stack(outs, dim=1), cur


class TestParameterCounts:
    def test_exact_backbone_and_total_parameter_budget(self):
        vae = build_vae(seed=0)
        enc, pred_pa = build_pa(seed=0)
        wm_gru, act_pred = build_world_model("mingru", seed=0)
        wm_vit, _ = build_world_model("window_vit", seed=0)

        n_vae = sum(p.numel() for p in vae.parameters())
        n_pa = sum(p.numel() for p in enc.parameters()) + sum(
            p.numel() for p in pred_pa.parameters()
        )
        n_gru = sum(p.numel() for p in wm_gru.parameters())
        n_vit = sum(p.numel() for p in wm_vit.parameters())
        n_act = sum(p.numel() for p in act_pred.parameters())

        assert sum(p.numel() for p in wm_gru.entry_conv.parameters()) == 196_736
        assert n_gru == 3_872_896
        assert n_vit == 4_728_448
        assert n_act == 3_353_728

        total_gru = n_vae + n_pa + n_gru + n_act
        total_vit = n_vae + n_pa + n_vit + n_act
        assert total_gru == 19_095_092
        assert total_vit == 19_950_644
        assert 16_000_000 <= total_gru <= 20_000_000
        assert 16_000_000 <= total_vit <= 20_000_000

        # No-PA ablation (d_in_pa=32, target_dim=32) keeps Stage 3 capacity intact.
        wm_nopa, act_nopa = build_world_model(
            "mingru", seed=0, d_in_pa=TOKEN_DIM, target_dim=TOKEN_DIM
        )
        total_nopa = (
            n_vae
            + sum(p.numel() for p in wm_nopa.parameters())
            + sum(p.numel() for p in act_nopa.parameters())
        )
        assert 7_000_000 <= total_nopa <= 7_600_000


class TestStatefulMinGRUStack:
    @pytest.mark.parametrize("zero_s0", [True, False], ids=["s0=0", "s0!=0"])
    def test_scan_matches_step_by_step_with_mid_chunk_resets_float64(
        self, zero_s0: bool
    ):
        torch.manual_seed(0)
        wm = StatefulMinGRUStack(
            d_in_pa=16, grid=4, entry_channels=8, d_model=12, layers=4
        ).double()
        b, length = 3, 7
        e_seq = torch.randn(b, length, 16, 16, dtype=torch.float64, requires_grad=True)
        a_seq = torch.randn(b, length, 2, dtype=torch.float64, requires_grad=True)
        if zero_s0:
            states = tuple(
                torch.zeros(b, 12, dtype=torch.float64, requires_grad=True)
                for _ in range(4)
            )
        else:
            states = tuple(
                torch.randn(b, 12, dtype=torch.float64, requires_grad=True)
                for _ in range(4)
            )
        resets = torch.tensor(
            [
                [False, False, True, False, False, True, False],
                [True, False, False, True, False, False, False],
                [False, False, False, False, False, False, True],
            ]
        )

        b_scan, next_scan = wm(e_seq, a_seq, states, resets)
        b_ref, next_ref = _step_by_step_oracle(wm, e_seq, a_seq, states, resets)

        torch.testing.assert_close(b_scan, b_ref, rtol=0, atol=1e-12)
        for s_g, s_w in zip(next_scan, next_ref, strict=True):
            torch.testing.assert_close(s_g, s_w, rtol=0, atol=1e-12)

        w_out = torch.randn_like(b_scan)
        w_next = [torch.randn_like(s) for s in next_scan]
        loss_scan = (b_scan * w_out).sum() + sum(
            (s * w).sum() for s, w in zip(next_scan, w_next, strict=True)
        )
        loss_ref = (b_ref * w_out).sum() + sum(
            (s * w).sum() for s, w in zip(next_ref, w_next, strict=True)
        )

        wrt = [e_seq, a_seq, *states, *wm.parameters()]
        g_scan = torch.autograd.grad(loss_scan, wrt)
        g_ref = torch.autograd.grad(loss_ref, wrt)
        for ga, gb in zip(g_scan, g_ref, strict=True):
            torch.testing.assert_close(ga, gb, rtol=0, atol=1e-12)

    @pytest.mark.parametrize("do_reset", [False, True], ids=["keep", "reset"])
    def test_4layer_step_trace_matches_1step_bptt_float64(self, do_reset: bool):
        torch.manual_seed(2)
        wm = StatefulMinGRUStack(
            d_in_pa=16, grid=4, entry_channels=8, d_model=10, layers=4
        ).double()
        b = 2
        e_t = torch.randn(b, 16, 16, dtype=torch.float64)
        a_t = torch.randn(b, 2, dtype=torch.float64)
        states = tuple(torch.randn(b, 10, dtype=torch.float64) for _ in range(4))
        reset = torch.tensor([do_reset, False])
        delta_top = torch.randn(b, 10, dtype=torch.float64)

        traces = wm.make_traces((b,))
        # Prime traces with an earlier step so reset behavior is genuinely tested.
        wm.advance_traces(torch.randn_like(e_t), torch.randn_like(a_t), states, traces)

        b_trace, next_trace, got_grads = wm.step_trace(
            e_t, a_t, states, traces, reset=reset, delta_top=delta_top
        )
        assert got_grads is not None

        # Compare against 1-step BPTT starting from states (with pre-step reset).
        b_seq, next_bptt = wm(e_t[:, None], a_t[:, None], states, resets=reset[:, None])
        torch.testing.assert_close(b_trace, b_seq[:, 0], rtol=0, atol=1e-12)
        for sg, sw in zip(next_trace, next_bptt, strict=True):
            torch.testing.assert_close(sg, sw, rtol=0, atol=1e-12)

        # In 1-step BPTT starting from `states` (not the earlier primed step),
        # only step_trace without prior trace history matches full multi-step BPTT;
        # so when do_reset=True on stream 0, isolate stream 0!
        if not do_reset:
            # Verify 2-step exactness on 1-layer or 1-step exactness when traces are fresh:
            fresh_traces = wm.make_traces((b,))
            b_fresh, _, fresh_grads = wm.step_trace(
                e_t, a_t, states, fresh_traces, reset=reset, delta_top=delta_top
            )
            assert fresh_grads is not None
            torch.testing.assert_close(b_fresh, b_seq[:, 0], rtol=0, atol=1e-12)
            want_grads = torch.autograd.grad(
                (b_seq[:, 0] * delta_top).sum(), list(wm.parameters())
            )
            for gg, gw in zip(fresh_grads, want_grads, strict=True):
                torch.testing.assert_close(gg, gw, rtol=0, atol=1e-12)
        else:
            # Stream 0 had reset=True, so its accumulated trace was wiped before step t.
            # Zero out delta_top on stream 1 to check stream 0 matches 1-step BPTT from 0.
            d_zero_1 = torch.stack([delta_top[0], torch.zeros_like(delta_top[1])])
            grads_s0 = wm.trace_grads(
                e_t,
                a_t,
                tuple(torch.where(reset[:, None], 0.0, s) for s in states),
                traces,
                d_zero_1,
            )
            want_s0 = torch.autograd.grad(
                (b_seq[0, 0] * delta_top[0]).sum(), list(wm.parameters())
            )
            for gg, gw in zip(grads_s0, want_s0, strict=True):
                torch.testing.assert_close(gg, gw, rtol=0, atol=1e-12)

    def test_1layer_multistep_trace_with_mid_sequence_reset_matches_bptt_float64(self):
        torch.manual_seed(5)
        wm = StatefulMinGRUStack(
            d_in_pa=16, grid=4, entry_channels=8, d_model=10, layers=1
        ).double()
        b, length = 2, 6
        e_seq = torch.randn(b, length, 16, 16, dtype=torch.float64)
        a_seq = torch.randn(b, length, 2, dtype=torch.float64)
        deltas = torch.randn(b, length, 10, dtype=torch.float64)
        resets = torch.tensor(
            [
                [False, False, True, False, False, False],
                [False, True, False, False, True, False],
            ]
        )

        # Hold entry_conv inputs constant across steps to isolate exact MinGRU RTRL.
        with torch.no_grad():
            u_seq = wm.encode_inputs(e_seq, a_seq)
        traces = wm.make_traces((b,))
        states = wm.init_state(b)
        got_cell_grads = [torch.zeros_like(p) for p in wm.first.parameters()]
        for t in range(length):
            b_t, states, grads_t = wm.step_trace(
                e_seq[:, t],
                a_seq[:, t],
                states,
                traces,
                reset=resets[:, t],
                delta_top=deltas[:, t],
            )
            assert grads_t is not None
            cell_grads_t = grads_t[len(list(wm.entry_conv.parameters())) :]
            got_cell_grads = [
                acc + g for acc, g in zip(got_cell_grads, cell_grads_t, strict=True)
            ]

        # Exact BPTT over u_seq (with entry_conv held).
        b_seq, _ = wm.scan_vectors(u_seq.detach(), wm.init_state(b), resets)
        want_cell_grads = torch.autograd.grad(
            (b_seq * deltas).sum(), list(wm.first.parameters())
        )
        for gg, gw in zip(got_cell_grads, want_cell_grads, strict=True):
            torch.testing.assert_close(gg, gw, rtol=0, atol=1e-12)

    def test_trace_state_dict_resumes_identically(self):
        torch.manual_seed(6)
        wm = StatefulMinGRUStack(
            d_in_pa=16, grid=4, entry_channels=8, d_model=8, layers=2
        ).double()
        e_seq = torch.randn(2, 5, 16, 16, dtype=torch.float64)
        a_seq = torch.randn(2, 5, 2, dtype=torch.float64)
        delta = torch.randn(2, 8, dtype=torch.float64)

        tr_a = wm.make_traces((2,))
        st = wm.init_state(2)
        for t in range(3):
            _, st, _ = wm.step_trace(e_seq[:, t], a_seq[:, t], st, tr_a)

        saved = [{k: v.clone() for k, v in tr.state_dict().items()} for tr in tr_a]
        tr_b = wm.make_traces((2,))
        for tr, sd in zip(tr_b, saved, strict=True):
            tr.load_state_dict(sd)

        st_a, st_b = st, tuple(s.clone() for s in st)
        for t in range(3, 5):
            _, st_a, ga = wm.step_trace(
                e_seq[:, t], a_seq[:, t], st_a, tr_a, delta_top=delta
            )
            _, st_b, gb = wm.step_trace(
                e_seq[:, t], a_seq[:, t], st_b, tr_b, delta_top=delta
            )
            assert ga is not None and gb is not None
            for a_g, b_g in zip(ga, gb, strict=True):
                assert torch.equal(a_g, b_g)


class TestCausalWindowViT:
    def test_causality_and_segment_isolation_float64(self):
        torch.manual_seed(1)
        vit = CausalWindowViT(
            d_in_pa=16,
            grid=4,
            entry_channels=8,
            width=24,
            heads=3,
            depth=2,
            d_out=12,
            window=8,
        ).double()
        e_seq = torch.randn(2, 6, 16, 16, dtype=torch.float64)
        a_seq = torch.randn(2, 6, 2, dtype=torch.float64)
        resets = torch.tensor(
            [
                [False, False, False, True, False, False],
                [False, False, True, False, False, False],
            ]
        )

        with torch.no_grad():
            base = vit(e_seq, a_seq, resets=resets)

            # Causality: perturbing t >= 4 does not touch t < 4.
            e_fut = e_seq.clone()
            e_fut[:, 4:] += 50.0
            out_fut = vit(e_fut, a_seq, resets=resets)
            torch.testing.assert_close(out_fut[:, :4], base[:, :4], rtol=0, atol=1e-12)

            # Segment isolation on sample 0 (cut at t=3): perturbing seg 0 leaves seg 1 untouched.
            e_seg = e_seq.clone()
            e_seg[0, :3] -= 25.0
            out_seg = vit(e_seg, a_seq, resets=resets)
            torch.testing.assert_close(out_seg[0, 3:], base[0, 3:], rtol=0, atol=1e-12)

    def test_forward_windows_translation_invariance_and_prefix_parity(self):
        torch.manual_seed(9)
        w = 4
        vit = CausalWindowViT(
            d_in_pa=16,
            grid=4,
            entry_channels=8,
            width=24,
            heads=3,
            depth=2,
            d_out=12,
            window=w,
        ).double()
        e_seq = torch.randn(1, 10, 16, 16, dtype=torch.float64)
        a_seq = torch.randn(1, 10, 2, dtype=torch.float64)
        # Segment 0: steps 0..4; Segment 1: steps 5..9.
        resets = torch.zeros(1, 10, dtype=torch.bool)
        resets[0, 5] = True

        with torch.no_grad():
            out_win = vit.forward_windows(e_seq, a_seq, prefix_len=0, resets=resets)
            # Every step in segment 1 must match running forward() on segment 1 alone (up to window w).
            seg1_alone = vit(e_seq[:, 5:], a_seq[:, 5:])
            for k in range(w):
                torch.testing.assert_close(
                    out_win[:, 5 + k], seg1_alone[:, k], rtol=0, atol=1e-12
                )
            # Step 9 (5th token of segment 1) sees window [6..9] == fresh clip [6..9].
            clip_6_10 = vit(e_seq[:, 6:10], a_seq[:, 6:10])
            torch.testing.assert_close(
                out_win[:, 9], clip_6_10[:, -1], rtol=0, atol=1e-12
            )

            # Chunk evaluation with prefix_len=3 matches prefix_len=0[:, 3:].
            out_chunk = vit.forward_windows(e_seq, a_seq, prefix_len=3, resets=resets)
            torch.testing.assert_close(out_chunk, out_win[:, 3:], rtol=0, atol=1e-12)


class TestActionPredictor:
    def test_output_shape_lag_encoding_and_init_scaling(self):
        torch.manual_seed(0)
        pred = ActionPredictor(
            d_belief=BELIEF_DIM, width=PRED_WIDTH, target_dim=ENC_WIDTH
        )
        b = torch.randn(4, BELIEF_DIM)
        a_q = torch.rand(4, 2) * 2.0 - 1.0
        dt = torch.tensor([0, 1, -1, 8])
        out = pred(b, a_q, dt)
        assert out.shape == (4, 64, ENC_WIDTH)

        # Lag encoding properties.
        ell = encode_lag(torch.tensor([-4, -1, 0, 1, 4]))
        assert ell.dtype == torch.float64
        torch.testing.assert_close(
            ell, torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0], dtype=torch.float64)
        )

        # Init std checks: LeCun on out, INIT_STD * (512/256)**-0.5 on mem_proj.
        out_std = 1.0 / math.sqrt(PRED_WIDTH)
        mem_std = INIT_STD * ((BELIEF_DIM / 256.0) ** -0.5)
        assert 0.8 * out_std < float(pred.out.weight.std()) < 1.2 * out_std
        assert 0.8 * mem_std < float(pred.mem_proj.weight.std()) < 1.2 * mem_std

    def test_wm_loss_detaches_target_and_masks_invalid_rows(self):
        pred = torch.randn(4, 64, 16, dtype=torch.float64, requires_grad=True)
        tgt = torch.randn(4, 64, 16, dtype=torch.float64, requires_grad=True)
        valid = torch.tensor([True, False, True, False])

        # Inject NaNs in invalid target rows.
        tgt_nan = torch.where(valid[:, None, None], tgt, float("nan"))
        loss = wm_loss(pred, tgt_nan, valid)
        want = (pred[valid] - tgt[valid].detach()).square().mean()
        torch.testing.assert_close(loss, want, rtol=0, atol=1e-12)

        g_pred = torch.autograd.grad(loss, pred)[0]
        assert torch.isfinite(g_pred).all()
        assert torch.equal(g_pred[~valid], torch.zeros_like(g_pred[~valid]))
        assert tgt.grad is None

        # All-invalid mask yields 0 loss and exact 0 gradient.
        all_false = torch.zeros(4, dtype=torch.bool)
        loss0 = wm_loss(pred, tgt_nan, all_false)
        assert float(loss0) == 0.0
        g0 = torch.autograd.grad(loss0, pred)[0]
        assert torch.equal(g0, torch.zeros_like(g0))
