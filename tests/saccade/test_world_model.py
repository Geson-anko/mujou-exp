"""Theoretical oracle tests for exp.saccade.world_model (Stage 3 WM & ActionPredictor)."""

import math

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from exp.lib.mingru import ResidualMinGRU
from exp.saccade.pa import ENC_WIDTH, INIT_STD, RMS_EPS, TOKEN_DIM, build_pa
from exp.saccade.vae import build_vae
from exp.saccade.world_model import (
    BELIEF_DIM,
    PRED_WIDTH,
    SLOT_DIM,
    SLOT_MEM_GRID,
    ActionPredictor,
    CausalWindowViT,
    SpatialSlotMinGRU,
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

        # SpatialSlotMinGRU + slot-aligned ActionPredictor default budget.
        wm_slot, act_slot = build_world_model("spatial_slot", seed=0)
        assert isinstance(wm_slot, SpatialSlotMinGRU)
        assert wm_slot.d_model == (SLOT_MEM_GRID**2) * SLOT_DIM
        assert act_slot.slot_dim == SLOT_DIM
        assert sum(p.numel() for p in wm_slot.parameters()) > 1_000_000
        assert sum(p.numel() for p in act_slot.parameters()) < n_act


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

    @pytest.mark.parametrize(
        ("entry_mlp", "pre_norm"),
        [(True, False), (False, True), (True, True)],
        ids=["entry_mlp", "pre_norm", "entry_mlp+pre_norm"],
    )
    @pytest.mark.parametrize("zero_s0", [True, False], ids=["s0=0", "s0!=0"])
    def test_entry_mlp_and_prenorm_scan_matches_step_by_step_float64(
        self, entry_mlp: bool, pre_norm: bool, zero_s0: bool
    ):
        torch.manual_seed(10)
        wm = StatefulMinGRUStack(
            d_in_pa=16,
            grid=4,
            entry_channels=8,
            d_model=12,
            layers=4,
            entry_mlp=entry_mlp,
            entry_hidden=16,
            pre_norm=pre_norm,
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

    def test_prenorm_residual_adds_to_unnormed_stream_and_retains_unnormed_states(self):
        torch.manual_seed(11)
        wm = StatefulMinGRUStack(
            d_in_pa=8,
            grid=4,
            entry_channels=4,
            d_model=4,
            layers=2,
            entry_mlp=True,
            entry_hidden=8,
            pre_norm=True,
        ).double()
        assert wm.norms is not None and wm.out_norm is not None
        norm0 = wm.norms[0]
        layer0 = wm.rest[0]
        assert isinstance(norm0, torch.nn.RMSNorm)
        assert isinstance(layer0, ResidualMinGRU)
        assert norm0.weight is not None
        with torch.no_grad():
            norm0.weight.copy_(torch.tensor([0.5, 2.0, 1.5, 0.25], dtype=torch.float64))
            wm.out_norm.weight.copy_(
                torch.tensor([3.0, 0.5, 1.0, 2.0], dtype=torch.float64)
            )

        e_seq = torch.randn(2, 1, 16, 8, dtype=torch.float64) * 5.0
        a_seq = torch.randn(2, 1, 2, dtype=torch.float64)
        s0 = torch.randn(2, 4, dtype=torch.float64) * 3.0
        s1 = torch.randn(2, 4, dtype=torch.float64) * 3.0

        u = wm.encode_inputs(e_seq, a_seq)
        y0 = wm.first(u[:, 0], s0)
        y_in = F.rms_norm(y0, (4,), norm0.weight, eps=RMS_EPS)
        h1 = layer0.cell(F.gelu(y_in), s1)
        # Residual adds h1 to un-normed y0 (not y_in), while next_states retains (y0, h1).
        want_b = F.rms_norm(y0 + h1, (4,), wm.out_norm.weight, eps=RMS_EPS)

        b_scan, next_scan = wm(e_seq, a_seq, (s0, s1))
        b_step, next_step = wm.step_forward(u[:, 0], (s0, s1))

        torch.testing.assert_close(b_scan[:, 0], want_b, rtol=0, atol=1e-12)
        torch.testing.assert_close(b_step, want_b, rtol=0, atol=1e-12)
        torch.testing.assert_close(next_scan[0], y0, rtol=0, atol=1e-12)
        torch.testing.assert_close(next_scan[1], h1, rtol=0, atol=1e-12)
        torch.testing.assert_close(next_step[0], y0, rtol=0, atol=1e-12)
        torch.testing.assert_close(next_step[1], h1, rtol=0, atol=1e-12)

    @pytest.mark.parametrize(
        ("entry_mlp", "pre_norm"),
        [(True, False), (False, True), (True, True)],
    )
    def test_make_traces_raises_for_entry_mlp_or_pre_norm(
        self, entry_mlp: bool, pre_norm: bool
    ):
        wm = StatefulMinGRUStack(
            d_in_pa=16,
            grid=4,
            entry_channels=8,
            d_model=12,
            layers=2,
            entry_mlp=entry_mlp,
            entry_hidden=16,
            pre_norm=pre_norm,
        )
        with pytest.raises(ValueError, match="MinGRUTrace"):
            wm.make_traces((1,))

    @pytest.mark.parametrize("param", ["mup", "sp"])
    def test_init_mingru_stack_mup_scaling_and_bf16_autocast(self, param: str):
        wm_small, _ = build_world_model(
            "mingru",
            seed=0,
            d_belief=512,
            entry_hidden=512,
            entry_mlp=True,
            pre_norm=True,
            param=param,
        )
        wm_big, _ = build_world_model(
            "mingru",
            seed=0,
            d_belief=2048,
            entry_hidden=1024,
            entry_mlp=True,
            pre_norm=True,
            param=param,
        )
        assert isinstance(wm_small, StatefulMinGRUStack)
        assert isinstance(wm_big, StatefulMinGRUStack)
        assert wm_small.entry_mlp is not None and wm_big.entry_mlp is not None
        assert wm_small.norms is not None and wm_big.norms is not None
        assert wm_small.out_norm is not None and wm_big.out_norm is not None

        for wm, d_belief, entry_hidden in (
            (wm_small, 512, 512),
            (wm_big, 2048, 1024),
        ):
            assert wm.entry_mlp is not None
            assert wm.norms is not None and wm.out_norm is not None
            lin0 = wm.entry_mlp[0]
            lin2 = wm.entry_mlp[2]
            assert isinstance(lin0, torch.nn.Linear) and isinstance(
                lin2, torch.nn.Linear
            )
            k_wm = d_belief / 256.0
            k_entry = entry_hidden / 256.0
            entry_std = INIT_STD * (k_entry**-0.5 if param == "mup" else 1.0)
            wm_std = INIT_STD * (k_wm**-0.5 if param == "mup" else 1.0)

            assert 0.8 * INIT_STD < float(lin0.weight.detach().std()) < 1.2 * INIT_STD
            assert torch.equal(lin0.bias, torch.zeros_like(lin0.bias))
            assert 0.8 * entry_std < float(lin2.weight.detach().std()) < 1.2 * entry_std
            assert torch.equal(lin2.bias, torch.zeros_like(lin2.bias))
            for lin in (wm.first.gate, wm.first.candidate):
                assert (
                    0.8 * entry_std < float(lin.weight.detach().std()) < 1.2 * entry_std
                )
                assert torch.equal(lin.bias, torch.zeros_like(lin.bias))
            for layer in wm.rest:
                assert isinstance(layer, ResidualMinGRU)
                for lin in (layer.cell.gate, layer.cell.candidate):
                    assert (
                        0.8 * wm_std < float(lin.weight.detach().std()) < 1.2 * wm_std
                    )
                    assert torch.equal(lin.bias, torch.zeros_like(lin.bias))
            for norm in wm.norms:
                assert isinstance(norm, torch.nn.RMSNorm)
                assert norm.weight is not None
                assert torch.equal(norm.weight, torch.ones_like(norm.weight))
            assert wm.out_norm.weight is not None
            assert torch.equal(wm.out_norm.weight, torch.ones_like(wm.out_norm.weight))

        # pre_norm=True without entry_mlp keeps first at INIT_STD.
        wm_prenorm, _ = build_world_model(
            "mingru",
            seed=0,
            d_belief=1024,
            entry_mlp=False,
            pre_norm=True,
            param="mup",
        )
        assert isinstance(wm_prenorm, StatefulMinGRUStack)
        assert (
            0.8 * INIT_STD
            < float(wm_prenorm.first.gate.weight.detach().std())
            < 1.2 * INIT_STD
        )

        # Verify bf16 autocast runs cleanly with finite gradients.
        e_seq = torch.randn(2, 3, 64, ENC_WIDTH, dtype=torch.float32)
        a_seq = torch.rand(2, 3, 2, dtype=torch.float32) * 2.0 - 1.0
        with torch.autocast("cpu", dtype=torch.bfloat16):
            b_seq, next_states = wm_small(e_seq, a_seq)
        assert torch.isfinite(b_seq).all()
        loss = b_seq.float().square().mean() + sum(
            s.float().square().mean() for s in next_states
        )
        loss.backward()
        for p in wm_small.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()


class TestSpatialSlotMinGRU:
    @pytest.mark.parametrize("zero_s0", [True, False], ids=["s0=0", "s0!=0"])
    def test_scan_matches_step_by_step_with_mid_chunk_resets_float64(
        self, zero_s0: bool
    ):
        torch.manual_seed(0)
        wm = SpatialSlotMinGRU(
            d_in_pa=16,
            grid=4,
            entry_channels=8,
            mem_grid=2,
            d_slot=6,
            slot_sigma=0.4,
            entry_hidden=12,
            layers=4,
        ).double()
        b, length = 3, 7
        e_seq = torch.randn(b, length, 16, 16, dtype=torch.float64, requires_grad=True)
        a_seq = (
            torch.rand(b, length, 2, dtype=torch.float64) * 2.0 - 1.0
        ).requires_grad_()
        if zero_s0:
            states = tuple(
                torch.zeros(b, 4, 6, dtype=torch.float64, requires_grad=True)
                for _ in range(4)
            )
        else:
            states = tuple(
                torch.randn(b, 4, 6, dtype=torch.float64, requires_grad=True)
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

        z_in, w = wm.encode_inputs(e_seq, a_seq)
        cur = states
        outs: list[Tensor] = []
        for t in range(length):
            bt, cur = wm.step_forward((z_in[:, t], w[:, t]), cur, reset=resets[:, t])
            outs.append(bt)
        b_ref = torch.stack(outs, dim=1)
        next_ref = cur

        torch.testing.assert_close(b_scan, b_ref, rtol=0, atol=1e-12)
        for s_g, s_w in zip(next_scan, next_ref, strict=True):
            torch.testing.assert_close(s_g, s_w, rtol=0, atol=1e-12)

        w_out = torch.randn_like(b_scan)
        w_next = [torch.randn_like(s) for s in next_scan]
        loss_scan = (b_scan * w_out).sum() + sum(
            (s * w_t).sum() for s, w_t in zip(next_scan, w_next, strict=True)
        )
        loss_ref = (b_ref * w_out).sum() + sum(
            (s * w_t).sum() for s, w_t in zip(next_ref, w_next, strict=True)
        )

        wrt = [e_seq, a_seq, *states, *wm.parameters()]
        g_scan = torch.autograd.grad(loss_scan, wrt)
        g_ref = torch.autograd.grad(loss_ref, wrt)
        for ga, gb in zip(g_scan, g_ref, strict=True):
            torch.testing.assert_close(ga, gb, rtol=0, atol=1e-12)

    def test_slot_centers_and_localization_invariance_float64(self):
        wm = SpatialSlotMinGRU(
            d_in_pa=16,
            grid=4,
            entry_channels=8,
            mem_grid=4,
            d_slot=8,
            slot_sigma=0.05,
            entry_hidden=12,
            layers=3,
        ).double()
        # Check exact 4x4 row-major centers {-0.75, -0.25, 0.25, 0.75}^2.
        expected_c0 = torch.tensor([-0.75, -0.75], dtype=torch.float64)
        expected_c15 = torch.tensor([0.75, 0.75], dtype=torch.float64)
        torch.testing.assert_close(
            wm.slot_centers[0].double(), expected_c0, rtol=0, atol=1e-12
        )
        torch.testing.assert_close(
            wm.slot_centers[15].double(), expected_c15, rtol=0, atol=1e-12
        )

        # Gaze focused exactly on slot 0 (-0.75, -0.75): w[0] == 1, w[15] ~ 0.
        torch.manual_seed(3)
        e_seq = torch.randn(1, 3, 16, 16, dtype=torch.float64)
        a_seq = expected_c0.view(1, 1, 2).expand(1, 3, 2).clone()
        _, w = wm.encode_inputs(e_seq, a_seq)
        assert float(w[0, 0, 0, 0]) == pytest.approx(1.0, abs=1e-12)
        dist2_15 = float((expected_c0 - expected_c15).square().sum())
        want_w15 = math.exp(-dist2_15 / (2.0 * 0.05 * 0.05))
        assert float(w[0, 0, 15, 0]) == pytest.approx(want_w15, abs=1e-12)
        assert float(w[0, 0, 15, 0]) < 1e-100

        # Non-zero initial state in distant slot 15 must be preserved when w_15 -> 0
        # (output b_15 equals the sum of preserved per-layer residual states).
        states = tuple(torch.randn(1, 16, 8, dtype=torch.float64) for _ in range(3))
        b_out, next_states = wm(e_seq, a_seq, states)
        b_slots = b_out.reshape(1, 3, 16, 8)
        expected_b15 = sum(s[:, 15, :] for s in states)
        assert isinstance(expected_b15, Tensor)
        torch.testing.assert_close(
            b_slots[:, :, 15, :],
            expected_b15[:, None, :].expand(1, 3, 8),
            rtol=0,
            atol=1e-12,
        )
        for s_in, s_out in zip(states, next_states, strict=True):
            torch.testing.assert_close(
                s_out[:, 15, :], s_in[:, 15, :], rtol=0, atol=1e-12
            )

        # Perturbing e_seq changes slot 0 but leaves distant slot 15 invariant.
        e_pert = e_seq + 10.0
        b_pert, _ = wm(e_pert, a_seq, states)
        b_pert_slots = b_pert.reshape(1, 3, 16, 8)
        assert (b_pert_slots[:, :, 0, :] - b_slots[:, :, 0, :]).abs().max() > 1e-3
        torch.testing.assert_close(
            b_pert_slots[:, :, 15, :], b_slots[:, :, 15, :], rtol=0, atol=1e-12
        )

    def test_slot_emb_initialized_and_bf16_autocast_runs_cleanly(self):
        torch.manual_seed(4)
        wm = SpatialSlotMinGRU(
            d_in_pa=16,
            grid=4,
            entry_channels=8,
            mem_grid=2,
            d_slot=16,
            entry_hidden=16,
            layers=2,
        )
        assert torch.isfinite(wm.slot_emb).all()
        assert float(wm.slot_emb.detach().std()) > 0.005

        e_seq = torch.randn(2, 3, 16, 16, dtype=torch.float32)
        a_seq = torch.rand(2, 3, 2, dtype=torch.float32) * 2.0 - 1.0
        states = wm.init_state(2, dtype=torch.float32)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            b_seq, next_states = wm(e_seq, a_seq, states)
        assert torch.isfinite(b_seq).all()
        loss = b_seq.float().square().mean() + sum(
            s.float().square().mean() for s in next_states
        )
        loss.backward()
        for p in wm.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()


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
        assert 0.8 * out_std < float(pred.out.weight.detach().std()) < 1.2 * out_std
        assert (
            0.8 * mem_std < float(pred.mem_proj.weight.detach().std()) < 1.2 * mem_std
        )

    def test_slot_mode_shape_init_scaling_and_validation(self):
        torch.manual_seed(0)
        pred = ActionPredictor(
            d_belief=16 * 128,
            width=PRED_WIDTH,
            target_dim=ENC_WIDTH,
            mem_grid=4,
            slot_dim=128,
        )
        assert pred.mem_proj.weight.shape == (PRED_WIDTH, 128)
        b = torch.randn(3, 16 * 128)
        a_q = torch.rand(3, 2) * 2.0 - 1.0
        dt = torch.tensor([0, 2, -4])
        out = pred(b, a_q, dt)
        assert out.shape == (3, 64, ENC_WIDTH)

        mem_std = INIT_STD * ((128 / 64.0) ** -0.5)
        assert (
            0.8 * mem_std < float(pred.mem_proj.weight.detach().std()) < 1.2 * mem_std
        )

        with pytest.raises(ValueError, match="mem_slots"):
            ActionPredictor(d_belief=512, mem_grid=4, slot_dim=64)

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
        assert float(loss0.detach()) == 0.0
        g0 = torch.autograd.grad(loss0, pred)[0]
        assert torch.equal(g0, torch.zeros_like(g0))

    @pytest.mark.parametrize("param", ["mup", "sp"])
    def test_scaled_width_and_depth_init_and_depth1_backward_compat(self, param: str):
        torch.manual_seed(0)
        pred = ActionPredictor(
            d_belief=512,
            width=512,
            heads=8,
            depth=3,
            target_dim=ENC_WIDTH,
            param=param,
        )
        assert len(pred.extra_blocks) == 2
        b = torch.randn(3, 512)
        a_q = torch.rand(3, 2) * 2.0 - 1.0
        dt = torch.tensor([0, 2, 8])
        out = pred(b, a_q, dt)
        assert out.shape == (3, 64, ENC_WIDTH)

        k_pred = 512.0 / 256.0
        scale = k_pred**-0.5 if param == "mup" else 1.0
        hid_std = INIT_STD * scale
        out_std = (1.0 / math.sqrt(512.0)) * scale
        mem_std = INIT_STD * ((512.0 / 256.0) ** -0.5)

        cond0 = pred.cond_mlp[0]
        cond2 = pred.cond_mlp[2]
        assert isinstance(cond0, torch.nn.Linear) and isinstance(cond2, torch.nn.Linear)
        assert 0.8 * INIT_STD < float(cond0.weight.detach().std()) < 1.2 * INIT_STD
        assert 0.8 * hid_std < float(cond2.weight.detach().std()) < 1.2 * hid_std
        for blk in (pred.block, *pred.extra_blocks):
            for mod in blk.modules():
                if isinstance(mod, torch.nn.Linear):
                    assert (
                        0.8 * hid_std < float(mod.weight.detach().std()) < 1.2 * hid_std
                    )
        assert 0.8 * out_std < float(pred.out.weight.detach().std()) < 1.2 * out_std
        assert (
            0.8 * mem_std < float(pred.mem_proj.weight.detach().std()) < 1.2 * mem_std
        )

        # depth=1 keeps state_dict backward compatible (no extra_blocks keys).
        pred_d1 = ActionPredictor(
            d_belief=BELIEF_DIM, width=PRED_WIDTH, depth=1, target_dim=ENC_WIDTH
        )
        assert len(pred_d1.extra_blocks) == 0
        assert not any(k.startswith("extra_blocks") for k in pred_d1.state_dict())

        with pytest.raises(ValueError, match="depth"):
            ActionPredictor(depth=0)
